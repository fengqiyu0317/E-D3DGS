// CUTLASS SM80 async-copy staging with the existing FP16 WMMA arithmetic.
// Two 16x128 half weight stages alias the first-head output scratch. Each
// deformation group supplies its own 128-thread barrier, including in mixed.
// Include inside deform.cu's anonymous namespace after Scratch/deform_sync.
template<int CacheGlobal>
__device__ __forceinline__ void first_weight_stage(
    half* destination, const half* weight, int k, int tid) {
    constexpr auto cache = CacheGlobal ? cutlass::arch::CacheOperation::Global
                                      : cutlass::arch::CacheOperation::Always;
#pragma unroll
    for (int vector = tid; vector < Width * 2; vector += Threads) {
        const int column = vector / 2, offset = (vector % 2) * 8;
        cutlass::arch::cp_async<16, cache>(destination + column * 16 + offset,
                                         weight + column * Width + k + offset);
    }
}

template<int KUnroll = 8, int Barrier = 0>
__device__ __forceinline__ void first_head(
    Scratch& s, const half* weight, int tid) {
    namespace wmma = nvcuda::wmma;
    static_assert(2 * 16 * Width * sizeof(half) <= sizeof(s.hidden),
                  "two async weight stages must fit existing shared scratch");
    half* stages = reinterpret_cast<half*>(s.hidden);
    const int warp = tid / 32;
    wmma::fragment<wmma::accumulator, 16,16,16,half> acc[2];
    wmma::fill_fragment(acc[0], __float2half_rn(0.0f));
    wmma::fill_fragment(acc[1], __float2half_rn(0.0f));
    first_weight_stage<ED3DGS_CUTLASS_CACHE_GLOBAL>(stages, weight, 0, tid);
    cutlass::arch::cp_async_fence();
#pragma unroll KUnroll
    for (int step = 0; step < Width / 16; ++step) {
        cutlass::arch::cp_async_wait<0>();
        deform_sync<Barrier>();
        half* current = stages + (step & 1) * 16 * Width;
        if (step + 1 < Width / 16) {
            first_weight_stage<ED3DGS_CUTLASS_CACHE_GLOBAL>(
                stages + ((step + 1) & 1) * 16 * Width, weight, (step + 1) * 16, tid);
            cutlass::arch::cp_async_fence();
        }
        wmma::fragment<wmma::matrix_a, 16,16,16,half,wmma::row_major> a;
        wmma::load_matrix_sync(a, s.activated + step * 16, ActivatedStride);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int column = warp * 16 + q * 64;
            wmma::fragment<wmma::matrix_b, 16,16,16,half,wmma::col_major> b;
            wmma::load_matrix_sync(b, current + column * 16, 16);
            wmma::mma_sync(acc[q], a, b, acc[q]);
        }
    }
    // No warp may overwrite the aliased weight stages before all consumers
    // have completed their final shared loads.
    deform_sync<Barrier>();
#pragma unroll
    for (int q = 0; q < 2; ++q)
        wmma::store_matrix_sync(stages + warp * 16 + q * 64, acc[q],
                               ActivatedStride, wmma::mem_row_major);
}
