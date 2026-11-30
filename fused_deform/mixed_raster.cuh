// Inference Raster adapter derived from GRAPHDECO forward.cu and the local
// 4DGaussians tacker_forward.cuh / tacker_mixed.cu ABI-v11 implementation.
// Original GRAPHDECO license: ../submodules/diff-gaussian-rasterization/LICENSE.md.
// Included inside deform.cu's anonymous namespace after deform_tile().
struct RasterParameters {
    const float2* xy;
    const float* rgb;
    const float4* conic;
    const uint2* ranges;
    const uint32_t* points;
    const float* background;
    float* image;
    int width, height, grid_x, tiles;
};
struct __align__(32) RasterScratch {
    float2 xy[256];
    float4 conic[256];
    float4 rgb[256];
};

template<int Barrier = 1>
__device__ __forceinline__ void raster_sync() {
    asm volatile("bar.sync %0, 256;" :: "n"(Barrier) : "memory");
}
template<int Barrier = 1>
__device__ __forceinline__ unsigned raster_done(bool done) {
    unsigned count;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; "
                 "bar.red.popc.u32 %0, %2, 256, p; }"
                 : "=r"(count) : "r"(static_cast<unsigned>(done)), "n"(Barrier) : "memory");
    return count;
}

template<int Barrier = 1>
__device__ __forceinline__ void raster_tiles(
    const RasterParameters& r, RasterScratch& s, int tid,
    int group = 0, int groups = 1, int64_t* ticks = nullptr) {
    for (int tile = blockIdx.x + group*gridDim.x; tile < r.tiles; tile += groups*gridDim.x) {
        const unsigned long long start_tick = ticks ? clock64() : 0;
        const int x = (tile % r.grid_x) * 16 + tid % 16;
        const int y = (tile / r.grid_x) * 16 + tid / 16;
        const bool inside = x < r.width && y < r.height;
        bool done = !inside;
        const uint2 range = r.ranges[tile];
        const int length = range.y - range.x;
        float t = 1.0f, red = 0.0f, green = 0.0f, blue = 0.0f;
        for (int start = 0; start < length; start += 256) {
            if (raster_done<Barrier>(done) == 256) break;
            if (start + tid < length) {
                const unsigned id = r.points[range.x + start + tid];
                s.xy[tid] = r.xy[id];
                s.conic[tid] = r.conic[id];
                s.rgb[tid] = make_float4(r.rgb[static_cast<size_t>(id)*3],
                                        r.rgb[static_cast<size_t>(id)*3+1],
                                        r.rgb[static_cast<size_t>(id)*3+2],0.0f);
            }
            raster_sync<Barrier>();
            const int batch = min(256,length-start);
            for (int j = 0; !done && j < batch; ++j) {
                const float4 c = s.conic[j];
                const float2 xy = s.xy[j];
                const float dx = xy.x-x, dy = xy.y-y;
                const float quadratic = fmaf(c.x,dx*dx,c.z*(dy*dy));
                const float power = fmaf(-c.y,dx*dy,-0.5f*quadratic);
                if (power > 0.0f || (c.w <= 1.0f && power < -5.55f)) continue;
                const float alpha = fminf(0.99f,c.w*__expf(power));
                if (alpha < 1.0f/255.0f) continue;
                const float next_t = fmaf(-alpha,t,t);
                if (next_t < 0.0001f) { done = true; continue; }
                const float4 rgb = s.rgb[j];
                const float weight = alpha*t;
                red = fmaf(rgb.x,weight,red);
                green = fmaf(rgb.y,weight,green);
                blue = fmaf(rgb.z,weight,blue);
                t = next_t;
            }
        }
        if (inside) {
            const int pixel = y*r.width+x, pixels = r.width*r.height;
            r.image[pixel] = red+t*r.background[0];
            r.image[pixels+pixel] = green+t*r.background[1];
            r.image[2*pixels+pixel] = blue+t*r.background[2];
        }
        raster_sync<Barrier>();
        if (ticks && tid == 0) ticks[tile] = clock64()-start_tick;
    }
}

// Select the busiest Raster tile in each group to carry an additional Deform
// tile, as v11 does. Strict '>' gives deterministic ties and unique ownership.
__device__ __forceinline__ int extra_deform_rank(
    const uint2* ranges, int raster_tiles, int extras, int tile) {
    const long long group = ((static_cast<long long>(tile)+1)*extras-1)/raster_tiles;
    const int begin = group*raster_tiles/extras;
    const int end = (group+1)*raster_tiles/extras;
    int best = begin;
    unsigned count = ranges[begin].y-ranges[begin].x;
    for (int i = begin+1; i < end; ++i) {
        const unsigned candidate = ranges[i].y-ranges[i].x;
        if (candidate > count) { best = i; count = candidate; }
    }
    return best == tile ? static_cast<int>(group) : -1;
}

__global__ __launch_bounds__(256) void ed3dgs_raster_fast(RasterParameters r) {
    __shared__ RasterScratch s;
    raster_tiles(r,s,threadIdx.x);
}

__global__ __launch_bounds__(384,4) void ed3dgs_mixed_raster_deform(
    RasterParameters r, Parameters p, int tiles) {
    __shared__ RasterScratch raster;
    __shared__ Scratch deform;
    __shared__ int extra;
    if (threadIdx.x < 256) {
        raster_tiles(r,raster,threadIdx.x);
        return;
    }
    const int tid = threadIdx.x-256;
    if (gridDim.x == r.tiles && tiles > r.tiles && tiles < 2*r.tiles) {
        if (tid == 0) extra = extra_deform_rank(r.ranges,r.tiles,tiles-r.tiles,blockIdx.x);
        deform_sync<2>();
        deform_tile<2>(p,deform,blockIdx.x*Rows,tid);
        if (extra >= 0) deform_tile<2>(p,deform,(r.tiles+extra)*Rows,tid);
    } else {
        for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x)
            deform_tile<2>(p,deform,tile*Rows,tid);
    }
}

// Tacker gen_mix.py mapping: group g starts at blockIdx.x + g*B,
// advances by groups*B, and subtracts thread_base for its local thread ID.
template<int Barrier>
__device__ __forceinline__ void mixed_deform_tiles(
    const Parameters& p, Scratch& s, int tiles, int tid,
    int group, int groups, const int2* work) {
    if (work) {
        const int2 range = work[blockIdx.x + group*gridDim.x];
        for (int tile = range.x; tile < range.y; ++tile)
            deform_tile<Barrier>(p,s,tile*Rows,tid);
    } else {
        for (int tile = blockIdx.x + group*gridDim.x; tile < tiles; tile += groups*gridDim.x)
            deform_tile<Barrier>(p,s,tile*Rows,tid);
    }
}

template<int RasterGroups, int DeformGroups>
__global__ __launch_bounds__(256*RasterGroups + Threads*DeformGroups,
                             RasterGroups == 1 && DeformGroups == 1 ? 4 : 2)
void ed3dgs_mixed_grouped(RasterParameters r, Parameters p, int tiles, const int2* work) {
    __shared__ RasterScratch raster[RasterGroups];
    __shared__ Scratch deform[DeformGroups];
    if (threadIdx.x < 256*RasterGroups) {
        const int group = threadIdx.x/256, tid = threadIdx.x%256;
        if (group == 0) raster_tiles<1>(r,raster[0],tid,0,RasterGroups);
        else if constexpr (RasterGroups == 2) raster_tiles<2>(r,raster[1],tid,1,RasterGroups);
    } else {
        const int local = threadIdx.x-256*RasterGroups;
        const int group = local/Threads, tid = local%Threads;
        if (group == 0)
            mixed_deform_tiles<RasterGroups+1>(p,deform[0],tiles,tid,0,DeformGroups,work);
        else if constexpr (DeformGroups == 2)
            mixed_deform_tiles<RasterGroups+2>(p,deform[1],tiles,tid,1,DeformGroups,work);
    }
}

// Offline diagnostics only. Elapsed SM clocks capture Raster early termination;
// they guide search and scheduling, never replace whole-sequence validation.
__global__ __launch_bounds__(256) void ed3dgs_raster_profile(RasterParameters r, int64_t* ticks) {
    __shared__ RasterScratch s;
    raster_tiles(r,s,threadIdx.x,0,1,ticks);
}
__global__ __launch_bounds__(Threads) void ed3dgs_deform_profile(Parameters p, int64_t* ticks) {
    __shared__ Scratch s;
    const auto begin = clock64();
    deform_tile<0>(p,s,blockIdx.x*Rows,threadIdx.x);
    if (threadIdx.x == 0) ticks[blockIdx.x] = clock64()-begin;
}
