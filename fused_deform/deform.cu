// Experimental: FP16 WMMA backbone and heads; FP32 time prefix/residual/output.
// Inference adaptation of the local 4DGaussians v11 MLP: 16 rows/128 threads,
// skewed WMMA scratch, two-row in-place compaction, independent padded heads.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>
#include "cutlass/arch/memory_sm80.h"
#include <array>
#include <algorithm>
#include <climits>
#include <vector>

namespace {
constexpr int Rows = 16, Width = 128, Threads = 128;
constexpr int ActivatedStride = 136, HiddenStride = 132;
constexpr int BackboneFeatureStride = 40;
constexpr int TailOutputOffset = Rows * ActivatedStride / 2;
struct __align__(32) Scratch {
    float features[Rows * 32];
    half activated[Rows * ActivatedStride];
    float hidden[Rows * HiddenStride];
    float residual[Rows * 64];
};
static_assert(sizeof(Scratch) == 18944, "unexpected scratch size");
static_assert(Rows * BackboneFeatureStride * sizeof(half) <= Rows * 32 * sizeof(float),
              "backbone features exceed scratch");
static_assert(32 * Width * sizeof(half) <= Rows * HiddenStride * sizeof(float),
              "backbone weights exceed scratch");
static_assert(TailOutputOffset + Rows * 48 <= Rows * HiddenStride,
              "tail scratch overlaps its activation input");

struct Parameters {
    const float* base[5];
    float* output[5];
    const float* embeddings;
    const float* backbone;       // [2,32,128]
    const float* frame_bias;     // [2,128]: W_time * temporal + bias
    const half* first;           // [2,5,128,128], [branch,head,out,in]
    const float* first_bias;     // [2,5,128]
    const half* tail;            // [2,112,128], independently padded heads
    const float* tail_bias;      // [2,59]
    int rows, branches, heads;
    float coefficient, delayed_coefficient;
};

__device__ __forceinline__ int head_width(int h) {
    return h < 2 ? 3 : (h == 2 ? 4 : (h == 3 ? 1 : 48));
}
__device__ __forceinline__ int head_offset(int h) {
    return h == 0 ? 0 : (h == 1 ? 3 : (h == 2 ? 6 : (h == 3 ? 10 : 11)));
}
__device__ __forceinline__ float relu(float x) {
    return x < 0.0f ? 0.0f : x;  // Preserve NaNs, like the reference ReLU.
}

template<int Barrier>
__device__ __forceinline__ void deform_sync() {
    if constexpr (Barrier) asm volatile("bar.sync %0, 128;" :: "n"(Barrier) : "memory");
    else __syncthreads();
}

// FP32 checkpoint storage is preserved. Only the WMMA operands and
// arithmetic are half; stage weights into hidden, which is idle until heads.
template<int Barrier>
__device__ __forceinline__ void backbone_wmma(
    const Parameters& p, Scratch& s, int branch, int tid) {
    namespace wmma = nvcuda::wmma;
    half* weights = reinterpret_cast<half*>(s.hidden);
    const half* features = reinterpret_cast<const half*>(s.features);
    for (int e = tid; e < 32 * Width; e += Threads)
        weights[e] = __float2half_rn(p.backbone[branch * 32 * Width + e]);
    deform_sync<Barrier>();
    const int warp = tid / 32;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int column = warp * 16 + q * 64;
        wmma::fragment<wmma::matrix_a, 16,16,16,half,wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16,16,16,half,wmma::row_major> b;
        wmma::fragment<wmma::accumulator, 16,16,16,half> acc;
        wmma::fill_fragment(acc, __float2half_rn(0.0f));
#pragma unroll
        for (int k = 0; k < 32; k += 16) {
            wmma::load_matrix_sync(a, features + k, BackboneFeatureStride);
            wmma::load_matrix_sync(b, weights + k * Width + column, Width);
            wmma::mma_sync(acc, a, b, acc);
        }
        wmma::store_matrix_sync(s.activated + column, acc, ActivatedStride,
                               wmma::mem_row_major);
    }
    deform_sync<Barrier>();
    const half bias = __float2half_rn(p.frame_bias[branch * Width + tid]);
    const half zero = __float2half_rn(0.0f);
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const half v = __hadd_rn(s.activated[row * ActivatedStride + tid], bias);
        s.activated[row * ActivatedStride + tid] = __hlt(v, zero) ? zero : v;
    }
}

#include "first_head_cutlass_async.cuh"

__device__ __forceinline__ half relu_half(half x) {
    const half zero = __float2half_rn(0.0f);
    return __hlt(x, zero) ? zero : x;  // Preserve NaNs and signed zero.
}

template<int Barrier>
__device__ __forceinline__ void compact_head(
    Scratch& s, const float* bias, int tid) {
    half* compact = reinterpret_cast<half*>(s.hidden);
    const half b = __float2half_rn(bias[tid]);
    // WMMA now stores FP16 results with the same 136-half row stride.
    // Round the bias to half; perform bias addition and ReLU in half.
#pragma unroll 1
    for (int pair = 0; pair < Rows / 2; ++pair) {
        const int row = pair * 2;
        const half v0 = relu_half(__hadd_rn(compact[row * ActivatedStride + tid], b));
        const half v1 = relu_half(__hadd_rn(compact[(row + 1) * ActivatedStride + tid], b));
        deform_sync<Barrier>();
        compact[row * ActivatedStride + tid] = v0;
        compact[(row + 1) * ActivatedStride + tid] = v1;
    }
}

template<int KUnroll = 8>
__device__ __forceinline__ void tail_head(
    Scratch& s, const half* weight, int head, int tid) {
    namespace wmma = nvcuda::wmma;
    const int warp = tid / 32;
    if (warp >= (head == 4 ? 3 : 1)) return;
    const int column = warp * 16;
    wmma::fragment<wmma::matrix_a, 16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16,16,16,half,wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16,16,16,half> acc;
    wmma::fill_fragment(acc, __float2half_rn(0.0f));
#pragma unroll KUnroll
    for (int k = 0; k < Width; k += 16) {
        wmma::load_matrix_sync(a, reinterpret_cast<half*>(s.hidden) + k,
                               ActivatedStride);
        wmma::load_matrix_sync(b, weight + column * Width + k, Width);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(reinterpret_cast<half*>(s.hidden + TailOutputOffset) + column, acc, 48,
                           wmma::mem_row_major);
}

template<int Barrier>
__device__ __forceinline__ void deform_tile(
    const Parameters& p, Scratch& s, int begin, int tid) {
    half* features = reinterpret_cast<half*>(s.features);
    for (int e = tid; e < Rows * BackboneFeatureStride; e += Threads) {
        const int row = begin + e / BackboneFeatureStride;
        const int k = e % BackboneFeatureStride;
        features[e] = __float2half_rn(row < p.rows && k < 32
            ? p.embeddings[static_cast<size_t>(row) * 32 + k] : 0.0f);
    }
    for (int h = 0; h < 5; ++h) {
        const int width = head_width(h), offset = head_offset(h);
        for (int e = tid; e < Rows * width; e += Threads) {
            const int row = begin + e / width;
            s.residual[(e / width) * 64 + offset + e % width] =
                row < p.rows ? p.base[h][static_cast<size_t>(row) * width + e % width] : 0.0f;
        }
    }
    deform_sync<Barrier>();
    for (int branch = 0; branch < 2; ++branch) {
        if (!(p.branches & (1 << branch))) continue;
        backbone_wmma<Barrier>(p, s, branch, tid);
        deform_sync<Barrier>();
        for (int head = 0; head < 5; ++head) {
            if (!(p.heads & (1 << head))) continue;
            // Keep mixed WMMA live ranges short; standalone retains full unrolling.
            first_head<(Barrier ? 1 : 8), Barrier>(s, p.first + (branch * 5 + head) * Width * Width, tid);
            deform_sync<Barrier>();
            compact_head<Barrier>(s, p.first_bias + (branch * 5 + head) * Width, tid);
            deform_sync<Barrier>();
            tail_head<(Barrier ? 1 : 8)>(s, p.tail + (branch * 112 + head * 16) * Width, head, tid);
            deform_sync<Barrier>();
            const int width = head_width(head), offset = head_offset(head);
            for (int e = tid; e < Rows * width; e += Threads) {
                const int row = e / width, column = e % width;
                const half biased = __hadd_rn(
                    reinterpret_cast<const half*>(s.hidden + TailOutputOffset)[row * 48 + column],
                    __float2half_rn(p.tail_bias[branch * 59 + offset + column]));
                float delta = __half2float(biased);
                // Match the reference's separate multiply/add order.
                if (head == 4) delta *= p.delayed_coefficient;
                else {
                    delta *= p.coefficient;
                    if (head == 1 || head == 3) delta *= p.delayed_coefficient;
                }
                s.residual[row * 64 + offset + column] += delta;
            }
            deform_sync<Barrier>();
        }
    }
    // Raw additive updates finish before the inference activations.
    for (int h = 0; h < 5; ++h) {
        const int width = head_width(h), offset = head_offset(h);
        for (int e = tid; e < Rows * width; e += Threads) {
            const int local_row = e / width, row = begin + local_row;
            if (row >= p.rows) continue;
            float value = s.residual[local_row * 64 + offset + e % width];
            if (h == 1) value = expf(value);
            else if (h == 2) {
                const float* q = s.residual + local_row * 64 + 6;
                const float norm = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
                value /= fmaxf(norm, 1e-12f);
            } else if (h == 3) value = 1.0f / (1.0f + expf(-value));
            p.output[h][static_cast<size_t>(row) * width + e % width] = value;
        }
    }
    // A physical mixed CTA can process multiple logical deformation tiles.
    deform_sync<Barrier>();
}

__global__ __launch_bounds__(Threads) void ed3dgs_fused_deform(Parameters p) {
    __shared__ Scratch s;
    deform_tile<false>(p, s, blockIdx.x * Rows, threadIdx.x);
}

#include "mixed_raster.cuh"

void check(const at::Tensor& t, at::IntArrayRef shape, at::ScalarType dtype,
           const at::Device& device, const char* name) {
    TORCH_CHECK(t.device() == device && t.is_cuda() && t.is_contiguous() &&
                t.scalar_type() == dtype && t.sizes() == shape,
                name, " has an unsupported device, dtype, shape or layout");
}
} // namespace

Parameters make_parameters(
    const std::vector<at::Tensor>& base, const at::Tensor& embeddings,
    const std::vector<at::Tensor>& weights, const at::Tensor& frame_bias,
    int64_t branch_mask, int64_t head_mask, double coefficient,
    double delayed_coefficient, const std::vector<at::Tensor>& output) {
    TORCH_CHECK(base.size() == 5 && weights.size() == 5, "expected five base/weight tensors");
    TORCH_CHECK(embeddings.is_cuda() && embeddings.dim() == 2, "expected CUDA embeddings");
    TORCH_CHECK(embeddings.size(0) <= INT_MAX, "too many Gaussians");
    TORCH_CHECK(branch_mask >= 0 && branch_mask <= 3 && head_mask >= 0 && head_mask <= 31,
                "invalid branch/head mask");
    const int64_t n = embeddings.size(0);
    const auto device = embeddings.device();
    c10::cuda::CUDAGuard guard(device);
    check(embeddings, {n,32}, at::kFloat, device, "embeddings");
    check(base[0], {n,3}, at::kFloat, device, "xyz");
    check(base[1], {n,3}, at::kFloat, device, "scale");
    check(base[2], {n,4}, at::kFloat, device, "rotation");
    check(base[3], {n,1}, at::kFloat, device, "opacity");
    check(base[4], {n,16,3}, at::kFloat, device, "SH");
    check(weights[0], {2,32,128}, at::kFloat, device, "backbone");
    check(weights[1], {2,5,128,128}, at::kHalf, device, "head first weights");
    check(weights[2], {2,5,128}, at::kFloat, device, "head first biases");
    check(weights[3], {2,112,128}, at::kHalf, device, "head tail weights");
    check(weights[4], {2,59}, at::kFloat, device, "head tail biases");
    check(frame_bias, {2,128}, at::kFloat, device, "frame bias");
    TORCH_CHECK(output.size() == 5, "expected five output tensors");
    Parameters p{};
    for (int i = 0; i < 5; ++i) {
        check(output[i], base[i].sizes(), at::kFloat, device, "deformation output");
        for (const auto& t : base)
            TORCH_CHECK(!n || output[i].data_ptr() != t.data_ptr(), "output aliases base input");
        p.base[i] = base[i].data_ptr<float>();
        p.output[i] = output[i].data_ptr<float>();
    }
    p.embeddings = embeddings.data_ptr<float>();
    p.backbone = weights[0].data_ptr<float>();
    p.first = reinterpret_cast<const half*>(weights[1].data_ptr<at::Half>());
    p.first_bias = weights[2].data_ptr<float>();
    p.tail = reinterpret_cast<const half*>(weights[3].data_ptr<at::Half>());
    p.tail_bias = weights[4].data_ptr<float>();
    p.frame_bias = frame_bias.data_ptr<float>();
    p.rows = static_cast<int>(n); p.branches = branch_mask; p.heads = head_mask;
    p.coefficient = coefficient; p.delayed_coefficient = delayed_coefficient;
    return p;
}

void ed3dgs_deform_into(
    const std::vector<at::Tensor>& base, const at::Tensor& embeddings,
    const std::vector<at::Tensor>& weights, const at::Tensor& frame_bias,
    int64_t branch_mask, int64_t head_mask, double coefficient,
    double delayed_coefficient, const std::vector<at::Tensor>& output) {
    c10::cuda::CUDAGuard guard(embeddings.device());
    auto p = make_parameters(base, embeddings, weights, frame_bias, branch_mask,
                             head_mask, coefficient, delayed_coefficient, output);
    if (p.rows) {
        ed3dgs_fused_deform<<<(static_cast<int64_t>(p.rows) + Rows - 1) / Rows, Threads, 0,
                             c10::cuda::getCurrentCUDAStream()>>>(p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

std::vector<at::Tensor> ed3dgs_deform_forward(
    const std::vector<at::Tensor>& base, const at::Tensor& embeddings,
    const std::vector<at::Tensor>& weights, const at::Tensor& frame_bias,
    int64_t branch_mask, int64_t head_mask, double coefficient,
    double delayed_coefficient) {
    std::vector<at::Tensor> output;
    for (const auto& t : base) output.push_back(at::empty_like(t));
    ed3dgs_deform_into(base, embeddings, weights, frame_bias, branch_mask, head_mask,
                       coefficient, delayed_coefficient, output);
    return output;
}

std::vector<int64_t> ed3dgs_deform_resources() {
    cudaFuncAttributes a{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, ed3dgs_fused_deform));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, ed3dgs_fused_deform, Threads, 0));
    return {Threads, Rows, a.numRegs, static_cast<int64_t>(a.sharedSizeBytes),
            static_cast<int64_t>(a.localSizeBytes), blocks};
}

RasterParameters raster_parameters(const std::vector<at::Tensor>& raster,
                                  const at::Tensor& background, const at::Tensor& image) {
    TORCH_CHECK(raster.size() == 6 && image.dim() == 3 && image.size(0) == 3,
                "expected six Raster tensors and a CHW RGB image");
    const auto device = image.device();
    const int64_t h = image.size(1), w = image.size(2), n = raster[0].size(0);
    TORCH_CHECK(h > 0 && w > 0 && h*w <= INT_MAX, "unsupported image size");
    check(image, {3,h,w}, at::kFloat, device, "image");
    check(background, {3}, at::kFloat, device, "background");
    check(raster[0], {n,2}, at::kFloat, device, "screen positions");
    check(raster[1], {n,3}, at::kFloat, device, "RGB");
    check(raster[2], {n,4}, at::kFloat, device, "conic opacity");
    check(raster[3], {((h+15)/16)*((w+15)/16),2}, at::kInt, device, "tile ranges");
    TORCH_CHECK(raster[4].dim() == 1, "point list must be 1-D");
    check(raster[4], {raster[4].numel()}, at::kInt, device, "point list");
    check(raster[5], {n}, at::kInt, device, "radii");
    return {reinterpret_cast<const float2*>(raster[0].data_ptr<float>()),
            raster[1].data_ptr<float>(),
            reinterpret_cast<const float4*>(raster[2].data_ptr<float>()),
            reinterpret_cast<const uint2*>(raster[3].data_ptr<int>()),
            reinterpret_cast<const uint32_t*>(raster[4].data_ptr<int>()),
            background.data_ptr<float>(), image.data_ptr<float>(),
            static_cast<int>(w), static_cast<int>(h), static_cast<int>((w+15)/16),
            static_cast<int>(((h+15)/16)*((w+15)/16))};
}

void ed3dgs_raster_render(const std::vector<at::Tensor>& raster,
                         const at::Tensor& background, const at::Tensor& image) {
    c10::cuda::CUDAGuard guard(image.device());
    auto r = raster_parameters(raster, background, image);
    ed3dgs_raster_fast<<<r.tiles,256,0,c10::cuda::getCurrentCUDAStream()>>>(r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ed3dgs_mixed_forward(
    const std::vector<at::Tensor>& raster, const at::Tensor& background,
    const at::Tensor& image, const std::vector<at::Tensor>& base,
    const at::Tensor& embeddings, const std::vector<at::Tensor>& weights,
    const at::Tensor& frame_bias, const std::vector<at::Tensor>& output,
    int64_t branch_mask, int64_t head_mask, double coefficient,
    double delayed_coefficient, int64_t persistent_blocks, bool split_deform_tail,
    int64_t raster_groups, int64_t deform_groups, int64_t mixed_deform_tiles,
    const at::Tensor& work, bool candidate_aware) {
    c10::cuda::CUDAGuard guard(image.device());
    TORCH_CHECK(image.device() == embeddings.device(), "mixed tasks must share a device");
    auto r = raster_parameters(raster, background, image);
    auto p = make_parameters(base, embeddings, weights, frame_bias, branch_mask,
                             head_mask, coefficient, delayed_coefficient, output);
    TORCH_CHECK(persistent_blocks >= 0 && persistent_blocks <= INT_MAX, "invalid block count");
    TORCH_CHECK((raster_groups == 1 && (deform_groups == 1 || deform_groups == 2)) ||
                (raster_groups == 2 && deform_groups == 1), "supported group ratios are 1:1, 1:2, 2:1");
    const int default_blocks = (r.tiles+raster_groups-1)/raster_groups;
    const int blocks = persistent_blocks ? std::min<int64_t>(persistent_blocks,default_blocks) : default_blocks;
    const int tiles = (static_cast<int64_t>(p.rows)+Rows-1)/Rows;
    // Keep v11's one-or-two-tile pairing when it fits. For Deform-heavy grids,
    // pair one tile with each Raster CTA and drain the rest at standalone
    // occupancy rather than keeping 256 idle Raster threads per CTA.
    const int capacity = default_blocks*deform_groups;
    TORCH_CHECK(mixed_deform_tiles >= -1 && mixed_deform_tiles <= tiles, "invalid mixed Deform tile count");
    const int mixed_tiles = mixed_deform_tiles >= 0 ? mixed_deform_tiles :
        (split_deform_tail && tiles > 2*capacity ? capacity : tiles);
    const int2* work_ptr = nullptr;
    if (work.numel()) {
        check(work, {blocks*deform_groups,2}, at::kInt, image.device(), "Deform work ranges");
        work_ptr = reinterpret_cast<const int2*>(work.data_ptr<int>());
    }
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (!mixed_tiles) ed3dgs_raster_fast<<<r.tiles,256,0,stream>>>(r);
    else if (raster_groups == 1 && deform_groups == 1 && candidate_aware && !work_ptr)
        ed3dgs_mixed_raster_deform<<<blocks,384,0,stream>>>(r,p,mixed_tiles);
    else if (raster_groups == 1 && deform_groups == 1)
        ed3dgs_mixed_grouped<1,1><<<blocks,384,0,stream>>>(r,p,mixed_tiles,work_ptr);
    else if (raster_groups == 1)
        ed3dgs_mixed_grouped<1,2><<<blocks,512,0,stream>>>(r,p,mixed_tiles,work_ptr);
    else ed3dgs_mixed_grouped<2,1><<<blocks,640,0,stream>>>(r,p,mixed_tiles,work_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (mixed_tiles < tiles) {
        const int rows_done = mixed_tiles*Rows;
        for (int h = 0; h < 5; ++h) {
            const int width = h < 2 ? 3 : (h == 2 ? 4 : (h == 3 ? 1 : 48));
            p.base[h] += static_cast<size_t>(rows_done)*width;
            p.output[h] += static_cast<size_t>(rows_done)*width;
        }
        p.embeddings += static_cast<size_t>(rows_done)*32;
        p.rows -= rows_done;
        ed3dgs_fused_deform<<<tiles-mixed_tiles,Threads,0,stream>>>(p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

std::vector<int64_t> ed3dgs_mixed_resources(int64_t raster_groups, int64_t deform_groups, bool candidate_aware) {
    const void* kernel;
    if (raster_groups == 1 && deform_groups == 1 && candidate_aware) kernel = reinterpret_cast<const void*>(ed3dgs_mixed_raster_deform);
    else if (raster_groups == 1 && deform_groups == 1) kernel = reinterpret_cast<const void*>(ed3dgs_mixed_grouped<1,1>);
    else if (raster_groups == 1 && deform_groups == 2) kernel = reinterpret_cast<const void*>(ed3dgs_mixed_grouped<1,2>);
    else if (raster_groups == 2 && deform_groups == 1) kernel = reinterpret_cast<const void*>(ed3dgs_mixed_grouped<2,1>);
    else TORCH_CHECK(false, "supported group ratios are 1:1, 1:2, 2:1");
    const int threads = 256*raster_groups + Threads*deform_groups;
    cudaFuncAttributes a{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, kernel, threads, 0));
    return {threads, Rows, a.numRegs, static_cast<int64_t>(a.sharedSizeBytes),
            static_cast<int64_t>(a.localSizeBytes), blocks};
}

std::vector<at::Tensor> ed3dgs_profile_leaves(
    const std::vector<at::Tensor>& raster, const at::Tensor& background,
    const at::Tensor& image, const std::vector<at::Tensor>& base,
    const at::Tensor& embeddings, const std::vector<at::Tensor>& weights,
    const at::Tensor& frame_bias, const std::vector<at::Tensor>& output,
    int64_t branch_mask, int64_t head_mask, double coefficient, double delayed_coefficient) {
    c10::cuda::CUDAGuard guard(image.device());
    auto r = raster_parameters(raster,background,image);
    auto p = make_parameters(base,embeddings,weights,frame_bias,branch_mask,head_mask,
                             coefficient,delayed_coefficient,output);
    const int tiles = (static_cast<int64_t>(p.rows)+Rows-1)/Rows;
    auto raster_ticks = at::empty({r.tiles},image.options().dtype(at::kLong));
    auto deform_ticks = at::empty({tiles},image.options().dtype(at::kLong));
    const auto stream = c10::cuda::getCurrentCUDAStream();
    ed3dgs_raster_profile<<<r.tiles,256,0,stream>>>(r,raster_ticks.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (tiles) {
        ed3dgs_deform_profile<<<tiles,Threads,0,stream>>>(p,deform_ticks.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {raster_ticks,deform_ticks};
}
