// Inference-only preprocess/binning. Reuse the repository's original CUDA
// preprocessing math, without modifying or rebuilding its training extension.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/cub.cuh>
#include <climits>
#include <vector>
#include "../submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu"

namespace {
__global__ void duplicate(int n, const float2* xy, const float* depth,
    const uint32_t* offsets, uint64_t* keys, uint32_t* values,
    const int* radii, dim3 grid) {
    const int id = blockIdx.x*blockDim.x+threadIdx.x;
    if (id >= n || radii[id] <= 0) return;
    unsigned out = id ? offsets[id-1] : 0;
    uint2 low, high;
    getRect(xy[id],radii[id],low,high,grid);
    for (unsigned y = low.y; y < high.y; ++y)
        for (unsigned x = low.x; x < high.x; ++x) {
            keys[out] = (static_cast<uint64_t>(y*grid.x+x)<<32) | __float_as_uint(depth[id]);
            values[out++] = id;
        }
}
__global__ void identify(int n, const uint64_t* keys, uint2* ranges) {
    const int id = blockIdx.x*blockDim.x+threadIdx.x;
    if (id >= n) return;
    const unsigned tile = keys[id]>>32;
    if (!id) ranges[tile].x = 0;
    else {
        const unsigned previous = keys[id-1]>>32;
        if (tile != previous) { ranges[previous].y = id; ranges[tile].x = id; }
    }
    if (id == n-1) ranges[tile].y = n;
}
void validate(const at::Tensor& t, at::IntArrayRef shape, const at::Device& device) {
    TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == at::kFloat &&
                t.is_contiguous() && t.sizes() == shape,"unsupported Raster input layout");
}
}

std::vector<at::Tensor> ed3dgs_raster_prepare(
    const std::vector<at::Tensor>& state, const at::Tensor& view,
    const at::Tensor& projection, const at::Tensor& camera,
    int64_t width, int64_t height, double tan_x, double tan_y,
    int64_t degree, double scale_modifier) {
    TORCH_CHECK(state.size() == 5 && state[0].dim() == 2,"expected five Gaussian tensors");
    const auto device = state[0].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = state[0].size(0);
    TORCH_CHECK(n <= INT_MAX && width > 0 && height > 0 && width*height <= INT_MAX &&
                degree >= 0 && degree <= 3 && tan_x > 0 && tan_y > 0,"unsupported Raster dimensions");
    validate(state[0],{n,3},device); validate(state[1],{n,3},device);
    validate(state[2],{n,4},device); validate(state[3],{n,1},device);
    validate(state[4],{n,16,3},device);
    validate(view,{4,4},device); validate(projection,{4,4},device); validate(camera,{3},device);
    auto f = state[0].options(), i = f.dtype(at::kInt), b = f.dtype(at::kByte);
    const dim3 grid((width+15)/16,(height+15)/16);
    auto xy = at::empty({n,2},f), rgb = at::empty({n,3},f), conic = at::empty({n,4},f);
    auto radii = at::zeros({n},i), ranges = at::zeros({grid.x*grid.y,2},i);
    auto depth = at::empty({n},f), cov = at::empty({n,6},f);
    auto clamped = at::empty({n,3},f.dtype(at::kBool));
    auto touched = at::empty({n},i), offsets = at::empty({n},i);
    auto stream = c10::cuda::getCurrentCUDAStream();
    const float tx = tan_x, ty = tan_y;
    uint32_t count = 0;
    if (n) {
        preprocessCUDA<3><<<(n+255)/256,256,0,stream>>>(n,degree,16,
            state[0].data_ptr<float>(),reinterpret_cast<const glm::vec3*>(state[1].data_ptr<float>()),
            scale_modifier,reinterpret_cast<const glm::vec4*>(state[2].data_ptr<float>()),
            state[3].data_ptr<float>(),state[4].data_ptr<float>(),clamped.data_ptr<bool>(),
            nullptr,nullptr,view.data_ptr<float>(),projection.data_ptr<float>(),
            reinterpret_cast<const glm::vec3*>(camera.data_ptr<float>()),width,height,
            tx,ty,width/(2.0f*tx),height/(2.0f*ty),radii.data_ptr<int>(),
            reinterpret_cast<float2*>(xy.data_ptr<float>()),depth.data_ptr<float>(),cov.data_ptr<float>(),
            rgb.data_ptr<float>(),reinterpret_cast<float4*>(conic.data_ptr<float>()),grid,
            reinterpret_cast<uint32_t*>(touched.data_ptr<int>()),false);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        size_t bytes = 0;
        auto touched_ptr = reinterpret_cast<uint32_t*>(touched.data_ptr<int>());
        auto offsets_ptr = reinterpret_cast<uint32_t*>(offsets.data_ptr<int>());
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr,bytes,touched_ptr,offsets_ptr,n,stream));
        auto scratch = at::empty({static_cast<int64_t>(bytes)},b);
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scratch.data_ptr(),bytes,touched_ptr,offsets_ptr,n,stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(&count,offsets_ptr+n-1,sizeof(count),cudaMemcpyDeviceToHost,stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    TORCH_CHECK(count <= INT_MAX,"too many Gaussian/tile overlaps");
    auto values = at::empty({count},i);
    if (count) {
        auto values_in = at::empty({count},i);
        auto keys_in = at::empty({count},f.dtype(at::kLong)), keys_out = at::empty_like(keys_in);
        auto ki = reinterpret_cast<uint64_t*>(keys_in.data_ptr<int64_t>());
        auto ko = reinterpret_cast<uint64_t*>(keys_out.data_ptr<int64_t>());
        auto vi = reinterpret_cast<uint32_t*>(values_in.data_ptr<int>());
        auto vo = reinterpret_cast<uint32_t*>(values.data_ptr<int>());
        duplicate<<<(n+255)/256,256,0,stream>>>(n,reinterpret_cast<float2*>(xy.data_ptr<float>()),
            depth.data_ptr<float>(),reinterpret_cast<uint32_t*>(offsets.data_ptr<int>()),ki,vi,
            radii.data_ptr<int>(),grid);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        int bits = 0;
        for (unsigned tiles = grid.x*grid.y; tiles; tiles >>= 1) ++bits;
        size_t bytes = 0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr,bytes,ki,ko,vi,vo,count,0,32+bits,stream));
        auto scratch = at::empty({static_cast<int64_t>(bytes)},b);
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch.data_ptr(),bytes,ki,ko,vi,vo,count,0,32+bits,stream));
        identify<<<(static_cast<int64_t>(count)+255)/256,256,0,stream>>>(count,ko,reinterpret_cast<uint2*>(ranges.data_ptr<int>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {xy,rgb,conic,ranges,values,radii};
}
