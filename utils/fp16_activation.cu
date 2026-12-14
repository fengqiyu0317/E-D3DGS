// FP32 bias and ReLU, with a single rounding to FP16. One thread per four values.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_fp16.h>

namespace {
struct alignas(8) Half4 { __half2 lo, hi; };

__device__ inline float relu(float x) { return x < 0.f ? 0.f : x; }

__global__ void relu_half_kernel(const float4* x, const float4* bias, Half4* out,
                                 int64_t groups, int64_t width) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    float4 v = x[i];
    if (bias) {
        const float4 b = bias[i % width];
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
    }
    out[i] = {__floats2half2_rn(relu(v.x), relu(v.y)),
              __floats2half2_rn(relu(v.z), relu(v.w))};
}
}  // namespace

at::Tensor relu_half(const at::Tensor& x, const c10::optional<at::Tensor>& bias) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous()
                && x.dim() >= 1 && x.size(-1) % 4 == 0 && uintptr_t(x.data_ptr()) % 16 == 0,
                "expected contiguous, aligned CUDA FP32 input with width divisible by four");
    const c10::cuda::CUDAGuard guard(x.device());
    if (bias) {
        TORCH_CHECK(bias->device() == x.device() && bias->scalar_type() == at::kFloat
                    && bias->is_contiguous() && bias->dim() == 1 && bias->size(0) == x.size(-1)
                    && uintptr_t(bias->data_ptr()) % 16 == 0, "expected aligned FP32 bias");
    }
    auto output = at::empty(x.sizes(), x.options().dtype(at::kHalf));
    if (!x.numel()) return output;
    constexpr int threads = 256;
    const auto groups = x.numel() / 4;
    const auto blocks = (groups + threads - 1) / threads;
    relu_half_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(x.data_ptr<float>()),
        bias ? reinterpret_cast<const float4*>(bias->data_ptr<float>()) : nullptr,
        reinterpret_cast<Half4*>(output.data_ptr<at::Half>()), groups, x.size(-1) / 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("relu_half", &relu_half);
}
