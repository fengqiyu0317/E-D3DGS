// FP16-input, FP32-output GEMM for PyTorch versions without mm(out_dtype=...).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <limits>

at::Tensor mm(const at::Tensor& x, const at::Tensor& weight) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device() &&
                x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
                x.dim() == 2 && weight.dim() == 2 && x.size(1) == weight.size(1) &&
                x.is_contiguous() && weight.is_contiguous(),
                "expected compatible contiguous CUDA FP16 input and weight matrices");
    const c10::cuda::CUDAGuard guard(x.device());
    const auto rows = x.size(0), cols = weight.size(0), inner = x.size(1);
    const auto max_dim = std::numeric_limits<int>::max();
    TORCH_CHECK(rows <= max_dim && cols <= max_dim && inner <= max_dim,
                "FP16 head GEMM dimensions exceed the cuBLAS integer range");
    auto out = at::empty({rows, cols}, x.options().dtype(at::kFloat));
    if (out.numel() == 0) return out;
    if (inner == 0) return out.zero_();

    const float alpha = 1.0f, beta = 0.0f;
    // cuBLAS is column-major: compute out.T = weight @ x.T on the current stream.
    TORCH_CUDABLAS_CHECK(cublasGemmEx(
        at::cuda::getCurrentCUDABlasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        cols, rows, inner, &alpha, weight.data_ptr<at::Half>(), CUDA_R_16F, inner,
        x.data_ptr<at::Half>(), CUDA_R_16F, inner, &beta,
        out.data_ptr<float>(), CUDA_R_32F, cols, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm", &mm);
}
