"""FP16 operands and FP32 accumulation for the original deformation heads."""
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


_HAS_FP32_MM = "dtype" in getattr(torch.ops.aten.mm, "overloads", lambda: ())()


@lru_cache(maxsize=1)
def _legacy_gemm():
    # Upstream's PyTorch 1.13 lacks torch.mm(..., out_dtype=torch.float32).
    from torch.utils.cpp_extension import load

    return load(
        name="ed3dgs_fp16_head_gemm",
        sources=[str(Path(__file__).with_name("fp16_head_gemm.cpp"))],
        with_cuda=True,
        extra_ldflags=["-lcublas"],
    ).mm


@lru_cache(maxsize=1)
def _activation_kernel():
    """Load only on the CUDA inference path. CPU and training need no compiler."""
    try:
        from torch.utils.cpp_extension import load
        return load(
            name="gs_fp16_activation",
            sources=[str(Path(__file__).with_name("fp16_activation.cu"))],
        ).relu_half
    except (ImportError, OSError, RuntimeError) as exc:
        import warnings
        warnings.warn(f"FP16 activation kernel unavailable, using PyTorch: {exc}")
        return None


def relu_half(x, bias=None):
    """Apply optional bias and ReLU in FP32 before converting to half."""
    if (x.is_cuda and x.dtype == torch.float32 and not torch.is_grad_enabled()
            and x.is_contiguous() and x.size(-1) % 4 == 0 and x.data_ptr() % 16 == 0
            and (bias is None or (bias.dtype == torch.float32 and bias.is_contiguous()
                                  and bias.data_ptr() % 16 == 0))):
        kernel = _activation_kernel()
        if kernel is not None:
            return kernel(x, bias)
    return F.relu(x if bias is None else x + bias).half()


class FP16HeadLinear(nn.Linear):
    """Keep training and checkpoint parameters in FP32."""

    def _packed_weight(self):
        # Prepare a fresh FP16 weight on every call, including short-head padding.
        weight = self.weight.half()
        padding = -self.out_features % 8
        if padding:
            weight = F.pad(weight, (0, 0, 0, padding))
        return weight

    def forward(self, input, *, activate=False):
        if torch.is_grad_enabled() or not input.is_cuda:
            return super().forward(input)

        x = input.reshape(-1, self.in_features).half()
        weight = self._packed_weight()
        if _HAS_FP32_MM:
            output = torch.mm(x, weight.t(), out_dtype=torch.float32)
        else:
            output = _legacy_gemm()(x.contiguous(), weight.contiguous())
        output = output[:, :self.out_features]
        if activate:
            output = relu_half(output, self.bias)
        elif self.bias is not None:
            output = output + self.bias
        return output.reshape(*input.shape[:-1], self.out_features)


def prepare_hidden(hidden):
    """All active heads use the same first ReLU and FP16 input."""
    if hidden.is_cuda and not torch.is_grad_enabled():
        return relu_half(hidden)
    return hidden


def run_head(head, hidden):
    # Preserve the original Sequential and its state_dict keys for training.
    if torch.is_grad_enabled() or not hidden.is_cuda:
        return head(hidden)
    return head[3](head[1](hidden, activate=True))
