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


class FP16HeadLinear(nn.Linear):
    """Use the original FP32 parameters for training and checkpoint storage."""

    def forward(self, input):
        if torch.is_grad_enabled() or not input.is_cuda:
            return super().forward(input)

        # Align short heads (1, 3 or 4 channels) for Tensor Core GEMM.
        weight = self.weight.to(torch.float16)
        padding = -self.out_features % 8
        if padding:
            weight = F.pad(weight, (0, 0, 0, padding))
        x = input.reshape(-1, self.in_features).to(torch.float16)
        if _HAS_FP32_MM:
            output = torch.mm(x, weight.t(), out_dtype=torch.float32)
        else:
            output = _legacy_gemm()(x.contiguous(), weight.contiguous())
        output = output[:, :self.out_features]
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*input.shape[:-1], self.out_features)
