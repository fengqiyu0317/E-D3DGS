"""Fixed-checkpoint inference: small time prefix + fused coarse/fine CUDA MLP.

Interpolation retains the reference PyTorch semantics, sampling one 256-vector
instead of repeating it over all Gaussians. Outputs are already activated.
"""
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_EXTENSION = None
_HEADS = ("pos_deform", "scales_deform", "rotations_deform", "opacity_deform", "rgb_deform")
_WIDTHS = (3, 3, 4, 1, 48)


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        root = Path(__file__).resolve().parents[1] / "fused_deform"
        _EXTENSION = load(
            name="ed3dgs_fused_deform_v2_cg",
            sources=[str(root / "bindings.cpp"), str(root / "deform.cu"), str(root / "raster_prepare.cu")],
            extra_include_paths=[str(root.parent / "submodules/diff-gaussian-rasterization/third_party/glm"),
                                 str(root.parent / "third_party/cutlass/include")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--fmad=false", "-lineinfo", "-Xptxas=-v", "-U__CUDA_NO_HALF_CONVERSIONS__",
                               "-DED3DGS_CUTLASS_CACHE_GLOBAL=1"],
            verbose=os.environ.get("ED3DGS_FUSED_VERBOSE") == "1",
        )
    return _EXTENSION


def _tensor_stamp(t):
    # Ordinary tensors detect in-place checkpoint reloads. Inference tensors do
    # not have version counters: replace the network or clear its prepared cache.
    return (id(t), None if t.is_inference() else t._version, tuple(t.shape), t.device, t.dtype)


def _settings(network):
    names = ("no_ds", "no_dr", "no_do", "no_dc", "no_coarse_deform", "no_fine_deform",
             "use_coarse_temporal_embedding", "no_c2f_temporal_embedding", "use_anneal",
             "deform_from_iter")
    return tuple(getattr(network.args, name) for name in names)


class FusedDeformationInference:
    """Prepared W=128, Gaussian=32, temporal=256, single-linear backbone forward.

    Prepare and call under no_grad/inference_mode. Parameters are packed once;
    prepare a new instance after loading another checkpoint. This API returns
    five activated parameter tensors, with no coarse training intermediates.
    An instance owns mutable prefix buffers and must not be used concurrently
    from different CUDA streams; use one instance per pipeline slot instead.
    """
    def __init__(self, network, iteration, num_down_emb_c=30, num_down_emb_f=30, cam_no=None):
        if torch.is_grad_enabled():
            raise RuntimeError("prepare fused deformation under torch.no_grad()")
        if (network.W, network.gaussian_embedding_dim, network.temporal_embedding_dim) != (128,32,256):
            raise ValueError("fused inference requires width=128, Gaussian embedding=32, temporal embedding=256")
        for suffix in ("c", "f"):
            backbone = getattr(network, "feature_out_" + suffix)
            if (len(backbone) != 1 or not isinstance(backbone[0], nn.Linear)
                    or (backbone[0].in_features, backbone[0].out_features) != (288,128)):
                raise ValueError("fused inference requires one Linear(288,128) backbone")
            for name, width in zip(_HEADS, _WIDTHS):
                head = getattr(network, name + "_" + suffix)
                if (len(head) != 4 or not isinstance(head[0], nn.ReLU)
                        or not isinstance(head[1], nn.Linear) or not isinstance(head[2], nn.ReLU)
                        or not isinstance(head[3], nn.Linear)
                        or (head[1].in_features, head[1].out_features) != (128,128)
                        or (head[3].in_features, head[3].out_features) != (128,width)):
                    raise ValueError("unsupported head architecture: " + name)
        if not network.weight.is_cuda or any(p.dtype != torch.float32 for p in network.parameters()):
            raise ValueError("fused inference requires a CUDA FP32 checkpoint")
        if iteration is None:
            raise ValueError("fused inference requires the checkpoint iteration")
        self.network = network
        self.device = network.weight.device
        if torch.cuda.get_device_capability(self.device)[0] < 8:
            raise ValueError("fused inference v2 requires SM80+ for cp.async")
        self.backend = extension()
        backbones = [getattr(network, "feature_out_" + s)[0] for s in ("c", "f")]
        self.time_weights = [b.weight[:, :256].detach().contiguous() for b in backbones]
        self.backbone_bias = [b.bias.detach().contiguous() for b in backbones]
        backbone_weights = torch.stack([b.weight[:, 256:].T for b in backbones]).contiguous()
        first_weights, first_biases, tail_weights, tail_biases = [], [], [], []
        for suffix in ("c", "f"):
            heads = [getattr(network, name + "_" + suffix) for name in _HEADS]
            first_weights.append(torch.stack([h[1].weight for h in heads]).half())
            first_biases.append(torch.stack([h[1].bias for h in heads]))
            packed = torch.zeros((112,128), device=self.device, dtype=torch.float16)
            for index, (head, width) in enumerate(zip(heads, _WIDTHS)):
                packed[index * 16:index * 16 + width].copy_(head[3].weight)
            tail_weights.append(packed)
            tail_biases.append(torch.cat([h[3].bias for h in heads]))
        self.weights = [backbone_weights, torch.stack(first_weights).contiguous(),
                        torch.stack(first_biases).contiguous(), torch.stack(tail_weights).contiguous(),
                        torch.stack(tail_biases).contiguous()]

        def resolution(start, coarse):
            if coarse and network.args.use_coarse_temporal_embedding:
                return start
            if network.args.no_c2f_temporal_embedding:
                return network.max_embeddings
            return network.int_lininterp(iteration, start, network.max_embeddings, network.c2f_temporal_iter)

        self.tables = [F.interpolate(network.weight.detach()[None,None],
                                    size=(resolution(start, index == 0), 256),
                                    mode="bilinear", align_corners=True).contiguous()
                       for index, start in enumerate((num_down_emb_c, num_down_emb_f))]
        if cam_no is None:
            offset = network.offsets.detach().masked_select(network.offsets.detach().ne(0)).mean()
            self.offset = torch.nan_to_num(offset, nan=0.0).reshape(())
        else:
            if not isinstance(cam_no, int) or not 0 <= cam_no < network.offsets.shape[0]:
                raise ValueError("cam_no must be a valid integer camera index")
            self.offset = network.offsets[cam_no].detach().clone().reshape(())
        # Preserve the reference's finite-precision x grid coordinates.
        self.grid = torch.empty((1,1,256,2), device=self.device)
        self.grid[0,0,:,0] = (torch.arange(256, device=self.device) / 255 - 0.5) * 2
        self.frame_bias = torch.empty((2,128), device=self.device)
        self.branches = int(not network.args.no_coarse_deform) | (int(not network.args.no_fine_deform) << 1)
        self.heads = 1
        for index, flag in enumerate(("no_ds", "no_dr", "no_do", "no_dc"), 1):
            self.heads |= int(not getattr(network.args, flag)) << index
        self.coefficient = min(max(iteration / 1000, 0), 1) if network.args.use_anneal else 1.0
        self.delayed_coefficient = (min(max((iteration - network.args.deform_from_iter) / 1000, 0), 1)
                                    if network.args.use_anneal else 1.0)

    def prepare_time(self, timestamp):
        if timestamp.numel() != 1 or timestamp.device != self.device or timestamp.dtype != torch.float32:
            raise ValueError("timestamp must be one FP32 CUDA scalar on the checkpoint device")
        self.grid[0,0,:,1].copy_((timestamp.reshape(()) + self.offset - 0.5) * 2)
        for branch in range(2):
            if self.branches & (1 << branch):
                temporal = F.grid_sample(self.tables[branch], self.grid, align_corners=True,
                                         mode="bilinear", padding_mode="reflection").reshape(256)
                self.frame_bias[branch].copy_(F.linear(temporal, self.time_weights[branch],
                                                       self.backbone_bias[branch]))
        return self.frame_bias

    def forward_prepared(self, base, embeddings, out=None):
        if torch.is_grad_enabled():
            raise RuntimeError("fused deformation is inference-only; use torch.no_grad()")
        if out is not None:
            self.backend.forward_into(base, embeddings, self.weights, self.frame_bias,
                                      self.branches, self.heads, self.coefficient,
                                      self.delayed_coefficient, out)
            return out
        return self.backend.forward(base, embeddings, self.weights, self.frame_bias,
                                    self.branches, self.heads, self.coefficient, self.delayed_coefficient)

    def __call__(self, base, embeddings, timestamp):
        if torch.is_grad_enabled():
            raise RuntimeError("fused deformation is inference-only; use torch.no_grad()")
        self.prepare_time(timestamp)
        return self.forward_prepared(base, embeddings)


def prepared_inference(pc, iteration, num_down_emb_c, num_down_emb_f, cam_no=None):
    network = pc._deformation
    key = (id(network), iteration, num_down_emb_c, num_down_emb_f, cam_no, _settings(network),
           tuple(_tensor_stamp(p) for p in network.parameters()))
    cached = getattr(pc, "_fused_deform_inference", None)
    if cached is None or cached[0] != key:
        cached = (key, FusedDeformationInference(network, iteration, num_down_emb_c, num_down_emb_f, cam_no))
        pc._fused_deform_inference = cached
    return cached[1]
