# E-D3DGS · Deform v2, full 1:1 Mixed

Inference for E-D3DGS checkpoints with a 128-wide deformation network, 32-dimensional Gaussian embeddings and 256-dimensional time embeddings. The renderer computes the time prefix separately. Each mixed block assigns 256 threads to rasterizing the current frame and 128 to deforming the next frame. All Raster and Deform tiles execute in that launch. Deform v2 uses FP16 WMMA and two accumulators with CUTLASS 2.11.0 asynchronous double buffering of first-head weights. This is the E-D3DGS configuration corresponding to 4DGaussians v11's subgroup layout.

## Build and render

Use Linux, CUDA-enabled PyTorch and a compatible torchvision, a matching CUDA toolkit with nvcc, a C++ compiler and Ninja. Deform v2 requires SM80 or later. The reference environment is Jetson AGX Orin (SM 8.7), CUDA 12.6 and PyTorch 2.8. The required CUTLASS and GLM headers are included. The renderer builds the CUDA extension on its first run. Set `TORCH_EXTENSIONS_DIR` for a writable build cache and `MAX_JOBS` to limit compilation concurrency.

```bash
python3 -m pip install -r requirements.txt
python3 render_mixed.py --model /path/to/flame_steak_checkpoint \
  --data /path/to/prepared/flame_steak --iteration 80000 --frames 3 --output renders/example
```

Provide the upstream-format prepared scene and the checkpoint's `cfg_args`, `point_cloud/iteration_80000/point_cloud.ply` and `point_cloud/iteration_80000/deformation.pth`. The command uses the included DyNeRF flame_steak configuration. It renders the first three test views to a new PNG directory, including two mixed transitions. Omit `--frames` to render the complete test split.

The default `--schedule measured` uses the Orin work table for the 158,431-Gaussian flame_steak checkpoint and its 300 calibrated test views. The table assigns all 9,902 Deform tiles across 5,440 Raster blocks. It stores per-block counts for each view and reconstructs contiguous tile ranges at runtime. Device, checkpoint and view compatibility are checked on use. For other compatible checkpoints or Ampere-class and later devices, use `--schedule uniform` to select full 1:1 grid-stride scheduling, and pass the matching upstream Python scene configuration via `--config`.

## Code and attribution

- [Renderer](render_mixed.py), [cross-frame scheduler](gaussian_renderer/mixed_pipeline.py), [v2 CUDA implementation](fused_deform/deform.cu), [dual-accumulator first head](fused_deform/first_head_cutlass_async.cuh) and [Raster subgroup](fused_deform/mixed_raster.cuh). The SHA-256 of the archived v2 `deform.cu` is `2108f918d772a071629cf9e5793dd749ab8a0c9773eb92a8bf6a420e5f407f4e`.
- Based on the E-D3DGS project and its Graphdeco Gaussian-Splatting components. The upstream research and evaluation terms apply. [E-D3DGS upstream at a68543e](https://github.com/JeongminB/E-D3DGS/tree/a68543ed76e6627df2b8ec07a450c4632eb86f94) · [Project license](LICENSE.md) · [Rasterizer license](submodules/diff-gaussian-rasterization/LICENSE.md).
- NVIDIA CUTLASS 2.11.0 supplies the asynchronous-copy headers. The rasterizer uses GLM. [CUTLASS v2.11.0](https://github.com/NVIDIA/cutlass/tree/v2.11.0) · [CUTLASS license](third_party/cutlass/LICENSE.txt) · [GLM license](submodules/diff-gaussian-rasterization/third_party/glm/copying.txt).
