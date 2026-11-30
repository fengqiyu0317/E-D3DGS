"""Render a test-camera sequence with the published mixed kernel."""
import argparse
import ast
from pathlib import Path


def checkpoint_options(model):
    expression = ast.parse((model / "cfg_args").read_text(), mode="eval").body
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name) or expression.func.id != "Namespace" or expression.args:
        raise ValueError("Expected cfg_args to contain Namespace(key=value, ...)")
    return {kw.arg: ast.literal_eval(kw.value) for kw in expression.keywords}


def render_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Checkpoint directory containing cfg_args")
    parser.add_argument("--data", type=Path, required=True, help="Prepared scene directory")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration (-1 selects the latest point cloud)")
    parser.add_argument("--frames", type=int, help="Number of test frames, default all")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for RGB PNGs")
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "arguments/dynerf/flame_steak.py")
    parser.add_argument("--schedule", choices=("measured", "uniform"), default="measured",
                        help="Published flame_steak Orin work table, or full 1:1 grid-stride scheduling")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.iteration != -1 and args.iteration < 1:
        parser.error("--iteration must be positive or -1")
    return args


def write_frames(results, directory):
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=False)
    for index, result in enumerate(results):
        pixels = result["render"].detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(pixels).save(directory / f"{index:05d}.png")


def main():
    options = render_options()
    import torch
    from arguments import ModelParams, ModelHiddenParams, OptimizationParams, PipelineParams
    from gaussian_renderer.mixed_pipeline import MixedRenderPipeline
    from scene import GaussianModel, Scene
    from utils.params_utils import load_config, merge_hparams

    parser = argparse.ArgumentParser(add_help=False)
    model, hidden = ModelParams(parser), ModelHiddenParams(parser)
    opt, pipe = OptimizationParams(parser), PipelineParams(parser)
    parser.set_defaults(**checkpoint_options(options.model))
    args = merge_hparams(parser.parse_args([]), load_config(options.config))
    args.source_path, args.model_path, args.eval = str(options.data.resolve()), str(options.model.resolve()), True
    dataset, settings = model.extract(args), hidden.extract(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        gs = GaussianModel(dataset.sh_degree, settings)
        scene = Scene(dataset, gs, load_iteration=options.iteration, shuffle=False,
                      duration=settings.total_num_frames, loader=dataset.loader, opt=opt.extract(args))
        gs._deformation.eval()
        bg = torch.full((3,), float(dataset.white_background), dtype=torch.float32, device="cuda")
        mixed = MixedRenderPipeline(gs, pipe.extract(args), bg, scene.loaded_iter,
                                    settings.min_embeddings, settings.min_embeddings,
                                    persistent_blocks=0, raster_groups=1, deform_groups=1,
                                    split_deform_tail=False, mixed_deform_fraction=1.0,
                                    deform_per_raster=-1.0, mapping="measured" if options.schedule == "measured" else "tacker")
        views = scene.getTestCameras()[:options.frames]
        if not views:
            raise ValueError("No test cameras found")
        if options.schedule == "measured":
            mixed.load_work_counts(Path(__file__).parent / "profiles/flame_steak_orin.json.gz")
        print(f"Deform v2, 1:1 all-mixed, 256+128 threads, {options.schedule} scheduling")
        write_frames(mixed.render(views), options.output)
        print(f"{len(views)} frames, {len(views) - 1} mixed pairs")


if __name__ == "__main__":
    main()
