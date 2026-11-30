import copy
import os
import runpy


def _merge_dicts(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path):
    """Load the simple Python config hierarchy used by this repository."""
    path = os.path.abspath(path)
    namespace = {
        key: value
        for key, value in runpy.run_path(path).items()
        if not key.startswith("__")
    }
    bases = namespace.pop("_base_", None)
    if bases is None:
        return namespace
    if isinstance(bases, str):
        bases = [bases]

    config = {}
    for base in bases:
        base_path = base if os.path.isabs(base) else os.path.join(os.path.dirname(path), base)
        config = _merge_dicts(config, load_config(base_path))
    return _merge_dicts(config, namespace)


def merge_hparams(args, config):
    params = ["OptimizationParams", "ModelHiddenParams", "ModelParams", "PipelineParams"]
    for param in params:
        if param in config.keys():
            for key, value in config[param].items():
                if hasattr(args, key):
                    setattr(args, key, value)

    return args
