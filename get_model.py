"""Load BiomedCLIP from explicitly configured local config and checkpoint files."""

import hashlib
import json
import os
from pathlib import Path

import torch


def resolve_model_paths(config_path=None, weight_path=None):
    paths = []
    for value, env, flag in (
        (config_path, 'PRIMED_MODEL_CONFIG', '--model_config / --model-config'),
        (weight_path, 'PRIMED_MODEL_WEIGHTS', '--model_weights / --model-weights'),
    ):
        value = value or os.environ.get(env)
        if not value:
            raise ValueError(f'Missing local model path: specify {flag} or set {env}.')
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Model file does not exist: {path}')
        paths.append(str(path))
    return tuple(paths)


def get_model(model_name: str, config_path=None, weight_path=None, device=None):
    """Return exactly (model, tokenizer, evaluation_preprocess)."""
    if model_name != 'biomed_clip':
        raise ValueError(f"Unsupported model '{model_name}'; available: biomed_clip.")
    config_path, weight_path = resolve_model_paths(config_path, weight_path)
    with open(config_path, encoding='utf-8') as handle:
        config = json.load(handle)
    if not isinstance(config, dict) or not {'model_cfg', 'preprocess_cfg'} <= config.keys():
        raise ValueError('Model config must contain model_cfg and preprocess_cfg.')

    from open_clip.factory import _MODEL_CONFIGS
    from open_clip import create_model_and_transforms, get_tokenizer

    # Different local configurations must not reuse stale OpenCLIP registry entries.
    digest = hashlib.sha256(json.dumps(config['model_cfg'], sort_keys=True).encode()).hexdigest()[:12]
    internal_name = f'biomedclip_local_{digest}'
    _MODEL_CONFIGS[internal_name] = config['model_cfg']
    tokenizer = get_tokenizer(internal_name)
    model, _, preprocess = create_model_and_transforms(
        model_name=internal_name, pretrained=weight_path,
        **{f'image_{key}': value for key, value in config['preprocess_cfg'].items()},
    )
    device = torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    return model, tokenizer, preprocess
