"""Load the project's JSON splits without substituting corrupt samples."""

import json
import os
import warnings

from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset

from util import _transform


# Backwards-compatible defaults. Prefer --dataset_roots rather than editing code.
dataset_dict = dict.fromkeys([
    'eyepacs', 'chaoyang', 'odir5k', 'breakhis', 'nucls', 'pd', 'chexchonet',
    'ranzcr', 'airogs', 'farfum-rop', 'aod+odir5k', 'nctcrche100k',
    'NIH-Chest-X-ray-dataset', 'isic2024', 'PITVIS', 'bmc', 'aod',
], '')


class JsonImageDataset(Dataset):
    def __init__(self, json_path, split='train', dataset_name='', transform=None,
                 force_mode='RGB', root=None, on_error='raise'):
        if on_error not in ('raise', 'skip'):
            raise ValueError("on_error must be 'raise' or 'skip'.")
        root = root if root is not None else dataset_dict.get(dataset_name)
        if not root:
            raise ValueError(f"No image root configured for '{dataset_name}'; use --dataset_roots.")
        self.root = os.path.expanduser(os.fspath(root))
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f'Image root does not exist: {self.root}')
        self.json_path = json_path
        self.split = split
        self.dataset_name = dataset_name
        self.on_error = on_error
        self.force_mode = 'L' if dataset_name == 'ranzcr' else force_mode
        self.transform = transform if transform is not None else _transform(224, is_train=split == 'train')
        with open(json_path, encoding='utf-8') as handle:
            data = json.load(handle)
        if split not in data.get('data', {}):
            raise ValueError(f"Split '{split}' is missing from {json_path}.")
        self.samples = data['data'][split]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        relative_path, label = self.samples[idx]
        image_path = os.path.join(self.root, self.split, relative_path)
        try:
            with Image.open(image_path) as source:
                image = source.convert(self.force_mode)
        except (OSError, UnidentifiedImageError) as error:
            message = f'Cannot load {self.dataset_name}/{self.split} image: {image_path}: {error}'
            if self.on_error == 'raise':
                raise OSError(message) from error
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            # Collate functions remove this item; NEVER duplicate another sample.
            return None, None
        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)
