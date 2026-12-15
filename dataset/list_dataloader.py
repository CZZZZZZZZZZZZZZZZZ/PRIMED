"""RAG image/text pairs with explicit error handling (no recursive replacement)."""

import warnings

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


class ListDataset(Dataset):
    def __init__(self, metadata_list: list[dict], transform=None, on_error='raise'):
        if on_error not in ('raise', 'skip'):
            raise ValueError("on_error must be 'raise' or 'skip'.")
        self.metadata_list = metadata_list
        self.transform = transform
        self.on_error = on_error

    def __len__(self):
        return len(self.metadata_list)

    def __getitem__(self, index):
        metadata = self.metadata_list[index]
        image_path = metadata['image_path']
        text_pair = f"{metadata.get('query_caption', '')}:{metadata.get('original_caption', '')}"
        try:
            with Image.open(image_path) as source:
                image = source.convert('RGB')
        except (OSError, UnidentifiedImageError) as error:
            message = f'Cannot load reference image: {image_path}: {error}'
            if self.on_error == 'raise':
                raise OSError(message) from error
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            return None, None
        if self.transform is not None:
            image = self.transform(image)
        return image, text_pair
