from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}


def load_image(path: str | Path) -> np.ndarray:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {suffix}")
    if suffix == ".npy":
        array = np.load(file_path).astype(np.float32)
    else:
        array = np.asarray(Image.open(file_path))
        if array.dtype == np.uint8:
            array = array.astype(np.float32) / 255.0
        elif np.issubdtype(array.dtype, np.integer):
            array = array.astype(np.float32) / float(np.iinfo(array.dtype).max)
        else:
            array = array.astype(np.float32)
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[2] in (1, 3, 4):
        if array.shape[2] == 4:
            array = array[:, :, :3]
        return array.astype(np.float32)
    raise ValueError(f"Unsupported image shape: {array.shape}")


def save_image(path: str | Path, image: np.ndarray) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(image, dtype=np.float32)
    image = np.clip(image, 0.0, 1.0)
    if file_path.suffix.lower() == ".npy":
        np.save(file_path, image.astype(np.float32))
        return
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    image_u8 = (image * 255.0).round().astype(np.uint8)
    Image.fromarray(image_u8).save(file_path)
