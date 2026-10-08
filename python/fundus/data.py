"""Fundus image loading and the FundusAI preprocessing pipeline.

Pipeline from the CREST deck (slide 16), applied to every image:
  1. bicubic resize to 224x224
  2. CLAHE contrast enhancement on the green channel only
  3. ImageNet mean/std normalisation
  4. grayscale images stacked to 3 channels (done first here, so steps 1-3 see RGB)

CLAHE clip limit and tile grid are NOT stated in the deck. The defaults below
(2.0, 8x8) are OpenCV's usual choice and must be checked against the deployed
backend code (the Hugging Face Space). If they differ, the baseline accuracy will
not reproduce exactly. Pass the right values with --clahe-clip / --clahe-grid.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .model import CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# folder name (lower case, no separators) -> class index
_ALIASES = {
    "normal": 0,
    "diabeticretinopathy": 1, "dr": 1, "diabetic": 1,
    "cataract": 2,
    "glaucoma": 3,
}


@dataclass
class Preprocess:
    size: int = 224
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    use_clahe: bool = True

    def __call__(self, img: Image.Image) -> np.ndarray:
        import cv2
        img = img.convert("RGB")                                       # step 4
        img = img.resize((self.size, self.size), Image.BICUBIC)        # step 1
        a = np.asarray(img).copy()
        if self.use_clahe:                                             # step 2
            clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(self.clahe_grid,) * 2)
            a[..., 1] = clahe.apply(a[..., 1])
        a = (a.astype(np.float32) / 255.0 - MEAN) / STD                # step 3
        return a.transpose(2, 0, 1)                                    # CHW


def class_of_folder(name: str) -> int:
    key = "".join(ch for ch in name.lower() if ch.isalnum())
    if key not in _ALIASES:
        raise ValueError(f"unknown class folder '{name}', expected one of {CLASSES}")
    return _ALIASES[key]


def list_images(root: Path) -> list[tuple[Path, int]]:
    """root/<class folder>/<image>; returns sorted (path, label)."""
    items = []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        label = class_of_folder(d.name)
        items += [(f, label) for f in sorted(d.rglob("*")) if f.suffix.lower() in IMG_EXT]
    if not items:
        raise FileNotFoundError(f"no images under {root}/<class>/")
    return items


def load_tensor_set(root: Path, pre: Preprocess, cache: Path | None = None):
    """Preprocess every image once; returns (X float32 NCHW, y int64, paths)."""
    import torch
    items = list_images(root)
    key = hashlib.sha1(repr((pre, [(str(p), l) for p, l in items])).encode()).hexdigest()[:12]
    if cache is not None:
        f = Path(cache) / f"tensors_{Path(root).name}_{key}.pt"
        if f.exists():
            d = torch.load(f)
            return d["X"], d["y"], d["paths"]
    X = np.stack([pre(Image.open(p)) for p, _ in items])
    y = np.array([l for _, l in items])
    out = torch.from_numpy(X), torch.from_numpy(y), [str(p) for p, _ in items]
    if cache is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"X": out[0], "y": out[1], "paths": out[2]}, f)
    return out


def file_sha1(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def dhash(path: Path, size: int = 16) -> int:
    """Difference hash: robust to resizing / recompression, for near-duplicate checks."""
    g = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)
