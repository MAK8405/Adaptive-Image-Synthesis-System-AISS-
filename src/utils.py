"""Utility helpers for the AISS mosaic project (Stage A).

Provides simple image I/O, resizing/cropping and color statistics.

Short Persian notes are included alongside English comments.
"""

from __future__ import annotations

import json
import os
from typing import Iterable, List, Tuple

from PIL import Image
import numpy as np
import cv2


def list_image_files(
    directory: str, exts: Iterable[str] = (".jpg", ".jpeg", ".png")
) -> List[str]:
    """Return a sorted list of image file paths in a directory.

    لیستی از فایل‌های تصویری را باز می‌گرداند.
    """
    files = []
    if not os.path.isdir(directory):
        return files
    for name in sorted(os.listdir(directory)):
        if any(name.lower().endswith(e) for e in exts):
            files.append(os.path.join(directory, name))
    return files


def load_image(path: str) -> Image.Image:
    """Open an image and convert to RGB.

    باز کردن تصویر و تبدیل به حالت RGB
    """
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        raise
    return img


def save_image(img: Image.Image, path: str) -> None:
    """Save PIL image creating directories as needed.

    ذخیره تصویر و ایجاد پوشه در صورت نیاز
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)


def resize_and_crop_square(img: Image.Image, size: int) -> Image.Image:
    """Resize and center-crop an image to a square of `size`.

    این تابع تصویر را به اندازه دلخواه تغییر داده و از وسط برش مربع می‌زند.
    """
    w, h = img.size
    min_dim = min(w, h)
    # center crop
    left = (w - min_dim) // 2
    top = (h - min_dim) // 2
    right = left + min_dim
    bottom = top + min_dim
    img = img.crop((left, top, right, bottom))
    if min_dim != size:
        img = img.resize((size, size), Image.LANCZOS)
    return img


def mean_color(img: Image.Image) -> Tuple[float, float, float]:
    """Return the mean RGB color of an image as a tuple of floats.

    مقدار میانگین رنگ را برمی‌گرداند (R,G,B)
    """
    arr = np.asarray(img).astype(np.float32)
    if arr.ndim == 3:
        # shape (H,W,3)
        mean = arr.mean(axis=(0, 1))
        return float(mean[0]), float(mean[1]), float(mean[2])

    def mean_lab(img: Image.Image) -> Tuple[float, float, float]:
        """Return the mean LAB color of an image using OpenCV's LAB conversion.

        مقدار میانگین رنگ در فضای LAB را برمی‌گرداند (L,a,b)
        """
        # Convert to uint8 RGB array (OpenCV expects BGR or RGB depending on flag)
        arr = np.asarray(img).astype(np.uint8)
        # OpenCV expects images in RGB when using COLOR_RGB2LAB
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        mean = lab.mean(axis=(0, 1))
        return float(mean[0]), float(mean[1]), float(mean[2])

    # grayscale fallback
    m = float(arr.mean())
    return m, m, m


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
