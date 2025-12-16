"""Preprocess tile images for Stage A.

Resizes/crops tiles to square, computes mean color and stores metadata JSON.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

from tqdm import tqdm

from PIL import Image

from .utils import (
    list_image_files,
    load_image,
    resize_and_crop_square,
    mean_color,
    mean_lab,
    save_image,
    save_json,
)


def preprocess_tiles(
    src_dir: str,
    out_dir: str,
    tile_size: int = 64,
    metadata_path: str | None = None,
) -> List[Dict]:
    """Process tiles in src_dir and save resized tiles + metadata.

    ورودی: مسیر تصاویر خام، خروجی: تصاویر پردازش‌شده و متادیتا
    """
    os.makedirs(out_dir, exist_ok=True)
    files = list_image_files(src_dir)
    metadata = []
    for path in tqdm(files, desc="Preprocessing tiles"):
        try:
            img = load_image(path)
            img2 = resize_and_crop_square(img, tile_size)
            fname = os.path.basename(path)
            out_path = os.path.join(out_dir, fname)
            save_image(img2, out_path)
            mc = mean_color(img2)
            ml = mean_lab(img2)
            metadata.append(
                {
                    "filename": fname,
                    "mean_color": [mc[0], mc[1], mc[2]],
                    "mean_lab": [ml[0], ml[1], ml[2]],
                }
            )
        except Exception as e:
            print(f"Failed to process {path}: {e}")
    if metadata_path:
        save_json(metadata, metadata_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Preprocess tile images")
    parser.add_argument(
        "--src", type=str, default="data/tiles_raw", help="source tiles folder"
    )
    parser.add_argument(
        "--out", type=str, default="data/tiles_preprocessed", help="output tiles folder"
    )
    parser.add_argument("--size", type=int, default=64, help="tile size (px)")
    parser.add_argument(
        "--meta",
        type=str,
        default="data/tiles_preprocessed/metadata.json",
        help="metadata json path",
    )
    args = parser.parse_args()
    meta = preprocess_tiles(args.src, args.out, args.size, args.meta)
    print(f"Processed {len(meta)} tiles. Metadata saved to {args.meta}")


if __name__ == "__main__":
    main()
