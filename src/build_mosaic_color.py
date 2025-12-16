"""Build a color-based photo mosaic (Stage A).

Algorithm:
- Load preprocessed tile metadata (mean colors) and images.
- Build a KDTree on tile mean colors.
- Divide target image into a grid of tile_size and replace each cell with
  the nearest tile by color.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.spatial import KDTree

from .utils import list_image_files, load_image, load_json, save_image


def load_tiles_and_colors(tiles_dir: str, metadata_path: str):
    """Load tile file paths and mean colors from metadata JSON.

    بارگذاری کاشی‌ها و رنگ‌های میانگین
    """
    meta = load_json(metadata_path)
    colors = []
    paths = []
    for entry in meta:
        fname = entry["filename"]
        # prefer LAB mean color if available (better perceptual matching), fall back to RGB
        mc = (
            entry.get("mean_lab")
            if entry.get("mean_lab") is not None
            else entry.get("mean_color")
        )
        if mc is None:
            # skip entries without color info
            continue
        full = os.path.join(tiles_dir, fname)
        if os.path.exists(full):
            paths.append(full)
            colors.append(mc)
    return paths, np.array(colors, dtype=np.float32)


def build_mosaic(
    target_path: str,
    tiles_dir: str,
    metadata_path: str,
    tile_size: int = 64,
    blend: float = 0.0,
    out_path: str | None = None,
    seed: int | None = None,
    adaptive: bool = False,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    num_scales: int = 6,
):
    if seed is not None:
        random.seed(seed)

    tile_paths, colors = load_tiles_and_colors(tiles_dir, metadata_path)
    if len(tile_paths) == 0:
        raise RuntimeError("No tiles found. Run preprocess first.")

    tree = KDTree(colors)

    target = load_image(target_path)
    W, H = target.size

    # If adaptive is False, keep original fixed-grid behavior
    if not adaptive:
        grid_x = W // tile_size
        grid_y = H // tile_size
        canvas = Image.new("RGB", (grid_x * tile_size, grid_y * tile_size))
        for y in tqdm(range(grid_y), desc="Rows"):
            for x in range(grid_x):
                left = x * tile_size
                top = y * tile_size
                cell = target.crop(
                    (left, top, left + tile_size, top + tile_size)
                ).resize((tile_size, tile_size))
                cell_arr = np.asarray(cell).astype(np.float32)
                cell_mean = cell_arr.mean(axis=(0, 1))
                dist, idx = tree.query(cell_mean)
                tile_path = tile_paths[idx]
                tile_img = load_image(tile_path).resize((tile_size, tile_size))
                if blend and blend > 0.0:
                    tile_img = Image.blend(tile_img, cell, alpha=blend)
                canvas.paste(tile_img, (left, top))
    else:
        # Adaptive tiling: choose tile sizes between min_scale*tile_size and max_scale*tile_size
        # according to color similarity (closer color -> larger tile)
        # Build list of allowed sizes (geometric progression between min_scale and max_scale)
        scales = np.geomspace(min_scale, max_scale, num_scales)
        allowed_sizes = []
        for s in scales:
            sz = max(1, int(round(tile_size * float(s))))
            if sz not in allowed_sizes:
                allowed_sizes.append(sz)
        allowed_sizes = sorted(allowed_sizes)  # ensures ascending order

        # Precompute max distance for normalization (distance in RGB space)
        max_dist = np.linalg.norm(np.array([255.0, 255.0, 255.0], dtype=np.float32))

        canvas = Image.new("RGB", (W, H))
        occupied = np.zeros((H, W), dtype=bool)

        def can_place(px: int, py: int, sz: int) -> bool:
            if px + sz > W or py + sz > H:
                return False
            return not occupied[py : py + sz, px : px + sz].any()

        pbar = tqdm(desc="Adaptive placement")
        size_dist = {sz: 0 for sz in allowed_sizes}  # debug: count sizes used

        while True:
            # find next free pixel
            free = np.argwhere(~occupied)
            if free.size == 0:
                break
            py, px = free[0]

            # limit maximum size by remaining space
            max_fit = min(W - px, H - py)
            # pick largest allowed size that fits
            fit_sizes = [s for s in allowed_sizes if s <= max_fit]
            if not fit_sizes:
                # nothing fits? mark pixel as occupied and continue
                occupied[py, px] = True
                continue

            # Compute similarity for the best-fit size and choose tile
            largest_fit = fit_sizes[-1]
            region = target.crop((px, py, px + largest_fit, py + largest_fit))
            region_arr = np.asarray(region).astype(np.float32)
            region_mean = region_arr.mean(axis=(0, 1))
            dist, idx = tree.query(region_mean)

            # normalized similarity in [0,1] (1 = identical, 0 = max RGB distance)
            sim = 1.0 - min(dist / max_dist, 1.0)

            # Map similarity to size: use POWER to make high similarity favor larger sizes strongly
            # 0.0 -> min_scale, 1.0 -> max_scale
            # using sim^2 exponent to make the curve favor larger sizes more aggressively
            size_factor = sim**2.0  # aggressive: 0->0, 0.5->0.25, 1->1
            target_size_idx = int(
                np.clip(size_factor * len(fit_sizes), 0, len(fit_sizes) - 1)
            )
            target_size = fit_sizes[target_size_idx]

            # Try to place tile at target size; if occupied, try smaller sizes
            possible = [s for s in reversed(fit_sizes) if s <= max_fit]
            # Prioritize target_size, then fall back to smaller
            if target_size in possible:
                ordered = [target_size] + [s for s in possible if s != target_size]
            else:
                ordered = possible

            placed = False
            for sz in ordered:
                # if area is occupied, try smaller
                if not can_place(px, py, sz):
                    continue
                # paste tile at this size
                tile_img = load_image(tile_paths[idx]).resize((sz, sz))
                if blend and blend > 0.0:
                    region_resized = target.crop((px, py, px + sz, py + sz)).resize(
                        (sz, sz)
                    )
                    tile_img = Image.blend(tile_img, region_resized, alpha=blend)
                canvas.paste(tile_img, (px, py))
                occupied[py : py + sz, px : px + sz] = True
                size_dist[sz] += 1
                placed = True
                break

            if not placed:
                # fallback: mark single pixel as occupied to avoid infinite loop
                occupied[py, px] = True

            pbar.update(1)
        pbar.close()

        # Print size distribution for debugging
        print(f"\nSize distribution (adaptive):")
        for sz in sorted(size_dist.keys()):
            print(f"  Size {sz:3d}px: {size_dist[sz]:4d} tiles")

    if out_path is None:
        base = os.path.splitext(os.path.basename(target_path))[0]
        out_path = os.path.join("outputs", f"{base}_mosaic_color.png")
    save_image(canvas, out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Build color-based mosaic")
    parser.add_argument("--target", type=str, required=True, help="target image path")
    parser.add_argument(
        "--tiles", type=str, default="data/tiles_preprocessed", help="tiles folder"
    )
    parser.add_argument(
        "--meta",
        type=str,
        default="data/tiles_preprocessed/metadata.json",
        help="metadata json",
    )
    parser.add_argument("--tile_size", type=int, default=64, help="tile size in px")
    parser.add_argument("--blend", type=float, default=0.0, help="blend factor 0-1")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Enable adaptive tile sizes (from min_scale*tile_size to max_scale*tile_size)",
    )
    parser.add_argument(
        "--min_scale",
        type=float,
        default=0.25,
        help="Minimum tile scale relative to --tile_size (default 0.25)",
    )
    parser.add_argument(
        "--max_scale",
        type=float,
        default=4.0,
        help="Maximum tile scale relative to --tile_size (default 4.0)",
    )
    parser.add_argument(
        "--num_scales",
        type=int,
        default=6,
        help="Number of geometric scales between min_scale and max_scale (default 6)",
    )
    parser.add_argument("--out", type=str, default=None, help="output path")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()
    os.makedirs("outputs", exist_ok=True)
    out = build_mosaic(
        args.target,
        args.tiles,
        args.meta,
        args.tile_size,
        args.blend,
        args.out,
        args.seed,
        args.adaptive,
        args.min_scale,
        args.max_scale,
        args.num_scales,
    )
    print(f"Mosaic saved to {out}")


if __name__ == "__main__":
    main()
