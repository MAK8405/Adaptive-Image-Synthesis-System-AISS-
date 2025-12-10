# Adaptive Image Synthesis System (AISS)

# Adaptive Image Synthesis System (AISS) — Stage A

This repository implements Stage A: a color-based photo mosaic builder.

Quick start (Windows PowerShell) — recommended: use Conda

1. Create and activate the recommended conda environment (preferred):

```powershell
conda env create -f environment.yml
conda activate aiss-stage-a
```

If you don't use conda, a plain venv alternative is shown below.

2. (Alternative) Create a virtual environment and install dependencies with pip:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Prepare your images:

- Put small tile images in `data/tiles_raw/`.
- Put a target image in `data/target/` or reference its path.

3. Preprocess tiles (resize & compute mean colors):

```powershell
python -m src.preprocess --src data/tiles_raw --out data/tiles_preprocessed --size 64 --meta data/tiles_preprocessed/metadata.json
```

4. Build mosaic:

```powershell
python -m src.build_mosaic_color --target data/target/your_target.jpg --tiles data/tiles_preprocessed --meta data/tiles_preprocessed/metadata.json --tile_size 64 --blend 0.0
```

Outputs are saved to `outputs/`.

Notes:

- This stage uses mean RGB color matching with a KDTree.
- For large target images, ensure your tile_size divides the target dimensions or the target will be cropped to a grid.

## Overview

Adaptive Image Synthesis System (AISS) is a research-oriented framework designed to explore hierarchical approaches to image reconstruction and visual data composition.  
The project focuses on the relationship between local feature representation and global perceptual consistency across large-scale visual datasets.

## Objectives

- Investigate adaptive strategies for combining low-level visual components into coherent structures.
- Develop a framework capable of learning contextual visual similarities between heterogeneous image sources.
- Explore scalable architectures for high-resolution image synthesis using distributed computation.

## Methodology

AISS operates through a multi-stage synthesis pipeline:

1. **Feature Extraction** – Extracts multidimensional representations using modern feature encoders.
2. **Contextual Matching** – Performs adaptive similarity mapping across visual samples.
3. **Hierarchical Composition** – Reconstructs complex structures based on localized approximation criteria.
4. **Optimization & Refinement** – Enhances perceptual alignment through iterative refinement algorithms.

## Technical Highlights

- Modular design for experimentation with various feature encoders and matching strategies.
- Supports both CPU and GPU computation.
- Fully extensible with external datasets for large-scale visual research.
- Configurable for different visual domains, including texture, composition, and reconstruction tasks.

## Applications

Although initially developed for experimental image synthesis, AISS can be extended to:

- Visual similarity analysis
- Dataset augmentation
- Computational aesthetics
- Generative model evaluation

## Citation

If you use this framework in academic or research work, please cite it as:

> Siyavashi, S. (2025). _Adaptive Image Synthesis System (AISS): A Hierarchical Framework for Contextual Visual Reconstruction._

## License

This project is distributed under the MIT License.  
See `LICENSE` for details.
