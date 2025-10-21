
````md
# 🧩 PROJECT PROMPT — "AI Mosaic Builder"
### 📜 Project Definition for Copilot (VS Code)

👋 **Context for Copilot:**
You are assisting in a Python-based project that creates **AI-driven mosaic portraits** using a collection of small images (“tiles”).  
The goal is to produce a large target image (like a portrait or abstract design) by arranging smaller tile images intelligently — either by **color similarity** or **semantic similarity** using AI models.

---

## ⚙️ Project Rules

### 1️⃣ Project Stages
- **Stage A (Basic):**  
  Build a color-based photo mosaic using:
  - 🧰 `Pillow`, `NumPy`, `OpenCV`, `SciPy` (KDTree)
  - Match tile images based on average RGB color.
  - Optimize speed and memory.
  - Output high-resolution PNG (e.g., 4000×4000 px).

- **Stage B (Advanced):**  
  Upgrade the mosaic logic using AI for semantic matching:
  - 🤖 Use `torch`, `open_clip_torch` (CLIP model), and `faiss-gpu`.
  - Optionally use `YOLOv8` or `segment-anything` for object detection.
  - Combine color + semantic similarity:
    ```python
    score = α * semantic_similarity + β * color_similarity
    ```
    Default: α = 0.7, β = 0.3

---

## 💡 Technical Context

- Target system: **Windows Laptop (ASUS TUF)**  
  - GPU: RTX 3050 (CUDA enabled)  
  - CPU: Intel i7 12th gen  
  - RAM: 16 GB  
  - OS: Windows 11  
- Python version ≥ 3.9  
- Use CUDA when available for PyTorch and FAISS.  
- File structure:

````

mosaic_project/
├─ data/
│  ├─ tiles_raw/
│  ├─ tiles_preprocessed/
│  └─ target/
├─ src/
│  ├─ preprocess.py
│  ├─ build_mosaic_color.py
│  ├─ build_mosaic_sem.py
│  ├─ embed_index.py
│  ├─ detect_objects.py
│  └─ utils.py
├─ outputs/
└─ README.md

```

---

## 🧭 Coding Style Rules for Copilot

- Use **clean, modular Python code** (functions & classes).
- Always add **short docstrings** explaining what each function does.
- Use **progress bars (`tqdm`)** when looping over images.
- Use **type hints** for clarity.
- Add **comments in both English + short Persian notes** for clarity.
- When generating filenames or paths, use `os.path.join` (cross-platform).
- Never use hardcoded absolute paths.
- Always handle errors gracefully (`try/except` for file operations).
- Follow PEP8 formatting (spaces, lowercase, no long lines > 120 chars).

---

## 🎯 Functional Requirements
- Load and preprocess tile images (resize, crop, compute mean color, and optionally embeddings).
- Store precomputed embeddings or color histograms.
- Build mosaics by matching each cell in the target image with the best tile.
- Allow tuning of parameters:
  - tile size
  - blending factor (0–1)
  - α, β weights for color vs. semantic similarity
- Save output as `.png` in `/outputs`.

---

## ✨ Copilot Prompt Instructions
When writing code, **follow these mental rules:**
1. 🧩 Always write clean, reusable functions (no monolithic scripts).  
2. 🧠 Explain logic in inline comments before complex operations.  
3. ⚙️ Suggest installation commands if libraries are missing.  
4. 📁 Maintain consistent folder paths matching the structure above.  
5. 📷 Include optional visualization snippets (e.g., using `matplotlib`).  
6. 🚀 Prefer GPU acceleration (CUDA) when available.  
7. 🧮 Always include example usage in a `if __name__ == "__main__":` block.

---

## 📦 Example Goal for Copilot
> “Write a function that divides an image into tiles, finds the nearest match from a set of small images by color or CLIP similarity, and pastes them into a new mosaic image.”

---

## ✅ Output Expectations
- `.py` scripts should run independently and be chainable.  
- Final outputs saved as PNGs with filenames like:  
  - `mosaic_color.png`  
  - `mosaic_semantic.png`  
- Ensure reproducibility — random seeds should be fixed where randomness is used.  
- Copilot must **not generate UI code**, only backend logic.

---

## 📚 Helpful Packages
```

pip install pillow numpy opencv-python tqdm scikit-learn scipy
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install open-clip-torch faiss-gpu ultralytics

```

---

🧠 **Developer note for Copilot:**
> You are acting as a technical assistant to a developer building an AI-assisted mosaic generator.  
> Keep responses technical, precise, and relevant to image processing, AI embedding, and efficient code.  
> Your priority: clarity, performance, and modular design.

---

**End of Prompt**
```

---
