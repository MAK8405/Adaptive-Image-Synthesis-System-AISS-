"""Quick environment validator for Stage A packages.

Prints installed package versions used by Stage A.
"""

import importlib
import sys
from pathlib import Path

from PIL import Image


pkgs = [
    ("Pillow", "PIL"),
    ("numpy", "numpy"),
    ("opencv-python", "cv2"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("tqdm", "tqdm"),
    ("matplotlib", "matplotlib"),
]

print(f"Python executable: {sys.executable}")
print(f"Working dir: {Path('.').resolve()}")
print("\nChecking packages:\n")

for pretty, mod in pkgs:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", None)
        if ver is None:
            # some modules expose version in different places
            ver = getattr(m, "version", None)
        print(f"- {pretty} ({mod}): OK, version={ver}")
    except Exception as e:
        print(f"- {pretty} ({mod}): MISSING or failed to import: {e}")

print("\nSanity checks:")
try:
    import numpy as np

    a = np.zeros((2, 2, 3), dtype=np.uint8)
    print(f"- numpy array test: shape {a.shape}, dtype {a.dtype}")
except Exception as e:
    print(f"- numpy test failed: {e}")

try:
    from PIL import Image

    img = Image.new("RGB", (8, 8), color=(10, 20, 30))

    print(f"- Pillow image test: size {img.size}, mode {img.mode}")
except Exception as e:
    print(f"- Pillow test failed: {e}")

try:
    import cv2

    print(f"- OpenCV cv2: version {cv2.__version__}")
except Exception as e:
    print(f"- OpenCV test failed: {e}")

print("\nDone.")
