"""Copy a few validation-split images into ``samples/`` for the live demo.

Grabs one image each for a healthy leaf, two diseases, and the no-leaf
background class - all from the **val** split (so they're images the model was
never trained on, matching the assignment's demo scenarios). Run from the repo
root::

    python scripts/make_samples.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from torchvision.datasets import ImageFolder

from greenvision.constants import ARTIFACTS_DIR, DATA_ROOT, REPO_ROOT, SPLIT_INDICES_FILE

# key -> exact class name to pull a demo image for
WANTED = {
    "healthy": "Tomato___healthy",
    "diseased_late_blight": "Tomato___Late_blight",
    "diseased_apple_scab": "Apple___Apple_scab",
    "edge_non_leaf": "Background_without_leaves",
}


def main() -> None:
    dataset = ImageFolder(str(DATA_ROOT))  # same sorted order as training
    val_idx = json.loads((ARTIFACTS_DIR / SPLIT_INDICES_FILE).read_text())["val"]
    out_dir = REPO_ROOT / "samples"
    out_dir.mkdir(exist_ok=True)

    for key, class_name in WANTED.items():
        target = dataset.class_to_idx[class_name]
        for i in val_idx:
            path, label = dataset.samples[i]
            if label == target:
                dst = out_dir / f"{key}__{Path(path).name}"
                shutil.copy(path, dst)
                print(f"copied {class_name:45s} -> samples/{dst.name}")
                break
        else:
            print(f"WARNING: no val image found for {class_name}")

    print(f"\nDemo images in {out_dir} (gitignored). Also keep a non-leaf photo and a "
          ".txt file handy to show the edge cases.")


if __name__ == "__main__":
    main()
