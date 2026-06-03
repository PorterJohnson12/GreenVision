"""Experiment: does removing the background help a field photo get diagnosed?

The model is trained on isolated lab leaves, so cluttered field photos often read
as ``Background_without_leaves``. This isolates the leaf with ``rembg`` (a U^2-Net
foreground segmenter) and composites it onto a plain background (white *and* gray
- PlantVillage backgrounds are often gray), then runs the original and both
cutouts through the Production model and compares. **No retraining.**

It also saves the cutouts so you can eyeball *what* got segmented (if rembg grabs
the wrong leaf, the prediction won't mean much). Run from the repo root::

    pip install rembg            # one-time; downloads a ~176 MB U^2-Net model on first use
    python scripts/bg_removal_experiment.py samples/field_leaf.jpg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from PIL import Image

from greenvision.constants import (
    ARTIFACTS_DIR,
    CLASS_NAMES_FILE,
    CONF_LOW,
    PRODUCTION_STAGE,
    REGISTERED_MODEL_NAME,
    REPO_ROOT,
    TOP_K,
)
from greenvision.labels import invert_class_to_idx, is_background, pretty_name
from greenvision.transforms import val_tf


def load_model() -> torch.nn.Module:
    mlflow.set_tracking_uri((REPO_ROOT / "mlruns").as_uri())
    for uri in (
        f"models:/{REGISTERED_MODEL_NAME}/{PRODUCTION_STAGE}",
        f"models:/{REGISTERED_MODEL_NAME}@production",
    ):
        try:
            return mlflow.pytorch.load_model(uri).eval()
        except Exception:  # noqa: BLE001
            pass
    raise SystemExit("Could not load the Production model. Train first.")


def composite(rgba: Image.Image, bg: tuple[int, int, int, int]) -> Image.Image:
    base = Image.new("RGBA", rgba.size, bg)
    return Image.alpha_composite(base, rgba).convert("RGB")


def predict(model: torch.nn.Module, names: list[str], img: Image.Image) -> list[tuple[str, str, float]]:
    x = val_tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top = torch.topk(probs, TOP_K)
    return [
        (names[i], pretty_name(names[i]), float(p))
        for i, p in zip(top.indices.tolist(), top.values.tolist())
    ]


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "samples" / "field_leaf.jpg"
    if not path.exists():
        raise SystemExit(f"Image not found: {path}  (save your photo there first)")

    from rembg import remove  # imported here so the rest of the repo doesn't need rembg

    model = load_model()
    names = invert_class_to_idx(json.loads((ARTIFACTS_DIR / CLASS_NAMES_FILE).read_text()))

    original = Image.open(path).convert("RGB")
    print("Removing background (first run downloads the U^2-Net model)…")
    cutout = remove(original)  # RGBA with the background made transparent
    white = composite(cutout, (255, 255, 255, 255))
    gray = composite(cutout, (128, 128, 128, 255))

    out_dir = REPO_ROOT / "samples"
    white.save(out_dir / "_cutout_white.png")
    gray.save(out_dir / "_cutout_gray.png")

    for label, img in [("ORIGINAL (as uploaded)", original),
                       ("CUTOUT on WHITE", white),
                       ("CUTOUT on GRAY", gray)]:
        top = predict(model, names, img)
        best_raw, best_pretty, best_p = top[0]
        flags = f"is_leaf={not is_background(best_raw)}  low_conf={best_p < CONF_LOW}"
        print(f"\n[{label}]  ->  {best_pretty}  ({best_p * 100:.1f}%)   {flags}")
        for _, pretty, p in top:
            print(f"      {pretty:34s} {p * 100:5.1f}%")

    print(f"\nSaved cutouts to {out_dir}\\_cutout_white.png and _cutout_gray.png — "
          "open them to check rembg grabbed the right leaf.")


if __name__ == "__main__":
    main()
