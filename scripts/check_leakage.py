"""Near-duplicate leakage check for the train/val/test split.

PlantVillage is known to contain multiple near-identical shots of the same
physical leaf. Our split is random over individual images, so a near-duplicate
of a val/test image could sit in train - a mild leak that inflates val/test
accuracy. This scans for it.

Method: a 64-bit dHash per image, then for every val/test image find the
smallest Hamming distance to any **train** image *of the same class* (near
-duplicates are always same-class, which keeps the comparison cheap). Reports how
many eval images have a train near-duplicate at a few thresholds. Run from the
repo root::

    python scripts/check_leakage.py
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import ImageFolder

from greenvision.constants import ARTIFACTS_DIR, DATA_ROOT, SPLIT_INDICES_FILE

THRESHOLDS = [0, 3, 5, 10]  # Hamming distance over 64 bits


def dhash_bits(path: str, size: int = 8) -> np.ndarray:
    """64-bit difference hash as a boolean array."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()  # 64 bools


def main() -> None:
    dataset = ImageFolder(str(DATA_ROOT))
    split = json.loads((ARTIFACTS_DIR / SPLIT_INDICES_FILE).read_text())
    train_idx = split["train"]
    eval_idx = split["val"] + split["test"]
    labels = np.array([lab for _, lab in dataset.samples])
    n = len(dataset.samples)

    print(f"Hashing {n} images (dHash)…")
    bits = np.zeros((n, 64), dtype=bool)
    for i, (path, _) in enumerate(dataset.samples):
        try:
            bits[i] = dhash_bits(path)
        except Exception:  # noqa: BLE001 - skip unreadable image
            pass
        if (i + 1) % 10000 == 0:
            print(f"  {i + 1}/{n}")

    train_by_class: dict[int, list[int]] = collections.defaultdict(list)
    for i in train_idx:
        train_by_class[labels[i]].append(i)
    eval_by_class: dict[int, list[int]] = collections.defaultdict(list)
    for i in eval_idx:
        eval_by_class[labels[i]].append(i)

    counts = {t: 0 for t in THRESHOLDS}
    closest: list[tuple[int, int, int]] = []  # (hamming, eval_i, train_i)
    for cls, eval_ids in eval_by_class.items():
        train_ids = train_by_class.get(cls, [])
        if not train_ids:
            continue
        train_bits = bits[train_ids]  # (n_train, 64)
        for ei in eval_ids:
            ham = (train_bits != bits[ei]).sum(axis=1)  # (n_train,)
            best = int(ham.min())
            for t in THRESHOLDS:
                if best <= t:
                    counts[t] += 1
            if best <= 5:
                closest.append((best, ei, train_ids[int(ham.argmin())]))

    n_eval = len(eval_idx)
    print(f"\nEval images (val + test): {n_eval}")
    print("Eval images that have a *train* near-duplicate of the same class:")
    for t in THRESHOLDS:
        c = counts[t]
        print(f"  Hamming <= {t:2d}:  {c:5d}  ({c / n_eval * 100:5.2f}% of eval)")

    closest.sort()
    print("\nClosest cross-split pairs (Hamming | eval file | train file | class):")
    for ham, ei, ti in closest[:10]:
        print(f"  d={ham:2d}  {Path(dataset.samples[ei][0]).name:22s} <-> "
              f"{Path(dataset.samples[ti][0]).name:22s}  [{dataset.classes[labels[ei]]}]")
    if not closest:
        print("  (none at Hamming <= 5 — split looks clean of near-duplicate leakage)")


if __name__ == "__main__":
    main()
