"""Dataset loading, leakage-safe stratified splitting, and DataLoaders.

Key correctness points:

* The on-disk dataset has two variants. We load **only** the
  ``without_augmentation`` originals (``DATA_ROOT``) and augment on the fly. The
  pre-augmented variant must not be used for splitting: augmented copies of one
  source image would leak across train/val/test and silently inflate val
  accuracy.
* Train and val/test share one class ordering but different transforms. We build
  two ``ImageFolder`` instances on the same root (identical ``class_to_idx``) and
  index them with ``Subset`` - train draws from the augmenting dataset, val/test
  from the deterministic one.
* The split is stratified 80/10/10 and persisted to ``split_indices.json`` so
  reruns reuse the exact same partition.
* Class weights for the imbalance (~36x) are computed from the **train split
  only** (never val/test) and tempered to avoid over-correcting.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from greenvision.constants import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    CLASS_NAMES_FILE,
    CLASS_WEIGHT_TEMPER,
    DATA_ROOT,
    EXPECTED_NUM_CLASSES,
    NUM_WORKERS,
    PIN_MEMORY,
    PERSISTENT_WORKERS,
    PREFETCH_FACTOR,
    SEED,
    SPLIT_INDICES_FILE,
    TEST_FRACTION,
    VAL_FRACTION,
)
from greenvision.transforms import train_tf, val_tf

logger = logging.getLogger(__name__)


@dataclass
class DataBundle:
    """Everything training needs from the data layer."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: list[str]
    class_to_idx: dict[str, int]
    class_weights: torch.Tensor
    train_size: int
    val_size: int
    test_size: int
    num_classes: int


def _seed_worker(worker_id: int) -> None:
    """Seed numpy/random in each DataLoader worker for reproducible augmentation."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_imagefolders(data_root: Path = DATA_ROOT) -> tuple[ImageFolder, ImageFolder]:
    """Build the augmenting and deterministic ImageFolders over the same root.

    Args:
        data_root: Root containing one ``<Crop>___<Disease>/`` subfolder per class.

    Returns:
        ``(full_train, full_eval)`` - identical samples and ``class_to_idx``, but
        ``full_train`` applies ``train_tf`` and ``full_eval`` applies ``val_tf``.

    Raises:
        FileNotFoundError: If ``data_root`` does not exist.
        ValueError: If the discovered class count is not ``EXPECTED_NUM_CLASSES``.
    """
    if not data_root.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {data_root}. Expected the "
            "'Plant_leave_diseases_dataset_without_augmentation' folder under data/."
        )
    full_train = ImageFolder(str(data_root), transform=train_tf)
    full_eval = ImageFolder(str(data_root), transform=val_tf)
    n_classes = len(full_train.classes)
    if n_classes != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"Discovered {n_classes} classes in {data_root} but EXPECTED_NUM_CLASSES="
            f"{EXPECTED_NUM_CLASSES}. If the dataset legitimately changed, update the "
            "constant (and the design docs) deliberately."
        )
    return full_train, full_eval


def make_splits(
    labels: np.ndarray, artifacts_dir: Path = ARTIFACTS_DIR
) -> tuple[list[int], list[int], list[int]]:
    """Stratified 80/10/10 split, persisted to ``split_indices.json`` and reused.

    Args:
        labels: Integer class label per sample, in ImageFolder order.
        artifacts_dir: Where ``split_indices.json`` is read/written.

    Returns:
        ``(train_idx, val_idx, test_idx)`` as lists of ints.

    Raises:
        ValueError: If a persisted split exists but does not cover ``labels``
            (i.e. the dataset changed underneath it).
    """
    path = artifacts_dir / SPLIT_INDICES_FILE
    if path.exists():
        saved = json.loads(path.read_text())
        total = len(saved["train"]) + len(saved["val"]) + len(saved["test"])
        if total != len(labels):
            raise ValueError(
                f"{path} covers {total} samples but the dataset has {len(labels)}. "
                "Delete the file to regenerate the split."
            )
        logger.info("Reusing persisted split from %s", path)
        return saved["train"], saved["val"], saved["test"]

    # Local import: on Windows, DataLoader workers re-import this module on spawn;
    # keeping sklearn/scipy out of module scope stops every worker from loading
    # the LAPACK stack and exhausting the page-file commit limit.
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(labels))
    holdout_size = VAL_FRACTION + TEST_FRACTION
    train_idx, temp_idx = train_test_split(
        indices, test_size=holdout_size, stratify=labels, random_state=SEED
    )
    # Split the holdout in half -> val and test, still stratified.
    val_share = VAL_FRACTION / holdout_size
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=1.0 - val_share,
        stratify=labels[temp_idx],
        random_state=SEED,
    )
    train_idx, val_idx, test_idx = (
        sorted(int(i) for i in train_idx),
        sorted(int(i) for i in val_idx),
        sorted(int(i) for i in test_idx),
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"train": train_idx, "val": val_idx, "test": test_idx})
    )
    logger.info(
        "Wrote split (%d/%d/%d) to %s",
        len(train_idx),
        len(val_idx),
        len(test_idx),
        path,
    )
    return train_idx, val_idx, test_idx


def save_class_names(
    class_to_idx: dict[str, int], artifacts_dir: Path = ARTIFACTS_DIR
) -> Path:
    """Persist the index->class mapping (the inference contract) to JSON.

    Args:
        class_to_idx: ``ImageFolder.class_to_idx`` (name -> index).
        artifacts_dir: Destination directory.

    Returns:
        The path written.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / CLASS_NAMES_FILE
    path.write_text(json.dumps(class_to_idx, indent=2))
    return path


def compute_class_weights(
    labels: np.ndarray, train_idx: list[int], num_classes: int
) -> torch.Tensor:
    """Tempered inverse-frequency class weights from the TRAIN split only.

    ``w = (1 / count) ** CLASS_WEIGHT_TEMPER`` then normalized to mean 1.0. The
    temper exponent (<1) softens the ~36x raw imbalance so majority classes are
    not crushed while minority-class F1 still gets a lift.

    Args:
        labels: Integer label per sample (ImageFolder order).
        train_idx: Indices belonging to the training split.
        num_classes: Total number of classes.

    Returns:
        A float32 tensor of shape ``(num_classes,)``.
    """
    counts = np.bincount(labels[train_idx], minlength=num_classes).astype(np.float64)
    inverse = 1.0 / np.clip(counts, 1.0, None)
    weights = inverse**CLASS_WEIGHT_TEMPER
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _make_loader(
    dataset: Subset, *, batch_size: int, shuffle: bool, num_workers: int, generator
) -> DataLoader:
    """Construct a DataLoader with Windows/num_workers-safe optional kwargs."""
    kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": PIN_MEMORY,
        "drop_last": False,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = PERSISTENT_WORKERS
        kwargs["prefetch_factor"] = PREFETCH_FACTOR
        kwargs["worker_init_fn"] = _seed_worker
    if shuffle:
        kwargs["generator"] = generator
    return DataLoader(dataset, **kwargs)


def prepare_data(
    batch_size: int = BATCH_SIZE,
    *,
    data_root: Path = DATA_ROOT,
    artifacts_dir: Path = ARTIFACTS_DIR,
    num_workers: int | None = None,
) -> DataBundle:
    """Load data, split, persist artifacts, and build the three DataLoaders.

    Args:
        batch_size: Batch size for all loaders.
        data_root: Dataset root (defaults to the without-augmentation variant).
        artifacts_dir: Where ``class_names.json`` / ``split_indices.json`` live.
        num_workers: Override worker count (e.g. 0 for a quick smoke run);
            defaults to ``NUM_WORKERS``.

    Returns:
        A populated :class:`DataBundle`.
    """
    workers = NUM_WORKERS if num_workers is None else num_workers
    full_train, full_eval = load_imagefolders(data_root)
    class_names = list(full_train.classes)
    num_classes = len(class_names)

    labels = np.array([label for _, label in full_train.samples])
    train_idx, val_idx, test_idx = make_splits(labels, artifacts_dir)
    save_class_names(full_train.class_to_idx, artifacts_dir)
    class_weights = compute_class_weights(labels, train_idx, num_classes)

    generator = torch.Generator()
    generator.manual_seed(SEED)
    train_loader = _make_loader(
        Subset(full_train, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        generator=generator,
    )
    val_loader = _make_loader(
        Subset(full_eval, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        generator=generator,
    )
    test_loader = _make_loader(
        Subset(full_eval, test_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        generator=generator,
    )
    logger.info(
        "Data ready: %d train / %d val / %d test across %d classes (batch=%d, workers=%d)",
        len(train_idx),
        len(val_idx),
        len(test_idx),
        num_classes,
        batch_size,
        workers,
    )
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=class_names,
        class_to_idx=full_train.class_to_idx,
        class_weights=class_weights,
        train_size=len(train_idx),
        val_size=len(val_idx),
        test_size=len(test_idx),
        num_classes=num_classes,
    )
