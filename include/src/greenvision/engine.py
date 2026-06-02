"""Training / validation loops, EMA, metrics, and report artifacts.

The per-epoch sequence in :func:`train_one_epoch` is deliberate:
``model.train()`` -> :func:`~greenvision.model.apply_bn_eval` -> batch loop. The
``apply_bn_eval`` step re-freezes BatchNorm on the frozen backbone blocks that
``model.train()`` just flipped back to train mode - skipping it lets frozen BN
drift its running stats, a silent accuracy bug.

Validation runs on the **EMA-averaged** weights, since that is what ships.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from greenvision.model import apply_bn_eval

# sklearn.metrics is imported lazily inside the functions that use it so that
# DataLoader workers (Windows spawn re-imports this module) don't pull in
# scipy/LAPACK and exhaust the page-file commit limit.

logger = logging.getLogger(__name__)


@dataclass
class ValMetrics:
    """Validation results for one epoch (computed on the EMA model)."""

    loss: float
    acc: float
    macro_f1: float
    min_class_f1: float
    per_class_f1: np.ndarray
    labels: np.ndarray
    preds: np.ndarray


def create_ema_model(model: nn.Module, decay: float) -> AveragedModel:
    """Wrap ``model`` in an EMA :class:`AveragedModel` (buffers averaged too).

    Args:
        model: The model whose weights will be tracked.
        decay: EMA decay (e.g. 0.999).

    Returns:
        An ``AveragedModel``; call ``.update_parameters(model)`` after each
        optimizer step and evaluate/ship ``ema.module``.
    """
    return AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True
    )


def train_one_epoch(
    model: nn.Module,
    ema_model: AveragedModel,
    loader,
    optimizer,
    criterion,
    device: torch.device,
    amp_dtype: torch.dtype,
    bn_eval_until: int,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training epoch and update the EMA weights.

    Args:
        model: Model in (about to be) train mode.
        ema_model: EMA wrapper updated after every optimizer step.
        loader: Training DataLoader.
        optimizer: AdamW optimizer.
        criterion: Loss (CrossEntropyLoss, possibly weighted + label-smoothed).
        device: Target device.
        amp_dtype: Autocast dtype (bf16 on CUDA).
        bn_eval_until: Backbone blocks with index < this are forced to eval mode
            (frozen blocks). Pass ``num_feature_blocks(model)`` in Phase 1.
        max_batches: If set, stop after this many batches (smoke runs).

    Returns:
        ``(train_loss, train_acc)`` averaged over the seen samples.
    """
    model.train()
    apply_bn_eval(model, bn_eval_until)

    use_amp = device.type == "cuda"
    loss_sum, correct, total = 0.0, 0, 0
    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        ema_model.update_parameters(model)

        batch_n = targets.size(0)
        loss_sum += loss.item() * batch_n
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += batch_n
        if max_batches is not None and batch_idx + 1 >= max_batches:
            break

    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_classes: int,
    max_batches: int | None = None,
) -> ValMetrics:
    """Evaluate ``model`` (typically the EMA model) over ``loader``.

    Args:
        model: Model to evaluate (set to eval here).
        loader: Validation/test DataLoader.
        criterion: Loss used for the reported val loss.
        device: Target device.
        amp_dtype: Autocast dtype (bf16 on CUDA).
        num_classes: Class count (so F1 covers all classes even if some are
            absent from a small batch).
        max_batches: If set, stop after this many batches (smoke runs).

    Returns:
        A :class:`ValMetrics` with loss/acc/macro-F1/min-class-F1 and the raw
        label/pred arrays (for confusion matrix and reports).
    """
    model.eval()
    use_amp = device.type == "cuda"
    loss_sum, total = 0.0, 0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        loss_sum += loss.item() * targets.size(0)
        total += targets.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(targets.cpu().numpy())
        if max_batches is not None and batch_idx + 1 >= max_batches:
            break

    from sklearn.metrics import f1_score

    labels = np.concatenate(all_labels)
    preds = np.concatenate(all_preds)
    class_range = list(range(num_classes))
    per_class_f1 = f1_score(
        labels, preds, labels=class_range, average=None, zero_division=0
    )
    macro_f1 = float(f1_score(labels, preds, labels=class_range, average="macro", zero_division=0))
    return ValMetrics(
        loss=loss_sum / max(total, 1),
        acc=float((preds == labels).mean()),
        macro_f1=macro_f1,
        min_class_f1=float(np.min(per_class_f1)),
        per_class_f1=per_class_f1,
        labels=labels,
        preds=preds,
    )


def save_per_class_report(
    labels: np.ndarray, preds: np.ndarray, class_names: list[str], path: Path
) -> Path:
    """Write a per-class precision/recall/F1/support report as JSON."""
    from sklearn.metrics import classification_report

    report = classification_report(
        labels,
        preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    path.write_text(json.dumps(report, indent=2))
    return path


def save_top5_confused_pairs(
    labels: np.ndarray, preds: np.ndarray, class_names: list[str], path: Path
) -> Path:
    """Write the 5 most frequent (true -> predicted) off-diagonal confusions."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    pairs = []
    for true_idx in range(len(class_names)):
        for pred_idx in range(len(class_names)):
            if true_idx != pred_idx and cm[true_idx, pred_idx] > 0:
                pairs.append(
                    {
                        "true": class_names[true_idx],
                        "predicted": class_names[pred_idx],
                        "count": int(cm[true_idx, pred_idx]),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    path.write_text(json.dumps(pairs[:5], indent=2))
    return path


def save_confusion_matrix(
    labels: np.ndarray, preds: np.ndarray, class_names: list[str], path: Path
) -> Path:
    """Render a row-normalized confusion matrix heatmap to ``path`` (PNG)."""
    import matplotlib
    from sklearn.metrics import confusion_matrix

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = cm / np.clip(row_sums, 1, None)

    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(normalized, interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
