"""Two-phase training orchestrator for GreenVision.

Pipeline: seed -> data -> build model -> EMA -> MLflow parent run with one
nested run per phase -> Phase 1 (freeze backbone, head warmup) -> gate ->
Phase 2 (partial unfreeze, differential LRs, ReduceLROnPlateau, early stop) ->
pick the shipped checkpoint -> one-shot test evaluation -> register the model in
the MLflow Model Registry and promote it to Production.

Run it as a module::

    python -m greenvision.train            # full run
    python -m greenvision.train --smoke    # tiny end-to-end mechanics check
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# mlflow is imported lazily inside the functions that use it (train_phase,
# run_training, _log_pytorch_model) so that DataLoader workers (Windows spawn
# re-imports this module) stay lightweight and don't exhaust the page-file limit.

from greenvision.constants import (
    ADAM_BETAS,
    ADAM_EPS,
    AMP_DTYPE_STR,
    ARTIFACTS_DIR,
    BATCH_SIZE,
    BATCH_SIZE_FALLBACK,
    CLASS_NAMES_FILE,
    CONFUSION_MATRIX_FILE,
    EARLY_STOP_PATIENCE,
    EMA_DECAY,
    EPOCHS_P1_CAP,
    EPOCHS_P2_CAP,
    HEAD_LR_P1,
    HEAD_LR_P2,
    BACKBONE_LR,
    IMAGE_SIZE,
    LABEL_SMOOTHING,
    MLFLOW_EXPERIMENT,
    PER_CLASS_REPORT_FILE,
    PHASE1_PLATEAU_DELTA_PP,
    PHASE1_PLATEAU_WINDOW,
    PHASE2_GATE_IMPROVE_PP,
    PLATEAU_FACTOR,
    PLATEAU_PATIENCE,
    PRODUCTION_STAGE,
    REGISTERED_MODEL_NAME,
    SEED,
    SPLIT_INDICES_FILE,
    TOP5_CONFUSED_FILE,
    UNFREEZE_FROM_BLOCK,
    WEIGHT_DECAY,
)
from greenvision.data import prepare_data
from greenvision.engine import (
    create_ema_model,
    save_confusion_matrix,
    save_per_class_report,
    save_top5_confused_pairs,
    train_one_epoch,
    validate,
)
from greenvision.model import (
    build_model,
    build_param_groups,
    freeze_backbone,
    num_feature_blocks,
    set_partial_unfreeze,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("greenvision.train")


@dataclass
class PhaseResult:
    """Best-checkpoint summary for one training phase (selected by min val loss)."""

    phase: str
    best_val_loss: float
    best_val_acc: float
    best_macro_f1: float
    best_min_class_f1: float
    best_state_dict: dict
    epochs_run: int


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def set_seed(seed: int = SEED) -> None:
    """Seed Python/NumPy/torch and set the documented cuDNN throughput flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def resolve_device() -> torch.device:
    """Return CUDA if available, else CPU, logging what was chosen."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("Device: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        logger.warning("CUDA not available - running on CPU (training will be slow).")
    return device


def maybe_compile(model: nn.Module, enable: bool) -> nn.Module:
    """Optionally ``torch.compile`` the model, falling back to eager on failure.

    Off by default: Triton/Inductor support on Windows is unreliable, so compile
    is opt-in and never fatal.
    """
    if not enable:
        return model
    try:
        compiled = torch.compile(model)
        logger.info("torch.compile enabled.")
        return compiled
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("torch.compile failed (%s); continuing eager.", exc)
        return model


def _snapshot_state_dict(module: nn.Module) -> dict:
    """Detached CPU clone of a module's state_dict (a stable best-checkpoint copy)."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Remove the ``_orig_mod.`` prefix that ``torch.compile`` adds to keys."""
    prefix = "_orig_mod."
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


# --------------------------------------------------------------------------- #
# Core training
# --------------------------------------------------------------------------- #
def train_phase(
    *,
    phase: str,
    model: nn.Module,
    ema_model,
    data,
    criterion,
    device: torch.device,
    amp_dtype: torch.dtype,
    head_lr: float,
    backbone_lr: float,
    epoch_cap: int,
    bn_eval_until: int,
    use_scheduler: bool,
    early_stop_patience: int | None,
    plateau_window: int | None,
    log_params: dict,
    max_batches: int | None = None,
) -> PhaseResult:
    """Run one phase end to end, logging to the active (nested) MLflow run.

    The shipped checkpoint is the EMA weights at the epoch with the lowest
    validation loss. Phase 1 may stop early on a val-accuracy plateau; Phase 2
    on val-loss early stopping.

    Returns:
        A :class:`PhaseResult` with the best metrics and an EMA state_dict copy.
    """
    import mlflow

    mlflow.log_params(log_params)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, head_lr=head_lr, backbone_lr=backbone_lr),
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE
        )
        if use_scheduler
        else None
    )

    best_loss = float("inf")
    best: PhaseResult | None = None
    patience_count = 0
    plateau_best_acc = -1.0
    plateau_count = 0
    epochs_run = 0

    for epoch in range(1, epoch_cap + 1):
        epochs_run = epoch
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model, ema_model, data.train_loader, optimizer, criterion,
            device, amp_dtype, bn_eval_until, max_batches=max_batches,
        )
        val = validate(
            ema_model, data.val_loader, criterion, device, amp_dtype,
            data.num_classes, max_batches=max_batches,
        )
        if scheduler is not None:
            scheduler.step(val.loss)
        if device.type == "cuda":
            torch.cuda.synchronize()

        lr_head = optimizer.param_groups[-1]["lr"]
        lr_backbone = (
            optimizer.param_groups[0]["lr"] if len(optimizer.param_groups) > 1 else 0.0
        )
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
        )
        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val.loss,
                "val_acc": val.acc,
                "val_macro_f1": val.macro_f1,
                "val_min_class_f1": val.min_class_f1,
                "lr_head": lr_head,
                "lr_backbone": lr_backbone,
                "epoch_seconds": time.perf_counter() - start,
                "peak_vram_mb": peak_vram_mb,
            },
            step=epoch,
        )
        logger.info(
            "[phase %s] epoch %d/%d  train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f macroF1=%.4f minF1=%.4f",
            phase, epoch, epoch_cap, train_loss, train_acc,
            val.loss, val.acc, val.macro_f1, val.min_class_f1,
        )

        if val.loss < best_loss - 1e-6:
            best_loss = val.loss
            best = PhaseResult(
                phase=phase,
                best_val_loss=val.loss,
                best_val_acc=val.acc,
                best_macro_f1=val.macro_f1,
                best_min_class_f1=val.min_class_f1,
                best_state_dict=_snapshot_state_dict(ema_model.module),
                epochs_run=epoch,
            )
            patience_count = 0
        else:
            patience_count += 1

        if val.acc - plateau_best_acc > PHASE1_PLATEAU_DELTA_PP / 100.0:
            plateau_best_acc = val.acc
            plateau_count = 0
        else:
            plateau_count += 1

        if early_stop_patience is not None and patience_count >= early_stop_patience:
            logger.info("[phase %s] early stop at epoch %d", phase, epoch)
            break
        if plateau_window is not None and plateau_count >= plateau_window:
            logger.info("[phase %s] val-acc plateau at epoch %d", phase, epoch)
            break

    assert best is not None
    best.epochs_run = epochs_run
    return best


def promote_to_production(client: MlflowClient, name: str, version: str) -> str:
    """Promote a model version to Production, with an alias fallback.

    Newer MLflow deprecates stages in favor of aliases; try the stage transition
    the assignment asks for, and fall back to a ``production`` alias if the
    server rejects stages.

    Returns:
        The ``models:/...`` URI to load the production model from.
    """
    try:
        client.transition_model_version_stage(
            name=name, version=version, stage=PRODUCTION_STAGE,
            archive_existing_versions=True,
        )
        return f"models:/{name}/{PRODUCTION_STAGE}"
    except Exception as exc:  # MLflow >=3 may remove stages
        logger.warning("Stage transition failed (%s); using alias 'production'.", exc)
        client.set_registered_model_alias(name, "production", version)
        return f"models:/{name}@production"


def _log_pytorch_model(model: nn.Module, artifact_path: str):
    """``mlflow.pytorch.log_model`` compatible across the artifact_path/name rename."""
    import mlflow.pytorch

    try:
        return mlflow.pytorch.log_model(model, artifact_path=artifact_path)
    except TypeError:  # MLflow >=3 renamed artifact_path -> name
        return mlflow.pytorch.log_model(model, name=artifact_path)


def run_training(
    *, batch_size: int, device: torch.device, amp_dtype: torch.dtype,
    smoke: bool, compile_model: bool, register: bool, num_workers: int | None,
) -> None:
    """Execute the full two-phase pipeline at a given batch size."""
    import mlflow
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient

    max_batches = 2 if smoke else None
    p1_cap = 1 if smoke else EPOCHS_P1_CAP
    p2_cap = 1 if smoke else EPOCHS_P2_CAP
    workers = 0 if smoke else num_workers

    data = prepare_data(batch_size=batch_size, num_workers=workers)
    model = build_model(data.num_classes).to(device)
    model = maybe_compile(model, compile_model)
    ema_model = create_ema_model(model, EMA_DECAY)
    criterion = nn.CrossEntropyLoss(
        weight=data.class_weights.to(device), label_smoothing=LABEL_SMOOTHING
    )
    n_blocks = num_feature_blocks(model)

    common_params = {
        "weight_decay": WEIGHT_DECAY,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "amp_dtype": AMP_DTYPE_STR,
        "train_size": data.train_size,
        "val_size": data.val_size,
        "test_size": data.test_size,
        "aug_rotation_deg": 20,
        "aug_jitter_brightness": 0.2,
        "aug_jitter_contrast": 0.2,
        "aug_hflip": True,
        "aug_vflip": True,
        "label_smoothing": LABEL_SMOOTHING,
        "ema_decay": EMA_DECAY,
        "class_weight_scheme": "tempered_inverse_freq",
    }

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    parent_name = "greenvision_effb0_partial_unfreeze" + ("_smoke" if smoke else "")
    with mlflow.start_run(run_name=parent_name) as parent:
        mlflow.set_tags({"strategy": "two_phase_partial_unfreeze", "smoke": str(smoke)})
        mlflow.log_params(
            {"num_classes": data.num_classes, "seed": SEED, "image_size": IMAGE_SIZE}
        )

        # ---- Phase 1: freeze backbone, train head ----
        freeze_backbone(model)
        with mlflow.start_run(run_name="phase1_headlr1e3_frozen", nested=True):
            phase1 = train_phase(
                phase="1", model=model, ema_model=ema_model, data=data,
                criterion=criterion, device=device, amp_dtype=amp_dtype,
                head_lr=HEAD_LR_P1, backbone_lr=0.0, epoch_cap=p1_cap,
                bn_eval_until=n_blocks, use_scheduler=False,
                early_stop_patience=None, plateau_window=PHASE1_PLATEAU_WINDOW,
                max_batches=max_batches,
                log_params={**common_params, "phase": "1", "head_lr": HEAD_LR_P1,
                            "backbone_lr": "frozen", "epoch_cap": p1_cap,
                            "early_stop_patience": "none", "scheduler": "none",
                            "unfreeze_from_block": "none"},
            )

        # ---- Phase 2: partial unfreeze, differential LRs ----
        set_partial_unfreeze(model, UNFREEZE_FROM_BLOCK)
        with mlflow.start_run(run_name="phase2_partial_unfreeze_difflr", nested=True):
            phase2 = train_phase(
                phase="2", model=model, ema_model=ema_model, data=data,
                criterion=criterion, device=device, amp_dtype=amp_dtype,
                head_lr=HEAD_LR_P2, backbone_lr=BACKBONE_LR, epoch_cap=p2_cap,
                bn_eval_until=UNFREEZE_FROM_BLOCK, use_scheduler=True,
                early_stop_patience=EARLY_STOP_PATIENCE, plateau_window=None,
                max_batches=max_batches,
                log_params={**common_params, "phase": "2", "head_lr": HEAD_LR_P2,
                            "backbone_lr": BACKBONE_LR, "epoch_cap": p2_cap,
                            "early_stop_patience": EARLY_STOP_PATIENCE,
                            "scheduler": "ReduceLROnPlateau(factor=0.5,patience=2)",
                            "unfreeze_from_block": UNFREEZE_FROM_BLOCK},
            )

        # ---- Gate: ship Phase 2 only if it earns it ----
        beats = phase2.best_val_acc >= phase1.best_val_acc + PHASE2_GATE_IMPROVE_PP / 100.0
        ties_lower_loss = (
            abs(phase2.best_val_acc - phase1.best_val_acc) < 1e-9
            and phase2.best_val_loss < phase1.best_val_loss
        )
        shipped = phase2 if (beats or ties_lower_loss) else phase1
        logger.info(
            "Gate: phase1 val_acc=%.4f, phase2 val_acc=%.4f -> shipping phase %s",
            phase1.best_val_acc, phase2.best_val_acc, shipped.phase,
        )
        mlflow.log_params({"shipped_phase": shipped.phase})

        # ---- Rebuild a clean model from the shipped EMA weights ----
        clean = build_model(data.num_classes)
        clean.load_state_dict(_strip_compile_prefix(shipped.best_state_dict))
        clean.to(device).eval()

        # ---- One-shot test evaluation ----
        test = validate(
            clean, data.test_loader, criterion, device, amp_dtype,
            data.num_classes, max_batches=max_batches,
        )
        mlflow.log_metrics(
            {
                "test_acc": test.acc,
                "test_macro_f1": test.macro_f1,
                "test_min_class_f1": test.min_class_f1,
            }
        )
        logger.info(
            "TEST: acc=%.4f macroF1=%.4f minF1=%.4f", test.acc, test.macro_f1, test.min_class_f1
        )

        # ---- Artifacts (reports + contracts) ----
        save_confusion_matrix(test.labels, test.preds, data.class_names, ARTIFACTS_DIR / CONFUSION_MATRIX_FILE)
        save_per_class_report(test.labels, test.preds, data.class_names, ARTIFACTS_DIR / PER_CLASS_REPORT_FILE)
        save_top5_confused_pairs(test.labels, test.preds, data.class_names, ARTIFACTS_DIR / TOP5_CONFUSED_FILE)
        for fname in (CLASS_NAMES_FILE, SPLIT_INDICES_FILE, CONFUSION_MATRIX_FILE,
                      PER_CLASS_REPORT_FILE, TOP5_CONFUSED_FILE):
            fpath = ARTIFACTS_DIR / fname
            if fpath.exists():
                mlflow.log_artifact(str(fpath))

        # ---- Register + promote to Production, then verify the load ----
        # A smoke run registers under a *_smoke name so it can never leave an
        # untrained model sitting in the real GreenVision/Production slot.
        if register:
            registered_name = REGISTERED_MODEL_NAME + ("_smoke" if smoke else "")
            clean.to("cpu").eval()  # log a CPU-portable model; serving moves it to its own device
            _log_pytorch_model(clean, "model")
            model_uri = f"runs:/{parent.info.run_id}/model"
            version = mlflow.register_model(model_uri, registered_name).version
            load_uri = promote_to_production(MlflowClient(), registered_name, version)
            loaded = mlflow.pytorch.load_model(load_uri)
            loaded.eval()
            with torch.no_grad():
                out = loaded(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE))
            if tuple(out.shape) != (1, data.num_classes):
                raise RuntimeError(
                    f"Production model output {tuple(out.shape)} != (1, {data.num_classes})"
                )
            logger.info(
                "Registered %s v%s -> Production; verified load from %s",
                registered_name, version, load_uri,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="GreenVision two-phase training.")
    parser.add_argument("--smoke", action="store_true", help="Tiny end-to-end mechanics check.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (off by default).")
    parser.add_argument("--no-register", action="store_true", help="Skip MLflow Model Registry step.")
    return parser


def main() -> None:
    """CLI entry point: seed, resolve device, run training with CUDA-OOM fallback."""
    args = build_arg_parser().parse_args()
    set_seed()
    device = resolve_device()
    amp_dtype = torch.bfloat16
    batch_size = 8 if args.smoke else args.batch_size

    kwargs = dict(
        device=device, amp_dtype=amp_dtype, smoke=args.smoke,
        compile_model=args.compile, register=not args.no_register,
        num_workers=args.num_workers,
    )
    try:
        run_training(batch_size=batch_size, **kwargs)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        logger.warning(
            "CUDA OOM at batch=%d; retrying at fallback batch=%d.",
            batch_size, BATCH_SIZE_FALLBACK,
        )
        run_training(batch_size=BATCH_SIZE_FALLBACK, **kwargs)


if __name__ == "__main__":
    main()
