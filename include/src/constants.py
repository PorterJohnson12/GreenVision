"""Single source of truth for GreenVision constants and hyperparameters.

Every other module imports values from here - they are never duplicated inline
(per copilot-instructions.md). This module is deliberately pure-Python (stdlib
only, no torch) so it imports instantly and can be unit-tested without a GPU.

The values mirror IMPLEMENTATION_GUIDE.md. The two that changed during W9A1
implementation, justified in the guide:

* ``EXPECTED_NUM_CLASSES = 39`` - the on-disk dataset is the Mendeley
  "Plant_leave_diseases_dataset" variant, which adds a 39th
  ``Background_without_leaves`` reject class to the 38 PlantVillage classes.
* Phase 2 uses **partial** unfreezing (``UNFREEZE_FROM_BLOCK``) rather than a
  full backbone unfreeze.
"""

import os
from pathlib import Path

# --- Filesystem layout ------------------------------------------------------
# constants.py lives flat at include/src/constants.py, so:
#   parents[1] = include/    parents[2] = repo root
# The dataset lives under include/data/ in this project's layout; generated
# artifacts go to <repo root>/artifacts/.
INCLUDE_ROOT: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = INCLUDE_ROOT.parent
DATA_ROOT: Path = INCLUDE_ROOT / "data" / "Plant_leave_diseases_dataset_without_augmentation"
ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"

# Artifact filenames (the inference + reproducibility contracts).
CLASS_NAMES_FILE: str = "class_names.json"
SPLIT_INDICES_FILE: str = "split_indices.json"
CONFUSION_MATRIX_FILE: str = "confusion_matrix.png"
PER_CLASS_REPORT_FILE: str = "per_class_report.json"
TOP5_CONFUSED_FILE: str = "top5_confused_pairs.json"

# --- Critical constants (wired into ImageNet weights + data pipeline) -------
# Lift verbatim; wrong values do not error, they silently degrade accuracy.
IMAGE_SIZE: int = 224                       # model input height == width
RESIZE_SIZE: int = 256                      # val/inference Resize before CenterCrop(224)
EXPECTED_NUM_CLASSES: int = 39              # asserted against the dataset at load time
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]
FEATURE_DIM: int = 1280                     # EfficientNet-B0 penultimate dim (verify via in_features)
SEED: int = 42                              # split + torch + numpy + random

# --- Data split (stratified, persisted to split_indices.json) --------------
TRAIN_FRACTION: float = 0.8
VAL_FRACTION: float = 0.1
TEST_FRACTION: float = 0.1

# --- Two-phase fine-tuning --------------------------------------------------
# Phase 1: freeze backbone, train head only.
HEAD_LR_P1: float = 1e-3
EPOCHS_P1_CAP: int = 5
PHASE1_PLATEAU_DELTA_PP: float = 0.5        # "no improvement > 0.5pp" ...
PHASE1_PLATEAU_WINDOW: int = 2              # ... for 2 consecutive epochs => plateau

# Phase 2: partial unfreeze (features[UNFREEZE_FROM_BLOCK:]), differential LRs.
UNFREEZE_FROM_BLOCK: int = 5                # EfficientNet-B0 features index; [5:] = later blocks
HEAD_LR_P2: float = 1e-4
BACKBONE_LR: float = 1e-5
EPOCHS_P2_CAP: int = 40                     # raised from 25 (compute headroom); early stop governs
EARLY_STOP_PATIENCE: int = 5               # raised from 3 (avoid stopping on a noisy dip)
PLATEAU_FACTOR: float = 0.5                 # ReduceLROnPlateau on val_loss
PLATEAU_PATIENCE: int = 2
PHASE2_GATE_IMPROVE_PP: float = 2.0         # Phase 2 ships only if it beats Phase 1 by >= 2pp

# --- Optimizer (AdamW, both phases) ----------------------------------------
WEIGHT_DECAY: float = 1e-4
ADAM_BETAS: tuple[float, float] = (0.9, 0.999)
ADAM_EPS: float = 1e-8

# --- Accuracy / robustness boosters ----------------------------------------
LABEL_SMOOTHING: float = 0.1
EMA_DECAY: float = 0.999
CLASS_WEIGHT_TEMPER: float = 0.5           # exponent on inverse-freq weights; 1.0 = raw, 0 = uniform

# --- Quality gates ----------------------------------------------------------
MIN_CLASS_F1_GATE: float = 0.90            # every class must reach this val F1
TEST_GATE_PP: float = 1.0                  # test_acc within 1pp of best val_acc

# --- Hardware / runtime -----------------------------------------------------
BATCH_SIZE: int = 64                        # RTX 5070 Ti (16GB); auto-falls back on CUDA OOM
BATCH_SIZE_FALLBACK: int = 32               # for 8GB laptop GPUs / memory pressure
NUM_WORKERS: int = min(8, os.cpu_count() or 1)
PIN_MEMORY: bool = True                     # effective only on CUDA
PERSISTENT_WORKERS: bool = True             # only applied when NUM_WORKERS > 0
PREFETCH_FACTOR: int = 2
AMP_DTYPE_STR: str = "bfloat16"             # resolved to torch.bfloat16 at runtime; no GradScaler

# --- MLflow -----------------------------------------------------------------
MLFLOW_EXPERIMENT: str = "GreenVision"
REGISTERED_MODEL_NAME: str = "GreenVision"
PRODUCTION_STAGE: str = "Production"

# --- Serving (W10P1) --------------------------------------------------------
CONF_LOW: float = 0.40          # top prob below this -> "uncertain" / low-confidence
CONF_HIGH: float = 0.70         # top prob at/above this -> high-confidence tier
TOP_K: int = 3                  # number of alternatives /predict returns
API_HOST: str = "127.0.0.1"
API_PORT: int = 8000
TREATMENTS_FILE: str = "treatments.json"   # curated; lives in app/
ONNX_FILE: str = "greenvision.onnx"        # exported model (in artifacts/)

# --- Cheap self-checks (fail loud on an obviously broken edit) --------------
assert len(IMAGENET_MEAN) == len(IMAGENET_STD) == 3
assert abs(TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION - 1.0) < 1e-9
assert 0.0 <= CLASS_WEIGHT_TEMPER <= 1.0
