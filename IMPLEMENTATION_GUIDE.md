# IMPLEMENTATION_GUIDE.md — GreenVision Plant Disease Classifier

> **What this is:** The design document for the GreenVision build (Weeks 9–10).
>
> **This is a living document.** Where I'm unsure, it's written out.

## Why these decisions matter beyond the model

GreenVision's end user is a grower or agronomist who photographs a leaf and
needs a reliable disease name, not a confidence score, not something is wrong
with your tomato, but "Tomato___Late_blight" vs. "Tomato___Septoria_leaf_spot",
because those have different treatments and different urgency. Every design
decision below has a consequence at that end: wrong normalization silently
degrades accuracy and the farmer treats for the wrong disease; a broken
class-index mapping returns a plausible sounding but incorrect label with no
error message; heavy color jitter in training teaches the model that color
doesn't matter, when color is exactly what distinguishes a nutrient deficiency
from a fungal infection. The design is shaped by that: quiet failures are more
dangerous than loud ones in a diagnostic tool.

## Implementation deltas (W9A1, 2026-05-31)

The pipeline is now built under [`include/src/`](include/src/) (the flat
`greenvision` package) and verified end-to-end. Where this guide and the code
differ, **the code wins**;
these deltas were decided during W9A1 and supersede the original text wherever
they conflict:

- **39 classes, not 38.** The on-disk data is the *Plant_leave_diseases_dataset*
  (Mendeley) `without_augmentation` variant — 55,448 images, 39 classes: the 38
  PlantVillage classes **plus** `Background_without_leaves` (a no-leaf reject
  class). **Wherever this guide says "38", "Linear(1280, 38)", or
  "num_classes=38", read 39.** `EXPECTED_NUM_CLASSES=39` is derived from the
  dataset at runtime and asserted (fails loud on mismatch).
- **Dataset path / leakage:** load only
  `include/data/Plant_leave_diseases_dataset_without_augmentation/` and augment on
  the fly. The `with_augmentation` variant is never split over — augmented copies
  of one image would leak across train/val/test and inflate val accuracy.
- **Partial unfreeze (Phase 2):** unfreeze `features[5:]`, keep `features[:5]`
  frozen + `.eval()`. Chosen over a full unfreeze for better field
  generalization; `UNFREEZE_FROM_BLOCK=5` is tunable.
- **Accuracy boosters:** `label_smoothing=0.1`; weight EMA (decay 0.999,
  validated + shipped); tempered inverse-frequency class weights from the train
  split only (~36× imbalance); early-stop patience 3 → **5**; Phase 2 cap 25 → **40**.
- **MLflow:** the best model is `mlflow.pytorch.log_model`'d, registered as
  `GreenVision`, and promoted to the **Production** stage (needs MLflow < 3; the
  code falls back to a `production` alias on MLflow 3). A weights-only
  `state_dict.pt` artifact is also kept.
- **Serving confidence:** the model stays logits-only; the W10 service derives
  its 0–1 confidence with a *functional* `torch.softmax`, not a model layer.
- **Layout / hardware:** code is an installable package under `include/src`,
  imported as `greenvision`. It runs in a **project venv** (`.venv`, created with
  `--system-site-packages` and pinned to MLflow < 3 so Production *stages* work):
  activate `.venv\Scripts\Activate.ps1`, then `python -m greenvision.train`. The
  global interpreter keeps MLflow 3.x for other tools. Dev GPU is an RTX 4060
  Laptop (Ada); bf16 autocast works there and on the RTX 5070 Ti (Blackwell)
  target — the code is device-agnostic with a CUDA-OOM batch-size fallback.

## Project at a glance

| Item | Value |
|------|-------|
| Task | 39-class plant disease/health classification from leaf images |
| Base model | EfficientNet-B0, pre-trained on ImageNet |
| Dataset | Plant_leave_diseases_dataset (`without_augmentation`) — 55,448 images, 39 classes (incl. `Background_without_leaves`), 14 crops |
| Input size | 224 × 224 × 3 |
| Backbone feature dim | 1280 |
| Tracking | MLflow |
| Serving | FastAPI |
| Strategy | Two-phase transfer learning (feature extraction → fine-tuning) |

## Hyperparameters at a glance

Single source of truth — every value below is repeated in the relevant decision's
prose. If the table and the prose ever disagree, the table wins.

| Parameter | Phase 1 | Phase 2 | Notes |
|---|---|---|---|
| Backbone | frozen, BN in `.eval()` | `features[5:]` unfrozen; `features[:5]` frozen + `.eval()` | Decision 2 (partial unfreeze) |
| Head LR | 1e-3 | 1e-4 | AdamW |
| Backbone LR | n/a (frozen) | 1e-5 | tune on Phase 2 val curve |
| Weight decay | 1e-4 | 1e-4 | AdamW decoupled |
| Optimizer betas | (0.9, 0.999) | (0.9, 0.999) | AdamW defaults, explicit |
| Batch size | 64 | 64 | bf16 AMP; auto-fallback to 32 on CUDA OOM |
| Epoch budget | 5 (hard cap) | 40 (cap, early-stop) | early-stop on val_loss |
| Early-stop patience | n/a (val-acc plateau) | 5 epochs | best checkpoint kept |
| LR scheduler | none | `ReduceLROnPlateau` (factor 0.5, patience 2, on val_loss) | only Phase 2 |
| Loss | CE (weighted + smoothed) | CE (weighted + smoothed) | tempered inverse-freq weights + `label_smoothing=0.1` |
| Weight EMA | decay 0.999 | decay 0.999 | EMA weights validated + shipped |
| Mixed precision | bfloat16 autocast | bfloat16 autocast | no GradScaler (Ada / Blackwell) |
| Seed | 42 | 42 | torch + numpy + random |

## Data split

**Choice:** 80 / 10 / 10 train / val / test, **stratified by class**, single split,
indices persisted to disk.

On the 54,306-image PlantVillage dataset this gives ≈ **43,444 / 5,431 / 5,431**
images. Stratification is done with `sklearn.model_selection.train_test_split`
on `ImageFolder.samples` (which exposes `(path, class_idx)` tuples), running it
twice — once to peel off the 10 % test set, once more to split the remaining 90 %
into train (≈ 88.9 %) and val (≈ 11.1 %) so the final ratio lands at 80/10/10.

**Reasoning:** PlantVillage is class-imbalanced (some crop-disease folders are
several × larger than others). A uniform random split can leave a minority class
with only a handful of val/test images, which makes per-class metrics noisy and
makes early-stopping decisions unreliable. Stratified sampling guarantees every
class is represented in val and test at the same proportion as in train, so the
val metric is a stable proxy for the test metric. The test set is **touched
exactly once**, after Phase 2 is frozen — every in-loop decision is driven by
val.

```python
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from torchvision import datasets

full_ds = datasets.ImageFolder("data/plantvillage")
labels = [y for _, y in full_ds.samples]
indices = list(range(len(full_ds)))

# 90% trainval / 10% test (stratified)
trainval_idx, test_idx = train_test_split(
    indices, test_size=0.10, stratify=labels, random_state=42,
)
# Of the remaining 90%, peel off ~11.1% for val so final ratio is 80/10/10.
trainval_labels = [labels[i] for i in trainval_idx]
train_idx, val_idx = train_test_split(
    trainval_idx, test_size=0.111, stratify=trainval_labels, random_state=42,
)

Path("artifacts").mkdir(exist_ok=True)
with open("artifacts/split_indices.json", "w") as f:
    json.dump({"train": train_idx, "val": val_idx, "test": test_idx}, f)
with open("artifacts/class_names.json", "w") as f:
    json.dump(full_ds.class_to_idx, f, indent=2)
```

**Stakeholder impact:** A leaky or non-stratified split makes the val accuracy
the model reports during training a worse predictor of the accuracy the farmer
will actually experience. Stratification and a held-out, single-touch test set
are the cheapest way to keep the number the team optimizes for honest.

**Uncertainty:** Whether to switch to k-fold cross-validation if minority-class
F1 ends up noisy on a single 10 % val split. Single split first; revisit only if
val curves are too jittery to early-stop on.

---

## Decision 1 — Transfer learning strategy: two-phase fine-tuning

**Choice:** Use a two-phase approach rather than training from scratch or pure
feature extraction. Loss is plain `nn.CrossEntropyLoss()` (default
`reduction='mean'`) in both phases — multi-class single-label classification,
logits straight from the swapped head, no `Softmax` layer (CE applies log-softmax
internally).

- **Phase 1 — Feature extraction.** Freeze the entire EfficientNet-B0 backbone.
  Replace `classifier[1]` with a fresh `Linear(1280, 38)`. Train only the new
  head. **Hard cap: 5 epochs.**
- **Phase 2 — Fine-tuning.** Partial unfreeze: unfreeze the later backbone
  blocks (`features[5:]`), keep the early blocks frozen, and continue training
  with much smaller LRs. **Cap: 40 epochs, early-stop on val_loss with patience = 5.**

**Reasoning:** Training from scratch wastes the ImageNet features that are
already excellent generic edge/texture/color detectors, and 54k images, while
pretty good, is not from scratch scale. Pure feature extraction is fast and
overfitting resistant but caps accuracy, because the backbone never adapts to
leaf specific structure. The two phase approach gets the best of both: Phase 1
lets the randomly-initialized head stabilize against fixed features so it
stops producing huge destabilizing gradients; Phase 2 then gently adapts the
backbone. Doing Phase 2 first (or skipping Phase 1) risks the large early-head
gradients corrupting the pretrained weights — catastrophic forgetting.

**Stakeholder impact:** GreenVision needs to distinguish 38 specific
crop-disease pairs, not just "sick" vs. "healthy." A grower who receives
Tomato___Early_blight when the actual disease is Tomato___Late_blight will
apply the wrong solution at the wrong rate. Higher accuracy from proper two-
phase fine-tuning is the best way to make sure that is mitigated.

**Source:** Tan & Le, *EfficientNet* (2019); PyTorch transfer learning tutorial
(`docs.pytorch.org/tutorials`); Claude research sessions 1–2 (see RESEARCH_LOG).

**Pass/fail checkpoint:** Phase 1 must reach a stable val-accuracy plateau
(no improvement > 0.5 pp for 2 consecutive epochs) inside the 5-epoch cap before
Phase 2 starts. Phase 2 must beat Phase 1's best val accuracy by **≥ 2 percentage
points**, or tie on accuracy with lower val loss. If Phase 2 fails that bar, the
Phase 1 checkpoint ships and Phase 2 is discarded — fine-tuning that costs
accuracy is worse than no fine-tuning at all.

**Uncertainty:** Phase 1 epoch count — running with cap = 5 but the plateau
detector may stop earlier at 3 if the head settles fast. Phase 2 length is
governed by early stopping rather than a fixed count.

---

## Decision 2 — What gets frozen, and when (the freezing mechanics)

**Choice:**

- **Phase 1:** every backbone parameter `requires_grad = False`; only
  `classifier` parameters trainable.
- **Phase 2:** set the later backbone blocks (`features[5:]`) `requires_grad =
  True` — a **partial unfreeze**; the early edge/texture blocks (`features[:5]`)
  stay frozen and in `.eval()`.
- Backbone **BatchNorm layers stay in `.eval()` mode during Phase 1** so they
  use ImageNet running statistics rather than re-estimating from leaf batches.

**Reasoning:** Freezing = `requires_grad = False`, which tells autograd not to
update those weights. Gradients still flow through frozen layers
to reach trainable ones, freezing only blocks weight updates, not the chain
rule. Separately, `requires_grad` is not the same as `.eval()`:
`requires_grad` controls learning; `.eval()` controls BatchNorm/Dropout behavior. A frozen BatchNorm left in `.train()` mode will still drift its
running mean/variance, a silent bug, so during Phase 1 the backbone is
explicitly put in eval mode.

**Stakeholder impact:** Forgetting to put backbone BatchNorm in eval mode during
Phase 1 is the big silent failure bug for transfer learning. The model
trains, MLflow shows reasonable curves, nothing errors, but the BN layers'
running statistics quietly drift away from the ImageNet distribution the
backbone's conv filters were tuned to expect, and final accuracy lands a few
points lower than it should. A few points of accuracy on a 38-class diagnostic
task is the difference between a confident Tomato___Late_blight call and a
hedged one, and a hedged answer is the one a farmer doesn't act on. The
discipline of explicitly calling `.eval()` on the backbone during Phase 1
exists to protect against an invisible, untraceable degradation.

**Where the `.eval()` call actually lives:** `model.features.eval()` is called at
the top of `train_one_epoch()` (after `model.train()`), not inside `build_model()`.
This matters because `model.train()` at the start of each epoch otherwise flips
*every* submodule back to train mode — including the backbone's BN layers — so a
one-time `eval()` in the constructor would be silently undone on epoch 2. The
correct sequence per epoch is: `model.train()` → `model.features.eval()` →
training loop.

**Source:** PyTorch autograd docs; Claude research session 1.

**Uncertainty:** Whether to keep backbone BatchNorm frozen-in-eval during
Phase 2 as well, or let it re-estimate on leaf data. I'll watch validation-loss
stability, because instability after unfreezing is a sign BN should stay in eval.

---

## Decision 3 — Learning rates: differential, low for the backbone

**Choice:** Use differential learning rates via two optimizer parameter
groups.

| Phase | Head LR (start) | Backbone LR (start) |
|---|---|---|
| Phase 1 | ~1e-3 | n/a (frozen) |
| Phase 2 | ~1e-4 | ~1e-5 to 1e-4 |

Optimizer: **AdamW** (Adam with decoupled weight decay).

**Reasoning:** The backbone is already near a good solution, the head starts
random. Applying a large LR to the backbone lets the head's early large
gradients shove well tuned ImageNet weights off their optimum. A small backbone
LR nudges rather than shoves. A backbone LR roughly 10× smaller than the head
LR is a good starting ratio.

```python
# Two parameter groups → one optimizer, two learning rates (Phase 2)
optimizer = torch.optim.AdamW(
    [
        {"params": model.features.parameters(),   "lr": 1e-5},  # backbone: gentle
        {"params": model.classifier.parameters(), "lr": 1e-4},  # head: faster
    ],
    betas=(0.9, 0.999),  # AdamW defaults, made explicit
    eps=1e-8,
    weight_decay=1e-4,
)
```

**LR scheduler (Phase 2 only):** `ReduceLROnPlateau(optimizer, mode='min',
factor=0.5, patience=2)` stepped on `val_loss` at the end of each epoch. Phase 1
runs without a scheduler — five epochs is too short for one to matter.
`ReduceLROnPlateau` is the right pick over `CosineAnnealingLR` here because
cosine needs a known epoch budget, and early stopping makes that budget unknown.
A plateau-driven scheduler composes naturally with early stopping: both react to
the same val-loss signal.

**Stakeholder impact:** A too high backbone learning rate in Phase 2 is a pretty bad 
regression mode for the project: the head's still-large
gradients shove the ImageNet weights off their optimum (catastrophic
forgetting), and the model that ships from Phase 2 ends up less accurate than
the Phase 1 model would have been on its own. The user pays for the extra
training time with a worse diagnosis. The differential LR setup, backbone
roughly 10× gentler than the head, is the budget guard that keeps Phase 2
strictly additive: at worst it ties Phase 1, at best it meaningfully improves
on it, but it should never silently degrade the artifact the farmer relies on.

**Source:** PyTorch optimizer docs; transfer-learning blog (DebuggerCafe,
*Transfer Learning using EfficientNet PyTorch*); Claude research session 2.

**Uncertainty:** The exact backbone LR (1e-5 vs. 5e-5 vs. 1e-4) is just a
starting guess. I'll tune it against the Phase 2 validation curve, too high and
val loss spikes after unfreezing; too low and Phase 2 barely improves on Phase 1.

---

## Decision 4 — The model head

**Choice:** Replace only `model.classifier[1]` — the final `Linear` — swapping
`Linear(1280, 1000)` for `Linear(1280, 38)`. Keep the existing
`classifier[0]` `Dropout(p=0.2)`.

```python
import torchvision.models as models
import torch.nn as nn

def build_model(num_classes: int = 39) -> nn.Module:
    """Load ImageNet-pretrained EfficientNet-B0 and swap the classifier head.

    Args:
        num_classes: Number of output classes (39 for this dataset).

    Returns:
        EfficientNet-B0 with a fresh Linear(1280, num_classes) head.
    """
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
```

**Reasoning:** EfficientNet-B0's penultimate layer produces a 1280-dim feature
vector; the only mismatch with PlantVillage is the 1000-vs-38 output dimension.
Reusing the existing `Dropout(0.2)` keeps a built-in regularizer with no extra
work. Reading `in_features` from the model rather than hard-coding `1280` means
the code stays correct if the base model is ever changed.

**Source:** torchvision `efficientnet_b0` docs; PyTorch model printout.

**Uncertainty:** Whether to add an extra hidden layer
(`Linear(1280, 256) → ReLU → Dropout → Linear(256, 38)`). A single linear head
is simpler and less overfitting-prone; I'll probably only add capacity if the single-layer
head underfits.

---

## Decision 5 — Data pipeline: transforms, normalization, augmentation

**Choice:** Separate train and validation transform pipelines.

**Training transforms:** `Resize` → `RandomHorizontalFlip` →
`RandomVerticalFlip` → small `RandomRotation` (~±20°) → mild
`ColorJitter` (small brightness/contrast only) → `ToTensor` →
`Normalize(ImageNet)`.

**Validation transforms:** `Resize(256)` → `CenterCrop(224)` → `ToTensor` →
`Normalize(ImageNet)`. **Deterministic — no randomness.**

```python
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # mild on purpose
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
```

**Reasoning:**
- *Normalization* must use the exact ImageNet constants because EfficientNet-B0's
  filters were trained to expect that input distribution. Wrong values don't
  crash anything — they silently degrade transfer learning.
- *Augmentation is domain-aware.* Flips and small rotations are label-preserving
  (a leaf has no canonical orientation). Color jitter is kept mild because
  disease diagnosis depends on color — aggressive hue/saturation shifts could
  fabricate or erase a symptom and break the label.
- *Train ≠ val* because validation must measure the same thing every epoch.
  Random augmentation on validation makes the metric noisy and untrustworthy for
  early stopping and overfitting detection.
- *Order matters:* `train_tf` is wired into the train `Subset` only after the
  stratified split runs. Augmenting before the split would leak augmented
  variants of the same source image across train/val and inflate val accuracy.

**Stakeholder impact:** This is the decision most directly tied to what a farmer
sees. Plant disease diagnosis is color-dependent in ways that general image
classification is not: the rust-orange of Cedar_apple_rust and the yellow
halo of Bacterial_spot are not interchangeable. A standard tutorial would
recommend aggressive `ColorJitter` as free augmentation; applied here, it would
train the model to ignore the very signal a farmer is relying on. The mild jitter
setting is a domain-specific choice, not a conservative default.

**Source:** torchvision `transforms` docs; `EfficientNet_B0_Weights` inference
transforms; Claude research session 4.

**Uncertainty:** Augmentation strength (rotation degrees, jitter
magnitude) and whether to use gentle `Resize`+`RandomCrop` over
`RandomResizedCrop` (which can crop a lesion out of frame). Starting
conservative; will increase only if overfitting appears.

---

## Decision 6 — Class index mapping (the ImageFolder ordering trap)

**Choice:** Load data with `torchvision.datasets.ImageFolder`. Immediately after
loading, **save `dataset.class_to_idx` to a versioned artifact**
(`class_names.json`) and treat that file as the single source of truth for the
index→class-name mapping at inference.

**Reasoning:** `ImageFolder` assigns class indices by **sorting subfolder names
alphabetically**. So `Apple___Apple_scab` → 0, `Apple___Black_rot` → 1, and so
on. The model's output neuron *N* only means class *N* under that exact ordering.
If at inference the mapping is rebuilt from a directory whose folders differ, or
regenerated in a different order, every prediction is silently mislabeled — the
model is correct, the label lookup is wrong. Saving the mapping as an artifact
at training time and loading that same artifact at inference removes the risk.

**Stakeholder impact:** This is the most insidious failure mode in the entire
pipeline. If the class mapping drifts, the model returns a confident, specific,
wrong disease name, Grape___healthy when the plant has Grape___Black_rot,
with no error, no warning, and no low confidence score to raise suspicion. The
farmer receives a plausible answer and acts on it. Freezing the mapping to a
versioned artifact is the only safeguard.

```python
import json
from torchvision import datasets

train_ds = datasets.ImageFolder("data/plantvillage/train", transform=train_tf)
with open("artifacts/class_names.json", "w") as f:
    json.dump(train_ds.class_to_idx, f, indent=2)  # freeze the mapping
```

**Source:** torchvision `ImageFolder` docs; PlantVillage `Crop___Disease`
naming convention; Claude research session 4.

**Uncertainty:** None really on the mechanism. Only whether to
also log `class_names.json` as an MLflow artifact tied to each run (leaning yes, it keeps the mapping bound to the exact model that used it).

---

## Decision 7 — Overfitting control and when to stop training

**Choice:**
- **Detect** overfitting by tracking the train/val accuracy gap and validation
  loss every epoch.
- **Regularize** with the existing `Dropout(0.2)`, `weight_decay=1e-4` (AdamW),
  the augmentation from Decision 5, plus `label_smoothing=0.1` and a weight EMA
  (decay 0.999, shipped) added during implementation.
- **Stop** with early stopping on validation loss: keep the *best* checkpoint,
  stop after the loss fails to improve for a patience window (patience = 5).
- **Batch size:** 64 with bfloat16 AMP on the RTX 5070 Ti (16 GB). EfficientNet-B0
  at 224² with AdamW and bf16 fits comfortably under the VRAM budget; the actual
  peak is checked at runtime with `torch.cuda.max_memory_allocated()`. Fallback
  to 32 only if memory pressure shows up.

**Reasoning:** The overfitting signature is a widening train/val gap —
training accuracy climbing while validation accuracy stalls or drops, and
validation loss curving back upward. Dropout and weight decay attack overfitting
by different mechanisms (zeroing activations vs. penalizing large weights) and
are complementary. Early stopping on validation loss — keeping the best, not the
last, checkpoint — avoids both wasted epochs and training past the optimum.
Batch size 64 is comfortably under the 5070 Ti's VRAM budget for EfficientNet-B0
at 224² with bf16, and the gradient estimate at that size is stable enough that
the dropout + weight-decay pair handles regularization on its own; smaller
batches would only add gradient noise without a real generalization benefit
here.

**Stakeholder impact:** An overfitted model performs well on PlantVillage's
controlled-background lab images but fails on a farmer's phone photo taken in
uneven field lighting with a non-uniform background. The regularization choices
here, dropout, weight decay, conservative augmentation, are specifically aimed
at producing a model that generalizes to real-world conditions, not one that
scores well on a held-out split of the same controlled dataset.

**Class imbalance (38-class PlantVillage):** The class folders are uneven —
some crop-disease combos have several × more images than others. Strategy:

1. Use **tempered inverse-frequency class weights** (train split only) from the
   start — the ~36× imbalance warrants proactive handling — together with
   `label_smoothing=0.1`. *(Originally planned to start unweighted; revised in W9A1.)*
2. Log per-class precision, recall, F1, and **macro-F1** every epoch — not just
   top-1 accuracy. Top-1 can sit at 99 % while a minority class quietly sits at
   60 %, because the minority class barely moves the average.
3. **Intervention trigger:** if any class's val F1 drops below 0.90 *and*
   macro-F1 trails micro-accuracy by > 2 pp, switch to inverse-frequency-weighted
   `CrossEntropyLoss` (`weight = 1 / class_count`, normalized) and retry Phase 2.
   Documented in the open-questions list, not committed to up front.

**Source:** CS231n notes; PyTorch docs; MLflow docs; Claude research session 5.

**Uncertainty:** Early-stopping patience, 3 vs. 5 epochs. Depends on
how noisy the validation curve looks; a noisy curve needs more patience to avoid
stopping on a random dip. Likely just decided during implementation.

---

## Decision 8 — Experiment tracking, model persistence, and inference parity

**Choice:**
- **MLflow:** one parent run, two nested runs (Phase 1, Phase 2). Logged exactly:
  - **`mlflow.log_params` (once per nested run):** `phase`, `head_lr`,
    `backbone_lr`, `weight_decay`, `batch_size`, `epoch_cap`,
    `early_stop_patience`, `optimizer`, `scheduler`, `seed`, `image_size`,
    `amp_dtype`, `train_size`, `val_size`, `test_size`, and the augmentation
    settings (`aug_rotation_deg`, `aug_jitter_brightness`, `aug_jitter_contrast`,
    `aug_hflip`, `aug_vflip`).
  - **`mlflow.log_metrics(..., step=epoch)` per epoch:** `train_loss`,
    `train_acc`, `val_loss`, `val_acc`, `val_macro_f1`, `val_min_class_f1`,
    `lr_head`, `lr_backbone`, `epoch_seconds`, `peak_vram_mb`.
  - **End-of-phase artifacts:** best `state_dict.pt`, `class_names.json`,
    `split_indices.json`, `confusion_matrix.png`, `per_class_report.json`.
  - **Final (test set) — logged once on the parent run:** `test_acc`,
    `test_macro_f1`, `test_per_class_f1`, `top5_confused_pairs.json`.
- **Persistence:** save `model.state_dict()` (weights only), not the pickled
  model object. On load: rebuild the architecture via `build_model()`,
  `load_state_dict()`, then `.eval()`.
- **Inference parity:** define **one** preprocessing function and import it in
  *both* the validation pipeline and the FastAPI service — the inference
  transform must be byte-for-byte the validation transform.
- **FastAPI:** accept the image as a `multipart/form-data` upload (`UploadFile`),
  not base64 JSON.

**Reasoning:** Per-phase MLflow runs keep Phase 1 and Phase 2 independently
comparable. Saving the `state_dict` rather than the whole object is the
recommended PyTorch practice, it's portable and not tied to the source file
layout. The inference-parity rule is the single most bug-prone area in deployed
image models: the model only ever saw validation-preprocessed tensors, so an
uploaded image must get the identical resize, center crop, normalization,
channel order, and tensor layout. A mismatch doesn't error, it silently
shifts the input distribution and returns wrong predictions. One shared
function makes drift impossible. Multipart upload is the natural, lighter-weight
transport for binary image files.

**Stakeholder impact:** A preprocessing mismatch at the FastAPI endpoint is the
final place where the model can silently fail the end user. The grower uploads
a correctly-captured leaf photo, the endpoint applies subtly different
preprocessing than what the model was evaluated on, and the prediction degrades, with no indication that anything went wrong. The shared preprocessing function
is the contract between training and serving, and it exists entirely to protect
the farmer from an invisible engineering error.

**Source:** MLflow tracking docs; PyTorch save/load tutorial; FastAPI
request-files docs; Claude research session 5.

**Uncertainty:** Just nested-vs-separate MLflow runs.

---

## Decision 9 — Serving & inference (W10P1)

**Choice:** a **Cloud API** (FastAPI) is the MVP; an **ONNX** export is the
documented edge/offline path. The dashboard is a separate Streamlit app that
calls the API over HTTP.

- **Where inference happens.** Server-side FastAPI (`greenvision.serve`, [include/src/serve.py](include/src/serve.py))
  loads `models:/GreenVision/Production` once at startup and answers `/predict`.
  Tradeoff vs. edge: the server keeps the model private and updatable but needs
  connectivity — wrong for a rural field. The **ONNX** export
  ([scripts/export_onnx.py](scripts/export_onnx.py)) is the offline answer:
  platform-independent, no Python runtime, ~**6.8× faster on CPU** here
  (25→3.7 ms), parity max-abs-diff `2e-6`. Its catch: the target runtime must
  re-implement `val_tf` preprocessing exactly, or predictions are silently wrong.
- **Preprocessing parity.** `serve.py` imports `val_tf` from
  `greenvision.transforms` — never re-defined (the inference-parity contract).
- **Image formats.** Decode with PIL; `pillow-heif` registers HEIC; everything is
  flattened (alpha → white) and `.convert("RGB")`'d to the 3-channel input the
  model expects. Greenhouse/field color shifts are a *model-robustness* (OOD)
  issue, not a format one.
- **Class mapping.** Loaded from the `class_names.json` artifact in the
  Production run (local `artifacts/` fallback) and inverted to idx→name — never
  hardcoded.
- **Model loading.** Once, in a FastAPI lifespan handler; `/health` reports it.
  Per-request loading would cost seconds; we don't retrain during serving.
- **Confidence.** Functional `torch.softmax` on logits (no model-layer Softmax).
  Tiers: high ≥ 0.70 / medium / **low < 0.40 → "uncertain"**; `/predict` always
  returns top-3 so a farmer sees alternatives when the model hedges. Label
  smoothing (Decision 7) makes these probabilities better-calibrated.
- **Non-leaf / bad uploads.** Corrupt/non-image → fail-loud `400` at the decode
  boundary. Non-leaf → the `Background_without_leaves` class plus the
  low-confidence threshold (an honest MVP; an arbitrary OOD image can still fool
  a softmax — noted as a limitation, not solved).
- **Treatment text.** Comes from curated, cited data
  ([app/treatments.json](app/treatments.json)) keyed by the 39 class names — the
  model classifies, the JSON advises — with an AI disclaimer. Never from the model.

**Final architecture (end to end):**

```
include/data/  ──►  data.py (stratified 80/10/10, leakage-safe)  ──►  DataLoaders
                                                                          │
   transforms.py (train_tf / val_tf) ──────────────────────────────────► │
                                                                          ▼
            model.py (EfficientNet-B0, partial unfreeze)  ◄──►  engine.py (train/val, EMA)
                                                                          │
                                              train.py (two-phase) ──► MLflow runs + metrics
                                                                          │
                                          mlflow.pytorch.log_model ──► Registry: GreenVision @ Production
                                                                          │
   greenvision.serve (FastAPI: /health, /predict)  ◄── loads val_tf + class_names.json + the model
        │  multipart upload → val_tf → softmax → top-k + app/treatments.json
        ▼
   app/dashboard.py (Streamlit)  ──HTTP──►  serve  (separate ports, e.g. 8000 / 8501)
        │  upload+preview → formatted diagnosis, confidence tier, treatment, disclaimer
        ▼
   grower
```

---

## Reproducibility

```python
import random, numpy as np, torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True        # speed; kernels picked per input shape
torch.backends.cudnn.deterministic = False   # intentional — see below
```

`cudnn.benchmark = True` is on for throughput; `cudnn.deterministic = False` is
left off **on purpose** because full determinism costs ~10–20 % of training time
on Blackwell and the only thing it buys is bit-identical reruns. The split
indices, class mapping, and best-checkpoint artifact are versioned per MLflow
run, which is the kind of reproducibility that actually matters for re-deriving
a result. The seed (42) is logged with every run so two reruns with the same
seed and split file will land in the same neighborhood, not the same bits.

---

## Hardware and runtime config

Tuned to the dev box (RTX 5070 Ti, 16 GB, Blackwell). Anyone else picking this
up should re-confirm batch size against their VRAM before assuming these values
transfer.

| Knob | Value | Why |
|---|---|---|
| Device | `cuda:0` (RTX 5070 Ti, 16 GB) | single-GPU box |
| Mixed precision | `torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)` | Blackwell has native bf16 tensor cores; no `GradScaler` needed |
| Batch size | 64 | comfortably under the VRAM budget for EfficientNet-B0 at 224² with bf16 |
| `num_workers` | 8 | matches typical core count; tune via dataloader throughput |
| `pin_memory` | `True` | faster H→D copy on a CUDA device |
| `persistent_workers` | `True` | avoid per-epoch worker respawn cost |
| `prefetch_factor` | 2 | torch default; bump only if dataloader is bottleneck |
| `torch.compile(model)` | optional, off by default | 5–15 % speedup but slows the first epoch; on only if total train time matters |

**Why bf16 over fp16:** Blackwell's tensor cores hit full throughput on bf16
without a loss scaler. fp16 has a narrower exponent range, so it needs
`GradScaler` to avoid underflowing small gradients to zero. bf16 keeps fp32's
exponent range and just sacrifices mantissa precision — strictly simpler and
strictly more forgiving on the small backbone gradients in Phase 2.

---

## What good looks like — pass/fail checkpoints

No absolute accuracy target is committed up front. PlantVillage's
controlled-background lab images make an absolute number misleading as a
deployment metric, so success is defined as a set of relative gates instead:

- **Phase 1 pass:** val accuracy plateau (no improvement > 0.5 pp for 2
  consecutive epochs) inside the 5-epoch cap. If it hasn't plateaued by epoch 5,
  the head LR is wrong — investigate before unfreezing.
- **Phase 2 pass:** beats Phase 1's best val accuracy by ≥ 2 pp, **or** ties on
  accuracy with strictly lower val loss. Otherwise Phase 2 is discarded and the
  Phase 1 checkpoint ships.
- **Class-coverage pass:** every one of the 38 classes has val F1 ≥ 0.90. If any
  class fails, that's the trigger to revisit class-imbalance handling, not to
  ship a model with a silently-broken minority class.
- **Test gate (one-shot, after training is fully frozen):** `test_acc` within
  1 pp of best val_acc, and `test_macro_f1` within 1 pp of val_macro_f1. A gap
  > 1 pp signals val leakage or distribution drift between splits — investigate
  before serving.

**Stakeholder impact:** A model that scores 99 % overall but 60 % on
`Apple___Cedar_apple_rust` ships a confident wrong answer to every farmer with
that disease. The per-class F1 gate is the single rule that prevents that
failure mode from passing review.

---

## Two-phase training sequence (the build roadmap)

1. Load PlantVillage via `ImageFolder`; run stratified 80/10/10 split.
   **Produces:** `artifacts/class_names.json`, `artifacts/split_indices.json`.
2. Build EfficientNet-B0 via `build_model(num_classes=39)`; swap head to
   `Linear(1280, 39)`. **Produces:** model object, untrained head.
3. **Phase 1** — freeze backbone, set backbone BN to `.eval()` inside the epoch
   loop, train head only, head LR = 1e-3, cap 5 epochs, log to MLflow.
   **Produces:** nested MLflow run with logged hyperparams + per-epoch metrics;
   `phase1_best.pt` at best val_loss.
4. **Phase 2** — partial unfreeze (`features[5:]`), differential LRs (backbone
   1e-5, head 1e-4), `ReduceLROnPlateau` on val_loss, early-stop patience 5, cap
   40 epochs.
   **Produces:** second nested MLflow run; `phase2_best.pt` at best val_loss;
   scheduler-emitted LR decays logged as the `lr_*` metrics.
5. Run the test set **once** against the better of the two checkpoints (per the
   Phase 2 pass rule). **Produces:** `confusion_matrix.png`,
   `per_class_report.json`, `top5_confused_pairs.json`, and the final test
   metrics on the parent MLflow run.
6. FastAPI service loads the chosen checkpoint via `build_model()` →
   `load_state_dict()` → `.eval()`, applies the **shared** `val_tf` transform,
   returns the predicted class via `class_names.json`. **Produces:** running
   inference endpoint with byte-for-byte training-time preprocessing.

## Open questions carried into implementation

1. Phase 1 epoch count: plateau may stop at 3; cap is 5.
2. Phase 2 backbone LR: 1e-5 vs. 5e-5 vs. 1e-4 — starting at 1e-5, tune on val
   curve.
3. Phase 2 scope: full-backbone unfreeze vs. last-blocks-only.
4. Augmentation strength and `RandomResizedCrop` vs. `Resize`+`RandomCrop`.
5. Early-stopping patience: 3 vs. 5 epochs.
6. Backbone BatchNorm: eval vs. train mode during Phase 2.
7. Class imbalance: unweighted CE first; only switch to inverse-frequency
   weighted CE if the per-class F1 ≥ 0.90 gate fails.
8. `torch.compile(model)` on/off — only worth the first-epoch compile cost if
   total train time becomes a constraint.
9. Single 80/10/10 split vs. k-fold if minority-class val F1 ends up too noisy.

## Sources

- Tan & Le (2019), *EfficientNet: Rethinking Model Scaling for CNNs*.
- torchvision documentation — `efficientnet_b0`, `EfficientNet_B0_Weights`,
  `transforms`, `ImageFolder`.
- PyTorch tutorials — transfer learning; saving and loading models; autograd.
- MLflow documentation — tracking, `mlflow.pytorch`.
- FastAPI documentation — request files / `UploadFile`.
- Stanford CS231n — convolutional networks notes.
- DebuggerCafe — *Transfer Learning using EfficientNet PyTorch*;
  *PlantVillage Dataset Disease Recognition using PyTorch*.
- Mohanty, Hughes & Salathé (2016), *Using Deep Learning for Image-Based Plant
  Disease Detection* (PlantVillage dataset origin).
- Claude (Anthropic) — research conversations during the W8 design phase
  (see RESEARCH_LOG.md).

# Potential Additions/Changes
Multi step, revaluating what exactly we freeze and unfreeze.
Working with a 5070Ti Blackwell, let's maximize what the model can be.
