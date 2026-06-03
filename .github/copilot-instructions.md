# Copilot instructions — GreenVision plant disease classifier

> **Purpose:** Project context for GitHub Copilot (and future me) so generated
> code stays consistent with the design.
> **Source of truth:** [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md).
> If anything here contradicts the guide, the guide wins.

---

## Project description

GreenVision is a 39-class plant disease classifier built on EfficientNet-B0 with
two-phase transfer learning, trained on the Plant_leave_diseases_dataset
(PlantVillage + a `Background_without_leaves` reject class) and served via
FastAPI. The end user is a grower or agronomist photographing a leaf; the
endpoint returns one specific `Crop___Disease` label (e.g.
`Tomato___Late_blight`). The serving layer adds a confidence score (functional
softmax over the logits) and a treatment recommendation on top of that label.

The diagnostic stakes shape the entire design: different diseases need different
treatments. A confidently wrong label is worse than a noisy one because it leads
to wrong action without warning. Every rule below exists to prevent silent
failures (wrong normalization, drifted class mapping, mismatched inference
preprocessing, train/val leakage).

---

## Dataset

- **Plant_leave_diseases_dataset (without-augmentation variant)** — 55,448 leaf
  images, **39 classes** (38 crop-disease/healthy classes + 1
  `Background_without_leaves`), 14 crops.
- **Use the `without_augmentation` variant only.** Augment on the fly via
  `train_tf`. The sibling `with_augmentation` folder must **never** be used for
  splitting — augmented copies of one source image would leak across
  train/val/test and silently inflate val accuracy.
- **Layout:** `include/data/Plant_leave_diseases_dataset_without_augmentation/<Crop>___<Disease>/*.jpg`,
  loaded by `torchvision.datasets.ImageFolder`.
- **Class naming:** `Crop___Disease` (triple underscore, e.g. `Apple___Black_rot`,
  `Tomato___healthy`). Some names contain commas/parens/spaces
  (`Pepper,_bell___Bacterial_spot`) — preserve them verbatim.
- **Class indices:** assigned by `ImageFolder` from sorted folder names.
  **Never** hand-reorder, **never** hardcode the index→name mapping in code.
- **Single source of truth for the mapping:** `artifacts/class_names.json`,
  written at training time, loaded at inference. The model's output neuron *N*
  only means class *N* under that exact file.
- **Split:** 80 / 10 / 10 train/val/test (≈44,358 / 5,545 / 5,545), **stratified
  by class**, indices persisted to `artifacts/split_indices.json`. Test set is
  touched exactly once, after Phase 2 is frozen.
- **Imbalance (~36×, 152→5,507/class):** handled with tempered inverse-frequency
  class weights computed from the **train split only** (see Decision 7).

---

## Critical constants

These values are wired into ImageNet-pretrained weights and the data pipeline.
Changing them silently degrades accuracy — they do not raise errors. Lift them
verbatim, do not paraphrase or round. They live in one module,
[`include/src/constants.py`](../include/src/constants.py),
imported everywhere (never duplicated).

```python
# Values are byte-identical to IMPLEMENTATION_GUIDE.md.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_SIZE    = 224       # height = width, fed to model
EXPECTED_NUM_CLASSES = 39 # asserted against the dataset at load time
FEATURE_DIM   = 1280      # EfficientNet-B0 penultimate dim
SEED          = 42        # split, torch, numpy, random
```

> `EXPECTED_NUM_CLASSES` is **derived at runtime** from the dataset
> (`len(ImageFolder.classes)`) and asserted to equal 39; a mismatch fails loud.
> Do not change these values without first updating
> [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md) and explaining why.

---

## Code conventions

- **Imports:** standard library first, third-party second, local last; one blank
  line between groups. Prefer `from torchvision import transforms`.
- **Type hints:** required on every public function — parameters and return type.
- **Docstrings:** Google-style (`Args:` / `Returns:` / `Raises:`) on every public
  function. Match the style of `build_model()` in Decision 4 of the guide.
- **Paths:** `pathlib.Path` over `os.path`.
- **Error handling:**
  - *Fail loud at boundaries* — image decode, file load, model load, MLflow
    artifact write, dataset/class-count checks. Raise with a clear message.
  - *Trust the framework inside the loop* — no defensive `try` around
    `model(x)`, `loss.backward()`, `optimizer.step()`.
- **Logging:** standard `logging` module, not `print`.
- **Constants live in one module** (`include/src/constants.py`),
  imported everywhere — never duplicated.
- **Package import:** the code is an installable package under `include/src`
  (`pip install -e .`), imported as `greenvision`. Training and the W10 serving
  layer both `from greenvision.transforms import val_tf` — never redefine it.

---

## Architecture notes

Lifted from `IMPLEMENTATION_GUIDE.md`; deviations require updating the guide first.

- **Base model:** `torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)`.
  The backbone is `model.features` (an `nn.Sequential` of 9 blocks); the head is
  `model.classifier`. (There is no `model.backbone` attribute.)
- **Head swap:** replace only `model.classifier[1]` with
  `nn.Linear(in_features, NUM_CLASSES)` (read `in_features`, don't hardcode 1280).
  Keep the existing `Dropout(p=0.2)` at `classifier[0]`.
- **Loss:** `nn.CrossEntropyLoss(weight=<tempered inverse-freq>, label_smoothing=0.1)`.
  The model outputs **raw logits** — **never** add a `Softmax` *layer* (CE applies
  log-softmax internally). The serving layer derives its 0–1 confidence with a
  **functional** `torch.softmax(logits, -1)` at inference, not a model layer.
- **Optimizer:** `torch.optim.AdamW`, `betas=(0.9, 0.999)`, `eps=1e-8`,
  `weight_decay=1e-4`, built from only the currently trainable parameters.
- **Two-phase fine-tuning (partial unfreeze):**

  | Knob | Phase 1 (feature extraction) | Phase 2 (fine-tune) |
  |---|---|---|
  | Backbone | fully frozen, BN in `.eval()` | `features[5:]` unfrozen, `features[:5]` frozen+`.eval()` |
  | Head LR | 1e-3 | 1e-4 |
  | Backbone LR | n/a | 1e-5 |
  | Epoch cap | 5 | 40 (early stop governs) |
  | Scheduler | none | `ReduceLROnPlateau(factor=0.5, patience=2, mode='min')` on `val_loss` |
  | Early stop | n/a (val-acc plateau) | patience 5 on `val_loss`, best checkpoint kept |

- **Partial unfreeze rationale:** keeping the early edge/texture blocks frozen
  regularizes and generalizes better to real field photos than a full unfreeze.
  `UNFREEZE_FROM_BLOCK = 5` is the (tunable) cut.
- **`.eval()` placement (do not move this):** frozen backbone blocks are set to
  `.eval()` at the top of `train_one_epoch()` **after** `model.train()`, every
  epoch (`apply_bn_eval(model, from_block)`). `model.train()` at epoch start
  otherwise flips frozen BN back to train mode and its running stats drift.
- **EMA:** an `AveragedModel` (EMA decay 0.999, buffers averaged) tracks the
  weights; validation and the shipped checkpoint use the EMA weights.
- **Mixed precision:** `torch.autocast(device_type='cuda', dtype=torch.bfloat16)`,
  **no `GradScaler`**. bf16 is supported on both the current dev GPU (RTX 4060,
  Ada) and the RTX 5070 Ti (Blackwell) target; the code is device-agnostic.
- **Batch size:** 64, with automatic fallback to 32 on CUDA OOM (8 GB laptops).
- **Reproducibility:** seed 42 across `random`/`numpy`/`torch`/`torch.cuda`;
  `cudnn.benchmark = True`, `cudnn.deterministic = False` (intentional).
- **Inference parity:** `greenvision.serve` (W10) imports `val_tf` from
  `greenvision.transforms`. **Never** define a separate inference transform.
- **Persistence + registry:** save `model.state_dict()` (weights only) as an
  artifact, **and** `mlflow.pytorch.log_model` the best model, register it as
  `GreenVision`, and promote to the **Production** stage (MLflow < 3). On MLflow 3
  the code falls back to a `production` alias (`models:/GreenVision@production`).
- **Serving (W10P1):** `greenvision.serve` (FastAPI, in `include/src/serve.py`) loads the Production model +
  `class_names.json` at startup; `/predict` applies `val_tf`, takes a *functional*
  `torch.softmax` for confidence, and looks up advice in the curated, **cited**
  `app/treatments.json` (the model classifies; the JSON advises). `app/dashboard.py`
  (Streamlit) calls the API over HTTP. ONNX export: `scripts/export_onnx.py`.

---

## Where to find more

- **Design source of truth:** [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md).
- **Why each decision was made:** [`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md).
- **What Copilot Agent can and cannot do here:** [`agent.md`](agent.md).
