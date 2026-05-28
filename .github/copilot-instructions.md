# Copilot instructions — GreenVision plant disease classifier

> **Purpose:** Project context for GitHub Copilot (and future me) so generated
> code stays consistent with the design.
> **Source of truth:** [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md).
> If anything here contradicts the guide, the guide wins.

---

## Project description

GreenVision is a 38-class plant disease classifier built on EfficientNet-B0 with
two-phase transfer learning, trained on the PlantVillage dataset and served via
FastAPI. The end user is a grower or agronomist photographing a leaf; the
endpoint returns one specific `Crop___Disease` label (e.g.
`Tomato___Late_blight`) — never a "sick / healthy" binary, never a raw
confidence score.

The diagnostic stakes shape the entire design: different diseases need different
treatments. A confidently wrong label is worse than a noisy one because it leads
to wrong action without warning. Every rule below exists to prevent silent
failures (wrong normalization, drifted class mapping, mismatched inference
preprocessing).

---

## Dataset

- **PlantVillage** — 54,306 leaf images, 38 classes, 14 crops.
- **Layout:** `data/plantvillage/<Crop>___<Disease>/*.jpg`, loaded by
  `torchvision.datasets.ImageFolder`.
- **Class naming:** `Crop___Disease` (triple underscore between crop and
  disease, e.g. `Apple___Black_rot`, `Tomato___healthy`).
- **Class indices:** assigned by `ImageFolder` from sorted folder names.
  **Never** hand-reorder, **never** hardcode the index→name mapping in code.
- **Single source of truth for the mapping:** `artifacts/class_names.json`,
  written at training time, loaded at inference. The model's output neuron *N*
  only means class *N* under that exact file.
- **Split:** 80 / 10 / 10 train/val/test, **stratified by class**, indices
  persisted to `artifacts/split_indices.json`. Test set is touched exactly
  once, after Phase 2 is frozen.

---

## Critical constants

These values are wired into ImageNet-pretrained weights and the data pipeline.
Changing them silently degrades accuracy — they do not raise errors. Lift them
verbatim, do not paraphrase or round.

```python
# Values are byte-identical to IMPLEMENTATION_GUIDE.md.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_SIZE    = 224       # height = width, fed to model
NUM_CLASSES   = 38        # PlantVillage class count
FEATURE_DIM   = 1280      # EfficientNet-B0 penultimate dim
SEED          = 42        # split, torch, numpy, random
```

> Do not modify these values without first updating
> [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md) and explaining why.

---

## Code conventions

- **Imports:** standard library first, third-party second, local last; one blank
  line between groups. Prefer `from torchvision import transforms` over
  `import torchvision.transforms as T`.
- **Type hints:** required on every public function — parameters and return
  type.
- **Docstrings:** Google-style (`Args:` / `Returns:` / `Raises:` blocks) on
  every public function. Match the style of `build_model()` shown in Decision 4
  of the guide.
- **Paths:** `pathlib.Path` over `os.path`; `Path.mkdir(parents=True,
  exist_ok=True)` over manual checks.
- **Error handling:**
  - *Fail loud at boundaries* — image decode, file load, model load, MLflow
    artifact write. Raise with a clear message; do not swallow.
  - *Trust the framework inside the loop* — no defensive `try` around
    `model(x)`, `loss.backward()`, `optimizer.step()`. PyTorch's errors are
    informative; wrapping them hides bugs.
- **Logging:** use the standard `logging` module (`logger = logging.getLogger(
  __name__)`), not `print`. Console output and MLflow stay coherent when both
  channels read from the same logger.
- **Constants live in one module** (e.g. `src/greenvision/constants.py`) and
  are imported everywhere — never duplicated.

---

## Architecture notes

Lifted from `IMPLEMENTATION_GUIDE.md`; deviations require updating the guide
first.

- **Base model:** `torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)`.
- **Head swap:** replace only `model.classifier[1]` with
  `nn.Linear(FEATURE_DIM, NUM_CLASSES)`. Keep the existing `Dropout(p=0.2)` at
  `classifier[0]`.
- **Loss:** `nn.CrossEntropyLoss()` (unweighted to start). The model outputs
  raw logits — **never** add a `Softmax` layer; CE applies log-softmax
  internally.
- **Optimizer:** `torch.optim.AdamW` with two parameter groups (backbone, head),
  `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=1e-4`.
- **Two-phase fine-tuning:**

  | Knob | Phase 1 (feature extraction) | Phase 2 (fine-tune) |
  |---|---|---|
  | Backbone | frozen (`requires_grad=False`), BN in `.eval()` | unfrozen, BN in `.eval()` (tentative) |
  | Head LR | 1e-3 | 1e-4 |
  | Backbone LR | n/a | 1e-5 (start) |
  | Epoch cap | 5 | 25 |
  | Scheduler | none | `ReduceLROnPlateau(factor=0.5, patience=2, mode='min')` on `val_loss` |
  | Early stop | n/a | patience 3 on `val_loss`, best checkpoint kept |

- **`.eval()` placement (do not move this):** `model.backbone.eval()` is called
  at the top of `train_one_epoch()` **after** `model.train()`, every epoch.
  `model.train()` at epoch start otherwise flips BN back to train mode — a
  one-time `eval()` in the constructor is silently undone on epoch 2.
- **Mixed precision:** `torch.amp.autocast(device_type='cuda',
  dtype=torch.bfloat16)`. **No `GradScaler`** — bf16 doesn't need one
  (Blackwell tensor cores, native bf16).
- **Batch size:** 64. Fallback to 32 only if `torch.cuda.max_memory_allocated()`
  shows pressure.
- **Reproducibility:** seed (42) applied to `random`, `numpy`, `torch`,
  `torch.cuda`. `cudnn.benchmark = True`, `cudnn.deterministic = False`
  intentionally — documented throughput trade-off.
- **Inference parity:** the FastAPI service imports `val_tf` from the training
  module. **Never** define a separate inference transform; any drift is silent.
- **Persistence:** save `model.state_dict()` (weights only), never pickle the
  whole model. On load: `build_model()` → `load_state_dict()` → `.eval()`.

---

## Where to find more

- **Design source of truth:** [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md) (Decisions 1–8, hyperparameter table, pass/fail checkpoints).
- **Why each decision was made:** [`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md) (5 research sessions with prompts + takeaways).
- **What Copilot Agent can and cannot do here:** [`agent.md`](agent.md).
