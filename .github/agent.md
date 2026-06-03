# Copilot Agent guardrails — GreenVision

> **Purpose:** Define what Copilot Agent (autonomous mode) is allowed to do on
> its own in this repo, what it must check in first, and which files it must
> not touch without confirmation.
> **Source of truth for the constants and architecture these rules protect:**
> [`copilot-instructions.md`](copilot-instructions.md) and
> [`../IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md).

GreenVision is a diagnostic tool. The most dangerous failure mode is a
*confident wrong answer* — a model that returns `Tomato___Late_blight` when
the leaf actually has `Tomato___Early_blight`, with no warning. Most of the
"must not" rules below exist because the named action would silently produce
that failure mode. They are not stylistic preferences.

---

## 1. What Agent CAN do (autonomously, no confirmation)

Boilerplate, scaffolding, and documentation that follows the patterns already
defined in [`copilot-instructions.md`](copilot-instructions.md). Specifically:

- **DataLoader / Dataset boilerplate** that imports the constants
  (`IMAGE_SIZE`, `NUM_CLASSES`, `IMAGENET_MEAN`, `IMAGENET_STD`, `SEED`)
  verbatim from the shared constants module — no inline values.
- **Training-loop scaffolding** — `train_one_epoch()`, `validate()`, the AdamW
  setup with the two documented parameter groups, MLflow `log_params` /
  `log_metrics(step=epoch)` calls using the exact param/metric names listed in
  Decision 8 of the guide.
- **Docstrings** — write or improve Google-style docstrings (`Args:` /
  `Returns:` / `Raises:`) on existing functions. Don't invent semantics, just
  document what's already there.
- **Augmentation transforms inside the documented label-preserving set:**
  `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation` ≤ 20°,
  `ColorJitter` with mild brightness/contrast only. Suggesting a new transform
  outside this set goes in section 2.
- **FastAPI endpoint scaffolding** — `UploadFile`/multipart endpoints — provided
  the inference transform is imported (`from greenvision.transforms import
  val_tf`) and never re-defined locally.
- **Metrics reporting** — per-class precision / recall / F1, macro-F1,
  confusion-matrix plot, top-5 confused-pairs JSON. The metric *names* (e.g.
  `val_macro_f1`) must match those in Decision 8 of the guide so MLflow runs
  stay comparable.
- **Style fixes** — adding type hints, reordering imports to the documented
  three-group style, switching `os.path` → `pathlib.Path`, switching
  `print` → `logging`.
- **Tests** — pytest scaffolding, especially regression tests pinning the
  constants and the class-mapping artifact.

---

## 2. What Agent MUST NOT do without explicit confirmation

Each rule names the silent failure it prevents.

- **Never change `IMAGENET_MEAN`, `IMAGENET_STD`, `IMAGE_SIZE`, `NUM_CLASSES`,
  or `FEATURE_DIM`** — these are wired into pretrained weights and the data
  pipeline. Wrong values do not error; they silently degrade accuracy.
- **Never modify the structure, path, or write order of
  `artifacts/class_names.json` or `artifacts/split_indices.json`** — these are
  the inference-time contract. A drift here turns the model's output neuron *N*
  into a *different* class name at serving time, with no warning.
- **Never alter the two-phase training sequence** — Phase 1 (freeze backbone,
  train head only, head LR 1e-3) must run before Phase 2 (partial unfreeze of
  `features[5:]`, differential LRs head 1e-4 / backbone 1e-5, AdamW
  `weight_decay=1e-4`, `ReduceLROnPlateau`, early-stop patience 5). Reordering or
  skipping a phase risks catastrophic forgetting.
- **Never move the backbone `.eval()` call out of `train_one_epoch()`** into
  the model constructor or anywhere it's only called once. `model.train()` at
  the top of each epoch otherwise flips BN back to train mode and the
  constructor call is silently undone on epoch 2.
- **Never define a separate preprocessing function in the FastAPI service**
  instead of importing `val_tf` from the training module. Any drift between
  training preprocessing and serving preprocessing is silent and corrupts every
  prediction.
- **Never add a `Softmax` layer to the model** — `CrossEntropyLoss` applies
  log-softmax internally. A literal `Softmax` makes the loss compute on
  log-softmax-of-softmax, which trains but underperforms. (The serving layer's
  0–1 confidence is a *functional* `torch.softmax` on the logits at inference,
  not a model layer — that's expected, not a violation of this rule.)
- **Never remove error handling at I/O boundaries** — file load, image decode,
  model load, artifact write. These are the only places defensive `try` is
  allowed; removing them turns a corrupt input into a silent garbage prediction.
- **Never change the random seed (42), the 80/10/10 split ratio, or disable
  stratification.** Reproducibility for re-deriving results depends on the
  exact split file; changing the seed without regenerating
  `artifacts/split_indices.json` desynchronizes training data from the logged
  split.
- **Never set `cudnn.deterministic = True` or disable `cudnn.benchmark`** —
  documented throughput trade-off, intentional. Flip only with explicit user
  request.
- **Never switch from `model.state_dict()` persistence to whole-model pickle.**
  state_dict is portable and recommended; pickled models break across torch
  versions and source-layout changes.
- **Never hardcode the index→class-name mapping** anywhere in serving code
  instead of reading `artifacts/class_names.json`. The folder-sort order of
  `ImageFolder` is the only correct source.
- **Never ship fabricated or un-cited treatment text in `app/treatments.json`** —
  each entry drives a real agricultural action, so it needs a real source and the
  AI disclaimer, and the model must never generate the advice itself.

---

## 3. Files Agent must not modify without confirmation

These are either contracts, generated artifacts, or human-authored design /
research docs.

- [`IMPLEMENTATION_GUIDE.md`](../IMPLEMENTATION_GUIDE.md) — design source of
  truth; only edit when a real design decision is being revised.
- [`.github/copilot-instructions.md`](copilot-instructions.md) — drives every
  Copilot suggestion; changes here propagate everywhere.
- [`.github/agent.md`](agent.md) — this file.
- `artifacts/class_names.json` — inference contract; regenerated only by the
  training pipeline.
- `artifacts/split_indices.json` — reproducibility contract; regenerated only
  by the split step.
- Any `*.pt` model checkpoint — output of training, not source.
- Anything under `mlruns/` — MLflow tracking dir, machine-managed.
- [`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md) and
  [`docs/AUDIENCE_NOTES.md`](../docs/AUDIENCE_NOTES.md) — human-authored
  learning logs.

When in doubt, ask. The cost of a confirmation prompt is seconds; the cost of a
silent contract break is a farmer treating the wrong disease.
