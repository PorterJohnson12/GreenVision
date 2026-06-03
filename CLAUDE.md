# GreenVision — Claude Code project notes

39-class EfficientNet-B0 plant-disease classifier (course project: W9A1 training
pipeline, W10P1 FastAPI serving + Streamlit dashboard).

## Fresh-machine setup
**Follow [SETUP.md](SETUP.md).** Summary: clone → place the (gitignored) dataset
at `include/data/Plant_leave_diseases_dataset_without_augmentation/` → create a
venv with a **cu128** PyTorch (RTX 5070 Ti / Blackwell) → `pip install -e ".[dev]"`
(pins MLflow < 3 for Production stages).

## Run
Activate the venv (`.\.venv\Scripts\Activate.ps1`), then:
- `python -m greenvision.train` — full two-phase training (`--smoke` for a quick
  mechanics check; `--batch-size 32` if VRAM-limited).
- `mlflow ui` — view runs / the registered `GreenVision` model.
- `pytest tests -q` — unit tests.

## Layout & key facts
- **Package:** the `greenvision` package lives **flat** in `include/src/` (no
  nested folder; pyproject maps the name to that dir). Installable, import
  `greenvision`. Entry point: `greenvision.train`; FastAPI app: `greenvision.serve`.
- **Dataset:** `include/data/` — large, **not in Git**; use the
  `without_augmentation` variant only (the `with_augmentation` one leaks).
- **Constants** (`NUM_CLASSES=39`, ImageNet norm, etc.) live in one module,
  `include/src/constants.py` — never duplicate or change them without
  updating the guide.
- **Design source of truth:** [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md)
  (see its "Implementation deltas (W9A1)" section).
- **Guardrails — read before editing model/training code:**
  [.github/agent.md](.github/agent.md) (and
  [.github/copilot-instructions.md](.github/copilot-instructions.md)).
- **MLflow pinned `< 3`** on purpose (the assignment uses Production *stages*;
  MLflow 3 removed them — code falls back to a `production` alias on 3.x).
- **Environment:** dev box is an RTX 4060 Laptop (cu118); training target is an
  RTX 5070 Ti (Blackwell, cu128). Code is device-agnostic (bf16 autocast, no
  GradScaler) with a CUDA-OOM batch-size fallback.
