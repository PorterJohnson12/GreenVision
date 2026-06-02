# GreenVision 🌿

A 39-class plant-disease classifier: **EfficientNet-B0** (ImageNet-pretrained),
two-phase **partial fine-tuning**, tracked in **MLflow** and registered to
**Production**, served via FastAPI + Streamlit. The end user is a grower who
photographs a leaf and needs a specific `Crop___Disease` diagnosis — so the whole
design is built to avoid *confident wrong answers*.

> **Course project** — W9A1 (training pipeline, this repo) → W10P1 (serving + dashboard).

## Results (held-out test set)

| | |
|---|---|
| **Test accuracy** | **99.28 %** (val 99.26 %) |
| **Test macro-F1** | 0.991 |
| Baseline (random, 1/39) | 2.6 % → **+96.7 pp** |
| Registry | `GreenVision` v1 @ **Production** (load verified) |

Strategy: Phase 1 trains the head on a frozen backbone (95.4 %), Phase 2 unfreezes
the later blocks `features[5:]` for differential-LR fine-tuning (+3.9 pp → 99.3 %).
Full write-up: **[docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md)**.

## Quickstart

Full instructions (incl. the GPU-matched PyTorch build): **[SETUP.md](SETUP.md)**.

```powershell
# after placing the dataset at include/data/ (see SETUP.md) and installing a
# GPU-matched torch:
pip install -r requirements.txt          # package + all deps
pytest tests -q                          # 16 tests
python -m greenvision.train              # two-phase training -> MLflow -> Production
mlflow ui                                # view runs + the registered model
```

## Repository map

```
GreenVision/
├── include/
│   ├── src/greenvision/        # installable package  (import greenvision)
│   │   ├── constants.py        #   single source of truth (NUM_CLASSES=39, ImageNet norm, hyperparams)
│   │   ├── transforms.py       #   train_tf + shared val_tf  (the inference-parity contract)
│   │   ├── data.py             #   leakage-safe stratified split, dataloaders, class weights
│   │   ├── model.py            #   EfficientNet-B0 head swap, freeze / partial-unfreeze / BN mechanics
│   │   ├── engine.py           #   train + validate loops, EMA, macro/min-class F1, report artifacts
│   │   └── train.py            #   orchestrator + CLI  (python -m greenvision.train)
│   └── data/                   # dataset — gitignored, see SETUP.md
├── app/                        # W10 serving: serve.py (FastAPI) + dashboard.py (Streamlit)
├── tests/                      # pytest: constants, model shapes/freeze counts, val_tf determinism
├── artifacts/                  # class_names.json, split_indices.json, confusion_matrix.png, per-class report
├── docs/                       # RESEARCH_LOG, AUDIENCE_NOTES, TRAINING_REPORT, reference notebook
├── .github/                    # copilot-instructions.md, agent.md  (Copilot guardrails)
├── IMPLEMENTATION_GUIDE.md     # design source of truth (8 decisions + W9A1 implementation deltas)
├── SETUP.md  ·  CLAUDE.md      # fresh-machine setup · Claude Code notes
└── pyproject.toml  ·  requirements.txt
```

## Design notes
- **One preprocessing function.** `val_tf` lives in `greenvision.transforms` and is
  imported by both validation and the serving layer — never re-defined (silent
  drift would corrupt every prediction).
- **Class mapping is data.** `class_names.json` is written at training time and
  logged into the Production run; it's loaded at inference, never reconstructed.
- **Constants live in one module** (`constants.py`) and are mirrored in
  [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md); the guide is authoritative.
- **MLflow pinned `< 3`** so the Production *stage* flow works; the project runs in
  its own venv so a global MLflow 3.x stays untouched.
- See [.github/agent.md](.github/agent.md) for the guardrails (what must never
  change without confirmation, and why).
