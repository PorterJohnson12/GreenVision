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
pytest tests -q                          # 30 tests
python -m greenvision.train              # two-phase training -> MLflow -> Production
mlflow ui                                # view runs + the registered model
```

## Serving (W10P1)

Run the API and dashboard on separate ports (repo root, venv active):

```powershell
uvicorn greenvision.serve:app --port 8000   # FastAPI: GET /health, POST /predict
streamlit run app/dashboard.py              # dashboard at http://localhost:8501
```

- **`greenvision.serve`** (`include/src/serve.py`) loads `models:/GreenVision/Production` + `class_names.json` once at startup; `POST /predict` takes an image upload → disease (raw + readable), confidence (0–1) + top-3, healthy/leaf flags, and a treatment from `app/treatments.json`. Bad/non-image uploads → `400`; non-leaf → the `Background` reject class.
- **`app/dashboard.py`** (Streamlit) calls the API over HTTP — upload + preview, formatted diagnosis, confidence tier, treatment, AI disclaimer; friendly error if the API is down.
- **Edge/offline:** `python scripts/export_onnx.py` → `artifacts/greenvision.onnx` (~6.8× faster on CPU; parity 2e-6). The target runtime must replicate `val_tf`.

See **Decision 9** in [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) for the full serving design.

## Repository map

```
GreenVision/
├── include/
│   ├── src/                    # the `greenvision` package — flat, no nested folder (import greenvision)
│   │   ├── constants.py        #   single source of truth (NUM_CLASSES=39, ImageNet norm, hyperparams)
│   │   ├── transforms.py       #   train_tf + shared val_tf  (the inference-parity contract)
│   │   ├── data.py             #   leakage-safe stratified split, dataloaders, class weights
│   │   ├── model.py            #   EfficientNet-B0 head swap, freeze / partial-unfreeze / BN mechanics
│   │   ├── engine.py           #   train + validate loops, EMA, macro/min-class F1, report artifacts
│   │   ├── train.py            #   orchestrator + CLI  (python -m greenvision.train)
│   │   ├── labels.py           #   display formatting + healthy/background helpers (serving)
│   │   └── serve.py            #   FastAPI service  (uvicorn greenvision.serve:app)
│   └── data/                   # dataset — gitignored, see SETUP.md
├── app/                        # dashboard.py (Streamlit) · treatments.json
├── scripts/                    # export_onnx.py, make_samples.py, check_leakage.py
├── tests/                      # pytest: constants, model, transforms, labels, serve
├── artifacts/                  # class_names.json, split_indices.json, confusion_matrix.png, per-class report
├── docs/                       # RESEARCH_LOG, AUDIENCE_NOTES, TRAINING_REPORT, PRESENTATION, reference notebook
├── .github/                    # copilot-instructions.md, agent.md  (Copilot guardrails)
├── IMPLEMENTATION_GUIDE.md     # design source of truth (9 decisions incl. serving + deltas)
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
