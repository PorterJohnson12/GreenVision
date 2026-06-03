# GreenVision — fresh-machine setup (RTX 5070 Ti)

> **Claude Code:** to set this project up on a new machine, follow the steps
> below in order. The two things that are **not** in Git and must be handled by
> hand: (1) a GPU-matched PyTorch build, and (2) the dataset under
> `include/data/`.

This repo was developed on an RTX 4060 Laptop (cu118). The training target is an
**RTX 5070 Ti (Blackwell / sm_120)**, which requires a **CUDA 12.8** PyTorch
build — a cu118 wheel will **not** run on Blackwell.

---

## 0. Prerequisites

- **OS:** Windows 11 (the commands below are PowerShell — run them in a
  PowerShell terminal). Keep `torch.compile` off here (it's off by default);
  Triton/Inductor is unreliable on Windows.
- **Python 3.10–3.13** on PATH (`python --version`).
- **Git**.
- **NVIDIA driver** new enough for CUDA 12.8 (recent Game Ready / Studio driver).
  Check the GPU is visible: `nvidia-smi`.

---

## 1. Clone / pull

```powershell
git clone <your-repo-url> GreenVision
cd GreenVision
# (or: git pull, if already cloned)
```

## 2. Place the dataset (NOT in Git — gitignored)

Put the **without-augmentation** variant here, with one folder per class:

```
include/data/Plant_leave_diseases_dataset_without_augmentation/
    Apple___Apple_scab/ ... (39 class folders, ~55,448 images total)
```

Get it either way:
- **Copy** the `include/data/Plant_leave_diseases_dataset_without_augmentation`
  folder from the old machine (USB / network), **or**
- **Download** the Mendeley "Plant_leave_diseases_dataset" (PlantVillage +
  `Background_without_leaves`) and place its `without_augmentation` folder at the
  path above.

> Do **not** use the `with_augmentation` variant for training — it would leak
> augmented copies of one image across train/val/test.
> `artifacts/split_indices.json` (if committed) pins the exact 80/10/10 split;
> if absent, it regenerates deterministically from `SEED=42`.

## 3. Create the venv + install (clean, GPU-matched)

```powershell
python -m venv .venv
# If activation is blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

# (a) PyTorch FIRST, from the CUDA 12.8 index (Blackwell / RTX 5070 Ti):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# (b) The package + its deps (this pins MLflow < 3 so Production *stages* work):
pip install -e ".[dev]"

# (c) Optional now, needed for W10P1 serving (FastAPI + Streamlit):
pip install -e ".[serve]"
```

> A **clean** venv here (no `--system-site-packages`) is correct on a fresh box —
> there is no other Python project to coexist with, so MLflow 2.x lives only in
> this venv with no `packaging`/airflow conflict.

## 4. Verify

```powershell
# GPU + bf16 detected:
python -c "import torch; print(torch.cuda.get_device_name(0), '| bf16', torch.cuda.is_bf16_supported())"

# Unit tests (downloads EfficientNet-B0 ImageNet weights on first run):
pytest tests -q

# End-to-end mechanics on a tiny slice (registers GreenVision_smoke, loads it back):
python -m greenvision.train --smoke
```

Expect: GPU name printed with `bf16 True`; `30 passed`; the smoke run ending with
a Production-stage load of shape `(1, 39)`.

## 5. Real training

```powershell
python -m greenvision.train      # full two-phase run
mlflow ui                        # open http://127.0.0.1:5000 for curves + registry
```

Then fill the `«FILL»` fields in [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md)
and grab the two MLflow screenshots (val-accuracy curve; `GreenVision` @ Production).

## 6. Serving (W10P1)

Run the API and dashboard in two terminals (repo root, venv active):

```powershell
# Terminal 1 - FastAPI: GET /health, POST /predict, GET /metrics
uvicorn greenvision.serve:app --port 8000

# Terminal 2 - Streamlit dashboard (auto-opens http://localhost:8501)
streamlit run app/dashboard.py
```

Start the API first (it loads the Production model). Optional edge export:
`python scripts/export_onnx.py`. See **Decision 9** in
[IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) for the serving design.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `sm_120 is not compatible` / kernel errors on GPU | torch isn't a Blackwell build — reinstall from `--index-url https://download.pytorch.org/whl/cu128` (and update the NVIDIA driver). Use a torch ≥ 2.7 cu128 wheel. |
| CUDA out of memory | `python -m greenvision.train --batch-size 32` (it also auto-falls back on OOM). |
| `The paging file is too small` during data loading | Too many heavyweight DataLoader workers for the Windows commit limit. Run with `--num-workers 4` (or `2`), and/or raise the page file: System → Advanced system settings → Performance → Settings → Advanced → Virtual memory. |
| `models:/GreenVision/Production` not found | You must be on **MLflow < 3** (stages). `pip show mlflow` should read 2.x; `pip install -e .` enforces the pin. |
| `Dataset root not found ...include/data/...` | Step 2 — the dataset isn't in Git; place it at the exact path. |
| Slow first epoch | Normal — cuDNN autotuning + weight download + dataset index build. Steady-state is much faster. |
| Bare `uvicorn`/`streamlit`/`pytest` runs the wrong Python (e.g. `ModuleNotFoundError` for a venv-only package) | The venv shares the system site-packages, so the bare command resolves to a global shim. Prefix with the venv interpreter: `python -m uvicorn greenvision.serve:app`, `python -m streamlit run app/dashboard.py`, `python -m pytest`. |

## Why these pins
- **cu128 torch:** RTX 5070 Ti is Blackwell (sm_120); only CUDA 12.8 builds have those kernels. bf16 autocast (no GradScaler) is used.
- **MLflow < 3:** the assignment uses Production *stages* and `models:/GreenVision/Production`; MLflow 3 removed stages (the code falls back to a `production` alias if you ever must run on 3.x).
