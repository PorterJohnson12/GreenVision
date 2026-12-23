# GreenVision

**A computer vision project for plant-leaf classification, from model training through a local inference API and dashboard.**

GreenVision fine-tunes an ImageNet-pretrained EfficientNet-B0 to recognize 39 classes covering healthy leaves, plant diseases, and a non-leaf background class. Its goal is to give growers useful classification feedback while making uncertainty and model limitations visible, rather than treating a prediction as a definitive diagnosis.

Built as an individual university project (May–June 2026).

## Recorded results

| Metric | Result |
| --- | --- |
| Held-out test accuracy | **99.28%** (5,545 test images) |
| Held-out test macro-F1 | **0.991** |
| Validation accuracy | 95.35% → 99.26% after partial fine-tuning |
| Local CPU inference latency | 25 ms (PyTorch) → 3.7 ms (ONNX Runtime), approximately 6.8× faster |
| PyTorch–ONNX output parity | Maximum absolute difference of 2 × 10⁻⁶ in the recorded export comparison |

These are historical results from the course project, not a fresh benchmark or a measurement of field accuracy. A subsequent near-duplicate check identified potential train/test overlap (see Limitations below). The latency comparison measures local model inference at batch size 1, not HTTP request latency.

<details>
<summary>View the test-set confusion matrix</summary>

![Row-normalized test-set confusion matrix](artifacts/confusion_matrix.png)

</details>

Evaluation artifacts: [per-class metrics](artifacts/per_class_report.json), [split indices](artifacts/split_indices.json), [most-confused class pairs](artifacts/top5_confused_pairs.json), and [training report](docs/TRAINING_REPORT.md).

## How it works

```mermaid
flowchart LR
    A[Plant leaf images] --> B[Stratified train / validation / test split]
    B --> C[EfficientNet-B0 transfer learning]
    C --> D[MLflow experiments and model registry]
    D --> E[FastAPI inference service]
    E --> F[Streamlit dashboard]
    D --> G[ONNX export for CPU / offline inference]
```

- **Training:** Phase 1 trains a new 39-class classification head while freezing the pretrained backbone. Phase 2 unfreezes the later feature blocks with a lower backbone learning rate; the training loop uses label smoothing, class weighting and exponential moving average (EMA) weights.
- **Experiment tracking:** MLflow records training metrics and model artifacts. The selected model is registered in the local `GreenVision` registry using the `Production` stage. This is the MLflow stage name, not a production-hosted deployment.
- **Serving:** FastAPI loads the selected model and class mapping at startup. A Streamlit dashboard uploads an image and presents readable predictions, confidence, alternatives, and illustrative treatment information.
- **Portable inference:** ONNX export enables a lower-latency CPU inference path. A new runtime must reproduce the same validation preprocessing.

Two important design decisions are documented in the [implementation guide](IMPLEMENTATION_GUIDE.md): validation and serving share the same `val_tf` transform, and the class mapping is saved with the trained model rather than reconstructed at inference.

## Reproduce the project

**The raw dataset, trained model files, ONNX binaries and MLflow run store are not included in Git.** To run the inference service from a fresh clone, obtain the dataset separately and train/register the model first. The historical evaluation reports are included in `artifacts/`.

### 1. Install and prepare data

The original setup was tested on Windows with a GPU-matched PyTorch build. See [SETUP.md](SETUP.md) for environment setup and hardware-specific installation details.

```powershell
git clone https://github.com/PorterJohnson12/GreenVision.git
cd GreenVision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install torch and torchvision for your machine, following SETUP.md.
python -m pip install -r requirements.txt
```

Obtain the Mendeley `Plant_leave_diseases_dataset` **without-augmentation** variant (PlantVillage plus background images), reviewing its usage terms, and place the 39 class folders under:

```
include/data/Plant_leave_diseases_dataset_without_augmentation/
```

The recorded dataset contains 55,448 images: 44,358 training, 5,545 validation and 5,545 test. Augmentations are applied during training rather than splitting the pre-augmented dataset. The saved indices document the original stratified split.

### 2. Test and train

```powershell
python -m pytest tests -q
python -m greenvision.train --smoke
python -m greenvision.train
mlflow ui
```

The repository contains tests for configuration, model architecture, transforms, labels and inference endpoints. The smoke run exercises training and registry mechanics on a small subset; it is not the full experiment. The complete training run registers the model for the serving layer.

### 3. Run the local API and dashboard

After training, start each command in a separate terminal from the repository root, using the project virtual environment:

```powershell
python -m uvicorn greenvision.serve:app --port 8000
python -m streamlit run app/dashboard.py
```

- Dashboard: `http://localhost:8501`
- API documentation: `http://localhost:8000/docs`
- `GET /health`: model readiness and metadata.
- `POST /predict`: multipart image upload; returns the top prediction, confidence, top alternatives, healthy/background flags and disclaimer. Unreadable image uploads return HTTP 400.
- `GET /metrics`: historical model evaluation summary when the artifacts are available.

### 4. Optional ONNX export

```powershell
python -m pip install -e ".[onnx]"
python scripts/export_onnx.py
```

The export script verifies output parity and benchmarks local CPU inference. It creates `artifacts/greenvision.onnx`; the deployment runtime must replicate `val_tf` exactly.

## Limitations and next steps

- The 99.28% figure is from a held-out split of controlled dataset images. It does not establish accuracy on photos taken in real fields. A recorded test on a cluttered garden photo produced a non-leaf prediction.
- A subsequent perceptual-hash check documented approximately 1.3% train/test near-duplicates. Avoiding the pre-augmented dataset helps reduce leakage risk but does not guarantee independent leaves across splits; a better evaluation would group or deduplicate related images before splitting.
- Confidence scores can be overconfident on unfamiliar inputs. Gathering representative field images, improving confidence calibration and out-of-distribution rejection, and evaluating on an independent field dataset would be worthwhile next steps.
- Treatment text is illustrative educational information, not professional agricultural advice. The dashboard is a decision aid, not a substitute for expert confirmation.

## Repository structure

```text
GreenVision/
├── include/src/              # greenvision package: data, transforms, model, train, serve
├── app/                      # Streamlit dashboard and treatment information
├── scripts/                  # ONNX export, samples and leakage check
├── tests/                    # Unit and inference API tests
├── artifacts/                # Saved labels, split indices and evaluation reports
├── docs/                     # Research notes, training report, presentation
├── IMPLEMENTATION_GUIDE.md   # Architecture and engineering decisions
├── SETUP.md                  # Environment and setup instructions
└── pyproject.toml            # Python package and dependencies
```

**Further reading:** [Implementation guide](IMPLEMENTATION_GUIDE.md) · [Historical training report](docs/TRAINING_REPORT.md) · [Final project presentation notes](docs/PRESENTATION.md)
