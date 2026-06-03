"""FastAPI inference service for GreenVision (W10P1).

Loads the Production model and the class-name mapping from MLflow **once at
startup**, then serves ``GET /health`` and ``POST /predict``. The two
silent-failure contracts are honored here:

* preprocessing is the shared ``val_tf`` (imported, never re-defined);
* class indices come from the ``class_names.json`` artifact logged with the
  model, never a hardcoded list.

Confidence is a *functional* ``torch.softmax`` over the model's raw logits - the
model itself stays logits-only. Run with::

    uvicorn greenvision.serve:app --port 8000      # from the repo root
"""

from __future__ import annotations

import io
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from mlflow.tracking import MlflowClient
from PIL import Image
from pillow_heif import register_heif_opener

from greenvision.constants import (
    ARTIFACTS_DIR,
    CLASS_NAMES_FILE,
    CONF_HIGH,
    CONF_LOW,
    CONFUSION_MATRIX_FILE,
    PER_CLASS_REPORT_FILE,
    PRODUCTION_STAGE,
    REGISTERED_MODEL_NAME,
    REPO_ROOT,
    SPLIT_INDICES_FILE,
    TOP5_CONFUSED_FILE,
    TOP_K,
    TREATMENTS_FILE,
)
from greenvision.labels import invert_class_to_idx, is_background, is_healthy, pretty_name
from greenvision.transforms import val_tf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("greenvision.serve")

register_heif_opener()  # lets PIL open iPhone HEIC/HEIF uploads

# Populated at startup by the lifespan handler.
STATE: dict = {"model": None, "class_names": None, "treatments": None, "model_version": None}


# --------------------------------------------------------------------------- #
# Startup loading
# --------------------------------------------------------------------------- #
def _load_production_model():
    """Load the Production GreenVision model (stage URI, alias fallback)."""
    for uri in (
        f"models:/{REGISTERED_MODEL_NAME}/{PRODUCTION_STAGE}",
        f"models:/{REGISTERED_MODEL_NAME}@production",
    ):
        try:
            model = mlflow.pytorch.load_model(uri)
            model.eval()
            logger.info("Loaded model from %s", uri)
            return model
        except Exception as exc:  # try the next URI form
            logger.warning("load_model failed for %s (%s)", uri, exc)
    raise RuntimeError(
        f"Could not load {REGISTERED_MODEL_NAME} Production model. Has training run "
        "and registered it? (python -m greenvision.train)"
    )


def _load_class_names(client: MlflowClient) -> tuple[list[str], str | None]:
    """Load idx->name from the Production run's class_names.json (local fallback)."""
    try:
        versions = client.get_latest_versions(REGISTERED_MODEL_NAME, stages=[PRODUCTION_STAGE])
        if versions:
            run_id = versions[0].run_id
            path = mlflow.artifacts.download_artifacts(
                artifact_uri=f"runs:/{run_id}/{CLASS_NAMES_FILE}"
            )
            class_to_idx = json.loads(Path(path).read_text())
            return invert_class_to_idx(class_to_idx), versions[0].version
    except Exception as exc:
        logger.warning("Class names from MLflow run failed (%s); using local artifact.", exc)
    class_to_idx = json.loads((ARTIFACTS_DIR / CLASS_NAMES_FILE).read_text())
    return invert_class_to_idx(class_to_idx), None


def _load_metrics() -> dict | None:
    """Assemble the model-performance summary from the training artifacts."""
    try:
        report = json.loads((ARTIFACTS_DIR / PER_CLASS_REPORT_FILE).read_text())
        names = STATE["class_names"]
        per_class = [
            {
                "class": n,
                "pretty": pretty_name(n),
                "f1": report.get(n, {}).get("f1-score"),
                "support": report.get(n, {}).get("support"),
            }
            for n in names
        ]
        split = json.loads((ARTIFACTS_DIR / SPLIT_INDICES_FILE).read_text())
        confused = json.loads((ARTIFACTS_DIR / TOP5_CONFUSED_FILE).read_text())
        return {
            "test_accuracy": report.get("accuracy"),
            "test_macro_f1": report.get("macro avg", {}).get("f1-score"),
            "num_classes": len(names),
            "split": {k: len(v) for k, v in split.items()},
            "per_class": per_class,
            "confused_pairs": confused,
            "model_version": STATE["model_version"],
        }
    except Exception as exc:
        logger.warning("Metrics artifacts unavailable (%s); /metrics will 503.", exc)
        return None


def _load_state() -> None:
    """Populate STATE with the model, class names, and treatment data."""
    # Point MLflow at the repo's file store regardless of the process CWD.
    mlflow.set_tracking_uri((REPO_ROOT / "mlruns").as_uri())
    client = MlflowClient()
    STATE["model"] = _load_production_model()
    STATE["class_names"], STATE["model_version"] = _load_class_names(client)
    treatments = json.loads((REPO_ROOT / "app" / TREATMENTS_FILE).read_text())
    STATE["treatments"] = treatments
    STATE["disclaimer"] = treatments.get("_meta", {}).get("disclaimer", "")
    STATE["metrics"] = _load_metrics()
    logger.info(
        "Service ready: %d classes, model version %s",
        len(STATE["class_names"]),
        STATE["model_version"],
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_state()
    yield


app = FastAPI(title="GreenVision", version="1.0", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _to_rgb(img: Image.Image) -> Image.Image:
    """Normalize any uploaded image to 3-channel RGB (alpha flattened onto white)."""
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)
    return img.convert("RGB")


def _tier(confidence: float) -> str:
    if confidence >= CONF_HIGH:
        return "high"
    if confidence >= CONF_LOW:
        return "medium"
    return "low"


def _treatment_for(class_name: str) -> dict:
    entry = STATE["treatments"].get(class_name)
    if entry is None:
        return {
            "description": "No treatment information on file for this class.",
            "treatment": "Consult your local agricultural extension service.",
            "urgency": "unknown",
            "source": "-",
        }
    return entry


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict:
    """Liveness + readiness: confirms the model is loaded."""
    loaded = STATE["model"] is not None
    return {
        "status": "ok" if loaded else "model_not_loaded",
        "model_loaded": loaded,
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": STATE["model_version"],
        "num_classes": len(STATE["class_names"]) if STATE["class_names"] else 0,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    """Diagnose a single uploaded leaf image.

    Returns the predicted ``Crop___Disease`` (raw + readable), confidence (0-1)
    and tier, healthy / leaf flags, a low-confidence flag, the top-K
    alternatives, the matched treatment, and the disclaimer.
    """
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable image.")

    tensor = val_tf(_to_rgb(img)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(STATE["model"](tensor), dim=1)[0]

    k = min(TOP_K, probs.numel())
    top = torch.topk(probs, k=k)
    names = STATE["class_names"]
    top_idx = top.indices.tolist()
    top_prob = top.values.tolist()

    best = names[top_idx[0]]
    confidence = float(top_prob[0])
    return {
        "disease": best,
        "disease_pretty": pretty_name(best),
        "confidence": confidence,
        "confidence_tier": _tier(confidence),
        "is_healthy": is_healthy(best),
        "is_leaf": not is_background(best),
        "low_confidence": confidence < CONF_LOW,
        "top_k": [
            {"class": names[i], "pretty": pretty_name(names[i]), "prob": float(p)}
            for i, p in zip(top_idx, top_prob)
        ],
        "treatment": _treatment_for(best),
        "disclaimer": STATE.get("disclaimer", ""),
    }


@app.get("/metrics")
def metrics() -> dict:
    """Model-performance summary (test metrics, per-class F1, confused pairs)."""
    if STATE.get("metrics") is None:
        raise HTTPException(status_code=503, detail="Metrics artifacts not available.")
    return STATE["metrics"]


@app.get("/metrics/confusion-matrix.png")
def confusion_matrix_png() -> FileResponse:
    """Serve the row-normalized confusion-matrix image for the dashboard."""
    path = ARTIFACTS_DIR / CONFUSION_MATRIX_FILE
    if not path.exists():
        raise HTTPException(status_code=404, detail="Confusion matrix image not found.")
    return FileResponse(str(path), media_type="image/png")
