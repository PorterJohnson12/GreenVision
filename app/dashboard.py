"""Streamlit dashboard for GreenVision (W10P1).

A grower-facing front end with three tabs:

* **Diagnose** — upload (or one-click a sample), get a readable diagnosis,
  confidence, top-3 alternatives, and a treatment.
* **Model performance** — live KPIs, confusion matrix, per-class F1, and the
  most-confused pairs (from the API's ``/metrics``) — the "what does it get
  wrong?" view.
* **About** — how it works, intended use, and limitations.

It talks to the FastAPI service over HTTP only (never loads the model itself)::

    uvicorn greenvision.serve:app --port 8000   # terminal 1
    streamlit run app/dashboard.py              # terminal 2
"""

from __future__ import annotations

import io
import os
import time

import pandas as pd
import requests
import streamlit as st
from PIL import Image
from pillow_heif import register_heif_opener

from greenvision.constants import API_HOST, API_PORT, REPO_ROOT
from greenvision.labels import pretty_name

register_heif_opener()

API_URL = os.environ.get("GREENVISION_API_URL", f"http://{API_HOST}:{API_PORT}")
TIER_COLOR = {"high": "green", "medium": "orange", "low": "red"}
URGENCY_COLOR = {"high": "red", "moderate": "orange", "low": "blue", "none": "green", "unknown": "gray"}
SAMPLES_DIR = REPO_ROOT / "samples"

st.set_page_config(page_title="GreenVision", page_icon="🌿", layout="centered")
st.title("🌿 GreenVision — leaf disease diagnosis")


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
def _check_api() -> dict | None:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=4)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def _post_predict(name: str, data: bytes) -> tuple[dict | None, float | None]:
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            files={"file": (name, data, "application/octet-stream")},
            timeout=30,
        )
    except requests.RequestException:
        st.error("Lost connection to the API mid-request — is it still running?")
        return None, None
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if resp.status_code == 200:
        return resp.json(), elapsed_ms
    if resp.status_code == 400:
        st.error(f"❌ {resp.json().get('detail', 'That file was not a readable image.')}")
    else:
        st.error(f"API error {resp.status_code}: {resp.text[:200]}")
    return None, None


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _render_result(data: dict, elapsed_ms: float | None) -> None:
    if not data["is_leaf"]:
        st.warning("🪴 No leaf detected — please photograph a single leaf, well-lit, "
                   "against a plain background.")
        return

    name, conf, tier = data["disease_pretty"], data["confidence"], data["confidence_tier"]
    if data["low_confidence"]:
        st.error(f"⚠️ Low confidence — the model is unsure (possibly **{name}**). "
                 "Retake closer and well-lit, or compare the alternatives below.")
    elif data["is_healthy"]:
        st.success(f"✅ **{name}** — the leaf looks healthy.")
    else:
        st.subheader(f"🩺 {name}")

    st.markdown(f"Confidence: :{TIER_COLOR.get(tier, 'gray')}[**{conf * 100:.1f}%** ({tier})]")
    st.progress(min(max(conf, 0.0), 1.0))
    if elapsed_ms is not None:
        st.caption(f"Diagnosed in {elapsed_ms:.0f} ms (round-trip).")

    st.markdown("**Top alternatives**")
    for alt in data["top_k"]:
        st.write(f"{alt['pretty']} — {alt['prob'] * 100:.1f}%")
        st.progress(min(max(alt["prob"], 0.0), 1.0))

    t = data["treatment"]
    urg = t.get("urgency", "unknown")
    st.markdown("---")
    st.markdown(f"**What it is:** {t['description']}")
    st.markdown(f"**What to do:** {t['treatment']}")
    cols = st.columns(2)
    cols[0].markdown(f"**Urgency:** :{URGENCY_COLOR.get(urg, 'gray')}[{urg}]")
    cols[1].markdown(f"**Source:** {t['source']}")
    st.caption(f"_{data['disclaimer']}_")


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def _diagnose_tab() -> None:
    with st.expander("📸 Tips for a good photo"):
        st.markdown(
            "- One leaf, filling most of the frame\n"
            "- Even, natural light; avoid heavy shadows\n"
            "- Plain background (soil/hand/paper)\n"
            "- In focus — retake if blurry"
        )

    active_name = active_bytes = None
    auto = False

    sample_files = sorted(SAMPLES_DIR.glob("*")) if SAMPLES_DIR.exists() else []
    if sample_files:
        st.caption("Try a sample (held-out images the model never trained on):")
        cols = st.columns(len(sample_files))
        for col, path in zip(cols, sample_files):
            label = path.name.split("__")[0].replace("_", " ").title()
            if col.button(label, key=f"sample_{path.name}", use_container_width=True):
                st.session_state.active = {"name": path.name, "bytes": path.read_bytes()}
                auto = True

    uploaded = st.file_uploader("…or upload a leaf image",
                                type=["jpg", "jpeg", "png", "webp", "bmp", "heic", "heif"])
    if uploaded is not None and not auto:
        st.session_state.active = {"name": uploaded.name, "bytes": uploaded.getvalue()}

    active = st.session_state.get("active")
    if active:
        active_name, active_bytes = active["name"], active["bytes"]
        try:
            st.image(Image.open(io.BytesIO(active_bytes)), caption=active_name, use_container_width=True)
        except Exception:
            st.info("Preview unavailable for this format — diagnosis will still run.")

        if st.button("🔍 Diagnose", type="primary") or auto:
            with st.spinner("Diagnosing…"):
                data, ms = _post_predict(active_name, active_bytes)
            if data:
                _render_result(data, ms)
                hist = st.session_state.setdefault("history", [])
                tag = data["disease_pretty"] if data["is_leaf"] else "No leaf detected"
                hist.insert(0, f"{tag} — {data['confidence'] * 100:.0f}%")
                del hist[8:]


@st.cache_data(ttl=60)
def _fetch_metrics() -> dict | None:
    try:
        resp = requests.get(f"{API_URL}/metrics", timeout=8)
        return resp.json() if resp.ok else None
    except requests.RequestException:
        return None


def _metrics_tab() -> None:
    m = _fetch_metrics()
    if not m:
        st.info("Metrics unavailable — run training to generate the report artifacts.")
        return

    c = st.columns(4)
    c[0].metric("Test accuracy", f"{m['test_accuracy'] * 100:.2f}%")
    c[1].metric("Macro-F1", f"{m['test_macro_f1']:.3f}")
    c[2].metric("Classes", m["num_classes"])
    c[3].metric("vs random", f"+{m['test_accuracy'] * 100 - 2.6:.1f} pp")
    s = m["split"]
    st.caption(f"Stratified 80/10/10 — {s['train']:,} train / {s['val']:,} val / {s['test']:,} test "
               "(test set touched once).")

    st.subheader("Confusion matrix (test, row-normalized)")
    try:
        img = requests.get(f"{API_URL}/metrics/confusion-matrix.png", timeout=10)
        if img.ok:
            st.image(img.content, use_container_width=True)
    except requests.RequestException:
        st.info("Confusion-matrix image unavailable.")

    st.subheader("Per-class F1")
    per_class = [r for r in m["per_class"] if r["f1"] is not None]
    chart_df = pd.DataFrame({"F1": [r["f1"] for r in per_class]},
                            index=[r["pretty"] for r in per_class])
    st.bar_chart(chart_df, height=300)
    weakest = sorted(per_class, key=lambda r: r["f1"])[:6]
    st.markdown("**Weakest classes** — where the next gains are:")
    st.table(pd.DataFrame(
        [{"class": r["pretty"], "F1": round(r["f1"], 3), "test images": r["support"]} for r in weakest]
    ))

    st.subheader("Most-confused pairs")
    st.table(pd.DataFrame(
        [{"true": pretty_name(p["true"]), "predicted": pretty_name(p["predicted"]), "count": p["count"]}
         for p in m["confused_pairs"]]
    ))


def _about_tab() -> None:
    st.markdown(
        """
**GreenVision** turns a leaf photo into a specific `Crop — Disease` diagnosis,
a confidence level, and a treatment recommendation.

**How it works**
1. You upload an image → the **Streamlit** dashboard sends it to the **FastAPI** service.
2. The API applies the *same* preprocessing used in training (`val_tf`), runs
   **EfficientNet-B0**, and takes a softmax for confidence.
3. It looks up the treatment for the predicted class and returns everything as JSON.

**The model** — EfficientNet-B0 (ImageNet-pretrained), fine-tuned in two phases
(head-only warm-up → *partial* unfreeze of the later blocks) on ~55k PlantVillage
leaves across 39 classes. Test accuracy **99.28%**.

**Intended use** — a decision *aid* for growers/agronomists to triage likely leaf
diseases quickly.

**Limitations** — trained on controlled lab images, so real field photos
(uneven light, busy backgrounds) are harder; the model can be over-confident on
out-of-distribution images; and the treatment text is curated/illustrative, not a
prescription. Always confirm before acting.
        """
    )


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
health = _check_api()
if health is None:
    st.error(f"⚠️ Cannot reach the GreenVision API at {API_URL}.\n\n"
             "Start it first (from the repo root):\n\n`uvicorn greenvision.serve:app --port 8000`")
    st.stop()

st.sidebar.success("API connected")
st.sidebar.write(f"Model: `{health['model_name']}` v{health['model_version']}")
st.sidebar.write(f"Classes: {health['num_classes']}")
if st.session_state.get("history"):
    st.sidebar.markdown("**Recent**")
    for item in st.session_state["history"]:
        st.sidebar.caption(f"• {item}")

diagnose, metrics, about = st.tabs(["🔍 Diagnose", "📊 Model performance", "ℹ️ About"])
with diagnose:
    _diagnose_tab()
with metrics:
    _metrics_tab()
with about:
    _about_tab()
