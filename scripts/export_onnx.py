"""Export the Production GreenVision model to ONNX and verify parity.

ONNX is the platform-agnostic format for the *edge / offline* deployment path
(a farmer's phone in a field with no internet) - the FastAPI service is the MVP.
What changes with ONNX: ~2-5x faster inference, no Python runtime needed. What
stays the same: **preprocessing** - the target runtime must re-implement the
exact ``val_tf`` (Resize 256 -> CenterCrop 224 -> ToTensor -> ImageNet
normalize), or every prediction is silently wrong.

Run from the repo root::

    python scripts/export_onnx.py
"""

from __future__ import annotations

import time

import mlflow
import mlflow.pytorch
import numpy as np
import onnxruntime as ort
import torch

from greenvision.constants import (
    ARTIFACTS_DIR,
    IMAGE_SIZE,
    ONNX_FILE,
    PRODUCTION_STAGE,
    REGISTERED_MODEL_NAME,
    REPO_ROOT,
)


def _load_production_model() -> torch.nn.Module:
    mlflow.set_tracking_uri((REPO_ROOT / "mlruns").as_uri())
    for uri in (
        f"models:/{REGISTERED_MODEL_NAME}/{PRODUCTION_STAGE}",
        f"models:/{REGISTERED_MODEL_NAME}@production",
    ):
        try:
            model = mlflow.pytorch.load_model(uri).eval()
            print(f"Loaded model from {uri}")
            return model
        except Exception as exc:  # noqa: BLE001 - try the next URI form
            print(f"  (load failed for {uri}: {exc})")
    raise SystemExit("Could not load the Production model. Run training first.")


def main() -> None:
    model = _load_production_model()
    onnx_path = ARTIFACTS_DIR / ONNX_FILE
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # --- Parity: PyTorch vs onnxruntime on the same input ---
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(["logits"], {"input": dummy.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - onnx_out)))
    if not np.allclose(torch_out, onnx_out, atol=1e-3, rtol=1e-3):
        raise SystemExit(f"PARITY FAILED: max abs diff {max_abs_diff:.2e}")
    print(f"Parity OK: PyTorch vs ONNX max abs diff = {max_abs_diff:.2e}")

    # --- Rough latency comparison (CPU, batch 1) ---
    runs = 50
    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.no_grad():
            model(dummy)
    torch_ms = (time.perf_counter() - t0) / runs * 1000
    t0 = time.perf_counter()
    for _ in range(runs):
        session.run(["logits"], {"input": dummy.numpy()})
    onnx_ms = (time.perf_counter() - t0) / runs * 1000
    print(f"Latency (CPU, batch 1): PyTorch {torch_ms:.1f} ms  |  ONNX {onnx_ms:.1f} ms")
    print("Remember: the target runtime must replicate val_tf preprocessing exactly.")


if __name__ == "__main__":
    main()
