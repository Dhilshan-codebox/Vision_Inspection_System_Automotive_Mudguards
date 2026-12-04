"""
FastAPI REST API Server for AI Mudguard Quality Inspection System.

Exposes the InspectionPipeline via a production-ready REST API that
exactly matches the payload schema expected by the React frontend's
inspectionClient.js.

Endpoints
---------
POST  /api/v1/inspect          Single-image inspection (one camera view)
POST  /api/v1/inspect/batch    Multi-view batch inspection (3 camera views)
GET   /api/v1/health           Liveness probe
GET   /api/v1/models           List available model variants

Run with:
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload

Frontend env var:
    VITE_API_BASE_URL=http://localhost:8000/api/v1
"""

from __future__ import annotations

import io
import time
import uuid
import random
import os
import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Annotated
from src.data.contracts import Decision

try:
    import numpy as np
    from PIL import Image as PILImage

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request, status
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False
    raise ImportError(
        "FastAPI not installed. Install the api extras:\n"
        "    pip install 'ai-mudguard-quality-inspection[api]'\n"
        "or manually:\n"
        "    pip install fastapi uvicorn python-multipart"
    )

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Mudguard Quality Inspection API",
    version="1.0.0",
    description=(
        "REST API for the AI-Mudguard-Quality-Inspection system. "
        "Exposes multi-view mudguard defect classification and severity scoring."
    ),
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)


@app.exception_handler(HTTPException)
async def structured_model_error(request: Request, exc: HTTPException):
    """Keep model readiness failures machine-readable at the response root."""
    if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE and isinstance(exc.detail, dict) and exc.detail.get("error"):
        return JSONResponse(status_code=exc.status_code, content=exc.detail, headers=exc.headers)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers)

# Only explicitly configured browser origins may call this API.
_cors_default = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]
_cors_origins = [value.strip() for value in os.getenv("CORS_ALLOWED_ORIGINS", ",".join(_cors_default)).split(",") if value.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Canonical constants (must match src/data/contracts.py)
# ---------------------------------------------------------------------------
CANONICAL_CLASSES = ["good", "dent", "paint_defect", "paint_misalignment", "scratch"]
CAMERA_VIEWS = ["side", "front", "top"]
MODEL_IDS = {"native_mudguard_5class", "carddd_yolo26"}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(40_000_000)))

SEVERITY_MAP = {
    "good": "none",
    "scratch": "low",
    "paint_misalignment": "low",
    "paint_defect": "medium",
    "dent": "high",
}

# ---------------------------------------------------------------------------
# Lazy pipeline loader (avoid heavy torch import at module load time)
# ---------------------------------------------------------------------------
_pipeline = None
_carddd_detector = None
ENABLE_MOCK_MODE = os.getenv("ENABLE_MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}


def _checkpoint_provenance(path: Optional[str]) -> tuple[str, bool]:
    if not path:
        return "unavailable", False
    checkpoint = Path(path)
    if not checkpoint.is_file():
        return str(checkpoint), False
    hasher = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    return f"{checkpoint.name} (sha256:{digest})", True


def _inference_provenance() -> dict:
    if ENABLE_MOCK_MODE:
        return {"runtime_mode": "explicit_mock", "model_checkpoint": "none", "is_calibrated": False, "is_simulated": True}
    checkpoint_path = "models/checkpoints/mudguard_efficientnet_best.pt"
    checkpoint_label, _ = _checkpoint_provenance(checkpoint_path)
    backbone = getattr(getattr(_pipeline, "detector", None), "backbone", None)
    return {
        "runtime_mode": "live_inference",
        "model_checkpoint": checkpoint_label,
        "is_calibrated": bool(getattr(backbone, "is_calibrated", False)),
        "is_simulated": False,
    }


def _get_carddd_detector():
    """Load the optional CardDD YOLO model on first use."""
    global _carddd_detector
    if _carddd_detector is None:
        try:
            from src.detection.carddd_yolo import CardDDYoloDetector
            _carddd_detector = CardDDYoloDetector()
        except Exception as exc:
            import warnings
            warnings.warn(f"Optional CardDD localizer unavailable: {exc}", RuntimeWarning, stacklevel=2)
            return None
    return _carddd_detector


def _inspect_carddd_view(upload: UploadFile, view: str, part_id: str) -> dict:
    """Use native mudguard model for the class decision; CardDD may only localize matching defects."""
    image = _decode_image(upload)
    pipeline = _get_pipeline()
    if pipeline == "mock":
        result = None
        base = _mock_view_result(view, part_id)
        label, confidence, bbox, elapsed_ms = base["label"], base["confidence"], base["bbox"], base["latency_ms"]
    else:
        started = time.perf_counter()
        result = pipeline.inspect_image(image)
        prediction = result.prediction
        label, confidence = prediction.label, float(prediction.confidence)
        bbox = list(prediction.bbox) if prediction.bbox is not None else None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if label in {"dent", "scratch"} and bbox is None:
            detector = _get_carddd_detector()
            if detector is not None:
                auxiliary = detector.predict(image).primary_prediction
                if auxiliary.label == label and auxiliary.bbox:
                    bbox = list(auxiliary.bbox)
    return {
        "view": view,
        "label": label,
        "confidence": confidence,
        "bbox": bbox,
        "file_name": f"part_{part_id}_cam_{view}.png",
        "latency_ms": round(elapsed_ms, 2),
    }


def _build_carddd_fused_response(part_id: str, view_results: list[dict]) -> InspectResponse:
    """Compatibility wrapper; class fusion always comes from the native mudguard model."""
    return _build_fused_response(part_id, view_results)


def _get_pipeline():
    """Lazily initialise the InspectionPipeline on first request."""
    global _pipeline
    if ENABLE_MOCK_MODE:
        return "mock"
    if _pipeline is None:
        try:
            from src.core.config import load_pipeline_config
            from src.pipeline.inspection_pipeline import InspectionPipeline
            config = load_pipeline_config("configs/pipeline.yaml")
            backbone_cfg = config.get("backbone", {})
            checkpoint_path = backbone_cfg.get("checkpoint_path")
            if not checkpoint_path or not Path(checkpoint_path).is_file():
                raise FileNotFoundError(f"Required model checkpoint is missing: {checkpoint_path}")
            _assert_checkpoint_promoted(checkpoint_path)
            _pipeline = InspectionPipeline(config=config)
        except HTTPException:
            _pipeline = None
            raise
        except Exception as exc:
            _pipeline = None
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error": "MODEL_UNAVAILABLE", "detail": str(exc)},
            )
    return _pipeline


def _assert_checkpoint_promoted(checkpoint_path: str | Path) -> None:
    """Reject weights without explicit factory provenance and promotion metadata."""
    try:
        import torch
        metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:  # Older torch releases do not expose weights_only.
        import torch
        metadata = torch.load(checkpoint_path, map_location="cpu")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "UNPROMOTED_OR_SYNTHETIC_MODEL", "detail": f"Checkpoint metadata could not be verified: {exc}"},
        ) from exc
    if not isinstance(metadata, dict) or metadata.get("promoted") is not True or metadata.get("dataset_source") != "factory_real":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "UNPROMOTED_OR_SYNTHETIC_MODEL",
                "detail": "Checkpoint must declare promoted=true and dataset_source=factory_real.",
            },
        )
    scores = metadata.get("per_class_f1")
    ece = metadata.get("ece")
    try:
        valid_scores = isinstance(scores, dict) and not (set(CANONICAL_CLASSES) - set(scores)) and all(
            math.isfinite(float(scores[name])) and 0.75 <= float(scores[name]) <= 1.0 for name in CANONICAL_CLASSES
        )
        valid_ece = ece is not None and math.isfinite(float(ece)) and 0.0 <= float(ece) <= 0.10
    except (TypeError, ValueError):
        valid_scores, valid_ece = False, False
    if not valid_scores or not valid_ece:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "UNPROMOTED_OR_SYNTHETIC_MODEL", "detail": "Checkpoint promotion metrics do not satisfy the production gates."},
        )


# ---------------------------------------------------------------------------
# Response schemas (match inspectionClient.js payload contract exactly)
# ---------------------------------------------------------------------------
class BoundingBox(BaseModel):
    """XYXY pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float


class ViewResult(BaseModel):
    view: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Optional[list[float]] = None  # [x1, y1, x2, y2] or null for 'good'
    file_name: str
    latency_ms: float


class InspectResponse(BaseModel):
    part_id: str
    timestamp: str
    decision: str                     # 'PASS' | 'FAIL' | 'REVIEW'
    fused_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    severity: str                     # 'none' | 'low' | 'medium' | 'high'
    latency_ms: float
    has_contradiction: bool
    agreement_score: float = Field(ge=0.0, le=1.0)
    views: dict                       # keyed by 'side' | 'front' | 'top'
    review_status: str                # 'PENDING'
    flagged_for_al: bool
    runtime_mode: str = "live_inference"
    model_checkpoint: str = "unavailable"
    is_calibrated: bool = False
    is_simulated: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _decode_image(upload: UploadFile) -> "np.ndarray":
    """Bound upload memory and decode only supported, reasonably sized images."""
    if upload.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Only JPEG, PNG, or WebP image uploads are supported.")
    raw_bytes = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"error": "IMAGE_TOO_LARGE", "detail": f"Image exceeds {MAX_UPLOAD_BYTES} bytes."})
    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(status_code=415, detail="Unsupported image format.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail={"error": "IMAGE_TOO_LARGE", "detail": f"Image exceeds {MAX_IMAGE_PIXELS} pixels."})
            pil_img = source.convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid supported image.") from exc
    return np.array(pil_img, dtype=np.uint8)


def _mock_view_result(view: str, part_id: str, label: Optional[str] = None) -> dict:
    """
    Return a deterministic mock result for a single camera view.
    Used when the real pipeline is unavailable.
    """
    rng = random.Random(hash(f"{part_id}-{view}") & 0xFFFFFFFF)
    if label is None:
        label = rng.choice(CANONICAL_CLASSES)
    confidence = rng.uniform(0.72, 0.99)
    has_defect = label != "good"
    bbox = None
    if has_defect:
        x1 = rng.uniform(50, 150)
        y1 = rng.uniform(50, 150)
        x2 = x1 + rng.uniform(40, 120)
        y2 = y1 + rng.uniform(40, 120)
        bbox = [x1, y1, x2, y2]
    return {
        "view": view,
        "label": label,
        "confidence": round(confidence, 4),
        "bbox": bbox,
        "file_name": f"part_{part_id}_cam_{view}.png",
        "latency_ms": round(rng.uniform(8.0, 35.0), 2),
    }


def _build_fused_response(part_id: str, view_results: list[dict]) -> InspectResponse:
    """
    Fuse per-view results into a final part-level verdict.
    Uses a simple majority-vote + confidence-weighted fusion strategy.
    """
    labels = [v["label"] for v in view_results]
    confidences = [v["confidence"] for v in view_results]
    latencies = [v["latency_ms"] for v in view_results]

    # Confidence-weighted vote
    label_scores: dict[str, float] = {}
    for label, conf in zip(labels, confidences):
        label_scores[label] = label_scores.get(label, 0.0) + conf

    fused_label = max(label_scores, key=lambda k: label_scores[k])
    fused_confidence = round(label_scores[fused_label] / len(view_results), 4)

    # Agreement score (fraction of views agreeing with fused label)
    agreement = round(sum(1 for lbl in labels if lbl == fused_label) / len(labels), 4)
    has_contradiction = len(set(labels)) > 1

    # Decision
    if fused_label == "good":
        decision = "PASS"
    elif fused_confidence < 0.70:
        decision = "REVIEW"
    else:
        decision = "FAIL"

    severity = SEVERITY_MAP.get(fused_label, "medium")
    total_latency = round(sum(latencies), 2)

    # Build views dict keyed by camera name (matches frontend contract)
    views_dict = {}
    for v in view_results:
        views_dict[v["view"]] = {
            "label": v["label"],
            "confidence": v["confidence"],
            "bbox": v["bbox"],
            "file_name": v["file_name"],
            "latency_ms": v["latency_ms"],
            "image_url": None,  # Backend does not serve images; frontend uses its own
        }

    provenance = _inference_provenance()
    return InspectResponse(
        part_id=part_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        decision=decision,
        fused_label=fused_label,
        confidence=fused_confidence,
        severity=severity,
        latency_ms=total_latency,
        has_contradiction=has_contradiction,
        agreement_score=agreement,
        views=views_dict,
        review_status="PENDING",
        flagged_for_al=decision == "REVIEW",
        **provenance,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", tags=["Health"])
@app.get("/api/v1/health", tags=["Health"])
async def health_check():
    """Readiness probe: report unavailable model state instead of healthy mock inference."""
    if not ENABLE_MOCK_MODE:
        try:
            _get_pipeline()
        except HTTPException as exc:
            return JSONResponse(status_code=503, content={"status": "unready", **(exc.detail if isinstance(exc.detail, dict) else {"detail": str(exc.detail)})})
    return {
        "status": "degraded" if ENABLE_MOCK_MODE else "healthy",
        "runtime_mode": "explicit_mock" if ENABLE_MOCK_MODE else "live_inference",
        "service": "ai-mudguard-quality-inspection",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/models", tags=["Models"])
async def list_models():
    """Return available model variants for the frontend model selector."""
    return {
        "models": [
            {
                "id": "native_mudguard_5class",
                "name": "Native Mudguard Five-Class Model",
                "runtime": "PyTorch",
                "description": "Project model for good, dent, paint defect, paint misalignment, and scratch.",
            },
            {
                "id": "carddd_yolo26",
                "name": "Native Five-Class + CardDD Auxiliary Localizer",
                "runtime": "PyTorch + optional Ultralytics localizer",
                "description": "Native mudguard model decides the class; CardDD may add matching dent/scratch boxes.",
            },
        ]
    }


@app.post("/api/v1/inspect", response_model=InspectResponse, tags=["Inspection"])
async def inspect_single_view(
    file: Annotated[UploadFile, File(description="Image file (JPEG/PNG)")],
    camera_id: Annotated[str, Form(description="Camera view: 'side' | 'front' | 'top'")] = "side",
    part_id: Annotated[str, Form(description="Part identifier, e.g. PART-0001")] = "PART-0001",
    model_id: Annotated[str, Form(description="Model variant ID")] = "native_mudguard_5class",
):
    """
    Inspect a single camera view image and return classification + bbox.

    The frontend calls this endpoint once per camera angle; call it three
    times (side, front, top) and aggregate results client-side, OR use
    POST /api/v1/inspect/batch for server-side multi-view fusion.
    """
    if camera_id not in CAMERA_VIEWS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"camera_id must be one of {CAMERA_VIEWS}",
        )
    if model_id not in MODEL_IDS:
        raise HTTPException(status_code=422, detail=f"model_id must be one of {sorted(MODEL_IDS)}")

    if model_id == "carddd_yolo26":
        return _build_carddd_fused_response(
            part_id, [_inspect_carddd_view(file, camera_id, part_id)]
        )

    pipeline = _get_pipeline()

    if pipeline == "mock":
        view_result = _mock_view_result(camera_id, part_id)
    elif not HAS_NUMPY:
        raise HTTPException(status_code=503, detail={"error": "MODEL_UNAVAILABLE", "detail": "NumPy/Pillow image runtime is unavailable."})
    else:
        try:
            img_array = _decode_image(file)
            t0 = time.perf_counter()
            result = pipeline.inspect_image(img_array)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pred = result.prediction
            label = pred.label
            confidence = float(pred.confidence)
            bbox = list(pred.bbox) if pred.bbox is not None else None
            view_result = {
                "view": camera_id,
                "label": label,
                "confidence": confidence,
                "bbox": bbox,
                "file_name": f"part_{part_id}_cam_{camera_id}.png",
                "latency_ms": round(elapsed_ms, 2),
            }
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Pipeline inference failed: {exc}",
            )

    # Wrap single-view result in a full fused response (trivial 1-view fusion)
    return _build_fused_response(part_id, [view_result])


@app.post("/api/v1/inspect/batch", response_model=InspectResponse, tags=["Inspection"])
async def inspect_batch_three_views(
    file_side: Annotated[UploadFile, File(description="Side camera image (JPEG/PNG)")],
    file_front: Annotated[UploadFile, File(description="Front camera image (JPEG/PNG)")],
    file_top: Annotated[UploadFile, File(description="Top camera image (JPEG/PNG)")],
    part_id: Annotated[str, Form(description="Part identifier, e.g. PART-0001")] = "PART-0001",
    model_id: Annotated[str, Form(description="Model variant ID")] = "native_mudguard_5class",
):
    """
    Inspect all three camera views simultaneously and return a fused part verdict.

    This matches the inspectionClient.js `inspectThreeViews()` call which
    sends FormData with keys: file_side, file_front, file_top, part_id.
    """
    view_files = {
        "side": file_side,
        "front": file_front,
        "top": file_top,
    }

    if model_id not in MODEL_IDS:
        raise HTTPException(status_code=422, detail=f"model_id must be one of {sorted(MODEL_IDS)}")

    if model_id == "carddd_yolo26":
        view_results = [
            _inspect_carddd_view(upload, view_name, part_id)
            for view_name, upload in view_files.items()
        ]
        return _build_carddd_fused_response(part_id, view_results)

    pipeline = _get_pipeline()

    view_results = []
    for view_name, upload in view_files.items():
        if pipeline == "mock":
            view_result = _mock_view_result(view_name, part_id)
        elif not HAS_NUMPY:
            raise HTTPException(status_code=503, detail={"error": "MODEL_UNAVAILABLE", "detail": "NumPy/Pillow image runtime is unavailable."})
        else:
            try:
                img_array = _decode_image(upload)
                t0 = time.perf_counter()
                result = pipeline.inspect_image(img_array)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                pred = result.prediction
                view_result = {
                    "view": view_name,
                    "label": pred.label,
                    "confidence": float(pred.confidence),
                    "bbox": list(pred.bbox) if pred.bbox is not None else None,
                    "file_name": f"part_{part_id}_cam_{view_name}.png",
                    "latency_ms": round(elapsed_ms, 2),
                }
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Pipeline inference failed for view={view_name}: {exc}",
                )
        view_results.append(view_result)

    return _build_fused_response(part_id, view_results)
