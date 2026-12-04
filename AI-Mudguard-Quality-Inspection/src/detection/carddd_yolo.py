"""Auxiliary adapter for a Hugging Face car-damage segmentation model.

The upstream model covers car-panel damage rather than the project's complete
mudguard taxonomy. Dent and scratch map directly; crack maps to paint_defect
as the nearest supported surface-defect class. Other vehicle classes are
ignored. This is Danishali273/Car-Damage-Type-Segmentation, distinct from
benallaldev/carddd. It must only provide a matching structural-defect box after
the native five-class mudguard model has made the class decision.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import numpy as np

from src.data.contracts import ModelMetadata, Prediction
from src.detection.detector_protocol import DetectionItem, DetectionOutput

HF_REPOSITORY = "Danishali273/Car-Damage-Type-Segmentation"
MODEL_ROLE = "auxiliary_localizer_only"
MODEL_LABEL_MAP = {"dent": "dent", "scratch": "scratch", "crack": "paint_defect"}


class CardDDYoloDetector:
    """Lazy-loaded Ultralytics adapter that returns the project's detector contract."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        device: Optional[str] = None,
    ) -> None:
        try:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "CardDD YOLO26 requires the optional dependencies. Install with: "
                "pip install -e '.[yolo]'"
            ) from exc

        resolved_weights = weights_path or os.getenv("CARD_DAMAGE_MODEL_PATH")
        if not resolved_weights:
            resolved_weights = hf_hub_download(
                repo_id=HF_REPOSITORY,
                filename="best.pt",
                repo_type="model",
            )

        self.model = YOLO(resolved_weights, task="segment")
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else float(os.getenv("CARD_DAMAGE_CONFIDENCE", "0.25"))
        )
        self.device = device or os.getenv("CARD_DAMAGE_DEVICE") or None
        self.names = self.model.names
        names = self.names.values() if isinstance(self.names, dict) else self.names
        normalized = {str(name).strip().lower().replace(" ", "_") for name in names}
        if not {"dent", "scratch"}.issubset(normalized):
            raise RuntimeError(
                f"Unexpected CardDD class list {self.names!r}; expected at least dent and scratch."
            )

    def predict(
        self,
        image: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DetectionOutput:
        start = time.perf_counter()
        # Ultralytics accepts OpenCV-style BGR ndarrays; API decoding returns RGB.
        source = np.ascontiguousarray(image[:, :, ::-1])
        result = self.model.predict(
            source=source,
            conf=self.confidence_threshold,
            imgsz=640,
            device=self.device,
            verbose=False,
        )[0]

        detections = []
        probabilities: Dict[str, float] = {"good": 0.0}
        boxes = result.boxes
        if boxes is not None:
            for class_id, score, xyxy in zip(boxes.cls, boxes.conf, boxes.xyxy):
                raw_name = self.names[int(class_id.item())]
                raw_name = str(raw_name).strip().lower().replace(" ", "_")
                canonical = MODEL_LABEL_MAP.get(raw_name)
                if canonical is None:
                    continue
                confidence = float(score.item())
                coords = [float(value) for value in xyxy.tolist()]
                detections.append(
                    DetectionItem(class_name=canonical, confidence=confidence, bbox=coords)
                )
                probabilities[canonical] = max(probabilities.get(canonical, 0.0), confidence)

        if detections:
            primary = max(detections, key=lambda item: item.confidence)
            label, confidence, bbox = primary.class_name, primary.confidence, primary.bbox
        else:
            # Do not present detector absence as certainty.
            label, confidence, bbox = "good", 0.75, None
            probabilities["good"] = confidence

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        severity = {"good": "none", "scratch": "low", "paint_defect": "medium", "dent": "high"}[label]
        return DetectionOutput(
            primary_prediction=Prediction(
                label=label, confidence=confidence, bbox=bbox, severity=severity
            ),
            detections=detections,
            class_probabilities=probabilities,
            severity_level=severity,
            severity_score=confidence if label != "good" else 0.0,
            latency_ms=elapsed_ms,
        )

    def get_model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            version="YOLO26 CardDD",
            name="CardDD Vehicle Damage Segmentation",
            thresholds={"confidence_threshold": self.confidence_threshold},
            source_repository=f"https://huggingface.co/{HF_REPOSITORY}",
            role=MODEL_ROLE,
            supported_classes=sorted(set(MODEL_LABEL_MAP.values())),
            limitations=[
                "Auxiliary localization only; cannot determine the mudguard class.",
                "Does not detect paint_misalignment.",
                "crack to paint_defect mapping is approximate.",
                "Not validated on this project's mudguard dataset.",
                "Distinct from benallaldev/carddd.",
            ],
            is_calibrated=False,
        )
