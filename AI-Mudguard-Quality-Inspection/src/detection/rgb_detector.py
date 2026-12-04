import time
from typing import Optional, Dict, Any, List
import numpy as np

from src.data.contracts import Prediction, ModelMetadata, CANONICAL_CLASSES
from src.detection.detector_protocol import (
    DetectorProtocol,
    DetectionOutput,
    DetectionItem,
)
from src.detection.backbone import SharedBackbone, BackboneOutput
from src.preprocessing.quality_gate import to_grayscale
from src.detection.defect_localizer import localize_surface_defects


DEFAULT_CLASSES: List[str] = list(CANONICAL_CLASSES)


class RGBBaselineDetector:
    """
    Baseline 4-class RGB detector and localization engine implementing DetectorProtocol.
    Capable of operating with neural backbone checkpoints or deterministic feature extractors.
    """

    def __init__(
        self,
        version: str = "1.0.0",
        name: str = "RGB_Baseline_Detector",
        classes: Optional[List[str]] = None,
        confidence_threshold: float = 0.50,
        checkpoint_path: Optional[str] = None,
        mock_mode: bool = False,
    ):
        self.version = version
        self.name = name
        self.classes = classes or DEFAULT_CLASSES
        self.confidence_threshold = confidence_threshold
        self.checkpoint_path = checkpoint_path
        self.mock_mode = mock_mode

        self.thresholds: Dict[str, float] = {
            "confidence_threshold": self.confidence_threshold,
            "scratch": 0.50,
            "dent": 0.55,
            "paint_defect": 0.50,
            "paint_misalignment": 0.60,
        }

    def get_model_metadata(self) -> ModelMetadata:
        """Return standardized model metadata contract."""
        return ModelMetadata(
            version=self.version,
            name=self.name,
            thresholds=self.thresholds,
        )

    def predict(
        self,
        image: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None
    ) -> DetectionOutput:
        """
        Execute forward pass inference on image array.
        """
        start_time = time.perf_counter()

        if self.mock_mode:
            mock_label = metadata.get("mock_label", "Good") if metadata else "Good"
            mock_conf = metadata.get("mock_confidence", 0.94) if metadata else 0.94
            mock_bbox = metadata.get("mock_bbox", [100.0, 100.0, 200.0, 200.0]) if mock_label != "Good" else None

            probs = {c: 0.05 for c in self.classes}
            probs[mock_label] = mock_conf

            detections: List[DetectionItem] = []
            if mock_bbox and mock_label != "Good":
                detections.append(DetectionItem(class_name=mock_label, confidence=mock_conf, bbox=mock_bbox))

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return DetectionOutput(
                primary_prediction=Prediction(label=mock_label, confidence=mock_conf),
                detections=detections,
                class_probabilities=probs,
                latency_ms=elapsed_ms,
            )

        loc = localize_surface_defects(image)
        raw_scores = loc.scores
        total = sum(raw_scores.values()) or 1.0
        class_probs = {k: float(v / total) for k, v in raw_scores.items()}
        top_label = loc.class_name
        top_confidence = float(class_probs[top_label])
        bbox = loc.bbox if top_label != "Good" and loc.bbox and loc.bbox[2] > loc.bbox[0] else None

        detections: List[DetectionItem] = []
        if top_label != "Good" and bbox is not None:
            detections.append(
                DetectionItem(class_name=top_label, confidence=max(top_confidence, loc.confidence), bbox=bbox)
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return DetectionOutput(
            primary_prediction=Prediction(
                label=top_label,
                confidence=max(top_confidence, loc.confidence),
                bbox=bbox,
            ),
            detections=detections,
            class_probabilities=class_probs,
            features=np.array(list(raw_scores.values()), dtype=np.float32),
            latency_ms=elapsed_ms,
        )


class BackboneDetector:
    """
    Detector implementation powered by the multi-head SharedBackbone.
    Conforms to DetectorProtocol while enriching output with severity,
    embedding, image quality, and geometry residual predictions.
    """

    def __init__(
        self,
        version: str = "2.0.0",
        name: str = "Backbone_Detector",
        classes: Optional[List[str]] = None,
        confidence_threshold: float = 0.50,
        checkpoint_path: Optional[str] = None,
        embedding_dim: int = 128,
        device: str = "cpu",
        mock_mode: bool = False,
        pretrained: bool = True,
        strict_checkpoint_check: bool = False,
    ):
        self.version = version
        self.name = name
        self.classes = classes or DEFAULT_CLASSES
        self.confidence_threshold = confidence_threshold
        self.checkpoint_path = checkpoint_path
        self.mock_mode = mock_mode

        self.backbone = SharedBackbone(
            classes=self.classes,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            device=device,
            checkpoint_path=checkpoint_path,
            mock_mode=mock_mode,
            strict_checkpoint_check=strict_checkpoint_check,
        )

        self.thresholds: Dict[str, float] = {
            "confidence_threshold": self.confidence_threshold,
            "scratch": 0.50,
            "dent": 0.55,
            "paint_defect": 0.50,
            "paint_misalignment": 0.60,
        }

    def get_model_metadata(self) -> ModelMetadata:
        """Return standardized model metadata contract."""
        return ModelMetadata(
            version=self.version,
            name=self.name,
            thresholds=self.thresholds,
        )

    def predict(
        self,
        image: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None
    ) -> DetectionOutput:
        """
        Execute forward prediction using SharedBackbone.
        """
        if self.mock_mode:
            mock_label = metadata.get("mock_label", "Good") if metadata else "Good"
            mock_conf = metadata.get("mock_confidence", 0.94) if metadata else 0.94
            mock_bbox = metadata.get("mock_bbox", [100.0, 100.0, 200.0, 200.0]) if mock_label != "Good" else None

            probs = {c: 0.05 for c in self.classes}
            probs[mock_label] = mock_conf

            detections: List[DetectionItem] = []
            if mock_bbox and mock_label != "Good":
                detections.append(DetectionItem(class_name=mock_label, confidence=mock_conf, bbox=mock_bbox))

            return DetectionOutput(
                primary_prediction=Prediction(label=mock_label, confidence=mock_conf),
                detections=detections,
                class_probabilities=probs,
                severity_level="none" if mock_label == "Good" else "medium",
                severity_score=0.0 if mock_label == "Good" else 0.5,
                embedding=np.zeros(128, dtype=np.float32),
                quality_scores={"is_acceptable_prob": 0.99, "blur_score": 100.0, "exposure_score": 0.5},
                geometry_residual=0.0,
                latency_ms=1.0,
            )

        out: BackboneOutput = self.backbone.forward(image)

        bbox = out.bbox_hint if out.top_class != "Good" else None
        detections: List[DetectionItem] = []
        if bbox:
            detections.append(
                DetectionItem(
                    class_name=out.top_class,
                    confidence=out.top_confidence,
                    bbox=bbox,
                )
            )

        return DetectionOutput(
            primary_prediction=Prediction(
                label=out.top_class,
                confidence=out.top_confidence,
                bbox=bbox,
            ),
            detections=detections,
            class_probabilities=out.defect_class_probs,
            features=out.features,
            severity_level=out.severity_level,
            severity_score=out.severity_score,
            embedding=out.embedding,
            quality_scores=out.quality_scores,
            geometry_residual=out.geometry_residual,
            latency_ms=out.latency_ms,
        )


def create_detector(
    detector_type: str = "backbone",
    version: str = "2.0.0",
    confidence_threshold: float = 0.50,
    checkpoint_path: Optional[str] = None,
    mock_mode: bool = False,
) -> DetectorProtocol:
    """Factory function to instantiate detector instances."""
    if detector_type.lower() == "baseline":
        return RGBBaselineDetector(
            version=version,
            confidence_threshold=confidence_threshold,
            checkpoint_path=checkpoint_path,
            mock_mode=mock_mode,
        )
    return BackboneDetector(
        version=version,
        confidence_threshold=confidence_threshold,
        checkpoint_path=checkpoint_path,
        mock_mode=mock_mode,
    )
