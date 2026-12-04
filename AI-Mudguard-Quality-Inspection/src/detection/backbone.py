import os
import time
import math
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
import numpy as np

from src.data.contracts import ModelMetadata, CANONICAL_CLASSES, normalize_label
from src.preprocessing.quality_gate import to_grayscale
from src.preprocessing.transforms import to_hwc_uint8, letterbox_pad, normalize_image
from src.detection.defect_localizer import localize_surface_defects

# Optional PyTorch & timm support
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

try:
    import timm
    HAS_TIMM = True
except ImportError:
    timm = None
    HAS_TIMM = False


DEFAULT_DEFECT_CLASSES = list(CANONICAL_CLASSES)
SEVERITY_LEVELS = ["none", "low", "medium", "high", "critical"]


@dataclass
class BackboneOutput:
    """Output contract for SharedBackbone containing all multi-head predictions."""
    defect_class_probs: Dict[str, float]
    top_class: str
    top_confidence: float
    severity_level: str
    severity_score: float
    quality_scores: Dict[str, float]
    embedding: np.ndarray  # (embedding_dim,) L2 normalized
    bbox_hint: Optional[List[float]] = None  # [x1, y1, x2, y2]
    geometry_residual: float = 0.0  # Estimated depth depression in mm from RGB
    features: Optional[np.ndarray] = None
    latency_ms: float = 0.0


if HAS_TORCH:
    class PyTorchMultiHeadNet(nn.Module):
        """PyTorch multi-head neural network wrapper around an EfficientNet feature extractor."""

        def __init__(
            self,
            model_name: str = "efficientnet_b0",
            pretrained: bool = True,
            embedding_dim: int = 128,
            num_classes: int = 5,
            num_severity: int = 5,
        ):
            super().__init__()
            self.feature_dim = 1280

            if HAS_TIMM:
                self.backbone = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    num_classes=0,  # return pooled features
                )
                self.feature_dim = self.backbone.num_features
            else:
                # Lightweight convolutional feature extractor fallback in pure PyTorch
                self.backbone = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(32),
                    nn.SiLU(),
                    nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(64),
                    nn.SiLU(),
                    nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(128),
                    nn.SiLU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                )
                self.feature_dim = 128

            # Head 1: Defect Classification
            self.defect_class_head = nn.Sequential(
                nn.Linear(self.feature_dim, 256),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(256, num_classes),
            )

            # Head 2: Severity Ordinal Regression
            self.severity_head = nn.Sequential(
                nn.Linear(self.feature_dim, 128),
                nn.SiLU(),
                nn.Linear(128, num_severity),
            )

            # Head 3: Image Quality
            self.quality_head = nn.Sequential(
                nn.Linear(self.feature_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 3),  # [is_acceptable_logit, blur_scalar, exposure_scalar]
            )

            # Head 4: Embedding Projection for Novelty / OOD
            self.embedding_head = nn.Sequential(
                nn.Linear(self.feature_dim, embedding_dim),
            )

            # Head 5: Defect ROI Bounding Box Hinting
            self.localization_head = nn.Sequential(
                nn.Linear(self.feature_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 4),
                nn.Sigmoid(),  # normalized coordinates [x1, y1, x2, y2]
            )

            # Head 6: Geometry Dent-Depth Residual (mm)
            self.geometry_residual_head = nn.Sequential(
                nn.Linear(self.feature_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            feats = self.backbone(x)
            if feats.ndim > 2:
                feats = torch.flatten(feats, 1)

            class_logits = self.defect_class_head(feats)
            severity_logits = self.severity_head(feats)
            quality_out = self.quality_head(feats)
            raw_emb = self.embedding_head(feats)
            emb = F.normalize(raw_emb, p=2, dim=-1)
            bbox = self.localization_head(feats)
            geo_res = self.geometry_residual_head(feats)

            return {
                "features": feats,
                "class_logits": class_logits,
                "severity_logits": severity_logits,
                "quality_out": quality_out,
                "embedding": emb,
                "bbox": bbox,
                "geometry_residual": geo_res,
            }
else:
    PyTorchMultiHeadNet = None


class SharedBackbone:
    """
    Unified Multi-Head Feature Extractor Backbone.
    Extracts features for defect classification, ordinal severity, image quality,
    128-dim novelty embedding, localization hinting, and geometry residual.
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        pretrained: bool = True,
        embedding_dim: int = 128,
        num_classes: int = 5,
        classes: Optional[List[str]] = None,
        device: str = "cpu",
        checkpoint_path: Optional[str] = None,
        mock_mode: bool = False,
        strict_checkpoint_check: bool = False,
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.embedding_dim = embedding_dim
        self.classes = classes or DEFAULT_DEFECT_CLASSES
        self.num_classes = len(self.classes)
        self.num_severity = len(SEVERITY_LEVELS)
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.mock_mode = mock_mode
        self.strict_checkpoint_check = strict_checkpoint_check
        self.temperature = 1.0
        self.is_calibrated = False

        # Cache deterministic projection matrix for high-performance NumPy fallback
        rng = np.random.RandomState(42)
        self._numpy_proj_matrix = rng.randn(10, self.embedding_dim).astype(np.float32)

        self.torch_model = None
        self.initialization_error: Optional[str] = None
        if strict_checkpoint_check and (not checkpoint_path or not os.path.isfile(checkpoint_path)):
            raise FileNotFoundError(f"Required model checkpoint is missing: {checkpoint_path}")
        if HAS_TORCH and not self.mock_mode:
            try:
                self.torch_model = PyTorchMultiHeadNet(
                    model_name=model_name,
                    pretrained=pretrained and not bool(checkpoint_path),
                    embedding_dim=embedding_dim,
                    num_classes=self.num_classes,
                    num_severity=self.num_severity,
                )
                self.torch_model.to(self.device)
                self.torch_model.eval()
                if checkpoint_path and os.path.isfile(checkpoint_path):
                    state = torch.load(checkpoint_path, map_location=self.device)
                    if strict_checkpoint_check:
                        if not isinstance(state, dict):
                            raise ValueError("Checkpoint metadata is missing.")
                        if state.get("dataset_source") != "factory_real" or state.get("promoted") is not True:
                            raise ValueError("Checkpoint is not promoted from a verified factory_real dataset.")
                        scores = state.get("per_class_f1") or {}
                        if any(not math.isfinite(float(scores.get(name, 0.0))) or not 0.75 <= float(scores.get(name, 0.0)) <= 1.0 for name in self.classes):
                            raise ValueError("Checkpoint per-class validation F1 does not meet the 0.75 promotion gate.")
                        checkpoint_ece = float(state.get("ece", 1.0))
                        if not math.isfinite(checkpoint_ece) or not 0.0 <= checkpoint_ece <= 0.10:
                            raise ValueError("Checkpoint ECE does not meet the 0.10 promotion gate.")
                        if state.get("classes") != self.classes:
                            raise ValueError("Checkpoint class order does not match the configured five-class taxonomy.")
                        if (state.get("calibration") or {}).get("method") != "temperature_scaling":
                            raise ValueError("Checkpoint has no verified temperature-scaling calibration metadata.")
                        temperature = float(state.get("temperature", 0.0))
                        if not math.isfinite(temperature) or not 0.05 <= temperature <= 20.0:
                            raise ValueError("Checkpoint calibration temperature must be finite and within [0.05, 20].")
                    self.temperature = max(0.05, float(state.get("temperature", 1.0))) if isinstance(state, dict) else 1.0
                    calibration = (state.get("calibration") or {}) if isinstance(state, dict) else {}
                    self.is_calibrated = calibration.get("method") == "temperature_scaling"
                    self.torch_model.load_state_dict(state.get("model_state_dict", state))
            except Exception as exc:
                self.torch_model = None
                self.initialization_error = str(exc)
                if strict_checkpoint_check:
                    raise
        elif strict_checkpoint_check and not HAS_TORCH:
            raise RuntimeError("PyTorch is required to load the configured mudguard checkpoint.")

    def _numpy_feature_pass(self, image: np.ndarray) -> BackboneOutput:
        """
        Deterministic NumPy multi-head engine using peak-residual localization.
        """
        img_hwc = to_hwc_uint8(image)
        img_gray = to_grayscale(img_hwc)
        loc = localize_surface_defects(image)
        raw_scores = loc.scores
        total = sum(raw_scores.values()) or 1.0
        class_probs = {k: float(v / total) for k, v in raw_scores.items()}
        top_class = loc.class_name
        top_conf = float(max(class_probs[top_class], loc.confidence))

        scratch_score = raw_scores["scratch"]
        dent_score = raw_scores["dent"]
        paint_defect_score = raw_scores["paint_defect"]
        misalignment_score = raw_scores["paint_misalignment"]
        good_score = raw_scores["good"]

        if top_class == "good":
            sev_idx = 0
            sev_score = 0.0
        else:
            sev_score = float(np.clip(top_conf * 0.9, 0.1, 1.0))
            if sev_score < 0.25:
                sev_idx = 1
            elif sev_score < 0.50:
                sev_idx = 2
            elif sev_score < 0.75:
                sev_idx = 3
            else:
                sev_idx = 4
        sev_level = SEVERITY_LEVELS[sev_idx]

        grad_x = np.abs(img_gray[:, 1:] - img_gray[:, :-1])
        blur_val = float(np.var(grad_x)) if grad_x.size else 0.0
        quality_scores = {
            "is_acceptable_prob": 1.0 if blur_val > 10.0 else 0.0,
            "blur_score": blur_val,
            "exposure_score": float(np.mean(img_gray) / 255.0),
        }

        feat_vector = np.array([
            scratch_score, dent_score, paint_defect_score, misalignment_score, good_score,
            loc.peak_residual, float(np.std(img_gray)), float(np.mean(img_gray)),
            float(np.std(img_gray)), blur_val
        ], dtype=np.float32)

        raw_emb = np.dot(feat_vector, self._numpy_proj_matrix)
        norm = np.linalg.norm(raw_emb) + 1e-8
        embedding = (raw_emb / norm).astype(np.float32)

        bbox_hint = loc.bbox if top_class != "Good" and loc.bbox and loc.bbox[2] > loc.bbox[0] else None
        geometry_residual = float(dent_score * 2.8) if dent_score > 0.3 else 0.0

        return BackboneOutput(
            defect_class_probs=class_probs,
            top_class=top_class,
            top_confidence=top_conf,
            severity_level=sev_level,
            severity_score=sev_score,
            quality_scores=quality_scores,
            embedding=embedding,
            bbox_hint=bbox_hint,
            geometry_residual=geometry_residual,
            features=feat_vector,
        )

    def forward(self, image: np.ndarray) -> BackboneOutput:
        """
        Execute forward pass across all 6 heads.
        """
        start_time = time.perf_counter()

        if self.torch_model is not None and HAS_TORCH:
            try:
                # Preprocess to tensor [1, 3, H, W]
                padded, _ = letterbox_pad(image, target_size=(640, 640))
                norm_img = normalize_image(padded, channel_first=True)
                tensor_input = torch.from_numpy(norm_img).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    out = self.torch_model(tensor_input)

                # 1. Defect classes
                class_probs_arr = F.softmax(out["class_logits"] / self.temperature, dim=-1).cpu().numpy()[0]
                class_probs = {self.classes[i]: float(class_probs_arr[i]) for i in range(min(len(self.classes), len(class_probs_arr)))}
                top_class = max(class_probs, key=class_probs.get)
                top_conf = class_probs[top_class]

                # 2. Severity
                sev_probs = F.softmax(out["severity_logits"], dim=-1).cpu().numpy()[0]
                sev_idx = int(np.argmax(sev_probs))
                sev_level = SEVERITY_LEVELS[sev_idx]
                sev_score = float(np.sum(sev_probs * np.linspace(0.0, 1.0, len(sev_probs))))

                # 3. Quality
                qual_out = out["quality_out"].cpu().numpy()[0]
                is_acc_prob = float(1.0 / (1.0 + np.exp(-qual_out[0])))
                quality_scores = {
                    "is_acceptable_prob": is_acc_prob,
                    "blur_score": float(qual_out[1]),
                    "exposure_score": float(qual_out[2]),
                }

                # 4. Embedding
                emb = out["embedding"].cpu().numpy()[0]

                # 5. Localization Bounding Box
                raw_bbox = out["bbox"].cpu().numpy()[0]
                h_orig, w_orig = image.shape[:2]
                bbox_hint = [
                    float(raw_bbox[0] * w_orig),
                    float(raw_bbox[1] * h_orig),
                    float(raw_bbox[2] * w_orig),
                    float(raw_bbox[3] * h_orig),
                ] if top_class != "Good" else None

                # 6. Geometry residual
                geo_res = float(out["geometry_residual"].cpu().numpy()[0][0])

                feats = out["features"].cpu().numpy()[0]

                elapsed = (time.perf_counter() - start_time) * 1000.0
                return BackboneOutput(
                    defect_class_probs=class_probs,
                    top_class=top_class,
                    top_confidence=top_conf,
                    severity_level=sev_level,
                    severity_score=sev_score,
                    quality_scores=quality_scores,
                    embedding=emb,
                    bbox_hint=bbox_hint,
                    geometry_residual=geo_res,
                    features=feats,
                    latency_ms=elapsed,
                )
            except Exception:
                pass  # Fall back to NumPy feature pass

        out = self._numpy_feature_pass(image)
        out.latency_ms = (time.perf_counter() - start_time) * 1000.0
        return out

    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        """Extract 128-dim normalized embedding for novelty / distance estimation."""
        out = self.forward(image)
        return out.embedding

    def export_onnx(self, output_path: str, input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640)) -> bool:
        """Export backbone PyTorch model to ONNX format."""
        if not HAS_TORCH or self.torch_model is None:
            return False
        try:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            dummy_input = torch.randn(*input_shape, device=self.device)
            torch.onnx.export(
                self.torch_model,
                dummy_input,
                output_path,
                input_names=["input_image"],
                output_names=["class_logits", "severity_logits", "quality_out", "embedding", "bbox", "geometry_residual"],
                dynamic_axes={"input_image": {0: "batch_size"}},
                opset_version=14,
            )
            return True
        except Exception:
            return False
