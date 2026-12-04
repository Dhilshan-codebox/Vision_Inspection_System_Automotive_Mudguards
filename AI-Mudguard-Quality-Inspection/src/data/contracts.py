"""
Core Data Contracts and Pydantic Schemas for AI Mudguard Quality Inspection.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ValidationInfo, field_validator


CANONICAL_CLASSES: List[str] = [
    "dent",
    "good",
    "paint_defect",
    "paint_misalignment",
    "scratch",
]

DEFECT_CLASSES: List[str] = [
    "dent",
    "paint_defect",
    "paint_misalignment",
    "scratch",
]

CAMERA_VIEWS: List[str] = ["side", "front", "top"]


def normalize_label(label: str) -> str:
    """Normalize class labels to canonical snake_case."""
    cleaned = label.strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned


class Decision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"
    RECAPTURE = "RECAPTURE"
    REQUEST_RECAPTURE = "REQUEST_RECAPTURE"


class SeverityLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EvidenceStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    SKIPPED = "SKIPPED"
    CONTRADICTORY = "CONTRADICTORY"
    INCONCLUSIVE = "INCONCLUSIVE"


class QualityAction(str, Enum):
    ACCEPT = "ACCEPT"
    PROCEED_TO_INFERENCE = "ACCEPT"
    FLAG_FOR_REVIEW = "FLAG_FOR_REVIEW"
    REQUEST_RECAPTURE = "REQUEST_RECAPTURE"
    REJECT = "REJECT"


class ImageRecord(BaseModel):
    image_id: str
    file_path: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    camera_id: str = "cam_main"
    part_id: Optional[str] = None
    view_id: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = 3


class Evidence(BaseModel):
    perspective: str
    status: EvidenceStatus = EvidenceStatus.AVAILABLE
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    region: Optional[List[float]] = None  # [x1, y1, x2, y2]
    reference: Optional[str] = None
    runtime_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    reasoning: Optional[str] = None

    @field_validator("score", "confidence")
    @classmethod
    def validate_probabilities(cls, v: Optional[float], info: ValidationInfo) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"{info.field_name} must be between 0.0 and 1.0")
        return v


class Prediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Optional[List[float]] = None
    severity: Optional[SeverityLevel] = None


class ModelMetadata(BaseModel):
    version: str
    name: str
    thresholds: Dict[str, float] = Field(default_factory=dict)
    trained_at: Optional[str] = None
    source_repository: Optional[str] = None
    role: Optional[str] = None
    supported_classes: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    is_calibrated: bool = False


class ImageQualityAssessment(BaseModel):
    is_acceptable: bool
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)
    action: QualityAction = QualityAction.ACCEPT
    recommended_action: Optional[QualityAction] = None
    blur_score: float = 0.0
    is_blurry: bool = False
    exposure_score: float = 0.0
    saturation_score: float = 0.0
    is_overexposed: bool = False
    is_underexposed: bool = False
    coverage_score: float = 1.0
    has_missing_region: bool = False
    reasons: List[str] = Field(default_factory=list)
    metrics: Dict[str, float] = Field(default_factory=dict)


class InspectionResult(BaseModel):
    inspection_id: str
    decision: Decision
    image_record: ImageRecord
    evidence: List[Evidence] = Field(default_factory=list)
    primary_prediction: Optional[Prediction] = None
    prediction: Optional[Prediction] = None
    severity: SeverityLevel = SeverityLevel.NONE
    model_metadata: Optional[ModelMetadata] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ManifestRecord(BaseModel):
    path: str
    label: str
    split: str = "train"
    part_id: Optional[str] = None
    view_id: Optional[str] = None
    severity: SeverityLevel = SeverityLevel.NONE
    image_hash: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = 3
    is_valid: bool = True


class DatasetManifest(BaseModel):
    dataset_name: str = "mudguard_dataset"
    version: str = "1.0.0"
    records: List[ManifestRecord] = Field(default_factory=list)
    total_images: int = 0
    classes_found: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuditFinding(BaseModel):
    category: str
    severity: str = "WARNING"
    message: str
    affected_files: List[str] = Field(default_factory=list)


class DatasetAuditReport(BaseModel):
    dataset_root: str
    total_images: int = 0
    valid_images: int = 0
    corrupted_images: int = 0
    duplicate_images: int = 0
    split_leakage_count: int = 0
    part_leakage_count: int = 0
    class_counts: Dict[str, int] = Field(default_factory=dict)
    split_counts: Dict[str, int] = Field(default_factory=dict)
    dimension_stats: Dict[str, Any] = Field(default_factory=dict)
    findings: List[AuditFinding] = Field(default_factory=list)
    passed_quality_gate: bool = True


class BBoxAnnotation(BaseModel):
    """Unified bounding-box defect annotation."""
    category: str
    bbox: List[float] = Field(..., min_length=4, max_length=4)  # [x, y, w, h]
    area: float = Field(ge=0.0)
    iscrowd: int = 0

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str) -> str:
        norm = normalize_label(v)
        if norm not in DEFECT_CLASSES:
            raise ValueError(f"Annotation category '{v}' must be one of {DEFECT_CLASSES}")
        return norm


class UnifiedSample(BaseModel):
    """Single source-of-truth image sample uniting classification and detection."""
    image_id: int
    file_name: str
    part_id: str
    view: str
    label: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    annotations: List[BBoxAnnotation] = Field(default_factory=list)

    @field_validator("label")
    @classmethod
    def validate_label(cls, v: str) -> str:
        norm = normalize_label(v)
        if norm not in CANONICAL_CLASSES:
            raise ValueError(f"Sample label '{v}' must be one of {CANONICAL_CLASSES}")
        return norm

    @field_validator("view")
    @classmethod
    def validate_view(cls, v: str) -> str:
        v_norm = v.strip().lower().removeprefix("cam_").removeprefix("view_")
        if v_norm not in CAMERA_VIEWS:
            raise ValueError(f"Camera view '{v}' must be one of {CAMERA_VIEWS}")
        return v_norm


class UnifiedSplitManifest(BaseModel):
    """Schema-validated split manifest (annotations/train.json, val.json, test.json)."""
    version: str = "2.0.0"
    split: str
    dataset_source: Optional[str] = None
    classes: List[str] = Field(default_factory=lambda: list(CANONICAL_CLASSES))
    samples: List[UnifiedSample] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
