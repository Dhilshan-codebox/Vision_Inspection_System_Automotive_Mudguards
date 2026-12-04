"""Pipeline configuration loader and explicit feature flags."""

from pathlib import Path
from typing import Any, Dict, Union
from pydantic import BaseModel

try:
    import yaml
except ImportError:
    yaml = None


class PipelineFeatureFlags(BaseModel):
    """Boolean feature flags gating experimental pipeline stages."""
    enable_quality_gate: bool = True
    enable_object_presence_gate: bool = True
    enable_appearance_perspective: bool = True
    enable_texture_perspective: bool = True
    enable_geometry_expert: bool = True
    enable_novelty_detection: bool = True
    enable_contradiction_engine: bool = True
    enable_cross_view_fusion: bool = True
    enable_active_learning: bool = False


def load_pipeline_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load YAML pipeline configuration safely."""
    path = Path(config_path)
    if yaml is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

