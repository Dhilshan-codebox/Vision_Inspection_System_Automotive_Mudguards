"""Part / object presence check so empty camera frames cannot auto-PASS."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from src.preprocessing.quality_gate import to_grayscale, compute_coverage_metric


@dataclass(frozen=True)
class ObjectPresenceResult:
    present: bool
    score: float
    coverage: float
    area_ratio: float
    bbox: Optional[Tuple[float, float, float, float]]
    reason: str


def estimate_object_presence(
    image: np.ndarray,
    min_area_ratio: float = 0.06,
    max_area_ratio: float = 0.95,
    min_coverage: float = 0.10,
    live_mode: bool = False,
) -> ObjectPresenceResult:
    """
    Estimate whether a mudguard (or similarly sized part) is in the frame.

    Still-image mode treats a well-exposed filled frame as present (fixture fill).
    Live mode additionally requires a distinct foreground blob so an empty wall
    or idle camera cannot be treated as a good part.
    """
    gray = to_grayscale(image)
    if gray.size == 0 or gray.shape[0] < 8 or gray.shape[1] < 8:
        return ObjectPresenceResult(False, 0.0, 0.0, 0.0, None, "frame_too_small")

    coverage = compute_coverage_metric(gray)
    std = float(np.std(gray))
    mean = float(np.mean(gray))

    if coverage < min_coverage:
        return ObjectPresenceResult(False, coverage, coverage, 0.0, None, "insufficient_coverage")
    if mean < 12.0 and std < 6.0:
        return ObjectPresenceResult(False, 0.0, coverage, 0.0, None, "empty_dark_frame")

    h, w = gray.shape[:2]
    small_h = max(32, h // 4)
    small_w = max(32, w // 4)
    ys = np.linspace(0, h - 1, small_h).astype(np.int32)
    xs = np.linspace(0, w - 1, small_w).astype(np.int32)
    small = gray[np.ix_(ys, xs)]

    thresh = float(np.mean(small) * 0.55 + 8.0)
    mask = small > thresh
    area_ratio = float(np.mean(mask))

    bbox = None
    if np.any(mask):
        ys_n, xs_n = np.nonzero(mask)
        scale_y = h / float(small_h)
        scale_x = w / float(small_w)
        bbox = (
            float(np.min(xs_n) * scale_x),
            float(np.min(ys_n) * scale_y),
            float((np.max(xs_n) + 1) * scale_x),
            float((np.max(ys_n) + 1) * scale_y),
        )

    present = coverage >= min_coverage and not (mean < 12.0 and std < 6.0)
    if live_mode:
        present = present and (min_area_ratio <= area_ratio <= max_area_ratio) and std >= 12.0

    score = float(np.clip(0.5 * coverage + 0.5 * min(area_ratio / 0.4, 1.0), 0.0, 1.0))
    reason = "object_present" if present else "no_distinct_part"
    return ObjectPresenceResult(present, score, coverage, area_ratio, bbox, reason)
