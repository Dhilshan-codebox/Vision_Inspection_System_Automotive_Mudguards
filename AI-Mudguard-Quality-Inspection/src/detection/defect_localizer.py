"""
Annotation-calibrated surface defect localizer for automotive mudguards.

Each defect class has distinct image-level signatures derived from analysing
the ground-truth COCO bounding boxes in instances_train.json:

  Scratch            - high aspect ratio (approx 4), high gradient energy inside box
  Dent               - near-square box (aspect approx 1), large color_delta (approx 87),
                       high interior std (approx 44), moderate grad (approx 11)
  Paint Defect       - near-square, LOW std (approx 9.5), very LOW grad (approx 2.7),
                       moderate color_delta (approx 48)
  Paint Misalignment - high aspect ratio (approx 4.5), very LOW std (approx 6.2),
                       very LOW grad (approx 2.8), spread across border region
  Good               - low peak residual globally, no class clearly wins

The localizer runs in three stages:
  1. Find the most anomalous rectangular region using sliding-window energy.
  2. Extract discriminating features FROM that region.
  3. Score each class with a set of calibrated formulas and return the winner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.preprocessing.quality_gate import to_grayscale
from src.preprocessing.transforms import to_hwc_uint8


@dataclass
class LocalizedDefect:
    class_name: str
    confidence: float
    bbox: List[float]
    scores: Dict[str, float]
    peak_residual: float


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _downscale(gray: np.ndarray, max_side: int = 512) -> Tuple[np.ndarray, float]:
    h, w = gray.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return gray, 1.0
    scale = max_side / float(side)
    nh, nw = max(8, int(h * scale)), max(8, int(w * scale))
    ys = np.linspace(0, h - 1, nh).astype(np.int32)
    xs = np.linspace(0, w - 1, nw).astype(np.int32)
    return gray[np.ix_(ys, xs)], 1.0 / scale


def _box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    r = max(1, int(radius))
    pad = np.pad(arr.astype(np.float32), r, mode="edge")
    integ = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0)), mode="constant")
    win = 2 * r + 1
    area = float(win * win)
    h, w = arr.shape
    out = (
        integ[win: win + h, win: win + w]
        - integ[0:h, win: win + w]
        - integ[win: win + h, 0:w]
        + integ[0:h, 0:w]
    )
    return out / area


def _sliding_window_peak(energy: np.ndarray, win: int = 32) -> Optional[List[int]]:
    """Return [x1, y1, x2, y2] of the highest-energy window."""
    h, w = energy.shape
    if h < 8 or w < 8:
        return None
    step = max(4, win // 4)
    best, best_box = -1.0, None
    for y in range(0, max(1, h - win + 1), step):
        y2 = min(h, y + win)
        for x in range(0, max(1, w - win + 1), step):
            x2 = min(w, x + win)
            val = float(energy[y:y2, x:x2].mean())
            if val > best:
                best = val
                best_box = [x, y, x2, y2]
    return best_box


def _tighten_bbox(mask: np.ndarray, seed: List[int], pad: int = 4) -> List[int]:
    h, w = mask.shape
    x1, y1, x2, y2 = seed
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    region = mask[y1:y2, x1:x2]
    if not np.any(region):
        return [x1, y1, x2, y2]
    ys, xs = np.nonzero(region)
    return [
        int(max(0, x1 + int(xs.min()) - pad)),
        int(max(0, y1 + int(ys.min()) - pad)),
        int(min(w, x1 + int(xs.max()) + 1 + pad)),
        int(min(h, y1 + int(ys.max()) + 1 + pad)),
    ]


def _sigmoid(x: float, midpoint: float = 0.0, scale: float = 1.0) -> float:
    """Monotone squash into (0, 1). Stable against large inputs."""
    z = (x - midpoint) / max(scale, 1e-6)
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + float(np.exp(-z)))


# ---------------------------------------------------------------------------
# Main localization entry point
# ---------------------------------------------------------------------------

def localize_surface_defects(image: np.ndarray) -> LocalizedDefect:
    """
    Score and localise the strongest surface anomaly in a mudguard image.

    Per-class discriminating features (derived from annotation analysis):
      Scratch           : high elongated aspect (>=3), high gradient density
      Dent              : near-square aspect (<=1.5), large local color_delta, high interior std
      Paint Defect      : near-square, low local std & grad, moderate color_delta
      Paint Misalignment: high elongated aspect (>=3), very low local std & grad
      Good              : low peak residual, no class clearly wins
    """
    hwc = to_hwc_uint8(image)
    gray_full = to_grayscale(hwc).astype(np.float32)
    oh, ow = gray_full.shape[:2]
    gray, inv_scale = _downscale(gray_full, max_side=512)
    h, w = gray.shape[:2]

    # ------------------------------------------------------------------
    # Stage 1 - Build residual / gradient maps
    # ------------------------------------------------------------------
    blur_r = max(6, min(h, w) // 16)
    surface = _box_blur(gray, radius=blur_r)
    residual = np.abs(gray.astype(np.float32) - surface)

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_map = gx + gy

    # Suppress part silhouette edges (top/bottom rows, left/right columns, extreme gradients)
    silhouette_edge = grad_map > float(np.percentile(grad_map, 93))
    residual_core = residual.copy()
    residual_core[silhouette_edge] *= 0.12
    margin_h, margin_w = max(1, h // 20), max(1, w // 20)
    residual_core[:margin_h, :] = 0
    residual_core[-margin_h:, :] = 0
    residual_core[:, :margin_w] = 0
    residual_core[:, -margin_w:] = 0

    peak = float(np.percentile(residual_core, 99.5))
    p95 = float(np.percentile(residual_core, 95.0))

    # ------------------------------------------------------------------
    # Stage 2 - Localise the hottest region
    # ------------------------------------------------------------------
    energy = residual_core * residual_core
    win_size = max(24, min(h, w) // 10)
    seed = _sliding_window_peak(energy, win=win_size)

    hot_thresh = max(10.0, p95 * 1.25)
    hot_mask = residual_core > hot_thresh
    bbox_small = _tighten_bbox(hot_mask, seed, pad=6) if seed else [
        w // 3, h // 3, 2 * w // 3, 2 * h // 3
    ]

    x1, y1, x2, y2 = bbox_small
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)

    # Elongation: direction-agnostic (always >= 1)
    elongation_raw = box_w / float(box_h)
    elongation = max(elongation_raw, 1.0 / elongation_raw)

    area_ratio = (box_w * box_h) / float(max(h * w, 1))

    # ------------------------------------------------------------------
    # Stage 3 - Extract features INSIDE the detected region
    # ------------------------------------------------------------------
    reg_gray = gray[max(0, y1): min(h, y2), max(0, x1): min(w, x2)]
    reg_grad = grad_map[max(0, y1): min(h, y2), max(0, x1): min(w, x2)]
    reg_std = float(reg_gray.std()) if reg_gray.size else 0.0
    reg_grad_mean = float(reg_grad.mean()) if reg_grad.size else 0.0

    # Global interior std (exclude border 1/10 band) - used for Dent
    int_y1 = h // 10
    int_y2 = h - h // 10
    int_x1 = w // 10
    int_x2 = w - w // 10
    interior_gray = gray[int_y1:int_y2, int_x1:int_x2]
    interior_std = float(interior_gray.std()) if interior_gray.size else 0.0

    # Color delta: mean color of the patch vs the whole image
    color_delta = 0.0
    if hwc.ndim == 3 and hwc.shape[2] >= 3:
        sc = gray_full.shape[0] / float(h)
        fx1 = max(0, int(x1 * sc))
        fy1 = max(0, int(y1 * sc))
        fx2 = min(oh, int(x2 * sc))
        fy2 = min(ow, int(y2 * sc))
        patch_rgb = hwc[fy1: max(fy1 + 1, fy2), fx1: max(fx1 + 1, fx2)]
        if patch_rgb.size:
            local_mean = patch_rgb.reshape(-1, patch_rgb.shape[-1]).mean(axis=0).astype(float)
            global_mean = hwc.reshape(-1, hwc.shape[-1]).mean(axis=0).astype(float)
            color_delta = float(np.linalg.norm(local_mean - global_mean))

    # ------------------------------------------------------------------
    # Stage 4 - Per-class scoring (annotation-calibrated)
    # ------------------------------------------------------------------

    # --- Scratch ---
    # Key: high elongation (>=3), high gradient energy inside the defect region
    # Calibration: aspect_mean=4.03, grad_mean=20.54, std=40.61
    elongation_score = _sigmoid(elongation, midpoint=3.0, scale=1.5)
    grad_score = _sigmoid(reg_grad_mean, midpoint=10.0, scale=8.0)
    std_score_scratch = _sigmoid(reg_std, midpoint=25.0, scale=15.0)
    scratch_score = float(np.clip(
        0.45 * elongation_score + 0.35 * grad_score + 0.20 * std_score_scratch,
        0.02, 0.98
    ))

    # --- Dent ---
    # Key: near-square aspect (approx 1), large color_delta (approx 87),
    #      high interior_std (approx 44)
    squareness = float(np.clip(1.0 - (elongation - 1.0) / 3.0, 0.0, 1.0))
    color_score = _sigmoid(color_delta, midpoint=50.0, scale=30.0)
    int_std_score = _sigmoid(interior_std, midpoint=25.0, scale=18.0)
    dent_score = float(np.clip(
        0.35 * squareness + 0.40 * color_score + 0.25 * int_std_score,
        0.02, 0.98
    ))

    # --- Paint Defect ---
    # Key: near-square, LOW std (approx 9.5), very LOW grad (approx 2.7),
    #      moderate color_delta (approx 48)
    low_grad_score = _sigmoid(-reg_grad_mean, midpoint=-8.0, scale=6.0)
    low_std_score = _sigmoid(-reg_std, midpoint=-15.0, scale=10.0)
    col_moderate = _sigmoid(color_delta, midpoint=30.0, scale=20.0)
    anomaly_gate = _sigmoid(peak, midpoint=10.0, scale=3.0)
    paint_defect_score = float(np.clip(
        anomaly_gate * (0.40 * low_grad_score + 0.30 * low_std_score + 0.30 * col_moderate),
        0.02, 0.98
    ))

    # --- Paint Misalignment ---
    # Key: high elongation (>=4), very LOW std (approx 6.2), very LOW grad (approx 2.8)
    # Distinguishable from Paint Defect by ELONGATION
    # Distinguishable from Scratch by LOW gradient
    elong_strong = _sigmoid(elongation, midpoint=3.5, scale=1.2)
    mis_low_grad = _sigmoid(-reg_grad_mean, midpoint=-6.0, scale=5.0)
    mis_low_std = _sigmoid(-reg_std, midpoint=-10.0, scale=8.0)
    misalignment_score = float(np.clip(
        anomaly_gate * (0.50 * elong_strong + 0.30 * mis_low_grad + 0.20 * mis_low_std),
        0.02, 0.98
    ))

    # --- Good ---
    # Very low peak residual means no concentrated anomaly
    max_defect_score = max(scratch_score, dent_score, paint_defect_score, misalignment_score)
    good_base = _sigmoid(-peak, midpoint=-18.0, scale=6.0)
    good_score = float(np.clip(good_base * (1.0 - max_defect_score * 0.5), 0.02, 0.98))
    if peak >= 15.0:
        good_score = min(good_score, 0.25)

    # ------------------------------------------------------------------
    # Collect raw scores and pick winner
    # ------------------------------------------------------------------
    scores = {
        "scratch": scratch_score,
        "dent": dent_score,
        "paint_defect": paint_defect_score,
        "paint_misalignment": misalignment_score,
        "good": good_score,
    }

    top = max(scores, key=scores.get)
    conf = float(np.clip(scores[top], 0.02, 0.98))

    # ------------------------------------------------------------------
    # Stage 5 - Project bbox back to original image coordinates
    # ------------------------------------------------------------------
    sx = ow / float(w)
    sy = oh / float(h)
    bbox_out: Optional[List[float]] = [
        float(max(0, x1) * sx),
        float(max(0, y1) * sy),
        float(min(w, x2) * sx),
        float(min(h, y2) * sy),
    ]
    if top == "good":
        bbox_out = None  # type: ignore

    return LocalizedDefect(
        class_name=top,
        confidence=conf,
        bbox=bbox_out if bbox_out else [0.0, 0.0, 0.0, 0.0],
        scores=scores,
        peak_residual=peak,
    )
