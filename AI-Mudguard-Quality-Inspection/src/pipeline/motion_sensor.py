"""Software motion sensor with optional external hardware trigger."""

from dataclasses import dataclass
from typing import Optional
import time
import numpy as np

from src.preprocessing.quality_gate import to_grayscale


@dataclass
class MotionEvent:
    motion: bool
    score: float
    triggered_inspect: bool
    source: str
    timestamp: float


class MotionSensor:
    """
    Frame-difference motion detector with debounce/cooldown.

    An external PIR / inductive / PLC pulse can call `external_trigger()` so the
    next update (or immediate inspect request) fires an inspection.
    """

    def __init__(
        self,
        threshold: float = 12.0,
        min_change_ratio: float = 0.012,
        cooldown_s: float = 1.5,
        warmup_frames: int = 5,
        downscale: int = 160,
    ):
        self.threshold = threshold
        self.min_change_ratio = min_change_ratio
        self.cooldown_s = cooldown_s
        self.warmup_frames = warmup_frames
        self.downscale = downscale
        self._prev: Optional[np.ndarray] = None
        self._frames_seen = 0
        self._last_trigger_ts = 0.0
        self._external_pending = False
        self._last_score = 0.0
        self._last_motion = False

    def reset(self) -> None:
        self._prev = None
        self._frames_seen = 0
        self._external_pending = False
        self._last_score = 0.0
        self._last_motion = False

    def external_trigger(self) -> None:
        """Hardware motion pin / HTTP webhook / GPIO pulse."""
        self._external_pending = True

    def update(self, frame: np.ndarray, force: bool = False) -> MotionEvent:
        now = time.monotonic()
        gray = to_grayscale(frame)
        h, w = gray.shape[:2]
        scale = self.downscale / float(max(h, w, 1))
        if scale < 1.0:
            new_h = max(16, int(h * scale))
            new_w = max(16, int(w * scale))
            ys = np.linspace(0, h - 1, new_h).astype(np.int32)
            xs = np.linspace(0, w - 1, new_w).astype(np.int32)
            small = gray[np.ix_(ys, xs)]
        else:
            small = gray

        self._frames_seen += 1
        source = "camera_diff"
        motion = False
        score = 0.0

        if self._prev is not None and self._prev.shape == small.shape:
            delta = np.abs(small.astype(np.float32) - self._prev.astype(np.float32))
            changed = delta > self.threshold
            score = float(np.mean(changed))
            motion = score >= self.min_change_ratio

        self._prev = small
        self._last_score = score
        self._last_motion = motion

        if self._frames_seen <= self.warmup_frames and not force and not self._external_pending:
            return MotionEvent(False, score, False, source, now)

        if self._external_pending:
            motion = True
            source = "external_sensor"
            self._external_pending = False

        if force:
            self._last_trigger_ts = now
            return MotionEvent(True, score, True, "force", now)

        cooled_down = (now - self._last_trigger_ts) >= self.cooldown_s
        triggered = bool(motion and cooled_down)
        if triggered:
            self._last_trigger_ts = now

        return MotionEvent(motion=motion, score=score, triggered_inspect=triggered, source=source, timestamp=now)

    @property
    def last_score(self) -> float:
        return self._last_score

    @property
    def last_motion(self) -> bool:
        return self._last_motion
