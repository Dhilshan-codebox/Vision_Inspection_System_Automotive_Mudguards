"""Live camera station: capture, motion gate, JPEG preview, inspect-on-trigger."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from src.pipeline.motion_sensor import MotionSensor, MotionEvent
from src.preprocessing.transforms import to_hwc_uint8

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


def _cv2():
    global cv2, HAS_CV2
    if HAS_CV2 and cv2 is not None:
        return cv2
    try:
        import cv2 as _cv2
        cv2 = _cv2
        HAS_CV2 = True
        return cv2
    except ImportError:
        HAS_CV2 = False
        return None


InspectFn = Callable[..., Dict[str, Any]]


class LiveCaptureStation:
    """
    Background camera loop. Full ML inspection runs only on motion (or force),
    with cooldown, max FPS, and a cached last result.
    """

    def __init__(
        self,
        inspect_fn: InspectFn,
        source: Union[int, str] = 0,
        motion_sensor: Optional[MotionSensor] = None,
        jpeg_quality: int = 80,
        preview_max_side: int = 640,
        target_fps: float = 12.0,
        camera_id: str = "cam_live",
        auto_inspect: bool = True,
    ):
        self.inspect_fn = inspect_fn
        self.source = source
        self.motion_sensor = motion_sensor or MotionSensor()
        self.jpeg_quality = jpeg_quality
        self.preview_max_side = preview_max_side
        self.target_fps = target_fps
        self.camera_id = camera_id
        self.auto_inspect = auto_inspect

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap = None
        self._running = False
        self._error: Optional[str] = None
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_motion: Optional[MotionEvent] = None
        self._latest_result: Optional[Dict[str, Any]] = None
        self._inspect_busy = False
        self._frames = 0
        self._inspections = 0

    def configure(
        self,
        source: Optional[Union[int, str]] = None,
        camera_id: Optional[str] = None,
        auto_inspect: Optional[bool] = None,
        cooldown_s: Optional[float] = None,
        min_change_ratio: Optional[float] = None,
    ) -> None:
        if source is not None:
            self.source = int(source) if str(source).isdigit() else source
        if camera_id is not None:
            self.camera_id = camera_id
        if auto_inspect is not None:
            self.auto_inspect = auto_inspect
        if cooldown_s is not None:
            self.motion_sensor.cooldown_s = float(cooldown_s)
        if min_change_ratio is not None:
            self.motion_sensor.min_change_ratio = float(min_change_ratio)

    def start(self) -> Dict[str, Any]:
        if self._running:
            return self.status()
        opencv = _cv2()
        if opencv is None:
            self._error = "OpenCV is not installed; cannot open camera"
            return self.status()

        cap = opencv.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            self._error = f"Unable to open camera source {self.source!r}"
            return self.status()

        opencv = _cv2()
        if opencv is not None:
            cap.set(opencv.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._error = None
        self._stop.clear()
        self.motion_sensor.reset()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="live-capture", daemon=True)
        self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        return self.status()

    def ingest_frame(self, frame: np.ndarray, force: bool = False) -> MotionEvent:
        """Test / simulation path: push a BGR or RGB frame without a device."""
        bgr = self._as_bgr(frame)
        return self._handle_frame(bgr, force=force)

    def trigger_external_motion(self) -> None:
        self.motion_sensor.external_trigger()

    def inspect_latest(self, force: bool = True) -> Optional[Dict[str, Any]]:
        with self._lock:
            frame = None if self._latest_bgr is None else self._latest_bgr.copy()
        if frame is None:
            return None
        event = self.motion_sensor.update(frame, force=force)
        if event.triggered_inspect or force:
            self._run_inspect(frame, event)
        with self._lock:
            return self._latest_result

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def status(self) -> Dict[str, Any]:
        with self._lock:
            motion = self._latest_motion
            result = self._latest_result
            return {
                "running": self._running,
                "source": self.source,
                "camera_id": self.camera_id,
                "auto_inspect": self.auto_inspect,
                "error": self._error,
                "frames": self._frames,
                "inspections": self._inspections,
                "inspect_busy": self._inspect_busy,
                "has_frame": self._latest_bgr is not None,
                "motion": bool(motion.motion) if motion else False,
                "motion_score": float(motion.score) if motion else 0.0,
                "motion_source": motion.source if motion else None,
                "last_decision": (result or {}).get("decision"),
                "last_inspection_id": (result or {}).get("inspection_id"),
                "last_result": result,
            }

    def _loop(self) -> None:
        interval = 1.0 / max(self.target_fps, 1.0)
        while not self._stop.is_set():
            t0 = time.perf_counter()
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if ok and frame is not None:
                self._handle_frame(frame, force=False)
            else:
                self._error = "camera_read_failed"
                time.sleep(0.05)
            elapsed = time.perf_counter() - t0
            remaining = interval - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def _handle_frame(self, bgr: np.ndarray, force: bool) -> MotionEvent:
        preview = self._downscale(bgr, self.preview_max_side)
        jpeg = self._encode_jpeg(preview)
        event = self.motion_sensor.update(preview, force=force)
        with self._lock:
            self._latest_bgr = preview
            self._latest_jpeg = jpeg
            self._latest_motion = event
            self._frames += 1
            busy = self._inspect_busy

        should_inspect = self.auto_inspect and event.triggered_inspect and not busy
        if should_inspect or (force and not busy):
            worker = threading.Thread(
                target=self._run_inspect,
                args=(preview.copy(), event),
                name="live-inspect",
                daemon=True,
            )
            worker.start()
        return event

    def _run_inspect(self, bgr: np.ndarray, event: MotionEvent) -> None:
        with self._lock:
            if self._inspect_busy:
                return
            self._inspect_busy = True
        try:
            rgb = bgr[:, :, ::-1].copy() if bgr.ndim == 3 and bgr.shape[2] == 3 else bgr
            result = self.inspect_fn(
                rgb,
                camera_id=self.camera_id,
                part_id="live_line",
                live_mode=True,
                metadata={
                    "live_mode": True,
                    "fast_mode": True,
                    "motion_score": event.score,
                    "motion_source": event.source,
                },
            )
            with self._lock:
                self._latest_result = result
                self._inspections += 1
        except Exception as exc:
            with self._lock:
                self._error = f"inspect_failed: {exc}"
        finally:
            with self._lock:
                self._inspect_busy = False

    @staticmethod
    def _as_bgr(frame: np.ndarray) -> np.ndarray:
        img = to_hwc_uint8(frame)
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        return img

    @staticmethod
    def _downscale(frame: np.ndarray, max_side: int) -> np.ndarray:
        h, w = frame.shape[:2]
        side = max(h, w)
        if side <= max_side:
            return frame
        scale = max_side / float(side)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        if HAS_CV2:
            opencv = _cv2()
            if opencv is not None:
                return opencv.resize(frame, (nw, nh), interpolation=opencv.INTER_AREA)
        ys = np.linspace(0, h - 1, nh).astype(np.int32)
        xs = np.linspace(0, w - 1, nw).astype(np.int32)
        return frame[np.ix_(ys, xs)]

    def _encode_jpeg(self, frame: np.ndarray) -> Optional[bytes]:
        if HAS_CV2:
            opencv = _cv2()
            if opencv is not None:
                ok, buf = opencv.imencode(".jpg", frame, [int(opencv.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok:
                    return buf.tobytes()
        try:
            from PIL import Image
            import io
            rgb = frame[:, :, ::-1] if frame.ndim == 3 else frame
            bio = io.BytesIO()
            Image.fromarray(rgb).save(bio, format="JPEG", quality=self.jpeg_quality)
            return bio.getvalue()
        except Exception:
            return None
