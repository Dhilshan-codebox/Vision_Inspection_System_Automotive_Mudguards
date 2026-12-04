"""Unified protocol and ABC definitions across detection, perspectives, and anomaly modules."""

from src.anomaly.anomaly_protocol import AnomalyDetectorProtocol
from src.detection.detector_protocol import DetectorProtocol
from src.perspectives.base import PerspectiveInterface

__all__ = [
    "DetectorProtocol",
    "PerspectiveInterface",
    "AnomalyDetectorProtocol",
]

