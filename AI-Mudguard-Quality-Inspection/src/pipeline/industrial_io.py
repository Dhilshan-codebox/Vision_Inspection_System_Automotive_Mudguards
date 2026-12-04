"""
Industrial Digital I/O and PLC Reject Gate Interface for Mudguard Quality Inspection.

Provides hardware-in-the-loop and simulated automation line signaling for:
  - PASS: Conveyor line pass strobe / green signal
  - FAIL: High-speed pneumatic reject gate solenoid actuator
  - REVIEW: Amber warning beacon and manual diversion diverter
  - HEARTBEAT: Line keep-alive pulse

Supports thread-safe execution, configurable pulse durations, structured JSONL audit logs,
and socket/simulation modes suitable for automotive plant integration.
"""

import os
import json
import time
import socket
import logging
import threading
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, Dict, Any, List, Union

from src.data.contracts import Decision

logger = logging.getLogger("mudguard.industrial_io")


class SignalType(str, Enum):
    PASS_PULSE = "PASS_PULSE"
    REJECT_ACTUATOR = "REJECT_ACTUATOR"
    REVIEW_ALARM = "REVIEW_ALARM"
    HEARTBEAT = "HEARTBEAT"
    SYSTEM_FAULT = "SYSTEM_FAULT"


class ActuatorState(str, Enum):
    IDLE = "IDLE"
    TRIGGERED = "TRIGGERED"
    RESET = "RESET"


@dataclass
class SignalEvent:
    event_id: str
    timestamp: str
    signal_type: SignalType
    decision: str
    inspection_id: str
    latency_ms: float = 0.0
    actuator_state: ActuatorState = ActuatorState.IDLE
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["signal_type"] = self.signal_type.value
        d["actuator_state"] = self.actuator_state.value
        return d


class IndustrialPLCInterface:
    """
    Industrial Digital I/O and PLC Actuator Controller.
    Thread-safe interface to communicate inspection verdicts to production line actuators.
    """

    def __init__(
        self,
        enabled: bool = True,
        simulation_mode: bool = True,
        protocol: str = "simulation",  # "simulation", "tcp_socket", "gpio_mock"
        host: Optional[str] = None,
        port: Optional[int] = None,
        pulse_duration_ms: float = 50.0,
        log_file_path: Optional[str] = "logs/industrial_io.jsonl",
        max_history: int = 500,
    ):
        self.enabled = enabled
        self.simulation_mode = simulation_mode
        self.protocol = protocol.lower()
        self.host = host
        self.port = port
        self.pulse_duration_ms = pulse_duration_ms
        self.log_file_path = log_file_path
        self.max_history = max_history

        self._lock = threading.Lock()
        self._history: List[SignalEvent] = []
        self._counters = {
            "total_signals": 0,
            "pass_pulses": 0,
            "reject_actuations": 0,
            "review_alarms": 0,
            "heartbeats": 0,
        }
        self._last_event: Optional[SignalEvent] = None

        if self.log_file_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_file_path)), exist_ok=True)

    def signal_decision(
        self,
        decision: Union[Decision, str],
        inspection_id: str,
        latency_ms: float = 0.0,
        defect_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SignalEvent:
        """
        Translates a quality decision into an automation line digital signal.
        """
        dec_val = decision.value if isinstance(decision, Decision) else str(decision).upper()

        if dec_val == Decision.FAIL.value or dec_val == "FAIL":
            return self.trigger_reject_actuator(
                inspection_id=inspection_id,
                latency_ms=latency_ms,
                reason=defect_type or "Quality threshold failure",
                metadata=metadata,
            )
        elif dec_val == Decision.PASS.value or dec_val == "PASS":
            return self.pulse_line_pass(
                inspection_id=inspection_id,
                latency_ms=latency_ms,
                metadata=metadata,
            )
        else:
            return self.pulse_review_alarm(
                inspection_id=inspection_id,
                latency_ms=latency_ms,
                reason=f"Ambiguous quality decision: {dec_val}",
                metadata=metadata,
            )

    def trigger_reject_actuator(
        self,
        inspection_id: str,
        latency_ms: float = 0.0,
        reason: str = "Defect detected",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SignalEvent:
        """
        Fires the pneumatic reject gate actuator for a defective mudguard.
        """
        event = self._create_event(
            signal_type=SignalType.REJECT_ACTUATOR,
            decision="FAIL",
            inspection_id=inspection_id,
            latency_ms=latency_ms,
            actuator_state=ActuatorState.TRIGGERED,
            details={
                "action": "ENGAGE_PNEUMATIC_REJECT_GATE",
                "pulse_duration_ms": self.pulse_duration_ms,
                "reason": reason,
                **(metadata or {}),
            },
        )
        self._dispatch_hardware_signal(event)
        with self._lock:
            self._counters["reject_actuations"] += 1
        return event

    def pulse_line_pass(
        self,
        inspection_id: str,
        latency_ms: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SignalEvent:
        """
        Pulses the conveyor line green pass digital output.
        """
        event = self._create_event(
            signal_type=SignalType.PASS_PULSE,
            decision="PASS",
            inspection_id=inspection_id,
            latency_ms=latency_ms,
            actuator_state=ActuatorState.IDLE,
            details={
                "action": "CONVEYOR_CONTINUE_STROBE",
                "pulse_duration_ms": self.pulse_duration_ms,
                **(metadata or {}),
            },
        )
        self._dispatch_hardware_signal(event)
        with self._lock:
            self._counters["pass_pulses"] += 1
        return event

    def pulse_review_alarm(
        self,
        inspection_id: str,
        latency_ms: float = 0.0,
        reason: str = "Manual review required",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SignalEvent:
        """
        Pulses amber review alarm and diverts part to quality technician buffer.
        """
        event = self._create_event(
            signal_type=SignalType.REVIEW_ALARM,
            decision="REVIEW",
            inspection_id=inspection_id,
            latency_ms=latency_ms,
            actuator_state=ActuatorState.TRIGGERED,
            details={
                "action": "ENGAGE_DIVERSION_CONVEYOR_AND_ALARM",
                "pulse_duration_ms": self.pulse_duration_ms,
                "reason": reason,
                **(metadata or {}),
            },
        )
        self._dispatch_hardware_signal(event)
        with self._lock:
            self._counters["review_alarms"] += 1
        return event

    def heartbeat(self) -> SignalEvent:
        """
        Line keep-alive heartbeat pulse.
        """
        event = self._create_event(
            signal_type=SignalType.HEARTBEAT,
            decision="NONE",
            inspection_id="HEARTBEAT",
            latency_ms=0.0,
            actuator_state=ActuatorState.IDLE,
            details={"action": "WATCHDOG_HEARTBEAT"},
        )
        self._dispatch_hardware_signal(event)
        with self._lock:
            self._counters["heartbeats"] += 1
        return event

    def get_status(self) -> Dict[str, Any]:
        """Returns the current operating status and counters of the PLC interface."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "simulation_mode": self.simulation_mode,
                "protocol": self.protocol,
                "pulse_duration_ms": self.pulse_duration_ms,
                "counters": dict(self._counters),
                "last_event": self._last_event.to_dict() if self._last_event else None,
                "history_length": len(self._history),
            }

    def get_signal_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Returns the recent history of emitted digital I/O events."""
        with self._lock:
            return [e.to_dict() for e in self._history[-limit:]]

    def reset_counters(self) -> None:
        """Resets the internal diagnostic counters."""
        with self._lock:
            for k in self._counters:
                self._counters[k] = 0
            self._history.clear()
            self._last_event = None

    def _create_event(
        self,
        signal_type: SignalType,
        decision: str,
        inspection_id: str,
        latency_ms: float,
        actuator_state: ActuatorState,
        details: Dict[str, Any],
    ) -> SignalEvent:
        event = SignalEvent(
            event_id=f"evt_{int(time.time() * 1000)}_{len(self._history)}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            signal_type=signal_type,
            decision=decision,
            inspection_id=inspection_id,
            latency_ms=round(latency_ms, 2),
            actuator_state=actuator_state,
            details=details,
        )
        with self._lock:
            self._counters["total_signals"] += 1
            self._history.append(event)
            if len(self._history) > self.max_history:
                self._history.pop(0)
            self._last_event = event

        self._log_to_file(event)
        return event

    def _dispatch_hardware_signal(self, event: SignalEvent) -> None:
        if not self.enabled:
            return

        if self.protocol == "tcp_socket" and self.host and self.port and not self.simulation_mode:
            try:
                msg = json.dumps(event.to_dict()) + "\n"
                with socket.create_connection((self.host, self.port), timeout=0.2) as sock:
                    sock.sendall(msg.encode("utf-8"))
            except Exception as e:
                logger.warning("Failed sending PLC signal over TCP socket %s:%s: %s", self.host, self.port, e)
        else:
            # Simulation / Mock mode
            logger.debug(
                "PLC Signal Dispatched [%s]: Decision=%s, Inspection=%s, Actuator=%s",
                event.signal_type.value,
                event.decision,
                event.inspection_id,
                event.actuator_state.value,
            )

    def _log_to_file(self, event: SignalEvent) -> None:
        if not self.log_file_path:
            return
        try:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event.to_dict()) + "\n")
        except Exception as e:
            logger.debug("Failed to write industrial I/O audit log: %s", e)
