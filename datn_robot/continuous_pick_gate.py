"""State gate for continuous DATN V2 pick execution.

Pure Python only:
- no ROS
- no MoveIt
- no robot control

Execution state:
    READY -> BUSY -> WAIT_CLEAR -> READY

After a successful physical pick, the runtime requires an INVALID target
observation before another VALID target may be accepted.  This prevents
queued/stale vision frames from immediately triggering a second pick.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any


class PickRuntimeState(str, Enum):
    READY = "READY"
    BUSY = "BUSY"
    WAIT_CLEAR = "WAIT_CLEAR"
    FAULT = "FAULT"


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    state: PickRuntimeState
    reason: str
    target_key: tuple[int, float | None] | None = None


class ContinuousPickGate:
    def __init__(self, recent_size: int = 64) -> None:
        if int(recent_size) < 1:
            raise ValueError("recent_size must be >= 1")

        self.state = PickRuntimeState.READY
        self._active_key = None
        self._recent = deque(maxlen=int(recent_size))

    @staticmethod
    def _is_valid_target(payload: Any) -> bool:
        return (
            isinstance(payload, dict)
            and payload.get("ok") is True
            and payload.get("state") == "VALID"
        )

    @staticmethod
    def _target_key(
        payload: dict[str, Any],
    ) -> tuple[int, float | None] | None:
        seq_raw = payload.get("source_rgb_seq")

        if seq_raw is None:
            return None

        try:
            seq = int(seq_raw)
        except Exception:
            return None

        stamp_raw = payload.get("source_rgb_stamp_s")

        if stamp_raw is None:
            return (seq, None)

        try:
            stamp = float(stamp_raw)
        except Exception:
            return None

        if not math.isfinite(stamp):
            return None

        # Stamp makes the key tolerant of an upstream rgb_seq restart.
        return (seq, stamp)

    def observe(self, payload: Any) -> GateResult:
        valid = self._is_valid_target(payload)

        if self.state == PickRuntimeState.FAULT:
            return GateResult(
                accepted=False,
                state=self.state,
                reason="FAULT_LATCHED",
            )

        if self.state == PickRuntimeState.WAIT_CLEAR:
            if not valid:
                self.state = PickRuntimeState.READY
                return GateResult(
                    accepted=False,
                    state=self.state,
                    reason="REARMED_AFTER_CLEAR",
                )

            return GateResult(
                accepted=False,
                state=self.state,
                reason="WAITING_FOR_TARGET_CLEAR",
            )

        if self.state == PickRuntimeState.BUSY:
            return GateResult(
                accepted=False,
                state=self.state,
                reason="BUSY",
            )

        if not valid:
            return GateResult(
                accepted=False,
                state=self.state,
                reason="TARGET_INVALID",
            )

        key = self._target_key(payload)

        if key is None:
            return GateResult(
                accepted=False,
                state=self.state,
                reason="MISSING_OR_INVALID_SOURCE_RGB_ID",
            )

        if key == self._active_key or key in self._recent:
            return GateResult(
                accepted=False,
                state=self.state,
                reason="DUPLICATE_TARGET",
                target_key=key,
            )

        self._active_key = key
        self.state = PickRuntimeState.BUSY

        return GateResult(
            accepted=True,
            state=self.state,
            reason="ACCEPTED",
            target_key=key,
        )

    def complete(
        self,
        *,
        success: bool,
        executed: bool,
    ) -> PickRuntimeState:
        if self.state != PickRuntimeState.BUSY:
            raise RuntimeError(
                f"complete() requires BUSY state, got {self.state}"
            )

        if self._active_key is not None:
            self._recent.append(self._active_key)

        self._active_key = None

        # Physical execution failure is latched.  The robot may be in an
        # unknown partial state (closed gripper, attached object, mid-pose...)
        # and must not automatically accept another target.
        if bool(executed) and not bool(success):
            self.state = PickRuntimeState.FAULT

        elif bool(success) and bool(executed):
            self.state = PickRuntimeState.WAIT_CLEAR

        else:
            self.state = PickRuntimeState.READY

        return self.state

    def reset_fault(self) -> PickRuntimeState:
        """Manual re-arm after the physical system has been inspected/reset."""
        if self.state != PickRuntimeState.FAULT:
            raise RuntimeError(
                f"reset_fault() requires FAULT state, got {self.state}"
            )

        self._active_key = None
        self.state = PickRuntimeState.READY
        return self.state
