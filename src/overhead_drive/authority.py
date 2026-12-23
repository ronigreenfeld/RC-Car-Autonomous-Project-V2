"""Platform-wide single-owner vehicle control authority lock.

Enforces Constitution Principle II: at most one active control source
(FPV_AUTO, FPV_MANUAL, or OVERHEAD_AUTO) may command the physical RC car at
any instant. Emergency Stop (E-STOP) is always permitted regardless of owner.
"""

from __future__ import annotations

from enum import Enum
import threading
import time
from typing import Any, Optional


class ControlOwner(str, Enum):
    NONE = "NONE"
    FPV_AUTO = "FPV_AUTO"
    FPV_MANUAL = "FPV_MANUAL"
    OVERHEAD_AUTO = "OVERHEAD_AUTO"


class ControlAuthorityLock:
    """Thread-safe exclusive vehicle control ownership arbiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: ControlOwner = ControlOwner.NONE
        self._acquired_at_s: Optional[float] = None

    @property
    def owner(self) -> ControlOwner:
        with self._lock:
            return self._owner

    @property
    def acquired_at_s(self) -> Optional[float]:
        with self._lock:
            return self._acquired_at_s

    def is_owned_by(self, candidate: ControlOwner) -> bool:
        with self._lock:
            return self._owner == candidate

    def acquire(self, candidate: ControlOwner) -> tuple[bool, str]:
        """Acquire exclusive vehicle control for `candidate` (idempotent if already owner)."""
        if candidate == ControlOwner.NONE:
            return False, "Cannot acquire ControlOwner.NONE"
        with self._lock:
            if self._owner in (ControlOwner.NONE, candidate):
                if self._owner == ControlOwner.NONE:
                    self._owner = candidate
                    self._acquired_at_s = time.perf_counter()
                return True, f"Control acquired by {candidate.value}"
            return (
                False,
                f"Control locked by {self._owner.value} — stop it first",
            )

    def release(self, candidate: ControlOwner) -> bool:
        """Release control lock if currently held by `candidate`."""
        with self._lock:
            if self._owner == candidate:
                self._owner = ControlOwner.NONE
                self._acquired_at_s = None
                return True
            return False

    def force_release_all(self) -> None:
        """Emergency/shutdown release clearing any active lock owner."""
        with self._lock:
            self._owner = ControlOwner.NONE
            self._acquired_at_s = None


_GLOBAL_AUTHORITY = ControlAuthorityLock()


def get_control_authority() -> ControlAuthorityLock:
    """Return the singleton platform-wide ControlAuthorityLock."""
    return _GLOBAL_AUTHORITY


class SharedCarHardwareRegistry:
    """Ensures at most ONE active CarController UDP sender exists across all tabs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._car: Optional[Any] = None
        self._owner_tag: Optional[str] = None

    def get_active(self) -> Optional[Any]:
        return self._car

    @property
    def owner_tag(self) -> Optional[str]:
        with self._lock:
            return self._owner_tag

    def register_external(self, car: Any, owner_tag: str = "live_control") -> None:
        """Register an externally managed CarController (e.g. Live Control) and stop any prior owned one."""
        to_stop = None
        with self._lock:
            if self._car is not None and self._car is not car and self._owner_tag == "overhead_drive":
                to_stop = self._car
            self._car = car
            self._owner_tag = owner_tag
        if to_stop is not None:
            try:
                to_stop.drive(throttle_pct=0.0, steering_pct=50.0)
                to_stop.stop()
            except Exception:
                pass

    def unregister_external(self, car: Any) -> None:
        with self._lock:
            if self._car is car:
                self._car = None
                self._owner_tag = None

    def acquire_or_create(self, factory: Any, owner_tag: str = "overhead_drive") -> tuple[Any, bool]:
        """Return (car, created_new), reusing any active CarController so two UDP senders never collide."""
        with self._lock:
            if self._car is not None:
                return self._car, False
            car = factory()
            self._car = car
            self._owner_tag = owner_tag
            return car, True

    def release_owned(self, owner_tag: str = "overhead_drive") -> None:
        to_stop = None
        with self._lock:
            if self._car is not None and self._owner_tag == owner_tag:
                to_stop = self._car
                self._car = None
                self._owner_tag = None
        if to_stop is not None:
            try:
                to_stop.drive(throttle_pct=0.0, steering_pct=50.0)
                to_stop.stop()
            except Exception:
                pass

    def immediate_stop(self, async_burst: bool = True) -> bool:
        """Lock-free immediate zero-throttle UDP dispatch (+ optional async emergency_stop burst)."""
        car = self._car
        if car is None:
            return False
        ok = False
        try:
            car.drive(throttle_pct=0.0, steering_pct=50.0)
            ok = True
        except Exception:
            pass
        if async_burst and hasattr(car, "emergency_stop"):
            threading.Thread(
                target=self._safe_emergency_burst,
                args=(car,),
                name="SharedCarEstopBurst",
                daemon=True,
            ).start()
        return ok

    @staticmethod
    def _safe_emergency_burst(car: Any) -> None:
        try:
            car.emergency_stop()
        except Exception:
            pass


_GLOBAL_CAR_REGISTRY = SharedCarHardwareRegistry()


def get_shared_car_registry() -> SharedCarHardwareRegistry:
    """Return the singleton platform-wide SharedCarHardwareRegistry."""
    return _GLOBAL_CAR_REGISTRY
