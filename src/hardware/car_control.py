"""
Core control layer for the WiFi FPV RC car.

Provides a thread-safe `CarController` with normalized percentage/angle APIs:
  - Throttle: -100.0 .. +100.0  (0 = stop, +100 = full forward, -100 = full reverse)
  - Steering:    0.0 ..  100.0  (0 = full left, 50 = straight, 100 = full right)
  - Steering angle: -max_steer_deg .. +max_steer_deg (default +/-19.0 deg)

Commands are dispatched immediately over UDP on every update and continuously
refreshed by a background heartbeat thread so the car never drops connection
even if video processing or autonomous inference stalls.
"""

from __future__ import annotations

import logging
import math
import socket
import threading
import time
from dataclasses import dataclass

from src.hardware.car_config import CarConfig, DEFAULT_CONFIG

_logger = logging.getLogger(__name__)


def clamp(value: float, low: float, high: float, default: float | None = None) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        if default is not None:
            return default
        return 0.0 if low <= 0.0 <= high else low
    return max(low, min(high, fval))


def steering_pct_to_deg(steering_pct: float, max_steer_deg: float) -> float:
    """Convert normalized steering (0..100, 50=straight) to wheel angle in degrees."""
    pct = clamp(float(steering_pct), 0.0, 100.0, default=50.0)
    return ((pct - 50.0) / 50.0) * max_steer_deg


def steering_deg_to_pct(deg: float, max_steer_deg: float) -> float:
    """Convert wheel angle in degrees (-max..+max) to normalized steering (0..100)."""
    if not math.isfinite(max_steer_deg) or max_steer_deg <= 0:
        raise ValueError("max_steer_deg must be positive and finite")
    clamped_deg = clamp(float(deg), -max_steer_deg, max_steer_deg, default=0.0)
    return 50.0 + (clamped_deg / max_steer_deg) * 50.0


def steering_pct_to_raw(steering_pct: float, config: CarConfig = DEFAULT_CONFIG) -> int:
    """Map steering percentage (0..100, 50=center) to raw protocol byte (0..255)."""
    pct = clamp(float(steering_pct), 0.0, 100.0, default=50.0)
    if config.invert_steering:
        pct = 100.0 - pct

    center = int(
        clamp(
            config.steering_raw_center + config.steering_trim_raw,
            config.steering_raw_min,
            config.steering_raw_max,
        )
    )
    if pct == 50.0:
        raw = center
    elif pct < 50.0:
        ratio = pct / 50.0
        raw = round(
            config.steering_raw_min
            + ratio * (center - config.steering_raw_min)
        )
    else:
        ratio = (pct - 50.0) / 50.0
        raw = round(
            center
            + ratio * (config.steering_raw_max - center)
        )

    return int(clamp(raw, 0, 255))


def throttle_pct_to_raw(throttle_pct: float, config: CarConfig = DEFAULT_CONFIG) -> int:
    """Map throttle percentage (-100..+100, 0=stop) to raw protocol byte (0..255)."""
    pct = clamp(float(throttle_pct), -100.0, 100.0)
    if config.invert_throttle:
        pct = -pct

    if pct == 0.0:
        raw = config.throttle_raw_stop
    elif pct > 0.0:
        mag = pct / 100.0
        start = min(
            config.throttle_raw_stop + config.throttle_deadzone_raw,
            config.throttle_raw_max,
        )
        raw = round(start + mag * (config.throttle_raw_max - start))
    else:
        mag = -pct / 100.0
        start = max(
            config.throttle_raw_stop - config.throttle_deadzone_raw,
            config.throttle_raw_min,
        )
        raw = round(start - mag * (start - config.throttle_raw_min))

    return int(clamp(raw, 0, 255))


def build_packet(
    raw_steering: int,
    raw_throttle: int,
    config: CarConfig = DEFAULT_CONFIG,
) -> bytearray:
    """Build a 16-byte UDP control packet with a freshly computed XOR checksum."""
    steering_byte = int(clamp(raw_steering, 0, 255))
    throttle_byte = int(clamp(raw_throttle, 0, 255))

    packet = config.base_packet
    packet[config.steering_byte_offset] = steering_byte
    packet[config.throttle_byte_offset] = throttle_byte

    checksum = 0
    for offset in config.checksum_input_offsets:
        checksum ^= packet[offset]
    packet[config.checksum_byte_offset] = checksum

    return packet


@dataclass(frozen=True)
class CarState:
    """Immutable snapshot of the currently commanded car state."""

    throttle_pct: float
    steering_pct: float
    steering_deg: float
    raw_throttle: int
    raw_steering: int


class CarController:
    """Thread-safe UDP controller with instant dispatch and background heartbeat."""

    def __init__(
        self,
        config: CarConfig | None = None,
        sock: socket.socket | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self._external_sock = sock is not None
        self._sock: socket.socket | None = sock

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._running = False

        self._throttle_pct: float = 0.0
        self._steering_pct: float = 50.0
        self._state = self._make_state(self._throttle_pct, self._steering_pct)
        self._estop_latched: bool = False
        self._last_cmd_ts: float = time.monotonic()
        self._cmd_watchdog_s: float = 0.50
        self._last_watchdog_log_ts: float = 0.0
        self._consecutive_send_errors: int = 0
        self._max_consecutive_send_errors: int = 5
        self._max_heartbeat_send_errors: int = 10
        self._last_hb_error_log_ts: float = 0.0

    def _make_state(self, throttle_pct: float, steering_pct: float) -> CarState:
        t_pct = clamp(float(throttle_pct), -100.0, 100.0, default=0.0)
        s_pct = clamp(float(steering_pct), 0.0, 100.0, default=50.0)
        return CarState(
            throttle_pct=t_pct,
            steering_pct=s_pct,
            steering_deg=steering_pct_to_deg(s_pct, self.config.max_steer_deg),
            raw_throttle=throttle_pct_to_raw(t_pct, self.config),
            raw_steering=steering_pct_to_raw(s_pct, self.config),
        )

    def _send_unlocked(self, state: CarState) -> None:
        if self._sock is None:
            return
        packet = build_packet(state.raw_steering, state.raw_throttle, self.config)
        self._sock.sendto(packet, (self.config.car_ip, self.config.control_port))

    def start(self) -> None:
        """Open the UDP socket (if not injected) and start the heartbeat thread."""
        with self._lock:
            if self._running:
                return
            if self._sock is None:
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._stop_event.clear()
            self._consecutive_send_errors = 0
            self._estop_latched = False
            self._last_cmd_ts = time.monotonic()
            self._running = True
            try:
                self._send_unlocked(self._state)
            except OSError:
                pass

            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="CarControllerHeartbeat",
                daemon=True,
            )
            self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        interval = 1.0 / max(self.config.heartbeat_hz, 1.0)
        while not self._stop_event.wait(interval):
            with self._lock:
                if not self._running:
                    break
                now = time.monotonic()
                if self._estop_latched and (self._throttle_pct != 0.0 or self._steering_pct != 50.0):
                    self._throttle_pct = 0.0
                    self._steering_pct = 50.0
                    self._state = self._make_state(0.0, 50.0)
                elif (
                    self._throttle_pct != 0.0
                    and (now - self._last_cmd_ts) > self._cmd_watchdog_s
                ):
                    self._throttle_pct = 0.0
                    self._steering_pct = 50.0
                    self._state = self._make_state(0.0, 50.0)
                    if now - self._last_watchdog_log_ts >= 1.0:
                        self._last_watchdog_log_ts = now
                        _logger.warning(
                            "Command-age watchdog (>%.2fs without drive() update) — overriding heartbeat to safe neutral",
                            self._cmd_watchdog_s,
                        )
                try:
                    self._send_unlocked(self._state)
                    self._consecutive_send_errors = 0
                except OSError as exc:
                    self._consecutive_send_errors += 1
                    now = time.monotonic()
                    if self._consecutive_send_errors >= self._max_heartbeat_send_errors:
                        if self._throttle_pct != 0.0 or self._steering_pct != 50.0:
                            self._throttle_pct = 0.0
                            self._steering_pct = 50.0
                            self._state = self._make_state(0.0, 50.0)
                        if now - self._last_hb_error_log_ts >= 1.0:
                            self._last_hb_error_log_ts = now
                            _logger.error(
                                "Heartbeat UDP send failures (%d consecutive): %s — state zeroed to safe neutral",
                                self._consecutive_send_errors,
                                exc,
                            )
                    elif now - self._last_hb_error_log_ts >= 1.0:
                        self._last_hb_error_log_ts = now
                        _logger.warning(
                            "Transient heartbeat UDP error (%d/%d): %s",
                            self._consecutive_send_errors,
                            self._max_heartbeat_send_errors,
                            exc,
                        )

    def _send_with_guard_unlocked(self, caller: str) -> OSError | None:
        """Send current state with transient OSError tolerance; returns fatal OSError on threshold."""
        try:
            self._send_unlocked(self._state)
            self._consecutive_send_errors = 0
            return None
        except OSError as exc:
            self._consecutive_send_errors += 1
            if self._consecutive_send_errors < self._max_consecutive_send_errors:
                _logger.warning(
                    "Transient UDP send error in %s (%d/%d): %s",
                    caller,
                    self._consecutive_send_errors,
                    self._max_consecutive_send_errors,
                    exc,
                )
                return None
            _logger.error(
                "Sustained UDP send failures in %s (%d consecutive): %s — triggering safe stop",
                caller,
                self._consecutive_send_errors,
                exc,
            )
            self._state = self._make_state(0.0, 50.0)
            self._throttle_pct = 0.0
            self._steering_pct = 50.0
            return exc

    def drive(self, throttle_pct: float, steering_pct: float) -> CarState:
        """Atomically set throttle (-100..+100) and steering (0..100) and send immediately."""
        with self._lock:
            if self._estop_latched:
                return self._state
            self._last_cmd_ts = time.monotonic()
            self._state = self._make_state(throttle_pct, steering_pct)
            self._throttle_pct = self._state.throttle_pct
            self._steering_pct = self._state.steering_pct
            fatal_exc = self._send_with_guard_unlocked("drive()")
            state = self._state

        if fatal_exc is not None:
            self.emergency_stop()
            raise fatal_exc
        return state

    def drive_angle(self, throttle_pct: float, steering_deg: float) -> CarState:
        """Atomically set throttle (-100..+100) and wheel angle in degrees, and send immediately."""
        steering_pct = steering_deg_to_pct(steering_deg, self.config.max_steer_deg)
        return self.drive(throttle_pct, steering_pct)

    def set_throttle(self, throttle_pct: float) -> CarState:
        """Set throttle (-100..+100), preserving current steering, and send immediately."""
        with self._lock:
            if self._estop_latched:
                return self._state
            self._last_cmd_ts = time.monotonic()
            self._state = self._make_state(throttle_pct, self._steering_pct)
            self._throttle_pct = self._state.throttle_pct
            fatal_exc = self._send_with_guard_unlocked("set_throttle()")
            state = self._state

        if fatal_exc is not None:
            self.emergency_stop()
            raise fatal_exc
        return state

    def set_steering(self, steering_pct: float) -> CarState:
        """Set steering (0..100, 50=straight), preserving current throttle, and send immediately."""
        with self._lock:
            if self._estop_latched:
                return self._state
            self._last_cmd_ts = time.monotonic()
            self._state = self._make_state(self._throttle_pct, steering_pct)
            self._steering_pct = self._state.steering_pct
            fatal_exc = self._send_with_guard_unlocked("set_steering()")
            state = self._state

        if fatal_exc is not None:
            self.emergency_stop()
            raise fatal_exc
        return state

    def set_steering_angle(self, deg: float) -> CarState:
        """Set steering by wheel angle in degrees (-max_steer_deg..+max_steer_deg)."""
        steering_pct = steering_deg_to_pct(deg, self.config.max_steer_deg)
        return self.set_steering(steering_pct)

    def center_steering(self) -> CarState:
        """Center the wheels to 50% (0 deg) immediately."""
        return self.set_steering(50.0)

    def stop_throttle(self) -> CarState:
        """Stop the motor (0% throttle) immediately while keeping steering unchanged."""
        return self.set_throttle(0.0)

    def touch_watchdog(self) -> None:
        """Refresh the command-age watchdog timestamp without sending UDP or clearing E-STOP."""
        with self._lock:
            self._last_cmd_ts = time.monotonic()

    def clear_estop(self) -> None:
        """Explicitly release the E-STOP latch when intentionally starting a new driving session."""
        with self._lock:
            self._estop_latched = False
            self._last_cmd_ts = time.monotonic()

    @property
    def estop_latched(self) -> bool:
        """Return True if emergency_stop() has latched the controller."""
        with self._lock:
            return self._estop_latched

    def emergency_stop(self) -> CarState:
        """Immediately latch E-STOP, zero throttle & center steering, and send a safety UDP burst."""
        with self._lock:
            self._estop_latched = True
            self._state = self._make_state(0.0, 50.0)
            self._throttle_pct = 0.0
            self._steering_pct = 50.0
            self._last_cmd_ts = time.monotonic()
            state = self._state

        for i in range(self.config.emergency_stop_repeats):
            with self._lock:
                try:
                    self._send_unlocked(state)
                except OSError:
                    pass
            if i + 1 < self.config.emergency_stop_repeats:
                time.sleep(self.config.emergency_stop_interval_s)

        return state

    def get_state(self) -> CarState:
        """Return an immutable snapshot of the current commanded state."""
        with self._lock:
            return self._state

    def stop(self) -> None:
        """Stop the heartbeat thread, send a safety stop burst, and close the socket."""
        with self._lock:
            was_running = self._running
            self._running = False
            thread = self._heartbeat_thread
            self._heartbeat_thread = None

        self._stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        try:
            if was_running:
                self.emergency_stop()
        finally:
            with self._lock:
                if self._sock is not None and not self._external_sock:
                    self._sock.close()
                    self._sock = None

    def __enter__(self) -> CarController:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

