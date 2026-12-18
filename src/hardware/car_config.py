"""
Hardware configuration and calibration parameters for the WiFi FPV RC car.

Shared by both manual driving and autonomous control modules so that network
settings, steering geometry, raw byte calibration, and timing live in one
place.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CarConfig:
    """Immutable configuration and calibration for the WiFi RC car."""

    # -- Network settings -----------------------------------------------------
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"

    # -- UDP control packet layout (16-byte protocol) -------------------------
    base_packet_hex: str = "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
    steering_byte_offset: int = 9
    throttle_byte_offset: int = 10
    checksum_byte_offset: int = 14
    checksum_input_offsets: tuple[int, ...] = (9, 10, 11)

    # -- Steering geometry & calibration --------------------------------------
    # Matches VehicleConfig.max_steer_deg and VisionConfig.max_steer_deg:
    #   0%   -> -max_steer_deg (full left)
    #   50%  ->  0 deg         (straight)
    #   100% -> +max_steer_deg (full right)
    max_steer_deg: float = 19.0
    steering_raw_min: int = 0x00     # full left raw byte (0)
    steering_raw_center: int = 0x74  # calibrated straight raw byte (116)
    steering_raw_max: int = 0xFF     # full right raw byte (255)
    steering_trim_raw: int = -2      # fine mechanical neutral trim (- = left, + = right)
    invert_steering: bool = False

    # -- Throttle calibration -------------------------------------------------
    # Scale: -100% (full reverse) .. 0% (stop) .. +100% (full forward)
    throttle_raw_min: int = 0x00     # full reverse raw byte (0)
    throttle_raw_stop: int = 0x80    # motor off raw byte (128)
    throttle_raw_max: int = 0xFF     # full forward raw byte (255)
    throttle_deadzone_raw: int = 0   # optional minimum raw offset from stop when non-zero
    invert_throttle: bool = False

    # -- Communication & safety timing ----------------------------------------
    heartbeat_hz: float = 40.0       # background resend rate (40 Hz = every 25ms)
    emergency_stop_repeats: int = 10
    emergency_stop_interval_s: float = 0.03

    @property
    def base_packet(self) -> bytearray:
        return bytearray.fromhex(self.base_packet_hex)


DEFAULT_CONFIG = CarConfig()

