"""
Central configuration for the IVF Sperm Selection System.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# ── Environment detection ──────────────────────────────────────────────────

def _detect_platform() -> Literal["JETSON", "LAPTOP"]:
    """
    Detect whether we are running on a Jetson device or a laptop.
    Reads the PLATFORM env var first (allows override in CI/tests),
    then falls back to reading /proc/device-tree/model on Linux.
    """
    override = os.environ.get("IVF_PLATFORM", "").upper()
    if override in ("JETSON", "LAPTOP"):
        return override  # type: ignore[return-value]

    model_file = Path("/proc/device-tree/model")
    if model_file.exists():
        try:
            model = model_file.read_text(errors="ignore").lower()
            if "jetson" in model or "orin" in model:
                return "JETSON"
        except OSError:
            pass

    return "LAPTOP"


PLATFORM: Literal["JETSON", "LAPTOP"] = _detect_platform()
IS_JETSON: bool = PLATFORM == "JETSON"


# ── Project root ───────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── Camera ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CameraConfig:
    sensor_id: int   = 0
    width: int        = 1280
    height: int       = 720
    fps: int          = 60
    # Backend is selected automatically by CameraFactory based on PLATFORM.
    # Override with env var IVF_CAMERA_BACKEND=opencv|gstreamer for testing.
    backend: str      = field(
        default_factory=lambda: (
            os.environ.get("IVF_CAMERA_BACKEND", "gstreamer" if IS_JETSON else "opencv")
        )
    )


CAMERA = CameraConfig()


# ── AI Model ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelConfig:
    # Paths are relative to PROJECT_ROOT
    weights_pt: Path      = PROJECT_ROOT / "models" / "weights" / "sperm_yolov8n.pt"
    weights_engine: Path  = PROJECT_ROOT / "models" / "weights" / "sperm_yolov8n.engine"
    conf_threshold: float = 0.40
    iou_threshold: float  = 0.50
    input_size: int       = 640
    # Inference backend: cpu | cuda | tensorrt
    # Overridable via env var IVF_INFERENCE_BACKEND
    inference_backend: str = field(
        default_factory=lambda: (
            os.environ.get(
                "IVF_INFERENCE_BACKEND",
                "tensorrt" if IS_JETSON else "cpu",
            )
        )
    )


MODEL = ModelConfig()


# ── WHO Scoring weights ────────────────────────────────────────────────────

@dataclass(frozen=True)
class ScoringConfig:
    w_morphology: float  = 0.35
    w_motility: float    = 0.35
    w_velocity: float    = 0.20
    w_linearity: float   = 0.10

    def __post_init__(self) -> None:
        total = (
            self.w_morphology + self.w_motility
            + self.w_velocity + self.w_linearity
        )
        if not abs(total - 1.0) < 1e-6:
            raise ValueError(
                f"WHO scoring weights must sum to 1.0, got {total:.4f}"
            )


SCORING = ScoringConfig()


# ── Kalman filter / motion prediction ─────────────────────────────────────

@dataclass(frozen=True)
class KalmanConfig:
    # Time the stage needs to physically reach the predicted position.
    # The Kalman predictor looks this far ahead so the laser arrives
    # at the right position when the stage stops.
    prediction_horizon_ms: int = 180
    camera_fps: int             = CAMERA.fps
    # Measurement noise covariance (R) — higher = trust detections less
    measurement_noise: float    = 5.0
    # Process noise covariance (Q) — higher = allow faster state changes
    process_noise: float        = 0.1
    # Initial state covariance (P)
    initial_covariance: float   = 10.0


KALMAN = KalmanConfig()


# ── Calibration ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CalibrationConfig:
    # Pixels per millimetre — computed once during setup via calibration routine.
    # This value is a safe default; the live value is loaded from the database
    # by CalibrationSystem at session start.
    pixels_per_mm: float = 45.2
    # Number of grid points used by the calibration routine
    grid_cols: int        = 5
    grid_rows: int        = 5
    # How far apart grid points are (mm)
    grid_spacing_mm: float = 5.0


CALIBRATION = CalibrationConfig()


# ── Stage & laser ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StageConfig:
    max_x_mm: float = 100.0
    max_y_mm: float = 100.0
    # Laser is co-mounted on the stage — same coordinate frame.
    # Laser dwell time after REACHED before LASER OFF is sent.
    laser_dwell_ms: int = 500
    # How long to wait for STM32 REACHED before declaring a timeout fault
    move_timeout_sec: float = 10.0


STAGE = StageConfig()


# ── UART protocol ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class UARTConfig:
    port: str         = "/dev/ttyTHS0" if IS_JETSON else (
        os.environ.get("IVF_SERIAL_PORT", "COM3")
    )
    baud: int          = 115200
    timeout_sec: float = 1.0
    # Retry logic
    max_retries: int   = 3
    retry_delay_sec: float = 0.05
    # Frame delimiter
    terminator: bytes  = b"\n"


UART = UARTConfig()


# ── Queues ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QueueConfig:
    frame_size: int   = 2     # Keep only the freshest frames
    result_size: int  = 2     # GUI always reads the latest result
    command_size: int = 5     # Small buffer for stage commands
    db_size: int      = 100   # DB writes can lag; big buffer prevents loss
    event_size: int   = 50    # EventBus internal queue


QUEUES = QueueConfig()


# ── Database ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DatabaseConfig:
    path: Path         = PROJECT_ROOT / "data" / "ivf_sessions.db"
    wal_mode: bool     = True   # Write-Ahead Logging for concurrent reads
    schema_version: int = 1


DATABASE = DatabaseConfig()


# ── GUI ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GUIConfig:
    refresh_ms: int     = 16    # ~60 FPS
    window_title: str   = "IVF Sperm Selection System"
    window_width: int   = 1280
    window_height: int  = 800
    theme: str          = "dark"


GUI = GUIConfig()


# ── Logging ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LoggingConfig:
    log_dir: Path       = PROJECT_ROOT / "logs"
    log_level: str      = os.environ.get("IVF_LOG_LEVEL", "INFO")
    max_bytes: int      = 10 * 1024 * 1024  # 10 MB per file
    backup_count: int   = 5
    # Also write to console during development
    console_output: bool = not IS_JETSON


LOGGING = LoggingConfig()