from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────
# ENUMERATIONS  (enforce valid string choices)
# ─────────────────────────────────────────────

class CameraBackend(str, Enum):
    """Active camera I/O backend.

    OPENCV   – laptop / USB / video-file development.
    GSTREAMER – production CSI pipeline on Jetson.
    """
    OPENCV    = "opencv"
    GSTREAMER = "gstreamer"


class CameraSource(str, Enum):
    """Physical or virtual video source type."""
    CSI   = "csi"       # MIPI CSI-2 (Jetson native)
    USB   = "usb"       # USB UVC camera
    RTSP  = "rtsp"      # Network stream
    FILE  = "file"      # Pre-recorded .mp4 / .avi


class FlipMethod(int, Enum):
    """nvvidconv / OpenCV flip convention (matches GStreamer flip-method)."""
    NONE            = 0
    COUNTERCLOCKWISE = 1
    ROTATE_180      = 2
    CLOCKWISE       = 3
    HORIZONTAL_FLIP  = 4
    UPPER_RIGHT_DIAGONAL = 5
    VERTICAL_FLIP   = 6
    UPPER_LEFT_DIAGONAL  = 7


# ─────────────────────────────────────────────
# INFRASTRUCTURE LAYER
# ─────────────────────────────────────────────

class CameraConfig(BaseModel):
    """Camera acquisition parameters.

    Abstracted so the rest of the system is backend-agnostic.
    The HAL layer reads this and selects the correct driver.
    """
    backend:      CameraBackend = CameraBackend.OPENCV
    source:       CameraSource  = CameraSource.FILE

    # Resolution & timing
    width:        int  = Field(default=1280, ge=320,  le=4096,  description="px")
    height:       int  = Field(default=720,  ge=240,  le=2160,  description="px")
    fps:          int  = Field(default=30,   ge=1,    le=120,   description="frames/s")

    # GStreamer / CSI specific
    sensor_id:    int  = Field(default=0,    ge=0,    le=3,     description="CSI port index")
    flip_method:  FlipMethod = FlipMethod.NONE

    # Source paths / addresses (mutually exclusive by source type)
    file_path:    str  = Field(default="",   description="Absolute path for FILE source")
    rtsp_url:     str  = Field(default="",   description="rtsp://... for RTSP source")
    usb_index:    int  = Field(default=0,    ge=0,    description="V4L2 device index")

    # Frame buffer
    buffer_size:  int  = Field(default=2,    ge=1,    le=10,    description="GStreamer appsink buffer")

    @model_validator(mode="after")
    def _validate_source_params(self) -> "CameraConfig":
        if self.source == CameraSource.GSTREAMER and self.backend == CameraBackend.OPENCV:
            # Allow during dev; warn only.  Strict enforcement on Jetson via env flag.
            pass
        if self.source == CameraSource.FILE and not self.file_path:
            raise ValueError("file_path must be set when source=FILE")
        if self.source == CameraSource.RTSP and not self.rtsp_url:
            raise ValueError("rtsp_url must be set when source=RTSP")
        return self


class StageConfig(BaseModel):
    """XY robotic stage (C-Beam + NEMA23 + STM32) parameters.

    All physical values must be calibrated per-machine.
    NEVER hardcode calibration here — use defaults.yaml overrides.
    """
    port:             str   = Field(default="/dev/ttyUSB0",  description="Serial port")
    baud_rate:        int   = Field(default=115200, description="UART baud rate")
    timeout_s:        float = Field(default=0.1,   ge=0.01, le=5.0, description="Serial read timeout")

    # Calibration — pixels to millimetres (set at microscope calibration step)
    mm_per_pixel_x:   float = Field(default=0.001, gt=0, description="mm/px horizontal")
    mm_per_pixel_y:   float = Field(default=0.001, gt=0, description="mm/px vertical")

    # Stage travel limits (hard stops, from machine datasheet)
    max_travel_x_mm:  float = Field(default=50.0,  gt=0,  description="mm")
    max_travel_y_mm:  float = Field(default=50.0,  gt=0,  description="mm")

    # Motion profile
    max_speed_mm_s:   float = Field(default=10.0,  gt=0,  description="mm/s")
    acceleration_mm_s2: float = Field(default=50.0, gt=0, description="mm/s²")

    # Command polling
    poll_interval_ms: int   = Field(default=16,    ge=1,  le=1000, description="ms")
    ack_timeout_ms:   int   = Field(default=200,   ge=10, le=5000, description="ms")

    # Safety
    home_on_startup:  bool  = Field(default=True,  description="Run homing sequence at boot")


class LaserConfig(BaseModel):
    """Laser / micromanipulation tool control via STM32."""
    port:             str   = Field(default="/dev/ttyUSB1")
    baud_rate:        int   = Field(default=115200)
    pulse_duration_ms: int  = Field(default=50,  ge=1,  le=1000, description="ms")
    warmup_ms:        int   = Field(default=500, ge=0,  le=5000, description="ms")
    enabled:          bool  = Field(default=True)


class DatabaseConfig(BaseModel):
    """SQLite persistence layer."""
    path:              Path  = Field(default=Path("data/ivf_sessions.db"))
    echo_sql:          bool  = Field(default=False,  description="Log every SQL statement")
    wal_mode:          bool  = Field(default=True,   description="Write-Ahead Logging for concurrency")
    busy_timeout_ms:   int   = Field(default=5000,   ge=100)


# ─────────────────────────────────────────────
# APPLICATION LAYER  (queues / threads)
# ─────────────────────────────────────────────

class QueueConfig(BaseModel):
    """Bounded queue sizes for every inter-thread channel.

    Sizes from system architecture diagram (Figure 1).
    Small queues enforce backpressure; large queues hide bottlenecks.
    """
    frame_queue_size:   int = Field(default=2,   ge=1, le=32,
                                    description="Camera → AI thread")
    result_queue_size:  int = Field(default=2,   ge=1, le=32,
                                    description="AI thread → GUI thread")
    command_queue_size: int = Field(default=5,   ge=1, le=64,
                                    description="AI thread → Stage thread")
    db_queue_size:      int = Field(default=100, ge=1, le=1000,
                                    description="AI thread → DB thread (async writes)")


class ThreadConfig(BaseModel):
    """Threading model parameters."""
    camera_thread_priority:  int = Field(default=90, ge=1, le=99,
                                         description="POSIX real-time priority (Jetson)")
    ai_thread_priority:      int = Field(default=80, ge=1, le=99)
    stage_thread_priority:   int = Field(default=70, ge=1, le=99)
    gui_refresh_rate_hz:     int = Field(default=60, ge=1, le=120,
                                         description="CustomTkinter target refresh")
    watchdog_timeout_s:      float = Field(default=5.0, ge=1.0,
                                           description="Thread hang detection threshold")


class PerformanceConfig(BaseModel):
    """Target latency budget (from README performance table)."""
    detection_latency_ms:   float = Field(default=15.0, gt=0)
    tracking_latency_ms:    float = Field(default=5.0,  gt=0)
    prediction_latency_ms:  float = Field(default=1.0,  gt=0)
    total_pipeline_ms:      float = Field(default=25.0, gt=0)
    target_fps:             int   = Field(default=40,   ge=1)


# ─────────────────────────────────────────────
# DOMAIN LAYER  (AI)
# ─────────────────────────────────────────────

class DetectionConfig(BaseModel):
    """YOLOv8 detection + ByteTrack parameters.

    Values sourced from validated pipeline.py — DO NOT change defaults
    without re-validating against the research dataset.
    """
    model_path:       Path  = Field(default=Path("models/detection_best.pt"))
    conf_threshold:   float = Field(default=0.6,  ge=0.01, le=1.0)
    imgsz:            int   = Field(default=256,  ge=32,   le=1280,
                                    description="Inference resolution (px square)")
    tracker:          str   = Field(default="bytetrack.yaml")
    vid_stride:       int   = Field(default=2,    ge=1,    le=10,
                                    description="Process every Nth frame")
    persist:          bool  = Field(default=True,
                                    description="Persist tracker IDs across frames")
    roi_margin_px:    int   = Field(default=60,   ge=0,    le=300,
                                    description="Dead-zone border around frame edges")

    @field_validator("model_path", mode="before")
    @classmethod
    def _coerce_path(cls, v: object) -> Path:
        return Path(str(v))


class SegmentationConfig(BaseModel):
    """YOLOv8-seg morphology model parameters."""
    model_path:    Path  = Field(default=Path("models/segmentation_best.pt"))
    imgsz:         int   = Field(default=640,  ge=32, le=1280)
    seg_every:     int   = Field(default=3,    ge=1,  le=30,
                                 description="Run segmentation every Nth tracked frame")
    min_area_px:   int   = Field(default=30,   ge=1,
                                 description="Reject masks smaller than this")
    max_area_px:   int   = Field(default=3000, ge=100,
                                 description="Reject masks larger than this (debris)")
    match_dist_px: int   = Field(default=50,   ge=5,
                                 description="Max px distance for detection↔mask match")

    @field_validator("model_path", mode="before")
    @classmethod
    def _coerce_path(cls, v: object) -> Path:
        return Path(str(v))


class TrackingConfig(BaseModel):
    """Trajectory cleaning thresholds (validated from pipeline.py)."""
    min_frames:           int   = Field(default=15,  ge=1,
                                        description="Discard tracks shorter than N frames")
    max_speed_px_frame:   float = Field(default=30.0, gt=0,
                                        description="Outlier velocity cutoff (px/frame)")
    min_trajectory_px:    float = Field(default=50.0, ge=0,
                                        description="Discard tracks with net displacement < N px")
    roi_x_min_ratio:      float = Field(default=0.2, ge=0.0, le=1.0,
                                        description="Inner ROI left boundary as fraction of width")
    roi_x_max_ratio:      float = Field(default=0.8, ge=0.0, le=1.0)
    roi_y_min_ratio:      float = Field(default=0.2, ge=0.0, le=1.0)
    roi_y_max_ratio:      float = Field(default=0.8, ge=0.0, le=1.0)
    zscore_threshold:     float = Field(default=3.0, gt=0,
                                        description="Feature outlier rejection threshold")

    @model_validator(mode="after")
    def _validate_roi_ratios(self) -> "TrackingConfig":
        if self.roi_x_min_ratio >= self.roi_x_max_ratio:
            raise ValueError("roi_x_min_ratio must be less than roi_x_max_ratio")
        if self.roi_y_min_ratio >= self.roi_y_max_ratio:
            raise ValueError("roi_y_min_ratio must be less than roi_y_max_ratio")
        return self


class ScoringConfig(BaseModel):
    """WHO-criteria sperm quality scoring weights.

    Weights must sum to 1.0 (enforced by validator).
    """
    motion_weight:    float = Field(default=0.5, ge=0.0, le=1.0,
                                    description="Weight of motion score in combined score")
    morph_weight:     float = Field(default=0.5, ge=0.0, le=1.0,
                                    description="Weight of morphology score")
    top_n_candidates: int   = Field(default=5, ge=1,
                                    description="Number of best candidates to retain")

    # Feature lists — must match pipeline.py validated feature set
    motion_features: List[str] = Field(
        default=["mean_speed", "straightness", "VCL", "VSL", "LIN"],
        description="Motion feature names used for scoring"
    )
    morph_top_n: int = Field(default=5, ge=1,
                             description="Top N morphology features selected by RF importance")

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "ScoringConfig":
        total = round(self.motion_weight + self.morph_weight, 6)
        if abs(total - 1.0) > 1e-5:
            raise ValueError(
                f"motion_weight + morph_weight must equal 1.0, got {total}"
            )
        return self


class PredictionConfig(BaseModel):
    """Kalman filter + LSTM trajectory prediction parameters."""
    # LSTM
    lstm_model_path:   Path  = Field(default=Path("models/motion_lstm.h5"))
    xy_scaler_path:    Path  = Field(default=Path("models/xy_scaler.save"))
    sequence_length:   int   = Field(default=10, ge=3, le=100,
                                     description="Input window length for LSTM")
    predict_after:     int   = Field(default=5,  ge=1,
                                     description="LSTM rolls forward N frames per step")
    max_predict_sec:   float = Field(default=15.0, gt=0,
                                     description="Maximum supported prediction horizon")

    # Time scale correction (from pipeline.py research comment)
    time_scale:        float = Field(default=1.666, gt=0,
                                     description="Maps real seconds → processed-video seconds")

    # Kalman filter noise tuning
    kalman_process_noise:     float = Field(default=0.01, gt=0)
    kalman_measurement_noise: float = Field(default=1.0,  gt=0)

    # Validation
    validation_box_px:    int   = Field(default=40, ge=5,
                                        description="ROI size for post-prediction contrast check")
    contrast_threshold:   float = Field(default=8.0, ge=0,
                                        description="Grayscale std threshold → sperm detected")

    @field_validator("lstm_model_path", "xy_scaler_path", mode="before")
    @classmethod
    def _coerce_path(cls, v: object) -> Path:
        return Path(str(v))


# ─────────────────────────────────────────────
# SESSION CONFIG
# ─────────────────────────────────────────────

class SessionConfig(BaseModel):
    """IVF session metadata defaults."""
    output_dir:        Path  = Field(default=Path("output"),
                                     description="Root dir for all session outputs")
    save_overlay_video: bool = Field(default=True)
    save_validation_frame: bool = Field(default=True)
    save_coordinates_json: bool = Field(default=True)
    operator_id:       str  = Field(default="", description="Logged per session")
    clinic_id:         str  = Field(default="", description="Logged per session")

    @field_validator("output_dir", mode="before")
    @classmethod
    def _coerce_path(cls, v: object) -> Path:
        return Path(str(v))


# ─────────────────────────────────────────────
# ROOT SETTINGS  (single entry point)
# ─────────────────────────────────────────────

class AppSettings(BaseModel):
    """Root configuration model.

    The entire application is configured through a single instance of this
    class, loaded once at boot by config.loader and injected everywhere via
    dependency injection.  No subsystem may import loader.py directly.

    Usage (from loader):
        settings = AppSettings(**yaml_dict)

    Usage (in any subsystem):
        def __init__(self, settings: AppSettings) -> None:
            self._cfg = settings.detection
    """
    camera:      CameraConfig      = Field(default_factory=CameraConfig)
    detection:   DetectionConfig   = Field(default_factory=DetectionConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    tracking:    TrackingConfig    = Field(default_factory=TrackingConfig)
    scoring:     ScoringConfig     = Field(default_factory=ScoringConfig)
    prediction:  PredictionConfig  = Field(default_factory=PredictionConfig)
    stage:       StageConfig       = Field(default_factory=StageConfig)
    laser:       LaserConfig       = Field(default_factory=LaserConfig)
    database:    DatabaseConfig    = Field(default_factory=DatabaseConfig)
    queues:      QueueConfig       = Field(default_factory=QueueConfig)
    threads:     ThreadConfig      = Field(default_factory=ThreadConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    session:     SessionConfig     = Field(default_factory=SessionConfig)

    # Global flags
    debug_mode:  bool = Field(default=False,
                              description="Enables verbose logging and extra overlays")
    dry_run:     bool = Field(default=False,
                              description="Run without hardware (stage/laser disabled)")

    model_config = {"frozen": True}   # Immutable after construction (thread-safe)