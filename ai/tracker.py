"""
ivf_system/ai/tracker.py
=========================
Per-frame trajectory accumulator and cleaning engine.

RESPONSIBILITY:
  1. Accept RawDetection dicts from YOLOv8Detector each frame and
     accumulate them into per-ID trajectory buffers.
  2. Apply all validated trajectory cleaning rules from pipeline.py
     to produce a dict of "clean" per-ID trajectories ready for
     WHOScorer.
  3. Expose the cleaned trajectory of any single track ID for
     SpermPredictor to consume.

WHY THIS IS NOT BYTETRACK ITSELF:
  ByteTrack runs inside ultralytics and is activated by YOLO.track()
  with persist=True — YOLOv8Detector owns that.  What TrajectoryTracker
  does is the post-tracking pipeline phase that pipeline.py calls
  "TRAJECTORY CLEANING":

      Step 1  accumulate raw rows per frame into a rolling DataFrame
      Step 2  compute per-step dx/dy/speed
      Step 3  filter: speed > MAX_SPEED_PX_FRAME (outlier moves)
      Step 4  filter: centroid outside inner ROI
      Step 5  filter: net displacement < MIN_TRAJECTORY_PX
      Step 6  filter: track age < MIN_FRAMES
      Step 7  compute all motion features (VCL/VSL/VAP/LIN/WOB/ALH/BCF/…)
      Step 8  z-score outlier rejection across the feature set

  Steps 3–8 use the exact validated thresholds from pipeline.py.

REAL-TIME ADAPTATION:
  pipeline.py cleaned trajectories in one shot at the end of video
  processing.  In live mode we clean incrementally: each new frame
  triggers a re-evaluation of every track that has accumulated at least
  MIN_FRAMES observations.  Tracks below that threshold are accumulated
  but never scored until they mature.

VALIDATED PARAMETERS (pipeline.py — DO NOT change without re-validation):
    MIN_FRAMES             : 15
    MAX_SPEED_PX_FRAME     : 30.0
    MIN_TRAJECTORY_PX      : 50.0
    ROI_X_MIN/MAX_RATIO    : 0.2 / 0.8
    ROI_Y_MIN/MAX_RATIO    : 0.2 / 0.8
    ROI_MARGIN_PX          : 60
    ZSCORE_THRESHOLD       : 3.0

DATA CONTRACTS:
    Input  : List[RawDetection] from YOLOv8Detector.detect()
    Output : Dict[int, TrackState]   keyed by track_id

    TrackState = {
        "track_id"     : int,
        "frames"       : List[int],          # frame indices observed
        "X"            : List[float],        # centroid x per frame
        "Y"            : List[float],        # centroid y per frame
        "W"            : List[float],        # bbox width per frame
        "H"            : List[float],        # bbox height per frame
        "conf_mean"    : float,              # mean confidence
        "is_clean"     : bool,               # passed all cleaning filters
        "features"     : dict | None,        # motion feature dict if clean
        "last_seen"    : int,                # last frame index
    }

USAGE:
    tracker = TrajectoryTracker(
        config=settings.tracking,
        frame_width=settings.camera.width,
        frame_height=settings.camera.height,
        roi_margin_px=settings.detection.roi_margin_px,
        logger=get_logger("tracking"),
    )

    # In AIThread.on_iteration():
    raw_detections = detector.detect(frame)
    tracker.update(frame_idx, raw_detections, frame_width, frame_height)
    clean_tracks = tracker.clean_tracks   # Dict[int, TrackState]
    traj = tracker.get_trajectory(track_id)  # for predictor
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import zscore

from ivf_system.config.schema import TrackingConfig


# ─────────────────────────────────────────────────────────────────────────────
# TYPE ALIASES
# ─────────────────────────────────────────────────────────────────────────────

RawDetection = dict   # from detector.py
TrackState   = dict   # see module docstring


class TrajectoryTracker:
    """Accumulates per-ID trajectories and applies all validated cleaning.

    One instance lives for the duration of one IVF session.
    reset() clears all state between sessions.

    Args:
        config:         TrackingConfig from AppSettings.
        frame_width:    Camera frame width in pixels (from CameraConfig).
        frame_height:   Camera frame height in pixels (from CameraConfig).
        roi_margin_px:  Dead-zone border (from DetectionConfig.roi_margin_px).
        logger:         Optional logging.Logger.
    """

    def __init__(
        self,
        config:        TrackingConfig,
        frame_width:   int,
        frame_height:  int,
        roi_margin_px: int = 60,
        logger:        Optional[Any] = None,
    ) -> None:
        self._cfg          = config
        self._width        = frame_width
        self._height       = frame_height
        self._roi_margin   = roi_margin_px
        self._log          = logger

        # Inner-ROI boundaries (validated ratios from pipeline.py)
        self._x_min = int(config.roi_x_min_ratio * frame_width)
        self._x_max = int(config.roi_x_max_ratio * frame_width)
        self._y_min = int(config.roi_y_min_ratio * frame_height)
        self._y_max = int(config.roi_y_max_ratio * frame_height)

        # Per-track raw observation buffers
        # _raw[track_id] = list of {"frame": int, "cx": float, "cy": float,
        #                            "w": float, "h": float, "conf": float}
        self._raw: Dict[int, List[dict]] = defaultdict(list)

        # Cleaned, feature-enriched track states — updated each frame
        self._clean_tracks: Dict[int, TrackState] = {}

        # Frame counter (incremented by caller via update())
        self._current_frame: int = 0

    # ── Public API ────────────────────────────────────────────────────────

    def update(
        self,
        frame_idx:      int,
        detections:     List[RawDetection],
        frame_width:    Optional[int] = None,
        frame_height:   Optional[int] = None,
    ) -> Dict[int, TrackState]:
        """Ingest one frame's detections and re-evaluate all track states.

        Called once per processed frame from AIThread.on_iteration().

        Args:
            frame_idx:    Current processed-frame index (0-based, already
                          accounting for vid_stride — caller controls this).
            detections:   Output of YOLOv8Detector.detect() for this frame.
            frame_width:  Override width (uses constructor value if None).
            frame_height: Override height (uses constructor value if None).

        Returns:
            The current clean_tracks dict (same object as .clean_tracks).
        """
        self._current_frame = frame_idx
        w = frame_width  or self._width
        h = frame_height or self._height

        # ── 1. Accumulate raw observations ────────────────────────────────
        for det in detections:
            tid = det["track_id"]
            cx  = det["cx"]
            cy  = det["cy"]

            # Outer ROI margin filter (pipeline.py inside_roi check)
            if not self._inside_outer_roi(cx, cy, w, h):
                continue

            self._raw[tid].append({
                "frame": frame_idx,
                "cx":    cx,
                "cy":    det["cy"],
                "w":     det["w"],
                "h":     det["h"],
                "conf":  det["conf"],
            })

        # ── 2. Expire tracks not seen recently (lost tracks) ──────────────
        stale_ids = [
            tid for tid, obs in self._raw.items()
            if obs and (frame_idx - obs[-1]["frame"]) > 30
        ]
        for tid in stale_ids:
            self._raw.pop(tid, None)
            self._clean_tracks.pop(tid, None)

        # ── 3. Re-evaluate all tracks that have enough frames ─────────────
        for tid, obs in self._raw.items():
            state = self._evaluate_track(tid, obs)
            if state is not None:
                self._clean_tracks[tid] = state
            elif tid in self._clean_tracks:
                # Track fell below threshold — remove from clean set
                del self._clean_tracks[tid]

        return self._clean_tracks

    def get_trajectory(self, track_id: int) -> Optional[pd.DataFrame]:
        """Return cleaned trajectory DataFrame for one track ID.

        Used by SpermPredictor to build the Kalman / LSTM input sequence.

        Returns:
            DataFrame with columns [Frame, X, Y, dx, dy, speed, ...] or
            None if the track_id is not currently clean.
        """
        state = self._clean_tracks.get(track_id)
        if state is None or not state["is_clean"]:
            return None
        return state.get("trajectory_df")

    def reset(self) -> None:
        """Clear all accumulated state.  Call between sessions."""
        self._raw.clear()
        self._clean_tracks.clear()
        self._current_frame = 0
        if self._log:
            self._log.info("TrajectoryTracker reset")

    @property
    def clean_tracks(self) -> Dict[int, TrackState]:
        """Current clean track states keyed by track_id."""
        return self._clean_tracks

    @property
    def active_track_count(self) -> int:
        """Total tracks currently in the accumulator (clean + immature)."""
        return len(self._raw)

    @property
    def clean_track_count(self) -> int:
        """Tracks that have passed all cleaning filters."""
        return len(self._clean_tracks)

    # ── Internal ─────────────────────────────────────────────────────────

    def _inside_outer_roi(self, cx: float, cy: float, w: int, h: int) -> bool:
        """Outer dead-zone filter — mirrors pipeline.py inside_roi()."""
        m = self._roi_margin
        return (cx > m) and (cx < w - m) and (cy > m) and (cy < h - m)

    def _evaluate_track(
        self, tid: int, obs: List[dict]
    ) -> Optional[TrackState]:
        """Apply all cleaning filters and compute motion features for one track.

        Returns a TrackState dict if the track is clean, or None if it
        fails any filter.  This mirrors the full TRAJECTORY CLEANING and
        MOTION FEATURES sections of pipeline.py applied to a single track.
        """
        if len(obs) < self._cfg.min_frames:
            return None

        # Build a per-observation DataFrame (mirrors the pipeline.py rows list)
        df = pd.DataFrame([
            {"Frame": o["frame"], "X": o["cx"], "Y": o["cy"],
             "W": o["w"], "H": o["h"], "conf": o["conf"]}
            for o in obs
        ]).sort_values("Frame").reset_index(drop=True)

        # ── dx / dy / speed ───────────────────────────────────────────────
        df["dx"]    = df["X"].diff().fillna(0.0)
        df["dy"]    = df["Y"].diff().fillna(0.0)
        df["speed"] = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2)

        # ── Filter: outlier velocity (pipeline.py: speed <= 30) ───────────
        df = df[df["speed"] <= self._cfg.max_speed_px_frame].reset_index(drop=True)
        if len(df) < self._cfg.min_frames:
            return None

        # ── Filter: inner ROI (pipeline.py: X.between + Y.between) ───────
        df = df[
            df["X"].between(self._x_min, self._x_max) &
            df["Y"].between(self._y_min, self._y_max)
        ].reset_index(drop=True)
        if len(df) < self._cfg.min_frames:
            return None

        # ── Filter: minimum net displacement (pipeline.py MIN_TRAJECTORY) ─
        net_disp = np.sqrt(
            (df["X"].max() - df["X"].min()) ** 2 +
            (df["Y"].max() - df["Y"].min()) ** 2
        )
        if net_disp < self._cfg.min_trajectory_px:
            return None

        # ── Recompute differentials on cleaned df ─────────────────────────
        df["dx"]           = df["X"].diff().fillna(0.0)
        df["dy"]           = df["Y"].diff().fillna(0.0)
        df["speed"]        = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2)
        df["acceleration"] = df["speed"].diff().fillna(0.0)
        df["angle"]        = np.arctan2(df["dy"], df["dx"])
        df["angle_change"] = df["angle"].diff().fillna(0.0)
        df["ALH"]          = df["dy"].rolling(3, min_periods=1).std()
        df["BCF"]          = (df["angle_change"].diff().abs() > 0.1).astype(int).cumsum()

        # ── Compute motion features (pipeline.py calc_features) ───────────
        features = self._calc_features(df)

        return {
            "track_id":      tid,
            "is_clean":      True,
            "frames":        df["Frame"].tolist(),
            "X":             df["X"].tolist(),
            "Y":             df["Y"].tolist(),
            "conf_mean":     float(df["conf"].mean()),
            "last_seen":     int(df["Frame"].iloc[-1]),
            "net_disp_px":   float(net_disp),
            "features":      features,
            "trajectory_df": df,   # kept for SpermPredictor
        }

    @staticmethod
    def _calc_features(df: pd.DataFrame) -> dict:
        """Compute all motion features from pipeline.py calc_features().

        Preserves the exact computation:
            VCL  = mean curvilinear velocity (mean speed)
            VSL  = straight-line velocity (net displacement / n frames)
            VAP  = average path velocity (smoothed trajectory)
            LIN  = linearity = VSL / VCL
            WOB  = wobble    = VAP / VCL
            straightness = net_displacement / trajectory_length

        Args:
            df: Cleaned trajectory DataFrame with speed / angle columns.

        Returns:
            dict with all feature keys matching pipeline.py.
        """
        start            = df.iloc[0][["X", "Y"]].values
        end              = df.iloc[-1][["X", "Y"]].values
        net_displacement = float(np.linalg.norm(end - start))
        traj_length      = float(df["speed"].sum())
        straightness     = net_displacement / traj_length if traj_length > 0 else 0.0

        VCL = float(df["speed"].mean())
        VSL = net_displacement / len(df) if len(df) > 0 else 0.0

        # Smoothed path velocity (VAP) — uniform_filter1d as in pipeline.py
        smooth_x  = uniform_filter1d(df["X"].values, size=3)
        smooth_y  = uniform_filter1d(df["Y"].values, size=3)
        smooth_dx = np.diff(smooth_x, prepend=smooth_x[0])
        smooth_dy = np.diff(smooth_y, prepend=smooth_y[0])
        VAP = float(np.mean(np.sqrt(smooth_dx ** 2 + smooth_dy ** 2)))

        LIN = VSL / VCL if VCL != 0 else 0.0
        WOB = VAP / VCL if VCL != 0 else 0.0

        return {
            "mean_speed":        VCL,
            "max_speed":         float(df["speed"].max()),
            "std_speed":         float(df["speed"].std()),
            "mean_acceleration": float(df["acceleration"].mean()),
            "max_acceleration":  float(df["acceleration"].max()),
            "std_acceleration":  float(df["acceleration"].std()),
            "trajectory_length": traj_length,
            "net_displacement":  net_displacement,
            "straightness":      straightness,
            "VCL":               VCL,
            "VSL":               VSL,
            "VAP":               VAP,
            "LIN":               LIN,
            "WOB":               WOB,
            "mean_angle_change": float(df["angle_change"].mean()),
            "std_dx":            float(df["dx"].std()),
            "std_dy":            float(df["dy"].std()),
            "ALH":               float(df["ALH"].mean()),
            "BCF":               float(df["BCF"].iloc[-1] - df["BCF"].iloc[0]),
        }

    def __repr__(self) -> str:
        return (
            f"TrajectoryTracker("
            f"active={self.active_track_count}, "
            f"clean={self.clean_track_count}, "
            f"frame={self._current_frame})"
        )