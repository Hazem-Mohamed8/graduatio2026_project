"""
ivf_system/tasks/pipeline_task.py
===================================
RunAIPipelineTask — the single unit of work executed by AIThread each frame.

RESPONSIBILITY:
  Orchestrate one complete frame through the AI pipeline:

    detector → tracker → (segmentation) → scorer → predictor → events → result

  This class owns NO threads, NO queues, NO event bus subscriptions.
  It is a pure execute()-per-frame unit of work owned by AIThread.

ARCHITECTURE CONTRACT:
  - Task ≠ Thread.  RunAIPipelineTask owns no loop and no stop event.
  - AIThread calls run_setup() once, execute(frame, frame_idx) each frame,
    run_teardown() once at shutdown.
  - All AI components are injected at construction time.
  - EventBus is injected (not owned) — this task PUBLISHES only.
  - No frame annotation.  Presentation belongs to GUI via GUIThread.
  - No mm conversion.  Robotics calibration is deferred; x_mm/y_mm = None.
  - Segmentation cadence is enforced here:
      frame_idx % settings.segmentation.seg_every == 0

EXECUTE PIPELINE ORDER (one call = one frame):
  1.  detector.detect(frame)                     → raw_detections
  2.  tracker.update(frame_idx, raw_detections)  → clean_tracks
  3.  Detect lost track IDs                      (prev_ids - current_ids)
  4.  Evict lost tracks from predictor, seg_worker, scorer; publish TRACK_LOST
  5.  Segmentation step (conditional on frame_idx % seg_every)
  6.  scorer.score_all(clean_tracks)             → ranked candidates
  7.  If best candidate:
        predictor.update(track_id, cx, cy)
        predictor.predict_kalman(track_id, steps=predict_after)
        publish BEST_SPERM_SELECTED
        publish CANDIDATE_SCORED
  8.  session_mgr.increment_frames()
  9.  session_mgr.increment_detections(len(raw_detections))
  10. Build track_boxes from clean_tracks
  11. Build AIResult TypedDict
  12. publish FRAME_PROCESSED
  13. return AIResult

DATA CONTRACT — AIResult:
  See AIResult TypedDict below.  No annotated_frame field.
  track_boxes: {track_id: [x1, y1, x2, y2]} from clean track bboxes.
  x_mm / y_mm are always None (calibration deferred).

LOST TRACK EVICTION:
  _prev_track_ids is maintained across calls.
  Lost IDs are evicted from predictor, seg_worker, and scorer each frame
  before any new scoring occurs.

VALIDATED PARAMETERS (from AppSettings — do NOT invent new fields):
  settings.segmentation.seg_every       — segmentation cadence
  settings.prediction.predict_after     — Kalman forward steps
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set

import numpy as np

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict  # Python < 3.8 fallback

from ivf_system.ai.detector import YOLOv8Detector
from ivf_system.ai.predictor import SpermPredictor
from ivf_system.ai.scorer import ScoredCandidate, WHOScorer
from ivf_system.ai.segmentation import SegmentationWorker
from ivf_system.ai.tracker import TrajectoryTracker
from ivf_system.config.schema import AppSettings
from ivf_system.events.event_bus import EventBus
from ivf_system.events.event_types import EventType
from ivf_system.tasks.base_task import BaseTask

# ─────────────────────────────────────────────────────────────────────────────
# RESULT TYPE
# ─────────────────────────────────────────────────────────────────────────────

class AIResult(TypedDict):
    """Complete per-frame output of RunAIPipelineTask.execute().

    Consumed by AIThread, placed on the result queue for GUIThread,
    and used by the robotics / stage layer.

    Fields:
        frame_idx:          Processed frame index (caller-supplied, accounts
                            for vid_stride — not a raw camera frame counter).
        raw_count:          Number of raw detections from YOLOv8.
        clean_count:        Number of tracks that passed all cleaning filters.

        best_track_id:      ByteTrack ID of the highest-scoring candidate,
                            or None if no clean tracks exist.
        best_score:         Combined WHO score [0.0, 1.0] of best candidate,
                            or None.

        best_cx_px:         Last-known centroid X of best candidate (pixels).
        best_cy_px:         Last-known centroid Y of best candidate (pixels).

        predicted_x_px:     Kalman-predicted X for best candidate (pixels),
                            or None if prediction was not possible.
        predicted_y_px:     Kalman-predicted Y for best candidate (pixels).

        x_mm:               Stage X in millimetres — always None until
                            calibration is wired (deferred).
        y_mm:               Stage Y in millimetres — always None.

        candidates:         Full ranked list of ScoredCandidate dicts,
                            best first.  Empty list if no clean tracks.

        track_boxes:        {track_id: [x1, y1, x2, y2]} for every clean
                            track.  Built from the last bbox in each
                            TrackState.  Used by GUIThread for overlay.

        timestamp_mono:     time.monotonic() at the start of execute().
    """
    frame_idx:       int
    raw_count:       int
    clean_count:     int

    best_track_id:   Optional[int]
    best_score:      Optional[float]

    best_cx_px:      Optional[float]
    best_cy_px:      Optional[float]

    predicted_x_px:  Optional[float]
    predicted_y_px:  Optional[float]

    x_mm:            Optional[float]
    y_mm:            Optional[float]

    candidates:      List[ScoredCandidate]

    track_boxes:     Dict[int, List[float]]

    timestamp_mono:  float


# ─────────────────────────────────────────────────────────────────────────────
# TASK
# ─────────────────────────────────────────────────────────────────────────────

class RunAIPipelineTask(BaseTask):
    """Per-frame AI pipeline task.

    Injected with all AI components and infrastructure at construction.
    AIThread calls run_setup() once during its on_setup(), then
    execute(frame, frame_idx) once per processed frame during on_iteration(),
    and run_teardown() during on_teardown().

    Args:
        settings:       Immutable AppSettings (frozen Pydantic model).
        detector:       Loaded YOLOv8Detector (load() already called by AIThread).
        tracker:        TrajectoryTracker instance for this session.
        scorer:         WHOScorer instance for this session.
        predictor:      SpermPredictor instance for this session.
        seg_worker:     SegmentationWorker instance for this session.
        event_bus:      Shared application EventBus (publish only).
        session_mgr:    SessionManager instance (increment_frames /
                        increment_detections).
        logger:         Optional logging.Logger.
    """

    def __init__(
        self,
        settings:    AppSettings,
        detector:    YOLOv8Detector,
        tracker:     TrajectoryTracker,
        scorer:      WHOScorer,
        predictor:   SpermPredictor,
        seg_worker:  SegmentationWorker,
        event_bus:   EventBus,
        session_mgr: Any,
        logger:      Optional[Any] = None,
    ) -> None:
        super().__init__(name="RunAIPipelineTask", logger=logger)

        self._settings    = settings
        self._detector    = detector
        self._tracker     = tracker
        self._scorer      = scorer
        self._predictor   = predictor
        self._seg_worker  = seg_worker
        self._event_bus   = event_bus
        self._session_mgr = session_mgr

        # Lost-track detection state — maintained across execute() calls
        self._prev_track_ids: Set[int] = set()

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Validate that injected components are ready for use.

        Does NOT call detector.load() — AIThread owns that.
        Resets the lost-track ID set so a fresh session starts cleanly.
        """
        if not self._detector.is_loaded:
            raise RuntimeError(
                "RunAIPipelineTask.setup(): YOLOv8Detector is not loaded. "
                "Call detector.load() in AIThread.on_setup() before run_setup()."
            )

        if not self._seg_worker.is_loaded:
            raise RuntimeError(
                "RunAIPipelineTask.setup(): SegmentationWorker is not loaded. "
                "Call seg_worker.load(...) in AIThread.on_setup() before run_setup()."
            )

        self._prev_track_ids = set()

        if self._log:
            self._log.info(
                "RunAIPipelineTask ready",
                extra={
                    "seg_every":    self._settings.segmentation.seg_every,
                    "predict_after": self._settings.prediction.predict_after,
                },
            )

    def teardown(self) -> None:
        """No resources to release — components are owned by AIThread."""
        self._prev_track_ids.clear()
        if self._log:
            self._log.info("RunAIPipelineTask teardown complete")

    # ── Execute ───────────────────────────────────────────────────────────

    def execute(self, frame: np.ndarray, frame_idx: int) -> AIResult:
        """Run the full AI pipeline for one frame.

        Must be called only after run_setup().  Call _require_setup() first.

        Args:
            frame:      uint8 BGR numpy array from CameraThread.
            frame_idx:  Caller-maintained processed-frame index (0-based,
                        already accounting for vid_stride).

        Returns:
            AIResult TypedDict with all pipeline outputs for this frame.

        Raises:
            TaskStateError: Called before run_setup() or after run_teardown().
        """
        self._require_setup()

        timestamp = time.monotonic()

        # ── 1. Detection ──────────────────────────────────────────────────
        raw_detections = self._detector.detect(frame)

        # ── 2. Tracking ───────────────────────────────────────────────────
        clean_tracks = self._tracker.update(frame_idx, raw_detections)

        # ── 3. Detect lost tracks ─────────────────────────────────────────
        current_ids = set(clean_tracks.keys())
        lost_ids    = self._prev_track_ids - current_ids

        # ── 4. Evict lost tracks ──────────────────────────────────────────
        for lost_id in lost_ids:
            self._predictor.evict_track(lost_id)
            self._seg_worker.evict_track(lost_id)
            self._scorer.clear_morph_score(lost_id)
            self._event_bus.publish(
                EventType.TRACK_LOST,
                data={"track_id": lost_id, "frame_idx": frame_idx},
                source="RunAIPipelineTask",
            )

        self._prev_track_ids = current_ids

        # ── 5. Segmentation (conditional) ─────────────────────────────────
        if clean_tracks and (frame_idx % self._settings.segmentation.seg_every == 0):
            active_centroids: Dict[int, Dict[str, float]] = {
                tid: {
                    "cx": float(state["X"][-1]),
                    "cy": float(state["Y"][-1]),
                }
                for tid, state in clean_tracks.items()
                if state.get("X") and state.get("Y")
            }
            if active_centroids:
                morph_scores = self._seg_worker.process_frame(frame, active_centroids)
                if morph_scores:
                    self._scorer.update_morph_scores(morph_scores)

        # ── 6. Scoring ────────────────────────────────────────────────────
        candidates = self._scorer.score_all(clean_tracks)
        best       = candidates[0] if candidates else None

        # ── 7. Prediction + events ────────────────────────────────────────
        predicted_x_px: Optional[float] = None
        predicted_y_px: Optional[float] = None

        if best is not None:
            best_tid = best["track_id"]
            best_cx  = best["cx"]
            best_cy  = best["cy"]

            # Kalman update — the ONLY mutating call (mutation contract)
            self._predictor.update(best_tid, best_cx, best_cy)

            # Read-only Kalman prediction (snapshot-based, no mutation)
            kalman_result = self._predictor.predict_kalman(
                best_tid,
                steps=self._settings.prediction.predict_after,
            )
            if kalman_result is not None:
                predicted_x_px, predicted_y_px = kalman_result

            self._event_bus.publish(
                EventType.BEST_SPERM_SELECTED,
                data={
                    "track_id":       best_tid,
                    "combined_score": best["combined_score"],
                    "cx_px":          best_cx,
                    "cy_px":          best_cy,
                    "predicted_x_px": predicted_x_px,
                    "predicted_y_px": predicted_y_px,
                    "x_mm":           None,
                    "y_mm":           None,
                },
                source="RunAIPipelineTask",
            )

            self._event_bus.publish(
                EventType.CANDIDATE_SCORED,
                data={
                    "track_id":       best_tid,
                    "combined_score": best["combined_score"],
                    "motion_score":   best["motion_score"],
                    "morph_score":    best["morph_score"],
                    "frame_idx":      frame_idx,
                },
                source="RunAIPipelineTask",
            )
        else:
            best_tid = None
            best_cx  = None
            best_cy  = None

        # ── 8–9. Session accounting ───────────────────────────────────────
        self._session_mgr.increment_frames()
        self._session_mgr.increment_detections(len(raw_detections))

        # ── 10. Build track_boxes ─────────────────────────────────────────
        # Each TrackState accumulates full bbox history; we want the last
        # observation.  Raw bbox is not stored in TrackState after cleaning,
        # so we use the last W/H around the last centroid as a fallback.
        # The detector's RawDetection bbox is the source of truth, but
        # TrajectoryTracker does not retain it after cleaning.  We
        # reconstruct a bbox from (cx, cy, W[-1], H[-1]) to provide GUIThread
        # with approximate overlay boxes without storing raw bbox in TrackState.
        track_boxes: Dict[int, List[float]] = {}
        for tid, state in clean_tracks.items():
            xs = state.get("X", [])
            ys = state.get("Y", [])
            ws = state.get("W", [])
            hs = state.get("H", [])
            if xs and ys and ws and hs:
                cx_last = float(xs[-1])
                cy_last = float(ys[-1])
                w_last  = float(ws[-1])
                h_last  = float(hs[-1])
                track_boxes[tid] = [
                    cx_last - w_last / 2.0,
                    cy_last - h_last / 2.0,
                    cx_last + w_last / 2.0,
                    cy_last + h_last / 2.0,
                ]

        # ── 11. Build AIResult ────────────────────────────────────────────
        result: AIResult = {
            "frame_idx":       frame_idx,
            "raw_count":       len(raw_detections),
            "clean_count":     len(clean_tracks),

            "best_track_id":   best_tid,
            "best_score":      float(best["combined_score"]) if best else None,

            "best_cx_px":      float(best_cx)  if best_cx  is not None else None,
            "best_cy_px":      float(best_cy)  if best_cy  is not None else None,

            "predicted_x_px":  predicted_x_px,
            "predicted_y_px":  predicted_y_px,

            "x_mm":            None,
            "y_mm":            None,

            "candidates":      candidates,
            "track_boxes":     track_boxes,

            "timestamp_mono":  timestamp,
        }

        # ── 12. Publish FRAME_PROCESSED ───────────────────────────────────
        self._event_bus.publish(
            EventType.FRAME_PROCESSED,
            data={
                "frame_idx":   frame_idx,
                "raw_count":   result["raw_count"],
                "clean_count": result["clean_count"],
                "best_track_id": result["best_track_id"],
            },
            source="RunAIPipelineTask",
        )

        # ── 13. Return ────────────────────────────────────────────────────
        return result

    # ── Debug ─────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"RunAIPipelineTask("
            f"setup={self.is_setup}, "
            f"torn_down={self.is_torn_down}, "
            f"active_tracks={len(self._prev_track_ids)})"
        )