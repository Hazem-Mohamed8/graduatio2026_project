"""
ivf_system/ai
=============
AI inference layer for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from detector, tracker, scorer, segmentation, or
predictor submodules.

    from ivf_system.ai import (
        YOLOv8Detector,
        TrajectoryTracker,
        WHOScorer,
        SegmentationWorker,
        SpermPredictor,
        KalmanFilter2D,
    )

Boot sequence (AIThread.on_setup() only):
    detector = YOLOv8Detector(config=settings.detection, logger=get_logger("detection"))
    detector.load()

    tracker  = TrajectoryTracker(
        config=settings.tracking,
        frame_width=settings.camera.width,
        frame_height=settings.camera.height,
        roi_margin_px=settings.detection.roi_margin_px,
        logger=get_logger("tracking"),
    )

    scorer   = WHOScorer(
        config=settings.scoring,
        zscore_threshold=settings.tracking.zscore_threshold,
        logger=get_logger("scoring"),
    )
    scorer.load_morph_assets(
        scaler_path=Path("models/morph_scaler.save"),
        features_path=Path("models/selected_features.json"),
    )

    seg_worker = SegmentationWorker(config=settings.segmentation, logger=get_logger("segmentation"))
    seg_worker.load(
        scaler_path=Path("models/morph_scaler.save"),
        features_path=Path("models/selected_features.json"),
    )

    predictor = SpermPredictor(config=settings.prediction, logger=get_logger("prediction"))
    predictor.load_lstm_assets()

Per-frame hot path (AIThread.on_iteration()):
    raw          = detector.detect(frame)
    clean_tracks = tracker.update(frame_idx, raw)

    if frame_idx % settings.segmentation.seg_every == 0:
        centroids = {tid: {"cx": s["X"][-1], "cy": s["Y"][-1]}
                     for tid, s in clean_tracks.items()}
        morph_scores = seg_worker.process_frame(frame, centroids)
        scorer.update_morph_scores(morph_scores)

    best = scorer.best_candidate(clean_tracks)
    if best:
        predictor.update(best["track_id"], best["cx"], best["cy"])

Session reset (SessionManager.on_session_ended event):
    tracker.reset()
    scorer.reset()
    seg_worker.reset()
    predictor.reset()

Package responsibilities
------------------------
This package wraps the validated research pipeline.py behaviour into clean,
dependency-injected, testable classes. No class in this package touches
hardware, queues, the EventBus, or GUI — that orchestration belongs to the
Task layer (Phase 9) and Thread layer (Phase 10), built on top of these
classes, not inside them.

  YOLOv8Detector    — ultralytics YOLO + ByteTrack single-frame inference
  TrajectoryTracker — rolling trajectory accumulation + cleaning (15 filters)
  WHOScorer         — WHO motion + morphology combined scoring
  SegmentationWorker — YOLOv8-seg + morphology feature extraction/scoring
  SpermPredictor    — Kalman filter + LSTM trajectory prediction
  KalmanFilter2D    — constant-velocity 2D Kalman filter (re-exported for
                      direct unit testing without constructing SpermPredictor)

Dependencies (all injected, never imported inside these modules):
  ultralytics         — YOLO model loading and inference
  numpy / pandas      — array and DataFrame operations
  scipy               — uniform_filter1d, zscore, cKDTree
  sklearn             — MinMaxScaler (scoring normalisation)
  skimage             — label, regionprops (morphology)
  tensorflow.keras    — LSTM model loading (predictor)
  joblib              — scaler persistence loading
  cv2                 — contrast validation (predictor)
"""

from ivf_system.ai.detector import YOLOv8Detector
from ivf_system.ai.tracker import TrajectoryTracker
from ivf_system.ai.scorer import WHOScorer
from ivf_system.ai.segmentation import SegmentationWorker
from ivf_system.ai.predictor import SpermPredictor, KalmanFilter2D

__all__ = [
    # Detection + tracking
    "YOLOv8Detector",
    "TrajectoryTracker",
    # Scoring
    "WHOScorer",
    # Morphology
    "SegmentationWorker",
    # Prediction
    "SpermPredictor",
    "KalmanFilter2D",
]