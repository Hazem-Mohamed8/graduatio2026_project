"""
ivf_system/ai/predictor.py
============================
Kalman filter + LSTM trajectory prediction, and post-prediction
contrast validation.

RESPONSIBILITY:
  Implement the PREDICTION INPUT, KALMAN FILTER, LSTM PREDICTION
  (MULTI-STEP), CONTINUE AFTER SATURATION, and VALIDATION sections of
  pipeline.py as one stateful, real-time-callable class.

PIPELINE.PY EQUIVALENCE:
  pipeline.py ran prediction ONCE per script execution, on a single
  chosen track, after the entire video had been processed offline and
  the operator typed a target second via input(). In real-time mode:

    - Kalman state is maintained per track_id and updated every frame
      (update()), exactly reproducing the per-row predict()/update()
      loop pipeline.py ran once over the full historical trajectory.
    - LSTM multi-step rollout and the "continue after saturation"
      linear-extrapolation fallback are reproduced exactly, but the
      number of seconds to predict is supplied by the caller
      (AIThread / robotics layer) instead of input().
    - Contrast validation is exposed as a pure function operating on
      a caller-supplied frame, instead of pipeline.py's own
      cv2.VideoCapture(output_video_path) + cap.set(POS_FRAMES) call —
      video I/O belongs to the camera/HAL layer, never to the AI layer.

VALIDATED PARAMETERS (pipeline.py — DO NOT change without re-validation):
    Kalman:
        Q = 0.01 * I(4)      kalman_process_noise
        R = 1.0  * I(2)      kalman_measurement_noise
        P0 = I(4)
        Constant-velocity model: state = [x, y, vx, vy]

    LSTM:
        SEQUENCE_LENGTH = 10
        PREDICT_AFTER   = 5
        TIME_SCALE      = 1.666     (real seconds → processed-video seconds)
        MAX_SEC         = settings.prediction.max_predict_sec

    Validation:
        VALIDATION_BOX_SIZE = settings.prediction.validation_box_px (40)
        CONTRAST_THRESHOLD  = settings.prediction.contrast_threshold (8.0)

KALMAN MUTATION CONTRACT
  update(track_id, x, y)           — the ONLY method that advances Kalman state.
  predict_kalman(track_id, steps)   — READ-ONLY. Operates on copies of kf.x and
                                      kf.P. The stored filter is never touched.

  This distinction is critical:
    - The GUI polls predict_kalman() on its refresh tick.
    - The Task System calls update() once per frame from the AI thread.
    - If predict_kalman() mutated the filter, each GUI poll would corrupt
      the filter state, producing wildly wrong predictions on the next update().

DATA CONTRACTS:
    KalmanFilter2D.predict() -> np.ndarray shape (2,)   [x, y]
    KalmanFilter2D.update(measurement: Sequence[float]) -> None

    SpermPredictor.update(track_id, x, y) -> None
        Feeds one new observation into that track's Kalman filter.

    SpermPredictor.predict_kalman(track_id, steps) -> Optional[Tuple[float, float]]
        Rolls a copy of the Kalman filter forward `steps` frames (no new
        measurements) and returns the final (x, y). The stored filter is
        never mutated by this call.

    SpermPredictor.predict_lstm_horizon(track_df, horizon_sec, fps) -> Tuple[float, float]
        Full pipeline.py LSTM MULTI-STEP + saturation-extrapolation
        logic for one chosen track's cleaned trajectory DataFrame.

    SpermPredictor.validate_contrast(frame, x, y) -> Tuple[float, bool]
        (contrast_std, sperm_detected) at the given point.

USAGE:
    predictor = SpermPredictor(
        config=settings.prediction,
        logger=get_logger("prediction"),
    )
    predictor.load_lstm_assets()   # loads motion_lstm.h5 + xy_scaler.save

    # Every frame (after TrajectoryTracker.update()):
    predictor.update(track_id, cx, cy)

    # On demand (task layer / GUI requests a future position):
    x_pred, y_pred = predictor.predict_kalman(track_id, steps=11)
    # — OR —
    x_pred, y_pred = predictor.predict_lstm_horizon(
        track_df=tracker.get_trajectory(chosen_id),
        horizon_sec=robotics_required_lead_time_s,
        fps=camera.fps,
    )

    # After the stage arrives at the predicted position:
    contrast, detected = predictor.validate_contrast(frame, x_pred, y_pred)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from ivf_system.config.schema import PredictionConfig

# ── Validated LSTM constants (pipeline.py — DO NOT change) ──────────────
SEQUENCE_LENGTH = 10
PREDICT_AFTER   = 5
TIME_SCALE      = 1.666
_FEATURES       = ["X", "Y"]


# ─────────────────────────────────────────────────────────────────────────────
# KALMAN FILTER  (exact pipeline.py KalmanFilter2D)
# ─────────────────────────────────────────────────────────────────────────────

class KalmanFilter2D:
    """Constant-velocity 2D Kalman filter — exact pipeline.py parameters.

    State vector: [x, y, vx, vy]^T
    Measurement:  [x, y]^T

    MUTATION CONTRACT
    -----------------
    Only two methods advance internal state:
        initialize(x, y)          — sets x; called once at track birth
        update(measurement)       — correct + predict; called every frame

    predict() is intentionally left as a pure-math helper so that
    SpermPredictor.predict_kalman() can call it on a COPY of [x, P],
    never on the live filter instance.

    Args:
        dt:                     Time step between predict() calls (frames).
        process_noise:          Diagonal Q scale.  pipeline.py: 0.01.
        measurement_noise:      Diagonal R scale.  pipeline.py: 1.0.
    """

    def __init__(
        self,
        dt: float = 1.0,
        process_noise: float = 0.01,
        measurement_noise: float = 1.0,
    ) -> None:
        self.dt = dt
        self.A = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        self.Q = np.eye(4) * process_noise
        self.R = np.eye(2) * measurement_noise
        self.P = np.eye(4)
        self.x = np.zeros((4, 1))

    def initialize(self, x: float, y: float) -> None:
        """Set initial state to a known position with zero velocity."""
        self.x = np.array([[x], [y], [0.0], [0.0]])

    def predict(self) -> np.ndarray:
        """Advance the state one dt step and return the predicted [x, y].

        WARNING: This method MUTATES self.x and self.P.
        External callers must operate on copies — see
        SpermPredictor.predict_kalman() for the correct pattern.
        """
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x[:2].flatten()

    def update(self, measurement: Sequence[float]) -> None:
        """Correct the state using a new [x, y] measurement."""
        z = np.array([[measurement[0]], [measurement[1]]])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


# ─────────────────────────────────────────────────────────────────────────────
# SPERM PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────

class SpermPredictor:
    """Per-track Kalman filtering + LSTM multi-step trajectory prediction.

    One instance lives for the duration of one session. Each tracked
    sperm gets its own KalmanFilter2D instance, created lazily on first
    update(). reset() clears all per-track state between sessions.

    MUTATION CONTRACT
    -----------------
    update(track_id, x, y)          → the ONLY mutating Kalman method.
    predict_kalman(track_id, steps) → READ-ONLY; copies state before rolling.

    This contract makes the class safe for concurrent GUI polling:
    the GUI thread may call predict_kalman() at any time without
    corrupting the filter state that the AI thread writes via update().
    An external RLock is still recommended if strict thread-safety is
    required in the future, but the mutation contract alone eliminates
    the class of bug where polling itself advances the filter.

    Args:
        config:  PredictionConfig from AppSettings.
        logger:  Optional logging.Logger.
    """

    def __init__(
        self,
        config: PredictionConfig,
        logger: Optional[Any] = None,
    ) -> None:
        self._cfg = config
        self._log = logger

        # Per-track Kalman filters: {track_id: KalmanFilter2D}
        self._kalman_filters: Dict[int, KalmanFilter2D] = {}

        # LSTM assets (loaded via load_lstm_assets)
        self._lstm_model = None
        self._xy_scaler  = None
        self._lstm_ready: bool = False

    # ── Setup ─────────────────────────────────────────────────────────────

    def load_lstm_assets(self) -> bool:
        """Load motion_lstm.h5 and xy_scaler.save from PredictionConfig paths.

        Returns:
            True if both assets loaded successfully; False otherwise
            (predict_lstm_horizon() raises ValueError when this is False).
        """
        try:
            from tensorflow.keras.models import load_model
            import joblib
        except ImportError as exc:
            if self._log:
                self._log.warning(
                    "tensorflow/joblib not available — LSTM prediction disabled",
                    extra={"error": str(exc)},
                )
            return False

        lstm_path   = self._cfg.lstm_model_path
        scaler_path = self._cfg.xy_scaler_path

        if not lstm_path.exists():
            if self._log:
                self._log.warning(
                    "motion_lstm.h5 not found — LSTM prediction disabled",
                    extra={"path": str(lstm_path)},
                )
            return False

        if not scaler_path.exists():
            if self._log:
                self._log.warning(
                    "xy_scaler.save not found — LSTM prediction disabled",
                    extra={"path": str(scaler_path)},
                )
            return False

        try:
            self._lstm_model = load_model(str(lstm_path), compile=False)
            self._xy_scaler  = joblib.load(str(scaler_path))
            self._lstm_ready = True
            if self._log:
                self._log.info(
                    "SpermPredictor LSTM assets loaded",
                    extra={"model": str(lstm_path), "scaler": str(scaler_path)},
                )
            return True
        except Exception as exc:
            if self._log:
                self._log.error(
                    "Failed to load LSTM assets — Kalman-only fallback",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
            self._lstm_ready = False
            return False

    # ── Kalman per-track update (ONLY mutating Kalman method) ─────────────

    def update(self, track_id: int, x: float, y: float) -> None:
        """Feed one new observation into the track's Kalman filter.

        This is the SOLE method permitted to advance Kalman state.
        Called once per processed frame by the Task Layer (RunAIPipelineTask).

        Creates a new KalmanFilter2D (with configured Q/R) and
        initializes it on the first observation for this track_id —
        reproducing pipeline.py's kf.initialize() + per-row predict()/
        update() loop, but incrementally instead of in one offline pass.
        """
        kf = self._kalman_filters.get(track_id)
        if kf is None:
            kf = KalmanFilter2D(
                dt=1.0,
                process_noise=self._cfg.kalman_process_noise,
                measurement_noise=self._cfg.kalman_measurement_noise,
            )
            kf.initialize(x, y)
            self._kalman_filters[track_id] = kf
        else:
            kf.predict()
            kf.update([x, y])

    # ── Read-only Kalman prediction (NO mutation of stored filter) ─────────

    def predict_kalman(
        self, track_id: int, steps: int = 1
    ) -> Optional[Tuple[float, float]]:
        """Roll a track's Kalman filter forward `steps` frames — READ ONLY.

        BUG FIX (vs. original implementation):
        The previous implementation called kf.predict() directly on the
        stored KalmanFilter2D instance. kf.predict() mutates both kf.x
        and kf.P. Each call from the GUI or Task Layer would advance the
        filter by one frame without a corresponding measurement update,
        permanently corrupting the filter state.

        FIX:
        This method now snapshots kf.x and kf.P, then simulates the
        prediction steps by applying the transition matrix (kf.A) and
        process noise (kf.Q) to those copies — identical math to
        kf.predict(), but the stored filter is never touched.

        update() remains the ONLY method that writes to kf.x / kf.P.

        Mirrors pipeline.py:
            future_preds = [kf.predict() for _ in range(future_frames)]
        but without the side effect.

        Args:
            track_id: Track to predict for. Must have had update() called
                      at least once.
            steps:    Number of dt-steps to roll forward.

        Returns:
            (x, y) after `steps` forward steps, or None if this
            track_id has no Kalman filter yet.
        """
        kf = self._kalman_filters.get(track_id)
        if kf is None:
            return None

        # ── Snapshot — never operate on the live filter ───────────────────
        x_sim = kf.x.copy()   # shape (4, 1)
        P_sim = kf.P.copy()   # shape (4, 4)

        # ── Simulate forward on copies (same math as KalmanFilter2D.predict) ─
        for _ in range(max(1, steps)):
            x_sim = kf.A @ x_sim
            P_sim = kf.A @ P_sim @ kf.A.T + kf.Q

        # Return only (x, y) — the position components of the state vector
        return float(x_sim[0, 0]), float(x_sim[1, 0])

    def evict_track(self, track_id: int) -> None:
        """Remove a lost track's Kalman filter to free memory."""
        self._kalman_filters.pop(track_id, None)

    # ── LSTM multi-step prediction (exact pipeline.py logic) ──────────────

    def predict_lstm_horizon(
        self,
        track_df: pd.DataFrame,
        horizon_sec: float,
        fps: float,
    ) -> Tuple[float, float]:
        """Predict (x, y) at `horizon_sec` real seconds ahead.

        Implements pipeline.py's PREDICTION INPUT + LSTM PREDICTION +
        CONTINUE AFTER SATURATION sections exactly:

          1. adjusted_sec = horizon_sec * TIME_SCALE
          2. future_frames = adjusted_sec * fps   (for reference / clamping)
          3. Build the LSTM input sequence from the last SEQUENCE_LENGTH
             scaled (X, Y) observations.
          4. Roll forward in PREDICT_AFTER-frame steps until
             max_predict_sec worth of frames is reached (saturation).
          5. If horizon_sec implies fewer steps than saturation, the
             rollout still reaches the same `steps` count as pipeline.py's
             `steps = max(1, max_steps - round(future_frames/PREDICT_AFTER) + 1)`
             formula — preserved verbatim.
          6. Inverse-transform the final scaled prediction.
          7. If horizon_sec exceeds ~8 processed-seconds (the LSTM's
             validated saturation point), extrapolate linearly using the
             mean dx/dy of the last 5 observations — pipeline.py's
             `extra_steps = max(0, int(sec - 8))` block, preserved exactly.

        Args:
            track_df:    Cleaned trajectory DataFrame for the chosen track
                         (from TrajectoryTracker.get_trajectory()), must
                         contain columns ["X", "Y"] sorted by Frame, with
                         at least SEQUENCE_LENGTH rows.
            horizon_sec: Real seconds ahead to predict, as requested by
                         the caller (Task Layer / robotics layer). Clamped
                         to settings.prediction.max_predict_sec.
            fps:         Frames-per-second of the active video/camera
                         stream (used only for the future_frames
                         reference calculation, matching pipeline.py).

        Returns:
            (pred_x, pred_y) in pixel coordinates, NOT yet clipped to
            frame bounds — the caller (robotics layer) owns clamping to
            width/height, since this class has no notion of frame size.

        Raises:
            ValueError: track_df has fewer than SEQUENCE_LENGTH rows, or
                        LSTM assets were never loaded successfully.
        """
        if not self._lstm_ready or self._lstm_model is None or self._xy_scaler is None:
            raise ValueError(
                "predict_lstm_horizon() requires load_lstm_assets() to "
                "have succeeded first."
            )

        if len(track_df) < SEQUENCE_LENGTH:
            raise ValueError(
                f"predict_lstm_horizon() requires at least {SEQUENCE_LENGTH} "
                f"trajectory points, got {len(track_df)}."
            )

        sec = min(float(horizon_sec), float(self._cfg.max_predict_sec))

        # ── PREDICTION INPUT (pipeline.py) ─────────────────────────────────
        adjusted_sec   = sec * TIME_SCALE
        future_frames  = int(adjusted_sec * fps)

        max_future_frames = int(self._cfg.max_predict_sec * fps)
        max_steps         = max(1, round(max_future_frames / PREDICT_AFTER))
        steps              = max(1, max_steps - round(future_frames / PREDICT_AFTER) + 1)

        # ── LSTM MULTI-STEP ROLLOUT ─────────────────────────────────────────
        xy_scaled = self._xy_scaler.transform(track_df[_FEATURES])
        current_seq = xy_scaled[-SEQUENCE_LENGTH:].copy()
        lstm_future_preds = []

        for _ in range(steps):
            input_seq   = current_seq.reshape(1, SEQUENCE_LENGTH, len(_FEATURES))
            pred_scaled = self._lstm_model.predict(input_seq, verbose=0)
            lstm_future_preds.append(pred_scaled[0])

            new_points  = np.tile(pred_scaled[0], (PREDICT_AFTER, 1))
            current_seq = np.vstack([current_seq[PREDICT_AFTER:], new_points])

        final_scaled = lstm_future_preds[-1].reshape(1, 2)
        final_pred   = self._xy_scaler.inverse_transform(
            pd.DataFrame(final_scaled, columns=_FEATURES)
        )
        final_pred_x = float(final_pred[0][0])
        final_pred_y = float(final_pred[0][1])

        # ── CONTINUE AFTER SATURATION (pipeline.py — preserved exactly) ────
        last_dx = track_df["X"].diff().iloc[-5:].mean()
        last_dy = track_df["Y"].diff().iloc[-5:].mean()

        extra_steps = max(0, int(sec - 8))

        pred_x = final_pred_x + extra_steps * last_dx * 10
        pred_y = final_pred_y + extra_steps * last_dy * 10

        return float(pred_x), float(pred_y)

    # ── Contrast validation ────────────────────────────────────────────────

    def validate_contrast(
        self,
        frame: np.ndarray,
        x: float,
        y: float,
    ) -> Tuple[float, bool]:
        """Check whether a sperm is actually present at a predicted point.

        Implements pipeline.py's VALIDATION — POSITION CHECK section
        exactly: crops a VALIDATION_BOX_SIZE square ROI centred on
        (x, y), converts to grayscale, and compares the standard
        deviation against CONTRAST_THRESHOLD.

        Args:
            frame: uint8 BGR numpy array (height, width, 3) — the frame
                   at the moment the stage/robot arrives at (x, y).
            x, y:  Predicted pixel position to validate.

        Returns:
            (contrast_std, sperm_detected)
            sperm_detected is True if contrast_std >= contrast_threshold.
        """
        height, width = frame.shape[:2]
        box = self._cfg.validation_box_px

        x1 = max(0, int(x) - box)
        y1 = max(0, int(y) - box)
        x2 = min(width,  int(x) + box)
        y2 = min(height, int(y) + box)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0, False

        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        contrast = float(np.std(gray_roi))
        detected = contrast >= self._cfg.contrast_threshold

        if self._log:
            self._log.debug(
                "Contrast validation",
                extra={
                    "x": x, "y": y,
                    "contrast": round(contrast, 2),
                    "threshold": self._cfg.contrast_threshold,
                    "detected": detected,
                },
            )

        return contrast, detected

    # ── Session boundary ─────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all per-track Kalman filter state. Call between sessions."""
        self._kalman_filters.clear()
        if self._log:
            self._log.info("SpermPredictor Kalman state cleared")

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def lstm_ready(self) -> bool:
        """True if motion_lstm.h5 and xy_scaler.save loaded successfully."""
        return self._lstm_ready

    @property
    def active_kalman_tracks(self) -> int:
        """Number of tracks with an active Kalman filter."""
        return len(self._kalman_filters)

    def __repr__(self) -> str:
        return (
            f"SpermPredictor("
            f"lstm_ready={self._lstm_ready}, "
            f"kalman_tracks={self.active_kalman_tracks})"
        )