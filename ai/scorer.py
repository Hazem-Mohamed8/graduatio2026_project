"""
ivf_system/ai/scorer.py
========================
WHO-criteria sperm quality scorer.

RESPONSIBILITY:
  Combine motion and morphology scores from all currently-clean tracks and
  return a ranked list with the best candidate identified.

  This implements the COMBINED SCORE → BEST SPERM section of pipeline.py
  in a stateful, incremental way suitable for real-time operation.

PIPELINE.PY EQUIVALENCE:
  The research pipeline computes scores in three offline phases:
    Phase A — motion scoring over all trajectories at once
    Phase B — morphology scoring over all frames at once
    Phase C — merge A + B, normalise, pick best

  In real-time mode each phase runs incrementally per-frame:
    - Motion scores are recomputed whenever a track's trajectory grows
      (called by AIThread after TrajectoryTracker.update()).
    - Morphology scores are accepted as optional updates from
      SegmentationWorker (injected via update_morph_scores()).  If no
      morphology data is available yet for a track, the scorer falls
      back to motion-only scoring for that track.
    - Combined score is computed on demand via score_all() and returns
      a sorted list — the top entry is the "best sperm" candidate.

VALIDATED PARAMETERS (pipeline.py — DO NOT change):
    MOTION_FEATURES_FULL  : all 19 features used for intra-population scaling
    SCORING_FEATURES      : ["mean_speed","straightness","VCL","VSL","LIN"]
                            (from the json export in pipeline.py)
    INVERT_MOTION         : ["mean_acceleration","max_acceleration"]
    INVERT_MORPH          : ["AspectRatio","Eccentricity","Elongation"]
    MOTION_WEIGHT         : 0.5   (from ScoringConfig default)
    MORPH_WEIGHT          : 0.5   (from ScoringConfig default)
    ZSCORE_THRESHOLD      : 3.0   (feature outlier rejection)

MORPHOLOGY NOTE:
  In pipeline.py a RandomForestRegressor selects the top-5 morphology
  features and a pre-fitted MinMaxScaler normalises them.  In real-time
  mode the morph_scaler is loaded from morph_scaler.save (produced by
  pipeline.py) and the top features list is loaded from
  selected_features.json.  If neither file is available the scorer
  operates in motion-only mode and logs a warning.

DATA CONTRACT:
    Input  : Dict[int, TrackState]   from TrajectoryTracker.clean_tracks
    Output : List[ScoredCandidate]   sorted descending by combined_score

    ScoredCandidate = {
        "track_id"      : int,
        "combined_score": float,   # 0.0 – 1.0
        "motion_score"  : float,
        "morph_score"   : float | None,
        "features"      : dict,    # full motion feature dict
        "cx"            : float,   # last-known centroid x
        "cy"            : float,   # last-known centroid y
        "conf_mean"     : float,
    }

USAGE:
    scorer = WHOScorer(config=settings.scoring, logger=get_logger("scoring"))
    scorer.load_morph_assets(
        scaler_path=settings.prediction.xy_scaler_path.parent / "morph_scaler.save",
        features_path=Path("models/selected_features.json"),
    )

    # Each frame (after tracker.update()):
    candidates = scorer.score_all(tracker.clean_tracks)
    best = candidates[0] if candidates else None
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import zscore as _scipy_zscore
from sklearn.preprocessing import MinMaxScaler

from ivf_system.config.schema import ScoringConfig


# ─────────────────────────────────────────────────────────────────────────────
# TYPE ALIASES
# ─────────────────────────────────────────────────────────────────────────────

TrackState      = dict   # from tracker.py
ScoredCandidate = dict   # see module docstring


# All 19 motion features used to scale across the population
_MOTION_FEATURES_FULL: List[str] = [
    "mean_speed", "max_speed", "std_speed",
    "mean_acceleration", "max_acceleration", "std_acceleration",
    "trajectory_length", "net_displacement", "straightness",
    "VCL", "VSL", "VAP", "LIN", "WOB",
    "mean_angle_change", "std_dx", "std_dy", "ALH", "BCF",
]

# Features inverted before summing (higher raw value = worse quality)
_INVERT_MOTION: frozenset[str] = frozenset({"mean_acceleration", "max_acceleration"})
_INVERT_MORPH:  frozenset[str] = frozenset({"AspectRatio", "Eccentricity", "Elongation"})


class WHOScorer:
    """WHO-criteria combined motion + morphology sperm scorer.

    Wraps the validated scoring logic from pipeline.py in a stateful class
    suitable for real-time per-frame scoring across a live track population.

    Args:
        config:  ScoringConfig from AppSettings.
        logger:  Optional logging.Logger.
    """

    def __init__(
        self,
        config: ScoringConfig,
        zscore_threshold: float = 3.0,
        logger: Optional[Any] = None,
    ) -> None:
        self._cfg               = config
        self._zscore_threshold  = zscore_threshold   # injected from settings.tracking.zscore_threshold
        self._log               = logger

        # Morphology assets (optional — loaded via load_morph_assets)
        self._morph_scaler: Optional[MinMaxScaler] = None
        self._morph_features: Optional[List[str]]  = None
        self._morph_mode: bool = False   # True once morph assets are ready

        # Per-track morphology scores updated from SegmentationWorker
        # {track_id: float}
        self._morph_scores: Dict[int, float] = {}

    # ── Setup ─────────────────────────────────────────────────────────────

    def load_morph_assets(
        self,
        scaler_path:   Path,
        features_path: Path,
    ) -> bool:
        """Load the morphology scaler and top-feature list from disk.

        These files are produced by pipeline.py:
            joblib.dump(morph_scaler, "morph_scaler.save")
            json.dump({"morph": top_features}, "selected_features.json")

        Args:
            scaler_path:   Path to morph_scaler.save (joblib format).
            features_path: Path to selected_features.json.

        Returns:
            True if assets were loaded successfully; False if either file
            is missing (scorer operates in motion-only mode).
        """
        try:
            import joblib
        except ImportError:
            if self._log:
                self._log.warning(
                    "joblib not available — morphology scoring disabled",
                )
            return False

        if not scaler_path.exists():
            if self._log:
                self._log.warning(
                    "morph_scaler.save not found — morphology scoring disabled",
                    extra={"path": str(scaler_path)},
                )
            return False

        if not features_path.exists():
            if self._log:
                self._log.warning(
                    "selected_features.json not found — morphology scoring disabled",
                    extra={"path": str(features_path)},
                )
            return False

        try:
            self._morph_scaler   = joblib.load(str(scaler_path))
            raw                  = json.loads(features_path.read_text(encoding="utf-8"))
            self._morph_features = raw["morph"]
            self._morph_mode     = True

            if self._log:
                self._log.info(
                    "WHOScorer morphology assets loaded",
                    extra={
                        "top_features": self._morph_features,
                        "scaler": str(scaler_path),
                    },
                )
            return True

        except Exception as exc:
            if self._log:
                self._log.error(
                    "Failed to load morphology assets — motion-only mode",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
            self._morph_mode = False
            return False

    # ── Morphology update (from SegmentationWorker) ───────────────────────

    def update_morph_scores(self, morph_scores: Dict[int, float]) -> None:
        """Accept updated morphology scores from the segmentation pipeline.

        Called by AIThread after SegmentationWorker produces new results
        (every seg_every frames).

        Args:
            morph_scores:  {track_id: morph_score} from SegmentationWorker.
        """
        self._morph_scores.update(morph_scores)

    def clear_morph_score(self, track_id: int) -> None:
        """Remove a lost track's cached morphology score."""
        self._morph_scores.pop(track_id, None)

    # ── Scoring ───────────────────────────────────────────────────────────

    def score_all(
        self,
        clean_tracks: Dict[int, TrackState],
    ) -> List[ScoredCandidate]:
        """Score all currently-clean tracks and return a ranked list.

        Implements the full pipeline.py COMBINED SCORE section:
          1. Extract motion features for each track.
          2. Negate inverted features.
          3. MinMax-scale across the population.
          4. Z-score outlier rejection.
          5. Sum selected features → motion_score.
          6. Combine with morph_score (if available) using config weights.
          7. Sort descending by combined_score.

        Args:
            clean_tracks:  From TrajectoryTracker.clean_tracks.

        Returns:
            Sorted list of ScoredCandidate dicts, best first.
            Empty list if clean_tracks is empty.
        """
        if not clean_tracks:
            return []

        # ── Build motion feature DataFrame across all clean tracks ─────────
        rows = []
        for tid, state in clean_tracks.items():
            feats = state.get("features")
            if feats is None:
                continue
            row = {"ID": tid, **feats}
            rows.append(row)

        if not rows:
            return []

        motion_df = pd.DataFrame(rows)
        missing   = [f for f in _MOTION_FEATURES_FULL if f not in motion_df.columns]
        if missing:
            # Fill any missing features with 0 (degenerate track)
            for col in missing:
                motion_df[col] = 0.0

        # ── Negate inverted features (pipeline.py: -mean_acceleration etc.) ─
        for feat in _INVERT_MOTION:
            if feat in motion_df.columns:
                motion_df[feat] = -motion_df[feat]

        # ── MinMax scale across population ────────────────────────────────
        scaler = MinMaxScaler()
        scaled_vals = scaler.fit_transform(motion_df[_MOTION_FEATURES_FULL])
        scaled_df   = pd.DataFrame(
            scaled_vals, columns=_MOTION_FEATURES_FULL, index=motion_df.index
        )
        scaled_df["ID"] = motion_df["ID"].values

        # ── Z-score outlier rejection (pipeline.py: z < 3 filter) ─────────
        if len(scaled_df) > 2:
            z         = scaled_df[_MOTION_FEATURES_FULL].apply(_scipy_zscore)
            mask      = (z.abs() < self._zscore_threshold).all(axis=1)
            scaled_df = scaled_df[mask].reset_index(drop=True)

        if scaled_df.empty:
            return []

        # ── Sum configured scoring features → motion_score ────────────────
        scoring_feats   = self._cfg.motion_features
        available_feats = [f for f in scoring_feats if f in scaled_df.columns]
        scaled_df["motion_score"] = scaled_df[available_feats].sum(axis=1)

        # ── Build candidates with combined score ───────────────────────────
        # Normalise motion_score to [0, 1] across the population
        m_min = scaled_df["motion_score"].min()
        m_max = scaled_df["motion_score"].max()
        m_range = m_max - m_min if m_max != m_min else 1.0
        scaled_df["motion_score_norm"] = (scaled_df["motion_score"] - m_min) / m_range

        candidates: List[ScoredCandidate] = []

        for _, row in scaled_df.iterrows():
            tid          = int(row["ID"])
            motion_score = float(row["motion_score_norm"])

            # Morphology score (may be None if not yet available)
            morph_score: Optional[float] = self._morph_scores.get(tid)

            # Combined score: weighted sum if morph available, else motion only
            if morph_score is not None:
                combined = (
                    self._cfg.motion_weight * motion_score
                    + self._cfg.morph_weight * morph_score
                )
            else:
                # Fall back: use motion score only, normalised to [0,1]
                combined = motion_score

            # Retrieve last position from clean_tracks for the event payload
            state = clean_tracks.get(tid, {})
            xs    = state.get("X", [0.0])
            ys    = state.get("Y", [0.0])
            cx    = float(xs[-1]) if xs else 0.0
            cy    = float(ys[-1]) if ys else 0.0

            candidates.append({
                "track_id":       tid,
                "combined_score": float(np.clip(combined, 0.0, 1.0)),
                "motion_score":   motion_score,
                "morph_score":    morph_score,
                "features":       clean_tracks.get(tid, {}).get("features", {}),
                "cx":             cx,
                "cy":             cy,
                "conf_mean":      float(state.get("conf_mean", 0.0)),
            })

        candidates.sort(key=lambda c: c["combined_score"], reverse=True)
        return candidates[: self._cfg.top_n_candidates]

    def best_candidate(
        self,
        clean_tracks: Dict[int, TrackState],
    ) -> Optional[ScoredCandidate]:
        """Return the single highest-scoring candidate, or None.

        Convenience wrapper around score_all() for the AIThread hot path.
        """
        ranked = self.score_all(clean_tracks)
        return ranked[0] if ranked else None

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def morph_mode_active(self) -> bool:
        """True if morphology assets were loaded successfully."""
        return self._morph_mode

    @property
    def cached_morph_count(self) -> int:
        """Number of tracks with a cached morphology score."""
        return len(self._morph_scores)

    def reset(self) -> None:
        """Clear per-track morphology score cache.  Call between sessions."""
        self._morph_scores.clear()
        if self._log:
            self._log.info("WHOScorer morph cache cleared")

    def __repr__(self) -> str:
        return (
            f"WHOScorer("
            f"morph_mode={self._morph_mode}, "
            f"motion_w={self._cfg.motion_weight}, "
            f"morph_w={self._cfg.morph_weight}, "
            f"cached_morph={self.cached_morph_count})"
        )