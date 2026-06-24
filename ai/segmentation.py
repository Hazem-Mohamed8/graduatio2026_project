"""
ivf_system/ai/segmentation.py
==============================
YOLOv8-seg morphology worker.

RESPONSIBILITY:
  Implement the SEGMENTATION + MORPHOLOGY PROCESSING sections of
  pipeline.py as a callable class.  Exactly:

      seg_model.predict(frame, imgsz=640, verbose=False)
      → r.masks.data                       (YOLO mask tensors)
      → binary mask → label() → regionprops()
      → area filter [30, 3000]             (min_area_px / max_area_px)
      → cKDTree nearest-neighbour match to track centroids (dist < 50px)
      → shape_feats [9 raw columns]
      → enrich_morph() [+4 derived columns: Roundness, FormFactor, Elongation, Convexity]
      → groupby(ID).mean()                 (average across frames per track)
      → morph_scaler.transform(top_features)
      → negate [AspectRatio, Eccentricity, Elongation]
      → sum(top_features) → morph_score per track ID

  Output: Dict[int, float] — one morph_score per track ID, ready for
  WHOScorer.update_morph_scores().

REAL-TIME ADAPTATION FROM PIPELINE.PY:
  pipeline.py ran segmentation in a second pass over the full video,
  caching regions with last_regions for frames between SEG_EVERY.
  In real-time mode:
    - process_frame() is called by AIThread every `seg_every` frames.
    - Between those calls the AIThread simply does not call it —
      WHOScorer keeps the last morph scores cached per track ID.
    - No "last_regions" caching needed: the caller controls the cadence.
  This preserves the SEG_EVERY=3 behaviour without the two-pass structure.

VALIDATED PARAMETERS (pipeline.py — DO NOT change):
    imgsz          : 640
    min_area_px    : 30
    max_area_px    : 3000
    match_dist_px  : 50
    INVERT_MORPH   : ["AspectRatio", "Eccentricity", "Elongation"]
    morph_top_n    : 5  (top features selected by RF, saved in selected_features.json)

ASSETS REQUIRED (produced by pipeline.py):
    morph_scaler.save         — fitted MinMaxScaler (joblib format)
    selected_features.json    — {"morph": [<top 5 feature names>]}

DATA CONTRACTS:
    Input  : frame (uint8 BGR numpy array)
              active_tracks: Dict[int, {"cx": float, "cy": float}]
                             — current centroid per track from TrajectoryTracker
    Output : Dict[int, float]  — morph_score per track ID
             (empty dict if model not loaded or no masks found)

USAGE:
    seg_worker = SegmentationWorker(
        config=settings.segmentation,
        logger=get_logger("segmentation"),
    )
    seg_worker.load(
        scaler_path=Path("models/morph_scaler.save"),
        features_path=Path("models/selected_features.json"),
    )

    # In AIThread.on_iteration() every seg_every frames:
    if frame_idx % settings.segmentation.seg_every == 0:
        centroids = {tid: {"cx": s["X"][-1], "cy": s["Y"][-1]}
                     for tid, s in tracker.clean_tracks.items()}
        morph_scores = seg_worker.process_frame(frame, centroids)
        scorer.update_morph_scores(morph_scores)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops

from ivf_system.config.schema import SegmentationConfig


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (column names matching pipeline.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

_RAW_MORPH_COLS: List[str] = [
    "Area", "MajorAxis", "MinorAxis", "AspectRatio",
    "Eccentricity", "Solidity", "ConvexArea", "Circularity", "Perimeter",
]
_DERIVED_COLS: List[str] = ["Roundness", "FormFactor", "Elongation", "Convexity"]

_ALL_MORPH_FEATURE_COLS: List[str] = [
    "Area", "MajorAxis", "MinorAxis", "AspectRatio", "Eccentricity",
    "Solidity", "ConvexArea", "Circularity", "Roundness",
    "FormFactor", "Elongation", "Convexity",
]

# Features inverted before summing (higher raw value = worse morphology)
_INVERT_MORPH: frozenset[str] = frozenset({"AspectRatio", "Eccentricity", "Elongation"})


class SegmentationWorker:
    """YOLOv8-seg morphology feature extractor and scorer.

    Wraps the validated SEGMENTATION + MORPHOLOGY PROCESSING sections
    of pipeline.py.  One instance lives for the duration of one session.
    reset() clears the per-track feature accumulator between sessions.

    Args:
        config:  SegmentationConfig from AppSettings.
        logger:  Optional logging.Logger.
    """

    def __init__(
        self,
        config: SegmentationConfig,
        logger: Optional[Any] = None,
    ) -> None:
        self._cfg    = config
        self._log    = logger
        self._model  = None
        self._loaded = False

        # Morphology scoring assets (loaded via load())
        self._morph_scaler   = None
        self._top_features:  Optional[List[str]] = None
        self._assets_ready:  bool = False

        # Rolling per-track raw morphology accumulator.
        # {track_id: List[List[float]]}  — list of 9-column raw rows per frame
        self._raw_accum: Dict[int, List[List[float]]] = defaultdict(list)

    # ── Setup ─────────────────────────────────────────────────────────────

    def load(
        self,
        scaler_path:   Path,
        features_path: Path,
    ) -> bool:
        """Load the segmentation model and morphology scoring assets.

        The YOLO seg model is loaded eagerly here (not lazily) because
        it shares the GPU with the detector and loading mid-session would
        cause a latency spike at the wrong moment.

        Args:
            scaler_path:   Path to morph_scaler.save (joblib format).
            features_path: Path to selected_features.json.

        Returns:
            True if all assets loaded successfully.

        Raises:
            FileNotFoundError: Segmentation model weights not found.
            RuntimeError:      ultralytics not available.
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for SegmentationWorker"
            ) from exc

        model_path = self._cfg.model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"Segmentation model not found: {model_path}"
            )

        self._model  = YOLO(str(model_path))
        self._loaded = True
        if self._log:
            self._log.info(
                "SegmentationWorker model loaded",
                extra={"model": str(model_path), "imgsz": self._cfg.imgsz},
            )

        # Load scoring assets (non-fatal if missing — worker still runs
        # but morph scores are not produced without the scaler)
        self._assets_ready = self._load_scoring_assets(scaler_path, features_path)
        return self._assets_ready

    def _load_scoring_assets(self, scaler_path: Path, features_path: Path) -> bool:
        try:
            import joblib
        except ImportError:
            if self._log:
                self._log.warning("joblib not available — morph scoring disabled")
            return False

        if not scaler_path.exists():
            if self._log:
                self._log.warning(
                    "morph_scaler.save not found",
                    extra={"path": str(scaler_path)},
                )
            return False

        if not features_path.exists():
            if self._log:
                self._log.warning(
                    "selected_features.json not found",
                    extra={"path": str(features_path)},
                )
            return False

        try:
            self._morph_scaler  = joblib.load(str(scaler_path))
            data                = json.loads(features_path.read_text(encoding="utf-8"))
            self._top_features  = data["morph"]
            if self._log:
                self._log.info(
                    "Morphology scoring assets loaded",
                    extra={"top_features": self._top_features},
                )
            return True
        except Exception as exc:
            if self._log:
                self._log.error(
                    "Failed to load morph scoring assets",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
            return False

    # ── Per-frame inference ───────────────────────────────────────────────

    def process_frame(
        self,
        frame:          np.ndarray,
        active_tracks:  Dict[int, Dict[str, float]],
    ) -> Dict[int, float]:
        """Run segmentation on one frame and return updated morph scores.

        Implements pipeline.py lines 235–278 (the SEG_EVERY branch):

          1. seg_model.predict(frame, imgsz=640, verbose=False)
          2. For each mask: binary → label() → regionprops()
          3. Area filter: [min_area_px, max_area_px]
          4. Build region list: [cx, cy, area, major, minor, ecc, sol, convex, per]
          5. cKDTree nearest-neighbour: match each track centroid to nearest region
             (dist < match_dist_px, default 50px)
          6. Accumulate 9 raw features per track per frame
          7. After accumulation: enrich_morph() + group mean + scale + score

        Args:
            frame:          uint8 BGR numpy array (height, width, 3).
            active_tracks:  {track_id: {"cx": float, "cy": float}}
                            Current centroid for each clean track.
                            Obtained from TrajectoryTracker.clean_tracks.

        Returns:
            Dict[int, float] — {track_id: morph_score} for all tracks
            that have accumulated enough morphology observations.
            Empty dict if model is not loaded or no masks are found.
        """
        if not self._loaded or self._model is None:
            return {}

        if not active_tracks:
            return {}

        # ── 1. Predict ────────────────────────────────────────────────────
        try:
            results = self._model.predict(
                frame,
                imgsz=self._cfg.imgsz,
                verbose=False,
            )
        except Exception as exc:
            if self._log:
                self._log.error(
                    "Segmentation predict failed",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
            return {}

        r = results[0]

        # ── 2+3. Extract regions from masks ───────────────────────────────
        regions = self._extract_regions(r)

        # ── 4. Match regions to track centroids via cKDTree ───────────────
        frame_raw = self._match_to_tracks(regions, active_tracks)

        # ── 5. Accumulate into rolling buffer ─────────────────────────────
        for tid, raw_row in frame_raw.items():
            self._raw_accum[tid].append(raw_row)

        # ── 6. Recompute morph scores for all tracks with enough data ──────
        return self._compute_morph_scores()

    # ── Internal helpers ─────────────────────────────────────────────────

    def _extract_regions(self, yolo_result: Any) -> List[List[float]]:
        """Extract valid regions from a YOLO segmentation result.

        Mirrors pipeline.py lines 239–250:
            for mask in r.masks.data.cpu().numpy():
                binary = (mask > 0).astype(np.uint8)
                labeled = label(binary)
                for region in regionprops(labeled):
                    if 30 <= region.area <= 3000:
                        regions.append([cx, cy, area, major, minor, ecc, sol, convex, per])

        Returns:
            List of 9-element lists.  Index mapping:
            [0]=cx  [1]=cy  [2]=area  [3]=major  [4]=minor
            [5]=ecc  [6]=solidity  [7]=convex_area  [8]=perimeter
        """
        regions: List[List[float]] = []

        if yolo_result.masks is None:
            return regions

        try:
            masks_np = yolo_result.masks.data.cpu().numpy()
        except Exception:
            return regions

        for mask in masks_np:
            binary  = (mask > 0).astype(np.uint8)
            labeled = label(binary)
            for region in regionprops(labeled):
                if not (self._cfg.min_area_px <= region.area <= self._cfg.max_area_px):
                    continue
                # centroid: regionprops returns (row, col) = (y, x)
                cy_reg = region.centroid[0]
                cx_reg = region.centroid[1]
                regions.append([
                    cx_reg,                 # 0: cx
                    cy_reg,                 # 1: cy
                    float(region.area),                     # 2
                    float(region.major_axis_length),        # 3
                    float(region.minor_axis_length),        # 4
                    float(region.eccentricity),             # 5
                    float(region.solidity),                 # 6
                    float(region.convex_area),              # 7
                    float(region.perimeter),                # 8
                ])

        return regions

    def _match_to_tracks(
        self,
        regions:       List[List[float]],
        active_tracks: Dict[int, Dict[str, float]],
    ) -> Dict[int, List[float]]:
        """Nearest-neighbour match between track centroids and mask regions.

        Mirrors pipeline.py lines 255–275:
            tree = cKDTree(region_xy)
            dist, idx = tree.query([cx, cy])
            if dist < 50:
                shape_feats = [area, major, minor, aspect, ecc, sol, convex, circ, per]

        Returns:
            {track_id: [9 raw feature values]}  for matched tracks.
            Unmatched tracks receive NaN rows which are excluded from scoring.
        """
        matched: Dict[int, List[float]] = {}

        if not regions:
            # No regions this frame — no matches possible
            return matched

        region_xy  = np.array([[reg[0], reg[1]] for reg in regions])
        tree       = cKDTree(region_xy)
        match_dist = self._cfg.match_dist_px

        for tid, centroid in active_tracks.items():
            cx = centroid["cx"]
            cy = centroid["cy"]
            dist, idx = tree.query([cx, cy])
            if dist >= match_dist:
                continue

            reg   = regions[idx]
            area  = reg[2]
            major = reg[3]
            minor = reg[4]
            per   = reg[8]

            # Exact pipeline.py shape_feats computation:
            matched[tid] = [
                area,                                           # Area
                major,                                          # MajorAxis
                minor,                                          # MinorAxis
                major / minor if minor > 0 else 0.0,           # AspectRatio
                reg[5],                                         # Eccentricity
                reg[6],                                         # Solidity
                reg[7],                                         # ConvexArea
                (4 * np.pi * area) / (per ** 2) if per > 0 else 0.0,  # Circularity
                per,                                            # Perimeter
            ]

        return matched

    def _compute_morph_scores(self) -> Dict[int, float]:
        """Compute per-track morph scores from the rolling accumulator.

        Implements pipeline.py MORPHOLOGY PROCESSING (lines 284–323):
          - enrich_morph(): add Roundness, FormFactor, Elongation, Convexity
          - groupby(ID).mean()
          - morph_scaler.transform(top_features)
          - negate [AspectRatio, Eccentricity, Elongation] if in top_features
          - sum(top_features) → morph_score

        Returns:
            {track_id: morph_score}  for all tracks with accumulated data.
            Empty if scoring assets not loaded.
        """
        if not self._assets_ready or self._morph_scaler is None or self._top_features is None:
            return {}

        if not self._raw_accum:
            return {}

        # Build DataFrame from all accumulated observations
        rows = []
        for tid, obs_list in self._raw_accum.items():
            for obs in obs_list:
                rows.append([tid] + obs)

        morph_df = pd.DataFrame(rows, columns=["ID"] + _RAW_MORPH_COLS)
        morph_df = morph_df.dropna(subset=_RAW_MORPH_COLS)
        if morph_df.empty:
            return {}

        # enrich_morph() — exact pipeline.py implementation
        derived = morph_df.apply(self._enrich_morph, axis=1)
        morph_df[_DERIVED_COLS] = derived

        # Drop rows where enrichment returned NaN (major == 0 guard)
        morph_df = morph_df.dropna(subset=_DERIVED_COLS)
        if morph_df.empty:
            return {}

        # Average across frames per track (pipeline.py: groupby(ID).mean())
        morph_mean = morph_df.groupby("ID")[_ALL_MORPH_FEATURE_COLS].mean().reset_index()

        # Keep only tracks for which all top features are available
        available = [f for f in self._top_features if f in morph_mean.columns]
        if len(available) < len(self._top_features):
            if self._log:
                missing = set(self._top_features) - set(available)
                self._log.warning(
                    "Some top morph features missing from accumulator",
                    extra={"missing": list(missing)},
                )
        if not available:
            return {}

        morph_valid = morph_mean.dropna(subset=available).copy()
        if morph_valid.empty:
            return {}

        # morph_scaler.transform (fitted offline by pipeline.py)
        try:
            scaled_vals = self._morph_scaler.transform(morph_valid[available])
        except Exception as exc:
            if self._log:
                self._log.error(
                    "morph_scaler.transform failed",
                    extra={"error": str(exc)},
                    exc_info=True,
                )
            return {}

        scaled_df = pd.DataFrame(scaled_vals, columns=available)
        scaled_df["ID"] = morph_valid["ID"].values

        # Negate quality-inverted features (pipeline.py lines 319–321)
        for feat in _INVERT_MORPH:
            if feat in scaled_df.columns:
                scaled_df[feat] = -scaled_df[feat]

        # Sum → morph_score (pipeline.py line 323)
        scaled_df["morph_score"] = scaled_df[available].sum(axis=1)

        return {
            int(row["ID"]): float(row["morph_score"])
            for _, row in scaled_df.iterrows()
        }

    @staticmethod
    def _enrich_morph(row: pd.Series) -> pd.Series:
        """Derived morphology features — exact pipeline.py enrich_morph().

        Computes:
            Roundness   = 4 * area / (π * major²)
            FormFactor  = 4π * area / perimeter²
            Elongation  = minor / major
            Convexity   = convex_area / area

        Returns pd.Series([nan, nan, nan, nan]) when major == 0 to
        preserve the exact pipeline.py guard.
        """
        area   = row["Area"]
        major  = row["MajorAxis"]
        minor  = row["MinorAxis"]
        convex = row["ConvexArea"]
        per    = row["Perimeter"]

        if major == 0:
            return pd.Series([np.nan, np.nan, np.nan, np.nan])

        roundness   = 4 * area / (np.pi * major ** 2)
        form_factor = (4 * np.pi * area / (per ** 2)) if per > 0 else np.nan
        elongation  = minor / major
        convexity   = convex / area if area > 0 else np.nan

        return pd.Series([roundness, form_factor, elongation, convexity])

    # ── Session boundary ─────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear the morphology accumulator.  Call between sessions."""
        self._raw_accum.clear()
        if self._log:
            self._log.info("SegmentationWorker accumulator cleared")

    def evict_track(self, track_id: int) -> None:
        """Remove a lost track from the accumulator.

        Called by AIThread when TrajectoryTracker drops a track (lost for
        > 30 frames), preventing stale morphology data from accumulating
        memory indefinitely.
        """
        self._raw_accum.pop(track_id, None)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def assets_ready(self) -> bool:
        """True if morph_scaler and top_features are loaded."""
        return self._assets_ready

    @property
    def tracked_id_count(self) -> int:
        """Number of track IDs with at least one accumulated observation."""
        return len(self._raw_accum)

    def __repr__(self) -> str:
        return (
            f"SegmentationWorker("
            f"loaded={self._loaded}, "
            f"assets={self._assets_ready}, "
            f"tracks={self.tracked_id_count})"
        )