"""
ivf_system/gui/live_feed_view.py
==================================
Live Feed view — AI pipeline overlay display for the IVF system.

RESPONSIBILITY
--------------
  Display a real-time visual overlay of the AI pipeline's per-frame output
  on the 'Live Feed' tab of MainWindow's CTkTabview.

  The result_queue carries AIResult TypedDict payloads (verified from
  pipeline_task.py). These contain no raw camera frames — only structured
  AI output data. The live feed therefore renders a synthetic overlay
  canvas that visualises:

    • Bounding boxes for all clean tracked sperm candidates
    • Colour-coded track IDs and combined scores
    • Best candidate highlight with predicted position crosshair
    • Per-frame statistics: FPS estimate, raw/clean detection counts

  Raw camera frames are NOT available through result_queue. Frame
  acquisition for visual display requires a dedicated camera preview path
  (Phase 17+). Until then, overlay is rendered on a dark background that
  clearly communicates it is AI data, not a live camera image.

  DESIGN NOTE ON FUTURE CAMERA INTEGRATION:
    When Phase 17 delivers a frame_queue consumer for GUI preview,
    a `receive_frame(np_array)` method will be added here and the canvas
    will switch from synthetic background to live frame rendering.
    The overlay drawing logic is already frame-independent and will work
    without changes.

AIResult PAYLOAD (verified from pipeline_task.py):
  frame_idx:       int
  raw_count:       int
  clean_count:     int
  best_track_id:   Optional[int]
  best_score:      Optional[float]
  best_cx_px:      Optional[float]
  best_cy_px:      Optional[float]
  predicted_x_px:  Optional[float]
  predicted_y_px:  Optional[float]
  x_mm:            Optional[float]    (always None until calibration)
  y_mm:            Optional[float]    (always None until calibration)
  candidates:      List[ScoredCandidate]
  track_boxes:     Dict[int, List[float]]   {track_id: [x1,y1,x2,y2]}
  timestamp_mono:  float

THREADING CONTRACT
------------------
  update_result() and mark_selected_sperm() are called exclusively from
  the Tk main thread (MainWindow._drain_result_queue() and an after(0,...)
  callback respectively). No additional locking is required.

DEPENDENCIES (injected)
-----------------------
  result_queue : TypedQueue[Any]  — AI→GUI queue; polled by MainWindow tick
                                    and passed here via update_result()
  logger       : logging.Logger
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import customtkinter as ctk

# ── Palette ────────────────────────────────────────────────────────────────
_CLR_BG            = "#12121E"
_CLR_PANEL         = "#1A1A2E"
_CLR_BORDER        = "#2E2E4E"
_CLR_TEXT          = "#E0E0E0"
_CLR_TEXT_DIM      = "#7A7A9A"
_CLR_CANVAS_BG     = "#0A0A14"    # near-black — simulates dark microscope field
_CLR_GRID          = "#1A1A2A"    # subtle grid lines on canvas
_CLR_TRACK_DEFAULT = "#4A90D9"    # standard track bounding box (blue)
_CLR_TRACK_BEST    = "#00E5C0"    # best candidate highlight (teal)
_CLR_TRACK_SCORED  = "#F39C12"    # tracks with a morph score (amber)
_CLR_PREDICT       = "#FF6B6B"    # predicted position crosshair (coral)
_CLR_LABEL_BG      = "#1A1A2E"    # track label background
_CLR_METRIC_VAL    = "#5BB3F0"
_CLR_FPS_OK        = "#27AE60"
_CLR_FPS_WARN      = "#F39C12"
_CLR_FPS_BAD       = "#E74C3C"

# Canvas logical dimensions — the overlay coordinate space.
# AIResult track_boxes uses pixel coordinates from the camera/AI pipeline.
# These are normalised to canvas dimensions at draw time.
_CANVAS_W = 854     # 16:9 at half-1080p width
_CANVAS_H = 480

# How many recent timestamps to keep for FPS estimation
_FPS_WINDOW = 20

# Crosshair arm length (px in canvas space)
_CROSSHAIR_ARM = 14

# Track label font size
_LABEL_FONT_SIZE = 9

# Maximum candidates to show in the sidebar list
_MAX_CANDIDATES_LIST = 10

# Assumed source resolution for coordinate scaling (matches DetectionConfig)
_SOURCE_W_DEFAULT = 1280
_SOURCE_H_DEFAULT = 720


class LiveFeedView:
    """AI pipeline overlay canvas for the Live Feed tab.

    Composed into the 'Live Feed' tab of MainWindow's CTkTabview.
    Receives pre-processed AIResult dicts — never raw camera frames.

    Args:
        parent:       CTkFrame of the Live Feed tab.
        result_queue: Injected for type-hint purposes; not polled here —
                      MainWindow drains the queue and calls update_result().
        logger:       Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        result_queue: Any,
        logger: Optional[Any] = None,
    ) -> None:
        self._result_queue = result_queue    # held but not polled here
        self._log          = logger

        # State tracking
        self._last_result:          Optional[dict] = None
        self._selected_track_id:    Optional[int]  = None
        self._frame_timestamps:     deque[float]   = deque(maxlen=_FPS_WINDOW)
        self._total_frames_rendered: int            = 0

        # Source resolution — updated from first AIResult if available
        # Used to scale pixel coordinates to canvas dimensions
        self._source_w = _SOURCE_W_DEFAULT
        self._source_h = _SOURCE_H_DEFAULT

        # Canvas draw ID registry — used for differential canvas updates
        self._draw_ids: Dict[str, Any] = {}

        # Build the layout
        self._build(parent)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> None:
        """Construct the live feed layout."""
        parent.columnconfigure(0, weight=3)   # canvas column (wider)
        parent.columnconfigure(1, weight=1)   # sidebar column
        parent.rowconfigure(0, weight=1)
        parent.rowconfigure(1, weight=0)      # stats strip

        # ── Main canvas ────────────────────────────────────────────────────
        canvas_panel = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        canvas_panel.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        canvas_panel.rowconfigure(1, weight=1)
        canvas_panel.columnconfigure(0, weight=1)

        _section_label(canvas_panel, "Live AI Overlay")

        # Tk Canvas inside a frame so it resizes correctly
        canvas_frame = ctk.CTkFrame(canvas_panel, fg_color=_CLR_CANVAS_BG, corner_radius=4)
        canvas_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        # Use tkinter Canvas directly — CTk has no Canvas equivalent
        import tkinter as tk
        self._canvas = tk.Canvas(
            canvas_frame,
            bg=_CLR_CANVAS_BG,
            highlightthickness=0,
            width=_CANVAS_W,
            height=_CANVAS_H,
        )
        self._canvas.grid(row=0, column=0, sticky="nsew")

        # Draw static background grid
        self._draw_background_grid()

        # "No data" placeholder
        self._placeholder_id = self._canvas.create_text(
            _CANVAS_W // 2,
            _CANVAS_H // 2,
            text="Waiting for AI pipeline…",
            fill=_CLR_TEXT_DIM,
            font=("Courier", 14),
        )

        # ── Sidebar: candidates + info ─────────────────────────────────────
        sidebar = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        sidebar.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(1, weight=1)

        _section_label(sidebar, "Candidates")

        # Scrollable candidate list
        self._candidate_scroll = ctk.CTkScrollableFrame(
            sidebar,
            fg_color="transparent",
            scrollbar_button_color="#2E2E4E",
        )
        self._candidate_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        # Candidate row cache — created on first appearance, updated thereafter
        self._candidate_rows: Dict[int, "_CandidateRow"] = {}

        # ── Bottom stats strip ─────────────────────────────────────────────
        stats_strip = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
            height=56,
        )
        stats_strip.grid(
            row=1, column=0, columnspan=2,
            sticky="ew", padx=8, pady=(0, 8),
        )
        stats_strip.grid_propagate(False)
        self._build_stats_strip(stats_strip)

    def _build_stats_strip(self, parent: Any) -> None:
        """Build the bottom statistics strip."""
        parent.columnconfigure(tuple(range(6)), weight=1)

        stat_defs = [
            ("FPS",       "fps"),
            ("Frame #",   "frame_idx"),
            ("Raw Det.",  "raw_count"),
            ("Tracked",   "clean_count"),
            ("Best ID",   "best_track_id"),
            ("Best Score","best_score"),
        ]

        self._stat_labels: Dict[str, ctk.CTkLabel] = {}

        for col, (label, key) in enumerate(stat_defs):
            cell = ctk.CTkFrame(parent, fg_color="transparent")
            cell.grid(row=0, column=col, padx=6, pady=6, sticky="ew")

            ctk.CTkLabel(
                cell,
                text=label.upper(),
                font=ctk.CTkFont(size=9),
                text_color=_CLR_TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")

            val_lbl = ctk.CTkLabel(
                cell,
                text="—",
                font=ctk.CTkFont(size=13, weight="bold", family="Courier"),
                text_color=_CLR_METRIC_VAL,
                anchor="w",
            )
            val_lbl.pack(anchor="w")
            self._stat_labels[key] = val_lbl

    # ─────────────────────────────────────────────
    # PUBLIC UPDATE API  (Tk main thread only)
    # ─────────────────────────────────────────────

    def update_result(self, result: Any) -> None:
        """Process one AIResult dict from the result_queue.

        Called by MainWindow._drain_result_queue() on the Tk main thread.
        Defensive: any missing key is treated as None — never raises.

        Args:
            result: AIResult TypedDict (or any dict) from the result_queue.
        """
        if not isinstance(result, dict):
            return

        self._last_result = result
        now = time.monotonic()
        self._frame_timestamps.append(now)
        self._total_frames_rendered += 1

        # ── Update stats strip ─────────────────────────────────────────────
        fps = self._estimate_fps()
        self._update_stat("fps",          f"{fps:.1f}")
        self._update_stat("frame_idx",    str(result.get("frame_idx", "—")))
        self._update_stat("raw_count",    str(result.get("raw_count", "—")))
        self._update_stat("clean_count",  str(result.get("clean_count", "—")))
        best_tid = result.get("best_track_id")
        self._update_stat("best_track_id", str(best_tid) if best_tid is not None else "—")
        best_score = result.get("best_score")
        self._update_stat(
            "best_score",
            f"{best_score:.4f}" if best_score is not None else "—",
        )

        # FPS colour
        fps_lbl = self._stat_labels.get("fps")
        if fps_lbl is not None:
            color = (
                _CLR_FPS_OK   if fps >= 25 else
                _CLR_FPS_WARN if fps >= 10 else
                _CLR_FPS_BAD
            )
            fps_lbl.configure(text_color=color)

        # ── Redraw overlay ─────────────────────────────────────────────────
        self._redraw_overlay(result)

        # ── Update candidate sidebar ───────────────────────────────────────
        candidates = result.get("candidates") or []
        self._update_candidate_list(candidates, best_track_id=best_tid)

    def mark_selected_sperm(self, data: dict) -> None:
        """Highlight the best-selected sperm on the canvas.

        Called from MainWindow after(0, ...) when BEST_SPERM_SELECTED fires.
        Stores the track ID so the next redraw will use the selection colour.

        Args:
            data: BEST_SPERM_SELECTED event.data dict.
                  Verified keys: track_id, combined_score, cx_px, cy_px,
                  predicted_x_px, predicted_y_px.
        """
        self._selected_track_id = data.get("track_id")
        # Trigger an immediate re-highlight if we have a last result
        if self._last_result is not None:
            self._redraw_overlay(self._last_result)

    # ─────────────────────────────────────────────
    # CANVAS DRAWING
    # ─────────────────────────────────────────────

    def _redraw_overlay(self, result: dict) -> None:
        """Clear and redraw all AI overlay elements on the canvas."""
        # Remove all dynamic overlay items (not the static grid)
        self._canvas.delete("overlay")

        # Remove placeholder on first real data
        if self._placeholder_id is not None:
            self._canvas.delete(self._placeholder_id)
            self._placeholder_id = None

        track_boxes: Dict[int, List[float]] = result.get("track_boxes") or {}
        best_track_id: Optional[int] = result.get("best_track_id")
        best_cx_px:    Optional[float] = result.get("best_cx_px")
        best_cy_px:    Optional[float] = result.get("best_cy_px")
        predicted_x:   Optional[float] = result.get("predicted_x_px")
        predicted_y:   Optional[float] = result.get("predicted_y_px")
        candidates:    list            = result.get("candidates") or []

        # Build morph-scored track set for colour differentiation
        morph_scored_ids: set[int] = set()
        for c in candidates:
            if isinstance(c, dict) and c.get("morph_score", 0.0) > 0.0:
                morph_scored_ids.add(c.get("track_id", -1))

        # ── Draw all track bounding boxes ──────────────────────────────────
        for track_id, bbox in track_boxes.items():
            if len(bbox) < 4:
                continue

            x1, y1, x2, y2 = bbox
            cx1, cy1 = self._scale_point(x1, y1)
            cx2, cy2 = self._scale_point(x2, y2)

            is_best     = (track_id == best_track_id)
            is_selected = (track_id == self._selected_track_id)

            if is_best or is_selected:
                color = _CLR_TRACK_BEST
                width = 2
            elif track_id in morph_scored_ids:
                color = _CLR_TRACK_SCORED
                width = 1
            else:
                color = _CLR_TRACK_DEFAULT
                width = 1

            # Bounding box rectangle
            self._canvas.create_rectangle(
                cx1, cy1, cx2, cy2,
                outline=color,
                width=width,
                tags="overlay",
            )

            # Track ID label
            lbl_x = cx1 + 2
            lbl_y = cy1 - 12 if cy1 > 14 else cy2 + 2
            self._canvas.create_text(
                lbl_x, lbl_y,
                text=f"#{track_id}",
                fill=color,
                font=("Courier", _LABEL_FONT_SIZE),
                anchor="nw",
                tags="overlay",
            )

        # ── Draw best candidate centroid dot ──────────────────────────────
        if best_cx_px is not None and best_cy_px is not None:
            bx, by = self._scale_point(best_cx_px, best_cy_px)
            r = 4
            self._canvas.create_oval(
                bx - r, by - r, bx + r, by + r,
                fill=_CLR_TRACK_BEST,
                outline="",
                tags="overlay",
            )

        # ── Draw predicted position crosshair ─────────────────────────────
        if predicted_x is not None and predicted_y is not None:
            px, py = self._scale_point(predicted_x, predicted_y)
            arm = _CROSSHAIR_ARM
            # Horizontal arm
            self._canvas.create_line(
                px - arm, py, px + arm, py,
                fill=_CLR_PREDICT, width=1, dash=(4, 3),
                tags="overlay",
            )
            # Vertical arm
            self._canvas.create_line(
                px, py - arm, px, py + arm,
                fill=_CLR_PREDICT, width=1, dash=(4, 3),
                tags="overlay",
            )
            # Line from centroid to predicted position
            if best_cx_px is not None and best_cy_px is not None:
                bx, by = self._scale_point(best_cx_px, best_cy_px)
                self._canvas.create_line(
                    bx, by, px, py,
                    fill=_CLR_PREDICT, width=1, dash=(2, 4),
                    tags="overlay",
                )

        # ── Frame index watermark ──────────────────────────────────────────
        frame_idx = result.get("frame_idx")
        if frame_idx is not None:
            self._canvas.create_text(
                _CANVAS_W - 6, _CANVAS_H - 6,
                text=f"f#{frame_idx}",
                fill=_CLR_TEXT_DIM,
                font=("Courier", 8),
                anchor="se",
                tags="overlay",
            )

    def _draw_background_grid(self) -> None:
        """Draw a subtle reference grid on the canvas background (static)."""
        cols = 8
        rows = 6
        step_x = _CANVAS_W // cols
        step_y = _CANVAS_H // rows

        for i in range(1, cols):
            x = i * step_x
            self._canvas.create_line(
                x, 0, x, _CANVAS_H,
                fill=_CLR_GRID, width=1, tags="grid",
            )
        for j in range(1, rows):
            y = j * step_y
            self._canvas.create_line(
                0, y, _CANVAS_W, y,
                fill=_CLR_GRID, width=1, tags="grid",
            )

        # Centre crosshair (indicates microscope optical axis)
        cx, cy = _CANVAS_W // 2, _CANVAS_H // 2
        arm = 20
        self._canvas.create_line(
            cx - arm, cy, cx + arm, cy,
            fill="#252535", width=1, tags="grid",
        )
        self._canvas.create_line(
            cx, cy - arm, cx, cy + arm,
            fill="#252535", width=1, tags="grid",
        )

    def _scale_point(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Scale a point from source resolution to canvas dimensions."""
        cx = (x_px / self._source_w) * _CANVAS_W
        cy = (y_px / self._source_h) * _CANVAS_H
        return cx, cy

    # ─────────────────────────────────────────────
    # CANDIDATE SIDEBAR
    # ─────────────────────────────────────────────

    def _update_candidate_list(
        self,
        candidates: list,
        *,
        best_track_id: Optional[int],
    ) -> None:
        """Refresh the candidate sidebar list.

        Creates row widgets on demand; updates existing ones via differential
        configure() calls. Rows beyond _MAX_CANDIDATES_LIST are ignored.

        Args:
            candidates:      List of ScoredCandidate dicts (best first).
            best_track_id:   The current best track ID for highlight.
        """
        # Hide rows not present in this frame
        active_ids: set[int] = set()

        for i, cand in enumerate(candidates[:_MAX_CANDIDATES_LIST]):
            if not isinstance(cand, dict):
                continue

            track_id = cand.get("track_id")
            if track_id is None:
                continue
            active_ids.add(track_id)

            if track_id not in self._candidate_rows:
                self._candidate_rows[track_id] = _CandidateRow(
                    self._candidate_scroll, track_id
                )

            self._candidate_rows[track_id].update(
                rank=i + 1,
                combined_score=cand.get("combined_score", 0.0),
                motion_score=cand.get("motion_score", 0.0),
                morph_score=cand.get("morph_score", 0.0),
                is_best=(track_id == best_track_id),
            )

        # Hide rows for tracks that disappeared
        for tid, row in self._candidate_rows.items():
            if tid not in active_ids:
                row.hide()

    # ─────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────

    def _estimate_fps(self) -> float:
        """Estimate frames-per-second from the recent timestamp window."""
        if len(self._frame_timestamps) < 2:
            return 0.0
        elapsed = self._frame_timestamps[-1] - self._frame_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_timestamps) - 1) / elapsed

    def _update_stat(self, key: str, text: str) -> None:
        """Differential update for a stats strip label."""
        lbl = self._stat_labels.get(key)
        if lbl is not None and lbl.cget("text") != text:
            lbl.configure(text=text)

    def __repr__(self) -> str:
        return (
            f"LiveFeedView("
            f"frames={self._total_frames_rendered}, "
            f"selected={self._selected_track_id})"
        )


# ─────────────────────────────────────────────
# CANDIDATE ROW WIDGET  (internal helper class)
# ─────────────────────────────────────────────

class _CandidateRow:
    """One row in the candidate sidebar list.

    Created on demand when a track_id first appears in a result.
    Updated cheaply via differential configure() calls.
    Hidden (not destroyed) when the track disappears for one frame —
    the same track may reappear in subsequent frames.
    """

    _CLR_BEST_ROW = "#0A2A1A"
    _CLR_NORM_ROW = "#1A1A2E"
    _CLR_BORDER_BEST = "#00E5C0"
    _CLR_BORDER_NORM = "#2E2E4E"

    def __init__(self, parent: Any, track_id: int) -> None:
        self._track_id   = track_id
        self._visible    = True

        self._frame = ctk.CTkFrame(
            parent,
            fg_color=self._CLR_NORM_ROW,
            corner_radius=4,
            border_width=1,
            border_color=self._CLR_BORDER_NORM,
        )
        self._frame.pack(fill="x", padx=4, pady=2)
        self._frame.columnconfigure(1, weight=1)

        # Rank badge
        self._lbl_rank = ctk.CTkLabel(
            self._frame,
            text="#1",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#A0A0C0",
            width=24,
            anchor="center",
        )
        self._lbl_rank.grid(row=0, column=0, rowspan=2, padx=(6, 4), pady=4)

        # Track ID
        self._lbl_id = ctk.CTkLabel(
            self._frame,
            text=f"Track {track_id}",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#C0C0E0",
            anchor="w",
        )
        self._lbl_id.grid(row=0, column=1, sticky="w", padx=2, pady=(4, 0))

        # Score bar
        self._lbl_scores = ctk.CTkLabel(
            self._frame,
            text="",
            font=ctk.CTkFont(size=9, family="Courier"),
            text_color="#8A8A9A",
            anchor="w",
        )
        self._lbl_scores.grid(row=1, column=1, sticky="w", padx=2, pady=(0, 4))

        # Combined score (right side)
        self._lbl_combined = ctk.CTkLabel(
            self._frame,
            text="0.000",
            font=ctk.CTkFont(size=12, weight="bold", family="Courier"),
            text_color="#5BB3F0",
            width=48,
            anchor="e",
        )
        self._lbl_combined.grid(row=0, column=2, rowspan=2, padx=(0, 6), pady=4)

        # Cache
        self._last_rank     = -1
        self._last_combined = -1.0
        self._last_is_best  = False

    def update(
        self,
        *,
        rank: int,
        combined_score: float,
        motion_score: float,
        morph_score: float,
        is_best: bool,
    ) -> None:
        """Differential update of the candidate row."""
        if not self._visible:
            self._frame.pack(fill="x", padx=4, pady=2)
            self._visible = True

        if rank != self._last_rank:
            self._lbl_rank.configure(text=f"#{rank}")
            self._last_rank = rank

        combined_rounded = round(combined_score, 3)
        if combined_rounded != round(self._last_combined, 3):
            self._lbl_combined.configure(text=f"{combined_score:.3f}")
            self._lbl_scores.configure(
                text=f"mot:{motion_score:.2f}  mor:{morph_score:.2f}"
            )
            self._last_combined = combined_score

        if is_best != self._last_is_best:
            if is_best:
                self._frame.configure(
                    fg_color=self._CLR_BEST_ROW,
                    border_color=self._CLR_BORDER_BEST,
                )
                self._lbl_combined.configure(text_color="#00E5C0")
            else:
                self._frame.configure(
                    fg_color=self._CLR_NORM_ROW,
                    border_color=self._CLR_BORDER_NORM,
                )
                self._lbl_combined.configure(text_color="#5BB3F0")
            self._last_is_best = is_best

    def hide(self) -> None:
        """Unpack the row without destroying it."""
        if self._visible:
            self._frame.pack_forget()
            self._visible = False


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _section_label(parent: Any, text: str) -> ctk.CTkLabel:
    """Create a section header label packed at the top of a panel."""
    lbl = ctk.CTkLabel(
        parent,
        text=text,
        font=ctk.CTkFont(size=12, weight="bold"),
        text_color="#A0A0C0",
        anchor="w",
    )
    lbl.pack(fill="x", padx=10, pady=(8, 4))
    ctk.CTkFrame(parent, height=1, fg_color="#2E2E4E").pack(
        fill="x", padx=8, pady=(0, 4)
    )
    return lbl