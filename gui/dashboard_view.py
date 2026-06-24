"""
ivf_system/gui/dashboard_view.py
=================================
Dashboard view — system health overview for operators and technicians.

RESPONSIBILITY
--------------
  Provide a single-glance view of the entire system's health:

  Left column — Thread Health Grid
    One HealthIndicator card per registered thread, laid out in a
    responsive grid. Cards are created lazily: the first call to
    update_thread_health() that carries a new thread name creates its
    card on the fly. Cards are never destroyed — a thread that
    disappears from health_snapshot() retains its last-known state
    with a "STOPPED" badge, which is correct clinical behaviour (the
    operator must know a thread stopped, not just that it vanished
    from the display).

  Right column — Watchdog Alert Panel
    Scrollable log of WATCHDOG_ALERT events. Each entry shows the
    thread name, reason, and a monotonic timestamp relative to the
    GUI start time. Persistent for the lifetime of the window.

  Bottom strip — Live Session Metrics
    Read from current_info() dict (polled by MainWindow tick and
    passed in via update_session_info()). Shows: duration, frames,
    detections, tracks, selections, and best score.

THREADING CONTRACT
------------------
  All public methods called from the Tk main thread only:
    • update_thread_health()   — from MainWindow._tick()
    • update_last_result()     — from MainWindow._drain_result_queue()
    • update_best_sperm()      — from MainWindow after(0, ...)
    • show_watchdog_alert()    — from MainWindow after(0, ...)
  No locking needed.

DEPENDENCIES (injected — none imported at module level from ivf_system)
-----------------------------------------------------------------------
  thread_manager : ThreadManager  — health_snapshot() is called by tick
                                    and results passed in; not called here
  session_manager: SessionManager — current_info() polled by tick and
                                    passed in via update_session_info()
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import customtkinter as ctk

from ivf_system.threads.thread_state import ThreadHealth, ThreadState
from ivf_system.gui.widgets.health_indicator import HealthIndicator

# ── Palette ────────────────────────────────────────────────────────────────
_CLR_BG          = "#12121E"
_CLR_PANEL       = "#1A1A2E"
_CLR_PANEL_ALT   = "#16213E"
_CLR_BORDER      = "#2E2E4E"
_CLR_TEXT        = "#E0E0E0"
_CLR_TEXT_DIM    = "#7A7A9A"
_CLR_TEXT_HEAD   = "#FFFFFF"
_CLR_ACCENT      = "#0F3460"
_CLR_OK          = "#27AE60"
_CLR_WARN        = "#F39C12"
_CLR_ERROR       = "#E74C3C"
_CLR_ALERT_BG    = "#1E0808"
_CLR_ALERT_ENTRY = "#2A1010"
_CLR_METRIC_VAL  = "#5BB3F0"
_CLR_BEST_SCORE  = "#00E5C0"   # teal — selected sperm highlight

# Max watchdog alert entries kept in the panel
_MAX_ALERT_ENTRIES = 50

# Grid layout — cards per row in the thread health panel
_CARDS_PER_ROW = 2


class DashboardView:
    """System health overview — the operator's first visual stop.

    Composed into the 'Dashboard' tab of MainWindow's CTkTabview.

    Args:
        parent:          The CTkFrame of the Dashboard tab.
        thread_manager:  ThreadManager (kept for check_for_stalled on demand).
        session_manager: SessionManager (read-only reference for stale checks).
        logger:          Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        thread_manager: Any,
        session_manager: Any,
        logger: Optional[Any] = None,
    ) -> None:
        self._thread_manager  = thread_manager
        self._session_manager = session_manager
        self._log             = logger

        # Monotonic reference for alert timestamps
        self._start_time = time.monotonic()

        # HealthIndicator registry: thread name → HealthIndicator
        self._indicators: Dict[str, HealthIndicator] = {}

        # Track current grid position for lazy card creation
        self._card_row = 0
        self._card_col = 0

        # Session info cache for differential label updates
        self._last_info: dict = {}

        # Best sperm cache
        self._last_best: Optional[dict] = None

        # Build layout
        self._build(parent)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> None:
        """Construct the full dashboard layout inside the parent tab frame."""
        parent.columnconfigure(0, weight=3)   # thread health (wider)
        parent.columnconfigure(1, weight=2)   # watchdog + best sperm
        parent.rowconfigure(0, weight=1)
        parent.rowconfigure(1, weight=0)      # metrics strip

        # ── Left: Thread Health Panel ──────────────────────────────────────
        left_panel = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)

        _section_header(left_panel, "Thread Health")

        # Scrollable area for cards
        self._cards_scroll = ctk.CTkScrollableFrame(
            left_panel,
            fg_color="transparent",
            scrollbar_button_color=_CLR_ACCENT,
        )
        self._cards_scroll.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # Configure 2-column grid inside scrollable frame
        for col in range(_CARDS_PER_ROW):
            self._cards_scroll.columnconfigure(col, weight=1)

        # ── Right: Watchdog + Best Sperm ──────────────────────────────────
        right_col = ctk.CTkFrame(parent, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        right_col.rowconfigure(0, weight=2)   # watchdog (taller)
        right_col.rowconfigure(1, weight=1)   # best sperm
        right_col.columnconfigure(0, weight=1)

        # Watchdog Alert Panel
        watchdog_panel = ctk.CTkFrame(
            right_col,
            fg_color=_CLR_ALERT_BG,
            corner_radius=8,
            border_width=1,
            border_color="#4A1A1A",
        )
        watchdog_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        watchdog_panel.rowconfigure(1, weight=1)
        watchdog_panel.columnconfigure(0, weight=1)

        _section_header(watchdog_panel, "⚠  Watchdog Alerts", text_color="#FF6B6B")

        self._alert_scroll = ctk.CTkScrollableFrame(
            watchdog_panel,
            fg_color="transparent",
            scrollbar_button_color="#4A1A1A",
        )
        self._alert_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        self._alert_entries: list[ctk.CTkLabel] = []

        # Empty-state label
        self._lbl_no_alerts = ctk.CTkLabel(
            self._alert_scroll,
            text="No alerts",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_no_alerts.pack(pady=12)

        # Best Sperm Panel
        best_panel = ctk.CTkFrame(
            right_col,
            fg_color=_CLR_PANEL_ALT,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        best_panel.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        best_panel.columnconfigure(0, weight=1)

        _section_header(best_panel, "Best Sperm Candidate")
        self._best_frame = self._build_best_sperm_panel(best_panel)

        # ── Bottom: Session Metrics Strip ─────────────────────────────────
        metrics_strip = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
            height=72,
        )
        metrics_strip.grid(
            row=1, column=0, columnspan=2,
            sticky="ew", padx=8, pady=(0, 8),
        )
        metrics_strip.grid_propagate(False)
        self._build_metrics_strip(metrics_strip)

    def _build_best_sperm_panel(self, parent: Any) -> ctk.CTkFrame:
        """Build the best-sperm-candidate data display."""
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        frame.columnconfigure((0, 1), weight=1)

        self._best_labels: dict[str, ctk.CTkLabel] = {}

        fields = [
            ("Score",   "best_score"),
            ("Track",   "track_id"),
            ("CX px",   "cx"),
            ("CY px",   "cy"),
            ("X mm",    "x_mm"),
            ("Y mm",    "y_mm"),
        ]
        for i, (label, key) in enumerate(fields):
            row = i // 2
            col = i % 2
            cell = ctk.CTkFrame(frame, fg_color="transparent")
            cell.grid(row=row, column=col, sticky="ew", padx=4, pady=2)
            ctk.CTkLabel(
                cell,
                text=label,
                font=ctk.CTkFont(size=9),
                text_color=_CLR_TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")
            val_lbl = ctk.CTkLabel(
                cell,
                text="—",
                font=ctk.CTkFont(size=13, weight="bold", family="Courier"),
                text_color=_CLR_BEST_SCORE,
                anchor="w",
            )
            val_lbl.pack(anchor="w")
            self._best_labels[key] = val_lbl

        return frame

    def _build_metrics_strip(self, parent: Any) -> None:
        """Build the bottom session metrics row."""
        parent.columnconfigure(tuple(range(6)), weight=1)

        metric_defs = [
            ("Duration",   "duration_s",             "{:.0f}s"),
            ("Frames",     "total_frames_processed",  "{:,}"),
            ("Detected",   "total_sperms_detected",   "{:,}"),
            ("Tracks",     "total_tracks_evaluated",  "{:,}"),
            ("Selections", "selection_count",          "{:,}"),
            ("Best Score", "best_score",              "{:.3f}"),
        ]

        self._metric_labels: dict[str, ctk.CTkLabel] = {}

        for col, (label, key, fmt) in enumerate(metric_defs):
            cell = ctk.CTkFrame(parent, fg_color="transparent")
            cell.grid(row=0, column=col, padx=8, pady=8, sticky="ew")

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
                font=ctk.CTkFont(size=14, weight="bold", family="Courier"),
                text_color=_CLR_METRIC_VAL,
                anchor="w",
            )
            val_lbl.pack(anchor="w")
            self._metric_labels[key] = (val_lbl, fmt)  # type: ignore[assignment]

    # ─────────────────────────────────────────────
    # PUBLIC UPDATE API  (Tk main thread only)
    # ─────────────────────────────────────────────

    def update_thread_health(self, health: Dict[str, ThreadHealth]) -> None:
        """Refresh all HealthIndicator cards from a health_snapshot() result.

        Creates a new card for any thread name not yet seen.
        Updates existing cards via differential refresh.

        Args:
            health: Dict[thread_name, ThreadHealth] from
                    ThreadManager.health_snapshot().
        """
        for name, thread_health in health.items():
            indicator = self._indicators.get(name)
            if indicator is None:
                indicator = self._add_card(name)
            indicator.refresh(thread_health)

    def update_session_info(self, info: dict) -> None:
        """Update the bottom metrics strip from current_info() data.

        Args:
            info: Dict returned by SessionManager.current_info().
                  Empty dict when state is IDLE.
        """
        if not info:
            # Clear all metrics when idle
            for key, (lbl, _) in self._metric_labels.items():  # type: ignore[misc]
                if lbl.cget("text") != "—":
                    lbl.configure(text="—")
            return

        for key, (lbl, fmt) in self._metric_labels.items():  # type: ignore[misc]
            value = info.get(key)
            if value is None:
                text = "—"
            else:
                try:
                    text = fmt.format(value)
                except (ValueError, TypeError):
                    text = str(value)
            # Differential update
            if lbl.cget("text") != text:
                lbl.configure(text=text)

    def update_last_result(self, result: Any) -> None:
        """Process one AI result dict from the result_queue.

        Called by MainWindow._drain_result_queue() for each item polled
        from the queue. The result format is defined by AIThread (Phase 9)
        and carries dicts. Defensive: we never assume key presence.

        Args:
            result: Any object from the result_queue (defensive handling).
        """
        # Currently we surface FPS from result if available.
        # Full overlay data goes to LiveFeedView — we only take summary scalars.
        if not isinstance(result, dict):
            return
        # Future: extract fps, detection_count from result dict here

    def update_best_sperm(self, data: dict) -> None:
        """Update the best-sperm panel from a BEST_SPERM_SELECTED payload.

        Args:
            data: event.data dict from BEST_SPERM_SELECTED event.
                  Verified keys from event_bus.py and session_state.py:
                  track_id, combined_score, cx_px, cy_px, x_mm, y_mm.
        """
        mapping = {
            "best_score": ("combined_score", "{:.4f}"),
            "track_id":   ("track_id",       "{:d}"),
            "cx":         ("cx_px",          "{:.1f}"),
            "cy":         ("cy_px",          "{:.1f}"),
            "x_mm":       ("x_mm",           "{:.3f}"),
            "y_mm":       ("y_mm",           "{:.3f}"),
        }
        for panel_key, (data_key, fmt) in mapping.items():
            lbl = self._best_labels.get(panel_key)
            if lbl is None:
                continue
            value = data.get(data_key)
            if value is None:
                text = "—"
            else:
                try:
                    text = fmt.format(value)
                except (ValueError, TypeError):
                    text = str(value)
            if lbl.cget("text") != text:
                lbl.configure(text=text)

    def show_watchdog_alert(self, data: dict) -> None:
        """Add a watchdog alert entry to the alert panel.

        Called from MainWindow after(0, ...) — guaranteed Tk main thread.
        Also flashes the HealthIndicator for the affected thread if present.

        Args:
            data: WATCHDOG_ALERT event.data dict.
                  Expected keys: 'thread', 'reason', 'error'.
        """
        thread_name = data.get("thread", "unknown")
        reason      = data.get("reason", "?")
        error       = data.get("error", "")

        elapsed = time.monotonic() - self._start_time
        timestamp_str = f"T+{elapsed:6.1f}s"

        text = f"{timestamp_str}  [{thread_name}]  {reason}"
        if error:
            text += f"\n  {error[:80]}"

        # Hide empty-state label on first alert
        if not self._alert_entries:
            self._lbl_no_alerts.pack_forget()

        # Evict oldest entry if at capacity
        if len(self._alert_entries) >= _MAX_ALERT_ENTRIES:
            oldest = self._alert_entries.pop(0)
            oldest.destroy()

        entry = ctk.CTkLabel(
            self._alert_scroll,
            text=text,
            font=ctk.CTkFont(size=10, family="Courier"),
            text_color="#FF8080",
            fg_color=_CLR_ALERT_ENTRY,
            corner_radius=4,
            anchor="w",
            justify="left",
            wraplength=240,
        )
        entry.pack(fill="x", padx=4, pady=2)
        self._alert_entries.append(entry)

        # Flash the affected thread's card
        indicator = self._indicators.get(thread_name)
        if indicator is not None:
            indicator.flash_alert()
            if reason == "crashed":
                indicator.mark_crashed()

    # ─────────────────────────────────────────────
    # INTERNAL
    # ─────────────────────────────────────────────

    def _add_card(self, thread_name: str) -> HealthIndicator:
        """Create and register a new HealthIndicator card for a thread.

        Cards are added left-to-right, top-to-bottom in the scrollable grid.
        """
        indicator = HealthIndicator(
            parent=self._cards_scroll,
            thread_name=thread_name,
            logger=self._log,
        )
        indicator.widget.grid(
            row=self._card_row,
            column=self._card_col,
            padx=4,
            pady=4,
            sticky="nsew",
        )
        self._indicators[thread_name] = indicator

        # Advance grid position
        self._card_col += 1
        if self._card_col >= _CARDS_PER_ROW:
            self._card_col = 0
            self._card_row += 1

        return indicator

    def __repr__(self) -> str:
        return (
            f"DashboardView("
            f"threads={len(self._indicators)}, "
            f"alerts={len(self._alert_entries)})"
        )


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _section_header(
    parent: Any,
    text: str,
    text_color: str = "#A0A0C0",
) -> ctk.CTkLabel:
    """Create a section header label packed at the top of a panel."""
    lbl = ctk.CTkLabel(
        parent,
        text=text,
        font=ctk.CTkFont(size=12, weight="bold"),
        text_color=text_color,
        anchor="w",
    )
    lbl.pack(fill="x", padx=10, pady=(8, 4))
    # Thin separator line below header
    ctk.CTkFrame(parent, height=1, fg_color="#2E2E4E").pack(
        fill="x", padx=8, pady=(0, 4)
    )
    return lbl