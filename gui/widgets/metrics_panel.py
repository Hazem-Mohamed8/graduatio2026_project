"""
ivf_system/gui/widgets/metrics_panel.py
=========================================
Reusable, read-only metrics display strip.

RESPONSIBILITY
--------------
  Render an arbitrary set of labelled scalar metrics (duration, frame
  counts, scores, etc.) as a horizontal strip of value cards, with
  differential updates so a 10 Hz refresh tick does not cause
  unnecessary Tk redraws.

  This widget is intentionally generic — it has NO knowledge of
  SessionManager, EventBus, or Database. The caller (DashboardView,
  ControlPanel, or any future view) is responsible for sourcing the
  metric values (e.g. from SessionManager.current_info()) and calling
  update_metrics() with a plain dict. This keeps MetricsPanel reusable
  across views without duplicating layout code.

RULES
-----
  - Read-only. Never writes to a database, never publishes to an
    EventBus, never mutates anything outside its own widget tree.
  - All public methods must be called from the Tk main thread —
    identical threading contract to every other widget in this package.

USAGE
-----
    panel = MetricsPanel(
        parent=some_frame,
        fields=[
            ("Duration",   "duration_s",             "{:.0f}s"),
            ("Frames",     "total_frames_processed",  "{:,}"),
            ("Best Score", "best_score",              "{:.3f}"),
        ],
    )
    panel.widget.pack(fill="x")

    # On each tick (Tk main thread only):
    panel.update_metrics(session_manager.current_info())
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import customtkinter as ctk

# ── Palette (matches the rest of the GUI package) ─────────────────────────
_CLR_PANEL      = "#1A1A2E"
_CLR_BORDER     = "#2E2E4E"
_CLR_TEXT_DIM   = "#7A7A9A"
_CLR_METRIC_VAL = "#5BB3F0"
_CLR_EMPTY      = "—"

# Type alias for one field definition: (display_label, data_key, format_string)
MetricField = Tuple[str, str, str]


class MetricsPanel:
    """Horizontal strip of read-only metric cards.

    Args:
        parent:       Parent Tk/CTk container.
        fields:       List of (label, data_key, format_string) tuples
                      defining which metrics to display, left to right.
        card_height:  Fixed panel height in px. Set None to let content
                      size the panel naturally.
        logger:       Optional logging.Logger (rarely needed — this
                      widget has almost nothing that can fail at runtime
                      beyond a bad format string, which is caught).
    """

    def __init__(
        self,
        parent: Any,
        fields: List[MetricField],
        *,
        card_height: Optional[int] = 72,
        logger: Optional[Any] = None,
    ) -> None:
        self._fields = fields
        self._log    = logger

        # value_label, format_string per data_key — used for differential updates
        self._labels: Dict[str, Tuple[ctk.CTkLabel, str]] = {}

        self.widget = self._build(parent, card_height)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any, card_height: Optional[int]) -> ctk.CTkFrame:
        root_frame = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
            height=card_height,
        )
        if card_height is not None:
            root_frame.grid_propagate(False)

        n = max(len(self._fields), 1)
        root_frame.columnconfigure(tuple(range(n)), weight=1)

        for col, (label, key, fmt) in enumerate(self._fields):
            cell = ctk.CTkFrame(root_frame, fg_color="transparent")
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
                text=_CLR_EMPTY,
                font=ctk.CTkFont(size=14, weight="bold", family="Courier"),
                text_color=_CLR_METRIC_VAL,
                anchor="w",
            )
            val_lbl.pack(anchor="w")

            self._labels[key] = (val_lbl, fmt)

        return root_frame

    # ─────────────────────────────────────────────
    # PUBLIC UPDATE API  (Tk main thread only)
    # ─────────────────────────────────────────────

    def update_metrics(self, data: dict) -> None:
        """Refresh all metric values from a plain data dict.

        Performs differential .configure() calls — only writes to a
        label if the rendered text actually changed.

        Args:
            data: Any dict containing zero or more of the configured
                  data_key values. Missing keys render as "—". Never
                  raises on missing or malformed values — falls back
                  to str(value) if the format string doesn't apply.
        """
        if not data:
            self.clear()
            return

        for key, (lbl, fmt) in self._labels.items():
            value = data.get(key)
            if value is None:
                text = _CLR_EMPTY
            else:
                try:
                    text = fmt.format(value)
                except (ValueError, TypeError):
                    text = str(value)

            if lbl.cget("text") != text:
                lbl.configure(text=text)

    def clear(self) -> None:
        """Reset all metric values to the empty-state placeholder."""
        for lbl, _fmt in self._labels.values():
            if lbl.cget("text") != _CLR_EMPTY:
                lbl.configure(text=_CLR_EMPTY)

    def __repr__(self) -> str:
        return f"MetricsPanel(fields={[f[1] for f in self._fields]})"