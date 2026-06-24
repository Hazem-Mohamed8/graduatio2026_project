"""
ivf_system/gui/history_view.py
================================
History view — session record browser for the IVF system.

RESPONSIBILITY
--------------
  Provide operators with a searchable, scrollable record of all completed
  IVF sessions stored in the SQLite database.

  Two-panel layout:
    Left  — Session list table (most-recent first)
    Right — Selection detail panel for the selected session

  On session row click:
    - Load session details via database.get_session(session_uuid)
    - Load selection records via database.get_selections(session_uuid)
    - Render selection rows in the detail panel

  refresh() is called by MainWindow._handle_session_completed() each
  time a session reaches a terminal state, so the list stays current
  without requiring manual operator action.

DATABASE APIs USED (all verified from database.py):
  get_recent_sessions(limit=20) → List[Dict[str, Any]]
  get_session(session_uuid)     → Optional[Dict[str, Any]]
  get_selections(session_uuid)  → List[Dict[str, Any]]

SESSION ROW COLUMNS (from schema.py sessions table):
  id, session_uuid, patient_id, doctor_name, clinic_id,
  date, ended_at, duration_seconds, total_detected, total_tracks,
  total_frames, final_state, failure_reason, notes

SELECTION ROW COLUMNS (from schema.py selected_sperms table):
  id, session_uuid, sperm_id, combined_score, motion_score, morph_score,
  cx_px, cy_px, predicted_x_px, predicted_y_px, x_mm, y_mm,
  selected_by, timestamp

THREADING CONTRACT
------------------
  All methods (refresh, _on_row_click) run on the Tk main thread only.
  database.get_recent_sessions() and database.get_selections() are
  called directly on the Tk thread. These are read-only SQLite queries
  with WAL mode enabled — read latency is negligible (< 1 ms for
  ≤ 100 rows) and will not cause Tk jank for normal session volumes.
  If future volumes require it, reads can be moved to a background
  thread with after() callbacks. For Phase 15, synchronous is correct.

DEPENDENCIES (injected)
-----------------------
  database : Database — read-only access only
  logger   : logging.Logger
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import customtkinter as ctk

# ── Palette ────────────────────────────────────────────────────────────────
_CLR_BG          = "#12121E"
_CLR_PANEL       = "#1A1A2E"
_CLR_PANEL_ALT   = "#16213E"
_CLR_BORDER      = "#2E2E4E"
_CLR_TEXT        = "#E0E0E0"
_CLR_TEXT_DIM    = "#7A7A9A"
_CLR_TEXT_HEAD   = "#FFFFFF"
_CLR_METRIC_VAL  = "#5BB3F0"
_CLR_OK          = "#27AE60"
_CLR_WARN        = "#F39C12"
_CLR_ERROR       = "#E74C3C"

# Session final_state → colour
_STATE_COLORS: Dict[str, str] = {
    "COMPLETED": _CLR_OK,
    "CANCELLED": _CLR_TEXT_DIM,
    "FAILED":    _CLR_ERROR,
}

# Maximum sessions displayed in the list
_MAX_SESSIONS = 50

# Maximum selections displayed in the detail panel
_MAX_SELECTIONS = 100


class HistoryView:
    """Session history browser — read-only view of persisted session data.

    Composed into the 'History' tab of MainWindow's CTkTabview.

    Args:
        parent:   CTkFrame of the History tab.
        database: Database instance (read-only methods only).
        logger:   Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        database: Any,
        logger: Optional[Any] = None,
    ) -> None:
        self._db  = database
        self._log = logger

        # Currently selected session UUID
        self._selected_uuid: Optional[str] = None

        # Cache of session rows for the currently loaded list
        self._session_rows: List[Dict[str, Any]] = []

        # Selection row widget cache
        self._selection_row_widgets: List["_SelectionRow"] = []

        self._build(parent)

        # Load initial data
        self.refresh()

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> None:
        """Construct the history layout."""
        parent.columnconfigure(0, weight=2)   # session list (wider)
        parent.columnconfigure(1, weight=3)   # session detail (widest)
        parent.rowconfigure(0, weight=1)

        # ── Left: session list ─────────────────────────────────────────────
        left = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.rowconfigure(2, weight=1)
        left.columnconfigure(0, weight=1)

        _section_label(left, "Session Records")

        # Refresh + search row
        toolbar = ctk.CTkFrame(left, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))
        toolbar.columnconfigure(0, weight=1)

        self._search_entry = ctk.CTkEntry(
            toolbar,
            placeholder_text="Search patient ID…",
            fg_color="#0D0D1A",
            border_color="#3E3E5E",
            text_color=_CLR_TEXT,
            height=28,
        )
        self._search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._search_entry.bind("<Return>", lambda _: self.refresh())

        ctk.CTkButton(
            toolbar,
            text="↻",
            width=36,
            height=28,
            command=self.refresh,
            font=ctk.CTkFont(size=14),
            fg_color="#1A3A6B",
            hover_color="#1A2A5C",
        ).grid(row=0, column=1)

        # Session rows container (scrollable)
        self._session_scroll = ctk.CTkScrollableFrame(
            left,
            fg_color="transparent",
            scrollbar_button_color="#2E2E4E",
        )
        self._session_scroll.grid(row=2, column=0, sticky="nsew", padx=6, pady=(0, 6))

        # Empty-state label
        self._lbl_empty = ctk.CTkLabel(
            self._session_scroll,
            text="No sessions recorded yet.",
            font=ctk.CTkFont(size=12),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_empty.pack(pady=20)

        # Session row widget registry: index → _SessionRow
        self._session_row_widgets: List["_SessionRow"] = []

        # ── Right: session detail ──────────────────────────────────────────
        right = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        right.rowconfigure(1, weight=0)   # session metadata
        right.rowconfigure(2, weight=1)   # selection table
        right.columnconfigure(0, weight=1)

        _section_label(right, "Session Detail")

        # Session metadata block
        meta_frame = ctk.CTkFrame(right, fg_color=_CLR_PANEL_ALT, corner_radius=6)
        meta_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 6))
        meta_frame.columnconfigure((1, 3), weight=1)

        meta_fields = [
            ("Session ID",   "session_uuid", 0, 0),
            ("Patient",      "patient_id",   0, 2),
            ("Operator",     "doctor_name",  1, 0),
            ("Clinic",       "clinic_id",    1, 2),
            ("Date",         "date",         2, 0),
            ("Duration",     "duration_seconds", 2, 2),
            ("State",        "final_state",  3, 0),
            ("Frames",       "total_frames", 3, 2),
            ("Detected",     "total_detected", 4, 0),
            ("Tracks",       "total_tracks", 4, 2),
        ]

        self._meta_labels: Dict[str, ctk.CTkLabel] = {}

        for label_text, key, row, col in meta_fields:
            ctk.CTkLabel(
                meta_frame,
                text=label_text + ":",
                font=ctk.CTkFont(size=10),
                text_color=_CLR_TEXT_DIM,
                anchor="w",
                width=80,
            ).grid(row=row, column=col, sticky="w", padx=(8, 2), pady=3)

            val_lbl = ctk.CTkLabel(
                meta_frame,
                text="—",
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color=_CLR_TEXT,
                anchor="w",
            )
            val_lbl.grid(row=row, column=col + 1, sticky="w", padx=(0, 8), pady=3)
            self._meta_labels[key] = val_lbl

        # Failure reason (hidden unless FAILED)
        self._lbl_failure_label = ctk.CTkLabel(
            meta_frame,
            text="Failure:",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_ERROR,
            anchor="w",
            width=80,
        )
        self._lbl_failure_val = ctk.CTkLabel(
            meta_frame,
            text="",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_ERROR,
            anchor="w",
            wraplength=340,
        )

        # Selection table header
        sel_header = ctk.CTkFrame(right, fg_color="transparent")
        sel_header.grid(row=2, column=0, sticky="new", padx=8, pady=(0, 2))
        sel_header.columnconfigure(tuple(range(7)), weight=1)

        headers = ["Rank", "Track ID", "Score", "Motion", "Morph", "CX px", "CY px"]
        for i, h in enumerate(headers):
            ctk.CTkLabel(
                sel_header,
                text=h,
                font=ctk.CTkFont(size=9, weight="bold"),
                text_color=_CLR_TEXT_DIM,
                anchor="w",
            ).grid(row=0, column=i, sticky="w", padx=4)

        ctk.CTkFrame(sel_header, height=1, fg_color=_CLR_BORDER).grid(
            row=1, column=0, columnspan=7, sticky="ew", pady=(2, 0)
        )

        # Scrollable selection table
        self._selection_scroll = ctk.CTkScrollableFrame(
            right,
            fg_color="transparent",
            scrollbar_button_color="#2E2E4E",
        )
        self._selection_scroll.grid(row=3, column=0, sticky="nsew", padx=6, pady=(0, 6))
        right.rowconfigure(3, weight=1)

        self._lbl_no_selections = ctk.CTkLabel(
            self._selection_scroll,
            text="Select a session to view its sperm selection records.",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_no_selections.pack(pady=20)

    # ─────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────

    def refresh(self) -> None:
        """Reload the session list from the database.

        Called by MainWindow after SESSION_COMPLETED, and by the operator
        clicking the refresh button.

        Safe to call even if the database is not yet initialised.
        """
        if self._db is None or not getattr(self._db, "is_ready", False):
            return

        search_term = self._search_entry.get().strip().lower()

        try:
            sessions = self._db.get_recent_sessions(limit=_MAX_SESSIONS)
        except Exception as exc:  # noqa: BLE001
            if self._log:
                self._log.error(
                    "HistoryView: get_recent_sessions failed",
                    extra={"error": str(exc)},
                )
            return

        # Apply search filter (client-side: avoids adding SQL complexity to DB layer)
        if search_term:
            sessions = [
                s for s in sessions
                if search_term in str(s.get("patient_id", "")).lower()
                or search_term in str(s.get("session_uuid", "")).lower()
                or search_term in str(s.get("doctor_name", "")).lower()
            ]

        self._session_rows = sessions
        self._render_session_list(sessions)

    # ─────────────────────────────────────────────
    # RENDERING
    # ─────────────────────────────────────────────

    def _render_session_list(self, sessions: List[Dict[str, Any]]) -> None:
        """Rebuild the session list from the given rows.

        Destroys and recreates rows on each refresh (list is typically
        ≤ 50 rows; the overhead is negligible compared to a DB read).
        """
        # Destroy existing row widgets
        for row_widget in self._session_row_widgets:
            row_widget.destroy()
        self._session_row_widgets.clear()

        if not sessions:
            self._lbl_empty.pack(pady=20)
            return

        self._lbl_empty.pack_forget()

        for i, session in enumerate(sessions):
            row = _SessionRow(
                parent=self._session_scroll,
                session=session,
                on_click=self._on_session_clicked,
                is_even=(i % 2 == 0),
            )
            self._session_row_widgets.append(row)

    def _on_session_clicked(self, session_uuid: str) -> None:
        """Handle a session row click — load and display the session detail.

        Runs on the Tk main thread (button command callback).
        """
        if session_uuid == self._selected_uuid:
            return   # already selected — no-op

        self._selected_uuid = session_uuid

        # Highlight selected row
        for row in self._session_row_widgets:
            row.set_selected(row.session_uuid == session_uuid)

        # Load session metadata
        if not getattr(self._db, "is_ready", False):
            return

        try:
            session = self._db.get_session(session_uuid)
        except Exception as exc:  # noqa: BLE001
            if self._log:
                self._log.error(
                    "HistoryView: get_session failed",
                    extra={"session_uuid": session_uuid, "error": str(exc)},
                )
            return

        if session is None:
            return

        self._render_session_meta(session)

        # Load selections
        try:
            selections = self._db.get_selections(session_uuid)
        except Exception as exc:  # noqa: BLE001
            if self._log:
                self._log.error(
                    "HistoryView: get_selections failed",
                    extra={"session_uuid": session_uuid, "error": str(exc)},
                )
            selections = []

        self._render_selections(selections)

    def _render_session_meta(self, session: Dict[str, Any]) -> None:
        """Populate the metadata labels from a session row dict."""
        def _fmt(key: str, default: str = "—") -> str:
            v = session.get(key)
            if v is None:
                return default
            if key == "duration_seconds":
                try:
                    secs = int(v)
                    mins, s = divmod(secs, 60)
                    return f"{mins:02d}:{s:02d}"
                except (TypeError, ValueError):
                    return str(v)
            if key == "date" or key == "ended_at":
                return str(v)[:19] if v else "—"
            return str(v) or default

        for key, lbl in self._meta_labels.items():
            text = _fmt(key)
            if lbl.cget("text") != text:
                lbl.configure(text=text)

            # Colour-code the state label
            if key == "final_state":
                color = _STATE_COLORS.get(str(text), _CLR_TEXT)
                lbl.configure(text_color=color)

        # Show/hide failure reason row
        failure = session.get("failure_reason")
        if failure:
            self._lbl_failure_label.grid(row=5, column=0, sticky="w", padx=(8, 2), pady=3)
            self._lbl_failure_val.configure(text=str(failure))
            self._lbl_failure_val.grid(row=5, column=1, columnspan=3, sticky="w", padx=(0, 8), pady=3)
        else:
            self._lbl_failure_label.grid_remove()
            self._lbl_failure_val.grid_remove()

    def _render_selections(self, selections: List[Dict[str, Any]]) -> None:
        """Rebuild the selection table for the given selection records."""
        # Destroy existing rows
        for row in self._selection_row_widgets:
            row.destroy()
        self._selection_row_widgets.clear()

        if not selections:
            self._lbl_no_selections.pack(pady=20)
            return

        self._lbl_no_selections.pack_forget()

        for i, sel in enumerate(selections[:_MAX_SELECTIONS]):
            row = _SelectionDetailRow(
                parent=self._selection_scroll,
                rank=i + 1,
                selection=sel,
                is_even=(i % 2 == 0),
            )
            self._selection_row_widgets.append(row)

    def __repr__(self) -> str:
        return (
            f"HistoryView("
            f"sessions={len(self._session_rows)}, "
            f"selected={self._selected_uuid[:8] if self._selected_uuid else 'none'})"
        )


# ─────────────────────────────────────────────
# SESSION LIST ROW WIDGET
# ─────────────────────────────────────────────

class _SessionRow:
    """One session entry in the history list."""

    _CLR_EVEN    = "#1A1A2E"
    _CLR_ODD     = "#16213E"
    _CLR_SELECTED = "#0F3460"
    _CLR_BORDER_SELECTED = "#5BB3F0"
    _CLR_BORDER_NORM     = "#2E2E4E"

    def __init__(
        self,
        parent: Any,
        session: Dict[str, Any],
        on_click: Any,
        is_even: bool,
    ) -> None:
        self.session_uuid = str(session.get("session_uuid", ""))
        self._on_click    = on_click
        self._is_selected = False

        bg = self._CLR_EVEN if is_even else self._CLR_ODD

        self._frame = ctk.CTkFrame(
            parent,
            fg_color=bg,
            corner_radius=4,
            border_width=1,
            border_color=self._CLR_BORDER_NORM,
            cursor="hand2",
        )
        self._frame.pack(fill="x", padx=4, pady=2)
        self._frame.columnconfigure(1, weight=1)

        # State dot
        final_state = str(session.get("final_state", "?"))
        dot_color   = _STATE_COLORS.get(final_state, _CLR_TEXT_DIM)
        ctk.CTkLabel(
            self._frame,
            text="●",
            font=ctk.CTkFont(size=10),
            text_color=dot_color,
            width=16,
        ).grid(row=0, column=0, rowspan=2, padx=(6, 4), pady=4)

        # Patient ID / date row
        patient = str(session.get("patient_id") or "—")
        date_str = str(session.get("date") or "")[:16]
        ctk.CTkLabel(
            self._frame,
            text=patient,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_CLR_TEXT,
            anchor="w",
        ).grid(row=0, column=1, sticky="w", padx=2, pady=(4, 0))

        ctk.CTkLabel(
            self._frame,
            text=date_str,
            font=ctk.CTkFont(size=9, family="Courier"),
            text_color=_CLR_TEXT_DIM,
            anchor="w",
        ).grid(row=1, column=1, sticky="w", padx=2, pady=(0, 4))

        # Short UUID on right
        short_uuid = self.session_uuid[:8] if self.session_uuid else "?"
        ctk.CTkLabel(
            self._frame,
            text=short_uuid + "…",
            font=ctk.CTkFont(size=9, family="Courier"),
            text_color=_CLR_TEXT_DIM,
            anchor="e",
            width=70,
        ).grid(row=0, column=2, rowspan=2, padx=(0, 6), pady=4)

        # Click binding — bind to frame and all children
        self._frame.bind("<Button-1>", self._clicked)
        for child in self._frame.winfo_children():
            child.bind("<Button-1>", self._clicked)

    def _clicked(self, _event: Any = None) -> None:
        self._on_click(self.session_uuid)

    def set_selected(self, selected: bool) -> None:
        """Toggle the visual selection state."""
        if selected == self._is_selected:
            return
        self._is_selected = selected
        if selected:
            self._frame.configure(
                fg_color=self._CLR_SELECTED,
                border_color=self._CLR_BORDER_SELECTED,
            )
        else:
            self._frame.configure(
                fg_color=self._CLR_EVEN,
                border_color=self._CLR_BORDER_NORM,
            )

    def destroy(self) -> None:
        self._frame.destroy()


# ─────────────────────────────────────────────
# SELECTION DETAIL ROW WIDGET
# ─────────────────────────────────────────────

class _SelectionDetailRow:
    """One sperm selection record in the session detail table."""

    _CLR_EVEN = "#1A1A2E"
    _CLR_ODD  = "#16213E"

    def __init__(
        self,
        parent: Any,
        rank: int,
        selection: Dict[str, Any],
        is_even: bool,
    ) -> None:
        bg = self._CLR_EVEN if is_even else self._CLR_ODD

        self._frame = ctk.CTkFrame(
            parent,
            fg_color=bg,
            corner_radius=3,
        )
        self._frame.pack(fill="x", padx=2, pady=1)
        self._frame.columnconfigure(tuple(range(7)), weight=1)

        def _v(key: str, fmt: str = "{}") -> str:
            v = selection.get(key)
            if v is None:
                return "—"
            try:
                if "score" in key:
                    return f"{float(v):.3f}"
                if key in ("cx_px", "cy_px"):
                    return f"{float(v):.1f}"
                return str(v)
            except (TypeError, ValueError):
                return str(v)

        cells = [
            str(rank),
            str(selection.get("sperm_id", "—")),
            _v("combined_score"),
            _v("motion_score"),
            _v("morph_score"),
            _v("cx_px"),
            _v("cy_px"),
        ]

        colors = [
            _CLR_TEXT_DIM,
            _CLR_TEXT,
            "#00E5C0" if rank == 1 else _CLR_METRIC_VAL,
            _CLR_METRIC_VAL,
            _CLR_METRIC_VAL,
            _CLR_TEXT_DIM,
            _CLR_TEXT_DIM,
        ]

        for col, (text, color) in enumerate(zip(cells, colors)):
            ctk.CTkLabel(
                self._frame,
                text=text,
                font=ctk.CTkFont(size=10, family="Courier"),
                text_color=color,
                anchor="w",
            ).grid(row=0, column=col, sticky="w", padx=4, pady=3)

    def destroy(self) -> None:
        self._frame.destroy()


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _section_label(parent: Any, text: str) -> ctk.CTkLabel:
    """Create a section header label."""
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