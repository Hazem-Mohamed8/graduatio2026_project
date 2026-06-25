"""
ivf_system/gui/session_view.py
================================
Session management view — patient intake form and session lifecycle controls.

RESPONSIBILITY
--------------
  Provide the operator interface for the complete session lifecycle:

  1. Patient / operator intake form
       • patient_id   (free-form text — name, MRN, or anonymised ID)
       • operator_id  (clinician name)
       • clinic_id    (lab identifier)
       • operator_notes (pre-session notes)

  2. Session lifecycle buttons
       • Start Session  — calls session_manager.start(...)
                          enabled only when state == IDLE
       • Pause          — calls session_manager.pause()
                          enabled only when state == ACTIVE
       • Resume         — calls session_manager.resume()
                          enabled only when state == PAUSED
       • Complete       — calls session_manager.complete(operator_notes)
                          enabled only when state == ACTIVE
       • Cancel         — calls session_manager.cancel(reason)
                          enabled only when state in {ACTIVE, PAUSED}

  3. Live session info panel
       • session_id, started_at_utc, duration_s, patient_id, operator_id
       • total_frames_processed, total_sperms_detected, total_tracks_evaluated
       • selection_count, best_score
       All sourced from current_info() — updated every tick via
       update_session_info() called by MainWindow._tick().

  4. Post-session notes capture
       • CTkTextbox for operator_notes shown only when completing.

STATE-MACHINE-AWARE BUTTON ENABLING
------------------------------------
  Buttons are enabled/disabled strictly according to the verified
  ALLOWED_SESSION_TRANSITIONS from session_state.py:

    IDLE:    [Start ✓]  [Pause ✗]  [Resume ✗]  [Complete ✗]  [Cancel ✗]
    ACTIVE:  [Start ✗]  [Pause ✓]  [Resume ✗]  [Complete ✓]  [Cancel ✓]
    PAUSED:  [Start ✗]  [Pause ✗]  [Resume ✓]  [Complete ✗]  [Cancel ✓]
    TERM:    all buttons disabled until reset to IDLE

  The view never trusts that a button click will succeed — it wraps every
  SessionManager call in try/except SessionError and surfaces the message
  to the operator without crashing.

BUTTON COLOR RESTORATION (FIX)
-------------------------------
  Previous implementation restored enabled-state button color by reading
  the private/internal `btn._fg_color` attribute. After the FIRST
  disable/enable cycle, `_fg_color` itself had already been overwritten to
  the disabled grey by a prior `.configure(fg_color=_BTN_DISABLED[0])`
  call, so every subsequent "enable" restored grey instead of the button's
  real color — buttons stayed permanently grey-tinted.

  FIX: each button's true enabled color is captured exactly ONCE, at
  construction time, into `self._btn_original_colors`. `_set_btn()` now
  restores from that dict instead of ever reading `btn._fg_color`.

GEOMETRY MANAGER FIX
---------------------
  Previous implementation built `_post_notes_frame` for use with pack(),
  but the parent (`form`, built with grid()) cannot host both geometry
  managers without Tkinter eventually raising:
      TclError: cannot use geometry manager pack inside .! ...
      which already has slaves managed by grid

  FIX: `_post_notes_frame` is now placed with `grid()` exactly once at
  construction time (in the same `form` grid), starts hidden via
  `grid_remove()`, and is shown/hidden via `grid()` / `grid_remove()` only.

THREADING CONTRACT
------------------
  All widget interactions originate from the Tk main thread (button clicks,
  after() callbacks). No background work is done here.
  SessionManager lifecycle calls (start, pause, resume, complete, cancel)
  are synchronous and acquire the SessionManager's internal RLock — they
  return quickly enough that blocking the Tk thread briefly is acceptable.
  If this ever becomes a latency concern the calls can be moved to a short-
  lived thread with an after()-based result callback. For now, synchronous
  is correct and simpler.

DEPENDENCIES (injected)
-----------------------
  session_manager : SessionManager  — lifecycle API + current_info()
  logger          : logging.Logger
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import customtkinter as ctk

from ivf_system.session.session_state import SessionError, SessionState

# ── Palette ────────────────────────────────────────────────────────────────
_CLR_BG          = "#12121E"
_CLR_PANEL       = "#1A1A2E"
_CLR_PANEL_ALT   = "#16213E"
_CLR_BORDER      = "#2E2E4E"
_CLR_TEXT        = "#E0E0E0"
_CLR_TEXT_DIM    = "#7A7A9A"
_CLR_TEXT_HEAD   = "#FFFFFF"
_CLR_INPUT_BG    = "#0D0D1A"
_CLR_INPUT_BORDER = "#3E3E5E"
_CLR_OK          = "#27AE60"
_CLR_WARN        = "#F39C12"
_CLR_ERROR       = "#E74C3C"
_CLR_METRIC_VAL  = "#5BB3F0"

# Button colour scheme by action type
_BTN_START    = ("#1A6B3A", "#145C30")     # dark green
_BTN_PAUSE    = ("#6B5A1A", "#5C4C15")     # amber
_BTN_RESUME   = ("#1A4A6B", "#15405C")     # blue
_BTN_COMPLETE = ("#0F3A6B", "#0C3060")     # navy
_BTN_CANCEL   = ("#6B1A1A", "#5C1515")     # dark red
_BTN_DISABLED = ("#2A2A3A", "#2A2A3A")     # flat grey

# Session state → display colour
_STATE_COLORS: dict[str, str] = {
    "IDLE":      "#5E5E7A",
    "ACTIVE":    "#27AE60",
    "PAUSED":    "#F39C12",
    "COMPLETED": "#5BB3F0",
    "CANCELLED": "#7A7A9A",
    "FAILED":    "#E74C3C",
}


class SessionView:
    """Patient intake form + session lifecycle controls.

    Composed into the 'Session' tab of MainWindow's CTkTabview.

    Args:
        parent:          CTkFrame of the Session tab.
        session_manager: SessionManager — public API only.
        logger:          Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        session_manager: Any,
        logger: Optional[Any] = None,
    ) -> None:
        self._sm   = session_manager
        self._log  = logger

        # Track last-known session state to drive button enable/disable
        self._current_state = SessionState.IDLE

        # FIX #1: original (enabled-state) fg_color per button, captured
        # exactly once at construction time. Never read from btn._fg_color.
        self._btn_original_colors: Dict[ctk.CTkButton, Any] = {}

        # Build widget tree
        self._build(parent)

        # Initial button state
        self._apply_state(SessionState.IDLE)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        # ── Left: intake form + controls ──────────────────────────────────
        left = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.columnconfigure(0, weight=1)

        self._build_intake_form(left)
        self._build_lifecycle_buttons(left)
        self._build_error_display(left)

        # ── Right: live session info ───────────────────────────────────────
        right = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        right.columnconfigure(0, weight=1)

        self._build_session_info_panel(right)

    def _build_intake_form(self, parent: Any) -> None:
        """Patient / operator intake form."""
        _section_label(parent, "Patient & Operator Details")

        form = ctk.CTkFrame(parent, fg_color="transparent")
        form.pack(fill="x", padx=12, pady=(0, 8))
        form.columnconfigure(1, weight=1)

        # patient_id
        ctk.CTkLabel(form, text="Patient ID", font=ctk.CTkFont(size=11),
                     text_color=_CLR_TEXT_DIM, anchor="w").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self._entry_patient_id = ctk.CTkEntry(
            form,
            placeholder_text="Name, MRN, or anonymised ID",
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            height=30,
        )
        self._entry_patient_id.grid(row=0, column=1, sticky="ew", pady=4)

        # operator_id
        ctk.CTkLabel(form, text="Operator", font=ctk.CTkFont(size=11),
                     text_color=_CLR_TEXT_DIM, anchor="w").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        self._entry_operator_id = ctk.CTkEntry(
            form,
            placeholder_text="Clinician name",
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            height=30,
        )
        self._entry_operator_id.grid(row=1, column=1, sticky="ew", pady=4)

        # clinic_id
        ctk.CTkLabel(form, text="Clinic / Lab", font=ctk.CTkFont(size=11),
                     text_color=_CLR_TEXT_DIM, anchor="w").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=4)
        self._entry_clinic_id = ctk.CTkEntry(
            form,
            placeholder_text="Clinic or lab identifier",
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            height=30,
        )
        self._entry_clinic_id.grid(row=2, column=1, sticky="ew", pady=4)

        # operator_notes (pre-session)
        ctk.CTkLabel(form, text="Pre-session Notes", font=ctk.CTkFont(size=11),
                     text_color=_CLR_TEXT_DIM, anchor="nw").grid(
            row=3, column=0, sticky="nw", padx=(0, 8), pady=(4, 0))
        self._text_pre_notes = ctk.CTkTextbox(
            form,
            height=60,
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            font=ctk.CTkFont(size=11),
        )
        self._text_pre_notes.grid(row=3, column=1, sticky="ew", pady=4)

        # ── FIX #2: Post-session notes (shown only at completion time) ─────
        # Placed in the SAME grid as the rest of `form`, at row=4.
        # Built with grid() exactly once here; never pack()'d. Starts
        # hidden via grid_remove() and is toggled with grid()/grid_remove()
        # only — never mixed with pack() on this frame or its parent.
        ctk.CTkLabel(
            form,
            text="Post-session Notes",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
            anchor="nw",
        ).grid(row=4, column=0, sticky="nw", padx=(0, 8), pady=(4, 0))

        self._text_post_notes = ctk.CTkTextbox(
            form,
            height=60,
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            font=ctk.CTkFont(size=11),
        )

        # We group the label + textbox into a single logical unit so both
        # can be shown/hidden together. Re-grid the label into a frame so
        # `grid_remove()` on one call hides the whole post-notes block.
        self._post_notes_frame = ctk.CTkFrame(form, fg_color="transparent")
        self._post_notes_frame.columnconfigure(1, weight=1)

        # Move the label we just created into the frame instead of leaving
        # it directly in `form` — keeps a single show/hide unit.
        # (Re-parent by destroying the standalone label and recreating
        # inside the frame, since CTkLabel doesn't support re-parenting.)
        for child in form.grid_slaves(row=4, column=0):
            child.destroy()

        ctk.CTkLabel(
            self._post_notes_frame,
            text="Post-session Notes",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
            anchor="nw",
        ).grid(row=0, column=0, sticky="nw", padx=(0, 8), pady=(4, 0))

        self._text_post_notes.grid(row=0, column=1, sticky="ew", pady=4)

        self._post_notes_frame.grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=0
        )
        # Hidden by default — shown only once a session is ACTIVE.
        self._post_notes_frame.grid_remove()

    def _build_lifecycle_buttons(self, parent: Any) -> None:
        """Session lifecycle control buttons."""
        _section_label(parent, "Session Controls")

        btn_frame = ctk.CTkFrame(parent, fg_color="transparent")
        btn_frame.pack(fill="x", padx=12, pady=(0, 8))
        btn_frame.columnconfigure((0, 1, 2, 3, 4), weight=1)

        btn_cfg = dict(height=36, corner_radius=6, font=ctk.CTkFont(size=12, weight="bold"))

        self._btn_start = ctk.CTkButton(
            btn_frame,
            text="▶  Start",
            fg_color=_BTN_START[0],
            hover_color=_BTN_START[1],
            command=self._on_start,
            **btn_cfg,
        )
        self._btn_start.grid(row=0, column=0, padx=3, pady=4, sticky="ew")

        self._btn_pause = ctk.CTkButton(
            btn_frame,
            text="⏸  Pause",
            fg_color=_BTN_PAUSE[0],
            hover_color=_BTN_PAUSE[1],
            command=self._on_pause,
            **btn_cfg,
        )
        self._btn_pause.grid(row=0, column=1, padx=3, pady=4, sticky="ew")

        self._btn_resume = ctk.CTkButton(
            btn_frame,
            text="▶  Resume",
            fg_color=_BTN_RESUME[0],
            hover_color=_BTN_RESUME[1],
            command=self._on_resume,
            **btn_cfg,
        )
        self._btn_resume.grid(row=0, column=2, padx=3, pady=4, sticky="ew")

        self._btn_complete = ctk.CTkButton(
            btn_frame,
            text="✓  Complete",
            fg_color=_BTN_COMPLETE[0],
            hover_color=_BTN_COMPLETE[1],
            command=self._on_complete,
            **btn_cfg,
        )
        self._btn_complete.grid(row=0, column=3, padx=3, pady=4, sticky="ew")

        self._btn_cancel = ctk.CTkButton(
            btn_frame,
            text="✕  Cancel",
            fg_color=_BTN_CANCEL[0],
            hover_color=_BTN_CANCEL[1],
            command=self._on_cancel,
            **btn_cfg,
        )
        self._btn_cancel.grid(row=0, column=4, padx=3, pady=4, sticky="ew")

        # FIX #1: capture each button's true enabled fg_color exactly once,
        # right after construction, before any disable/enable cycle can
        # ever touch it. _set_btn() will restore from this dict — never
        # from btn._fg_color.
        self._btn_original_colors[self._btn_start]    = _BTN_START[0]
        self._btn_original_colors[self._btn_pause]    = _BTN_PAUSE[0]
        self._btn_original_colors[self._btn_resume]   = _BTN_RESUME[0]
        self._btn_original_colors[self._btn_complete] = _BTN_COMPLETE[0]
        self._btn_original_colors[self._btn_cancel]   = _BTN_CANCEL[0]

    def _build_error_display(self, parent: Any) -> None:
        """Small error/feedback label shown when a lifecycle call fails."""
        self._lbl_feedback = ctk.CTkLabel(
            parent,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_ERROR,
            wraplength=360,
            anchor="w",
        )
        self._lbl_feedback.pack(fill="x", padx=12, pady=(0, 8))

    def _build_session_info_panel(self, parent: Any) -> None:
        """Live session information panel (right column)."""
        _section_label(parent, "Active Session")

        # State badge row
        state_row = ctk.CTkFrame(parent, fg_color="transparent")
        state_row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(
            state_row,
            text="State:",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")
        self._lbl_state_badge = ctk.CTkLabel(
            state_row,
            text="IDLE",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_state_badge.pack(side="left", padx=(6, 0))

        # Session ID
        sid_row = ctk.CTkFrame(parent, fg_color="transparent")
        sid_row.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(sid_row, text="Session ID:",
                     font=ctk.CTkFont(size=10), text_color=_CLR_TEXT_DIM).pack(side="left")
        self._lbl_session_id = ctk.CTkLabel(
            sid_row,
            text="—",
            font=ctk.CTkFont(size=10, family="Courier"),
            text_color=_CLR_TEXT,
        )
        self._lbl_session_id.pack(side="left", padx=(6, 0))

        # Thin separator
        ctk.CTkFrame(parent, height=1, fg_color=_CLR_BORDER).pack(
            fill="x", padx=10, pady=(6, 4)
        )

        # Scrollable metrics area
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # Define all info fields (label → current_info() key)
        info_fields = [
            ("Patient ID",       "patient_id"),
            ("Operator",         "operator_id"),
            ("Started",          "started_at_utc"),
            ("Duration",         "duration_s"),
            ("Frames Processed", "total_frames_processed"),
            ("Sperms Detected",  "total_sperms_detected"),
            ("Tracks Evaluated", "total_tracks_evaluated"),
            ("Selections",       "selection_count"),
            ("Best Score",       "best_score"),
        ]

        self._info_labels: dict[str, ctk.CTkLabel] = {}

        for row_idx, (label, key) in enumerate(info_fields):
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", padx=4, pady=3)
            row.columnconfigure(1, weight=1)

            ctk.CTkLabel(
                row,
                text=label,
                font=ctk.CTkFont(size=10),
                text_color=_CLR_TEXT_DIM,
                width=140,
                anchor="w",
            ).grid(row=0, column=0, sticky="w")

            val_lbl = ctk.CTkLabel(
                row,
                text="—",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=_CLR_METRIC_VAL,
                anchor="w",
            )
            val_lbl.grid(row=0, column=1, sticky="w", padx=(6, 0))
            self._info_labels[key] = val_lbl

    # ─────────────────────────────────────────────
    # PUBLIC UPDATE API  (Tk main thread only)
    # ─────────────────────────────────────────────

    def update_session_info(self, info: dict) -> None:
        """Refresh the live session info panel and button states.

        Called every 100 ms by MainWindow._tick().
        Performs differential label updates.

        Args:
            info: Dict from SessionManager.current_info().
                  Empty dict when IDLE.
        """
        # Derive current SessionState from the info dict
        state_name = info.get("state", "IDLE")
        try:
            new_state = SessionState[state_name]
        except KeyError:
            new_state = SessionState.IDLE

        if new_state != self._current_state:
            self._apply_state(new_state)

        # State badge
        color = _STATE_COLORS.get(state_name, _CLR_TEXT_DIM)
        current_badge = self._lbl_state_badge.cget("text")
        if current_badge != state_name:
            self._lbl_state_badge.configure(text=state_name, text_color=color)

        # Session ID
        sid = info.get("session_id", "—") or "—"
        current_sid = self._lbl_session_id.cget("text")
        if current_sid != sid:
            self._lbl_session_id.configure(text=sid)

        if not info:
            for lbl in self._info_labels.values():
                if lbl.cget("text") != "—":
                    lbl.configure(text="—")
            return

        # Update info field labels
        for key, lbl in self._info_labels.items():
            value = info.get(key)
            if value is None:
                text = "—"
            elif key == "duration_s":
                mins, secs = divmod(int(value), 60)
                text = f"{mins:02d}:{secs:02d}"
            elif key == "started_at_utc":
                # Show first 19 chars of ISO string (drop timezone suffix)
                text = str(value)[:19] if value else "—"
            elif key == "best_score":
                text = f"{value:.4f}" if value is not None else "—"
            elif isinstance(value, int):
                text = f"{value:,}"
            else:
                text = str(value) or "—"

            if lbl.cget("text") != text:
                lbl.configure(text=text)

    # ── EventBus event handlers (called from MainWindow after dispatch) ───

    def on_session_started(self, data: dict) -> None:
        """React to SESSION_STARTED event (marshalled to Tk thread)."""
        self._clear_feedback()
        # Lock intake form fields — session is underway
        self._set_form_editable(False)
        # FIX #2: show post-notes block via grid() only (no pack()).
        self._post_notes_frame.grid()

    def on_session_paused(self, data: dict) -> None:
        """React to SESSION_PAUSED event."""
        self._clear_feedback()

    def on_session_resumed(self, data: dict) -> None:
        """React to SESSION_RESUMED event."""
        self._clear_feedback()

    def on_session_completed(self, data: dict) -> None:
        """React to SESSION_COMPLETED event — reset form for next patient."""
        self._clear_feedback()
        self._reset_form()

    def on_session_cancelled(self, data: dict) -> None:
        """React to SESSION_CANCELLED event — reset form."""
        self._clear_feedback()
        self._reset_form()

    def on_session_failed(self, data: dict) -> None:
        """React to SESSION_FAILED event — show reason, reset form."""
        reason = data.get("failure_reason", "unknown fault")
        self._show_feedback(f"Session failed: {reason}", error=True)
        self._reset_form()

    # ─────────────────────────────────────────────
    # BUTTON HANDLERS
    # ─────────────────────────────────────────────

    def _on_start(self) -> None:
        """Handle Start Session button click."""
        self._clear_feedback()
        patient_id     = self._entry_patient_id.get().strip()
        operator_id    = self._entry_operator_id.get().strip()
        clinic_id      = self._entry_clinic_id.get().strip()
        pre_notes      = self._text_pre_notes.get("1.0", "end-1c").strip()

        try:
            session_id = self._sm.start(
                patient_id=patient_id,
                operator_id=operator_id,
                clinic_id=clinic_id,
                operator_notes=pre_notes,
            )
            if self._log:
                self._log.info(
                    "Session started via GUI",
                    extra={"session_id": session_id, "patient_id": patient_id},
                )
        except SessionError as exc:
            self._show_feedback(f"Cannot start: {exc}", error=True)
        except Exception as exc:  # noqa: BLE001
            self._show_feedback(f"Unexpected error: {exc}", error=True)
            if self._log:
                self._log.error("GUI start() failed", exc_info=True)

    def _on_pause(self) -> None:
        """Handle Pause button click."""
        self._clear_feedback()
        try:
            self._sm.pause()
        except SessionError as exc:
            self._show_feedback(f"Cannot pause: {exc}", error=True)
        except Exception as exc:  # noqa: BLE001
            self._show_feedback(f"Unexpected error: {exc}", error=True)
            if self._log:
                self._log.error("GUI pause() failed", exc_info=True)

    def _on_resume(self) -> None:
        """Handle Resume button click."""
        self._clear_feedback()
        try:
            self._sm.resume()
        except SessionError as exc:
            self._show_feedback(f"Cannot resume: {exc}", error=True)
        except Exception as exc:  # noqa: BLE001
            self._show_feedback(f"Unexpected error: {exc}", error=True)
            if self._log:
                self._log.error("GUI resume() failed", exc_info=True)

    def _on_complete(self) -> None:
        """Handle Complete Session button click — prompts for post-notes."""
        self._clear_feedback()
        post_notes = self._text_post_notes.get("1.0", "end-1c").strip()
        try:
            self._sm.complete(operator_notes=post_notes)
        except SessionError as exc:
            self._show_feedback(f"Cannot complete: {exc}", error=True)
        except Exception as exc:  # noqa: BLE001
            self._show_feedback(f"Unexpected error: {exc}", error=True)
            if self._log:
                self._log.error("GUI complete() failed", exc_info=True)

    def _on_cancel(self) -> None:
        """Handle Cancel Session button click — asks for confirmation."""
        self._clear_feedback()
        confirmed = self._ask_confirm(
            "Cancel Session",
            "Cancel the current session?\n\nPartial data will be retained for audit.",
        )
        if not confirmed:
            return
        try:
            self._sm.cancel(reason="Operator cancelled via GUI")
        except SessionError as exc:
            self._show_feedback(f"Cannot cancel: {exc}", error=True)
        except Exception as exc:  # noqa: BLE001
            self._show_feedback(f"Unexpected error: {exc}", error=True)
            if self._log:
                self._log.error("GUI cancel() failed", exc_info=True)

    # ─────────────────────────────────────────────
    # STATE-MACHINE BUTTON ENABLING
    # ─────────────────────────────────────────────

    def _apply_state(self, state: SessionState) -> None:
        """Enable/disable buttons strictly per ALLOWED_SESSION_TRANSITIONS.

        IDLE:    Start=on, Pause=off, Resume=off, Complete=off, Cancel=off
        ACTIVE:  Start=off, Pause=on, Resume=off, Complete=on, Cancel=on
        PAUSED:  Start=off, Pause=off, Resume=on, Complete=off, Cancel=on
        TERM:    All off (COMPLETED/CANCELLED/FAILED — waits for IDLE reset)
        """
        self._current_state = state

        idle     = state == SessionState.IDLE
        active   = state == SessionState.ACTIVE
        paused   = state == SessionState.PAUSED

        self._set_btn(self._btn_start,    enabled=idle)
        self._set_btn(self._btn_pause,    enabled=active)
        self._set_btn(self._btn_resume,   enabled=paused)
        self._set_btn(self._btn_complete, enabled=active)
        self._set_btn(self._btn_cancel,   enabled=active or paused)

        # Form fields editable only when IDLE (before session starts)
        self._set_form_editable(idle)

    def _set_btn(self, btn: ctk.CTkButton, *, enabled: bool) -> None:
        """Enable or disable a button with visual state change.

        FIX #1: restores the button's TRUE original enabled color from
        `self._btn_original_colors` (captured once at construction time).
        Never reads `btn._fg_color`, which becomes unreliable after the
        first disable (it would already hold the disabled grey).
        """
        if enabled:
            original_color = self._btn_original_colors.get(btn)
            btn.configure(state="normal", fg_color=original_color)
        else:
            btn.configure(state="disabled", fg_color=_BTN_DISABLED[0])

    def _set_form_editable(self, editable: bool) -> None:
        """Enable or disable all intake form fields."""
        state = "normal" if editable else "disabled"
        for entry in (
            self._entry_patient_id,
            self._entry_operator_id,
            self._entry_clinic_id,
        ):
            entry.configure(state=state)
        self._text_pre_notes.configure(state=state)

    # ─────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────

    def _show_feedback(self, message: str, *, error: bool = False) -> None:
        """Display a feedback message to the operator."""
        color = _CLR_ERROR if error else _CLR_OK
        self._lbl_feedback.configure(text=message, text_color=color)
        if self._log and error:
            self._log.warning("Session feedback shown", extra={"message": message})

    def _clear_feedback(self) -> None:
        if self._lbl_feedback.cget("text") != "":
            self._lbl_feedback.configure(text="")

    def _reset_form(self) -> None:
        """Clear intake form and re-enable for the next patient."""
        for entry in (
            self._entry_patient_id,
            self._entry_operator_id,
            self._entry_clinic_id,
        ):
            entry.configure(state="normal")
            entry.delete(0, "end")

        self._text_pre_notes.configure(state="normal")
        self._text_pre_notes.delete("1.0", "end")

        self._text_post_notes.delete("1.0", "end")

        # FIX #2: hide post-notes block via grid_remove() only.
        self._post_notes_frame.grid_remove()

        self._apply_state(SessionState.IDLE)

    def _ask_confirm(self, title: str, message: str) -> bool:
        """Synchronous yes/no dialog. Returns True if confirmed."""
        result: list[bool] = [False]

        # Find root window by walking up the parent hierarchy
        root = self._entry_patient_id.winfo_toplevel()

        dialog = ctk.CTkToplevel(root)
        dialog.title(title)
        dialog.geometry("380x180")
        dialog.resizable(False, False)
        dialog.grab_set()

        ctk.CTkLabel(
            dialog,
            text=message,
            wraplength=350,
            justify="left",
            font=ctk.CTkFont(size=12),
            text_color=_CLR_TEXT,
        ).pack(pady=(20, 16), padx=16)

        btn_row = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_row.pack(pady=(0, 20))

        def _yes() -> None:
            result[0] = True
            dialog.destroy()

        ctk.CTkButton(
            btn_row,
            text="Confirm Cancel",
            width=140,
            fg_color=_BTN_CANCEL[0],
            hover_color=_BTN_CANCEL[1],
            font=ctk.CTkFont(size=12, weight="bold"),
            command=_yes,
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            btn_row,
            text="Keep Session",
            width=120,
            command=dialog.destroy,
        ).pack(side="left", padx=8)

        root.wait_window(dialog)
        return result[0]

    def __repr__(self) -> str:
        return f"SessionView(state={self._current_state.name})"


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _section_label(parent: Any, text: str) -> ctk.CTkLabel:
    """Render a section header label with a thin separator below."""
    lbl = ctk.CTkLabel(
        parent,
        text=text,
        font=ctk.CTkFont(size=12, weight="bold"),
        text_color="#A0A0C0",
        anchor="w",
    )
    lbl.pack(fill="x", padx=12, pady=(10, 4))
    ctk.CTkFrame(parent, height=1, fg_color=_CLR_BORDER).pack(
        fill="x", padx=10, pady=(0, 6)
    )
    return lbl