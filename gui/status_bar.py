"""
ivf_system/gui/status_bar.py
==============================
Persistent status bar displayed at the bottom of the MainWindow.

RESPONSIBILITY
--------------
  Display a compact, always-visible summary of system state:
    - Active session ID and duration
    - Session lifecycle state
    - Pipeline running indicator
    - Stage X/Y position in mm
    - Thread health summary (N healthy / N total)
    - Rolling alert queue (last 3 alerts, auto-fading)
    - Hardware connection indicators

RULES
-----
  - Read-only. Never calls SessionManager.start() or any mutating method.
  - All updates come from MainWindow (the only caller) which guarantees
    they run on the Tk main thread.
  - Alert messages older than 8 seconds are automatically cleared.
  - Critical alerts (WATCHDOG, E-STOP, SESSION_FAILED) stay until
    manually dismissed or overwritten by the next critical alert.

THREADING CONTRACT
------------------
  All methods on this class are called exclusively from the Tk main thread,
  either by MainWindow._tick() or by the after(0, ...) callbacks.
  No additional locking is needed.

USAGE (MainWindow internal only):
    status_bar = StatusBar(parent=root, session_manager=sm, logger=log)
    status_bar.widget.grid(row=1, column=0, sticky="ew")

    # Called from _tick():
    status_bar.update_session(state="ACTIVE", session_id="abc-123", duration_s=45.2)
    status_bar.update_thread_count(total=5, unhealthy=0)
    status_bar.update_stage_position(x_mm=12.3, y_mm=8.7)
    status_bar.add_alert("Session started")
    status_bar.add_alert("WATCHDOG: CameraThread crashed", critical=True)
    status_bar.set_pipeline_state(True)
    status_bar.set_hardware_state(device="stage", connected=True)
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Optional

import customtkinter as ctk

# ── Palette — derived from the medical/dark-lab aesthetic ──────────────────
_CLR_BG          = "#1A1A2E"    # deep navy — lab dark background
_CLR_BG_PANEL    = "#16213E"    # slightly lighter panel
_CLR_ACCENT      = "#0F3460"    # dark-blue panel separator
_CLR_TEXT        = "#E0E0E0"    # primary text
_CLR_TEXT_DIM    = "#8A8A9A"    # secondary / label text
_CLR_OK          = "#27AE60"    # healthy green
_CLR_WARN        = "#F39C12"    # warning amber
_CLR_ERROR       = "#E74C3C"    # fault red
_CLR_CRITICAL    = "#FF2D55"    # e-stop / critical alert
_CLR_IDLE        = "#5E5E7A"    # inactive grey
_CLR_PIPE_ON     = "#00B4D8"    # pipeline active cyan

# Alert display duration for non-critical alerts (seconds)
_ALERT_TTL_S     = 8.0
_ALERT_QUEUE_LEN = 3

# Session state → colour mapping
_SESSION_COLORS: dict[str, str] = {
    "IDLE":      _CLR_IDLE,
    "ACTIVE":    _CLR_OK,
    "PAUSED":    _CLR_WARN,
    "COMPLETED": _CLR_OK,
    "CANCELLED": _CLR_TEXT_DIM,
    "FAILED":    _CLR_ERROR,
}


class _Alert:
    """One alert entry in the rolling queue."""
    __slots__ = ("message", "critical", "timestamp")

    def __init__(self, message: str, critical: bool) -> None:
        self.message   = message
        self.critical  = critical
        self.timestamp = time.monotonic()

    def is_expired(self) -> bool:
        if self.critical:
            return False   # critical alerts never auto-expire
        return (time.monotonic() - self.timestamp) > _ALERT_TTL_S


class StatusBar:
    """Compact system status bar.

    Constructed by MainWindow; all update methods called from Tk main thread.

    Args:
        parent:          Tkinter parent widget (the CTk root window).
        session_manager: SessionManager (read-only: .state property only).
        logger:          Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        session_manager: Any,
        logger: Optional[Any] = None,
    ) -> None:
        self._session_manager = session_manager
        self._log             = logger

        # Rolling alert queue
        self._alerts: deque[_Alert] = deque(maxlen=_ALERT_QUEUE_LEN)

        # Cached pipeline state
        self._pipeline_running = False

        # Stage position cache
        self._stage_x_mm = 0.0
        self._stage_y_mm = 0.0

        # Hardware connection states {device: bool}
        self._hw_states: dict[str, bool] = {}

        # Build the widget tree
        self.widget = self._build(parent)

        # Start alert GC cycle (clears expired non-critical alerts)
        self._schedule_alert_gc()

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> ctk.CTkFrame:
        """Build and return the root frame of the status bar."""
        root_frame = ctk.CTkFrame(
            parent,
            height=36,
            corner_radius=6,
            fg_color=_CLR_BG_PANEL,
            border_width=1,
            border_color=_CLR_ACCENT,
        )
        root_frame.grid_propagate(False)
        root_frame.columnconfigure(0, weight=0)   # session section
        root_frame.columnconfigure(1, weight=0)   # stage position
        root_frame.columnconfigure(2, weight=0)   # pipeline indicator
        root_frame.columnconfigure(3, weight=0)   # threads
        root_frame.columnconfigure(4, weight=1)   # alerts (expands)
        root_frame.columnconfigure(5, weight=0)   # hardware

        # ── Session section ────────────────────────────────────────────────
        session_frame = ctk.CTkFrame(root_frame, fg_color="transparent")
        session_frame.grid(row=0, column=0, padx=(10, 4), pady=4, sticky="w")

        self._lbl_session_state = ctk.CTkLabel(
            session_frame,
            text="●",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_IDLE,
            width=14,
        )
        self._lbl_session_state.pack(side="left")

        self._lbl_session_text = ctk.CTkLabel(
            session_frame,
            text="No session",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
            width=200,
            anchor="w",
        )
        self._lbl_session_text.pack(side="left", padx=(2, 0))

        # ── Separator ─────────────────────────────────────────────────────
        self._make_separator(root_frame, col=0)

        # ── Stage position ─────────────────────────────────────────────────
        stage_frame = ctk.CTkFrame(root_frame, fg_color="transparent")
        stage_frame.grid(row=0, column=1, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(
            stage_frame, text="XY:",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")

        self._lbl_stage = ctk.CTkLabel(
            stage_frame,
            text="0.000, 0.000 mm",
            font=ctk.CTkFont(size=11, family="Courier"),
            text_color=_CLR_TEXT,
            width=150,
            anchor="w",
        )
        self._lbl_stage.pack(side="left", padx=(2, 0))

        # ── Separator ─────────────────────────────────────────────────────
        self._make_separator(root_frame, col=1)

        # ── Pipeline indicator ─────────────────────────────────────────────
        pipe_frame = ctk.CTkFrame(root_frame, fg_color="transparent")
        pipe_frame.grid(row=0, column=2, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(
            pipe_frame, text="Pipeline:",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")

        self._lbl_pipeline = ctk.CTkLabel(
            pipe_frame,
            text="● STOPPED",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=_CLR_IDLE,
        )
        self._lbl_pipeline.pack(side="left", padx=(4, 0))

        # ── Separator ─────────────────────────────────────────────────────
        self._make_separator(root_frame, col=2)

        # ── Thread health summary ──────────────────────────────────────────
        thread_frame = ctk.CTkFrame(root_frame, fg_color="transparent")
        thread_frame.grid(row=0, column=3, padx=4, pady=4, sticky="w")

        ctk.CTkLabel(
            thread_frame, text="Threads:",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")

        self._lbl_threads = ctk.CTkLabel(
            thread_frame,
            text="—",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_CLR_TEXT,
            width=80,
            anchor="w",
        )
        self._lbl_threads.pack(side="left", padx=(4, 0))

        # ── Separator ─────────────────────────────────────────────────────
        self._make_separator(root_frame, col=3)

        # ── Alert ticker ──────────────────────────────────────────────────
        self._lbl_alert = ctk.CTkLabel(
            root_frame,
            text="System ready",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
            anchor="w",
        )
        self._lbl_alert.grid(row=0, column=4, padx=(8, 4), pady=4, sticky="ew")

        # ── Separator ─────────────────────────────────────────────────────
        self._make_separator(root_frame, col=4)

        # ── Hardware indicators ────────────────────────────────────────────
        hw_frame = ctk.CTkFrame(root_frame, fg_color="transparent")
        hw_frame.grid(row=0, column=5, padx=(4, 10), pady=4, sticky="e")

        ctk.CTkLabel(
            hw_frame, text="HW:",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")

        self._lbl_hw = ctk.CTkLabel(
            hw_frame,
            text="—",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
            width=100,
            anchor="w",
        )
        self._lbl_hw.pack(side="left", padx=(2, 0))

        return root_frame

    @staticmethod
    def _make_separator(parent: ctk.CTkFrame, col: int) -> None:
        """Insert a thin vertical separator after the given column."""
        sep = ctk.CTkFrame(parent, width=1, height=24, fg_color=_CLR_ACCENT)
        sep.grid(row=0, column=col, sticky="ns", padx=(0, 0), pady=6)
        # Place it visually between columns by using a sub-column trick
        # (we rely on natural column spacing here)

    # ─────────────────────────────────────────────
    # PUBLIC UPDATE API (called from Tk main thread)
    # ─────────────────────────────────────────────

    def update_session(
        self,
        *,
        state: str,
        session_id: Optional[str],
        duration_s: float,
    ) -> None:
        """Update the session indicator.

        Args:
            state:      SessionState name string (e.g. "ACTIVE").
            session_id: UUID4 string or None.
            duration_s: Elapsed seconds since session start.
        """
        color = _SESSION_COLORS.get(state, _CLR_IDLE)
        self._lbl_session_state.configure(text_color=color)

        if state == "IDLE" or session_id is None:
            self._lbl_session_text.configure(
                text="No session",
                text_color=_CLR_TEXT_DIM,
            )
        else:
            short_id = session_id[:8] if session_id else "?"
            mins, secs = divmod(int(duration_s), 60)
            self._lbl_session_text.configure(
                text=f"{state}  {short_id}…  {mins:02d}:{secs:02d}",
                text_color=_CLR_TEXT,
            )

    def update_thread_count(self, *, total: int, unhealthy: int) -> None:
        """Update the thread health indicator.

        Args:
            total:     Total registered threads.
            unhealthy: Threads in CRASHED or ERROR state.
        """
        if unhealthy == 0:
            text  = f"{total}/{total} OK"
            color = _CLR_OK
        else:
            text  = f"{total - unhealthy}/{total} OK"
            color = _CLR_ERROR

        self._lbl_threads.configure(text=text, text_color=color)

    def update_stage_position(self, *, x_mm: float, y_mm: float) -> None:
        """Update the stage X/Y display.

        Args:
            x_mm: Stage X position in millimetres.
            y_mm: Stage Y position in millimetres.
        """
        self._stage_x_mm = x_mm
        self._stage_y_mm = y_mm
        self._lbl_stage.configure(
            text=f"{x_mm:+7.3f}, {y_mm:+7.3f} mm"
        )

    def set_pipeline_state(self, running: bool) -> None:
        """Update the AI pipeline running indicator.

        Args:
            running: True if the AI pipeline is active.
        """
        self._pipeline_running = running
        if running:
            self._lbl_pipeline.configure(text="● RUNNING", text_color=_CLR_PIPE_ON)
        else:
            self._lbl_pipeline.configure(text="● STOPPED", text_color=_CLR_IDLE)

    def set_hardware_state(self, *, device: str, connected: bool) -> None:
        """Update a hardware device connection indicator.

        Args:
            device:    Device name (e.g. "stage", "laser").
            connected: True if connected.
        """
        self._hw_states[device] = connected
        # Rebuild the HW label
        parts = []
        for dev, state in self._hw_states.items():
            indicator = "●" if state else "○"
            parts.append(f"{indicator}{dev[:3].upper()}")
        text  = " ".join(parts) if parts else "—"
        color = _CLR_OK if all(self._hw_states.values()) else _CLR_WARN
        self._lbl_hw.configure(text=text, text_color=color)

    def add_alert(self, message: str, *, critical: bool = False) -> None:
        """Add an alert message to the rolling alert display.

        Critical alerts (e-stop, watchdog, session failed) are displayed
        in red and never auto-expire.  Non-critical alerts fade after
        _ALERT_TTL_S seconds.

        Args:
            message:  Alert text (keep under 80 chars for display).
            critical: True for alerts that should persist until cleared.
        """
        if self._log and critical:
            self._log.warning("StatusBar critical alert", extra={"alert": message})

        self._alerts.appendleft(_Alert(message, critical))
        self._render_alert()

    # ─────────────────────────────────────────────
    # INTERNAL
    # ─────────────────────────────────────────────

    def _render_alert(self) -> None:
        """Render the most recent non-expired alert to the label."""
        # Find the first non-expired alert
        live = next((a for a in self._alerts if not a.is_expired()), None)

        if live is None:
            self._lbl_alert.configure(text="System ready", text_color=_CLR_TEXT_DIM)
        elif live.critical:
            self._lbl_alert.configure(text=f"⚠  {live.message}", text_color=_CLR_CRITICAL)
        else:
            self._lbl_alert.configure(text=live.message, text_color=_CLR_TEXT)

    def _schedule_alert_gc(self) -> None:
        """Schedule periodic garbage collection of expired alerts."""
        # Remove expired non-critical alerts from the deque
        still_live = deque(
            (a for a in self._alerts if not a.is_expired()),
            maxlen=_ALERT_QUEUE_LEN,
        )
        if len(still_live) != len(self._alerts):
            self._alerts = still_live
            self._render_alert()

        # Re-schedule every 2 seconds
        try:
            self.widget.after(2000, self._schedule_alert_gc)
        except Exception:  # noqa: BLE001 — widget may be destroyed at shutdown
            pass

    def __repr__(self) -> str:
        return (
            f"StatusBar("
            f"pipeline={self._pipeline_running}, "
            f"alerts={len(self._alerts)})"
        )