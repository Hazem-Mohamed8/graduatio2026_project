"""
ivf_system/gui/widgets/health_indicator.py
===========================================
Reusable per-thread health indicator widget for the IVF System dashboard.

RESPONSIBILITY
--------------
  Display one ThreadHealth snapshot as a compact labelled card showing:
    • Thread name
    • State badge (colour-coded, with text label)
    • Heartbeat age in seconds ("3.2 s ago" / "—" if None)
    • Total iteration count
    • Error count (highlighted red if > 0)
    • Last error message (truncated, only shown when errors exist)

  Designed to be constructed once per thread and refreshed cheaply by
  calling .refresh(health) every tick — the method does differential
  updates: it only calls .configure() on a label if the value actually
  changed. This avoids unnecessary Tk redraws on a 10 Hz refresh cycle
  with up to 6 threads visible simultaneously.

THREADING CONTRACT
------------------
  All methods (including refresh()) MUST be called from the Tk main thread.
  MainWindow._tick() guarantees this — health_snapshot() is called on the
  tick, and the result is passed to DashboardView.update_thread_health(),
  which in turn calls HealthIndicator.refresh(). No locking needed here.

USAGE
-----
  # Constructed once per thread (in DashboardView):
  indicator = HealthIndicator(parent=frame, thread_name="CameraThread")
  indicator.widget.pack(...)

  # Called every 100 ms tick from DashboardView.update_thread_health():
  indicator.refresh(health)   # ThreadHealth dataclass instance

  # Called from MainWindow watchdog alert handler:
  indicator.flash_alert()     # brief red flash, then returns to normal
"""

from __future__ import annotations

import time
from typing import Any, Optional

import customtkinter as ctk

from ivf_system.threads.thread_state import ACTIVE_STATES, TERMINAL_STATES, ThreadHealth, ThreadState

# ── Colour palette (scoped to this widget) ────────────────────────────────
# Each ThreadState maps to (background, text) for the state badge.
_STATE_BADGE_COLORS: dict[ThreadState, tuple[str, str]] = {
    ThreadState.CREATED:  ("#2C2C3E", "#8A8A9A"),   # muted grey
    ThreadState.STARTING: ("#1A3A5C", "#5BB3F0"),   # blue  — warming up
    ThreadState.RUNNING:  ("#1A3A1A", "#27AE60"),   # green — healthy
    ThreadState.ERROR:    ("#3A2800", "#F39C12"),   # amber — degraded
    ThreadState.STOPPING: ("#2C2C3E", "#8A8A9A"),   # grey  — winding down
    ThreadState.STOPPED:  ("#2C2C3E", "#5E5E7A"),   # dark grey — terminal ok
    ThreadState.CRASHED:  ("#3A1A1A", "#E74C3C"),   # red   — fault
}

_CLR_CARD_BG     = "#1E1E2E"
_CLR_CARD_BORDER = "#2E2E4E"
_CLR_TEXT        = "#E0E0E0"
_CLR_TEXT_DIM    = "#7A7A9A"
_CLR_ERROR_TEXT  = "#E74C3C"
_CLR_ITER_TEXT   = "#5BB3F0"
_CLR_ALERT_FLASH = "#3A0000"   # temporary background for alert flash

_HEARTBEAT_STALE_S = 5.0       # threshold for showing heartbeat age in amber
_MAX_ERROR_MSG_LEN = 60        # truncate last_error_message at this length


class HealthIndicator:
    """Compact health card for one BaseThread.

    Differential updates: .refresh() only calls .configure() when values
    change, keeping Tk redraws minimal on a 10 Hz refresh cycle.

    Args:
        parent:       Parent CTkFrame (DashboardView grid cell).
        thread_name:  Display name (matches ThreadHealth.name).
        logger:       Optional logging.Logger (rarely needed here).
    """

    def __init__(
        self,
        parent: Any,
        thread_name: str,
        logger: Optional[Any] = None,
    ) -> None:
        self._thread_name = thread_name
        self._log         = logger

        # ── Cache: last-rendered values for differential updates ──────────
        self._last_state:      Optional[ThreadState] = None
        self._last_hb_age:     Optional[float]       = None
        self._last_iter_count: int                   = -1
        self._last_error_count: int                  = -1
        self._last_error_msg:  Optional[str]         = None
        self._is_flashing:     bool                  = False

        # Build widget tree
        self.widget = self._build(parent)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> ctk.CTkFrame:
        """Construct the card frame and all internal labels."""
        card = ctk.CTkFrame(
            parent,
            corner_radius=8,
            fg_color=_CLR_CARD_BG,
            border_width=1,
            border_color=_CLR_CARD_BORDER,
        )
        card.columnconfigure(0, weight=1)

        # ── Row 0: thread name + state badge ──────────────────────────────
        header = ctk.CTkFrame(card, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 2))
        header.columnconfigure(0, weight=1)
        header.columnconfigure(1, weight=0)

        self._lbl_name = ctk.CTkLabel(
            header,
            text=thread_name,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_CLR_TEXT,
            anchor="w",
        )
        self._lbl_name.grid(row=0, column=0, sticky="w")

        self._lbl_state = ctk.CTkLabel(
            header,
            text="CREATED",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#8A8A9A",
            corner_radius=4,
            fg_color="#2C2C3E",
            width=72,
            height=22,
        )
        self._lbl_state.grid(row=0, column=1, sticky="e", padx=(4, 0))

        # ── Divider ────────────────────────────────────────────────────────
        ctk.CTkFrame(card, height=1, fg_color=_CLR_CARD_BORDER).grid(
            row=1, column=0, sticky="ew", padx=10, pady=(4, 4)
        )

        # ── Row 2: metrics row ─────────────────────────────────────────────
        metrics = ctk.CTkFrame(card, fg_color="transparent")
        metrics.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 2))
        metrics.columnconfigure((0, 1, 2), weight=1)

        # Heartbeat age
        hb_frame = ctk.CTkFrame(metrics, fg_color="transparent")
        hb_frame.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            hb_frame,
            text="HB",
            font=ctk.CTkFont(size=9),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")
        self._lbl_heartbeat = ctk.CTkLabel(
            hb_frame,
            text="—",
            font=ctk.CTkFont(size=11, family="Courier"),
            text_color=_CLR_TEXT_DIM,
            width=52,
            anchor="w",
        )
        self._lbl_heartbeat.pack(side="left", padx=(3, 0))

        # Iterations
        iter_frame = ctk.CTkFrame(metrics, fg_color="transparent")
        iter_frame.grid(row=0, column=1, sticky="ew")
        ctk.CTkLabel(
            iter_frame,
            text="ITER",
            font=ctk.CTkFont(size=9),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")
        self._lbl_iters = ctk.CTkLabel(
            iter_frame,
            text="0",
            font=ctk.CTkFont(size=11, family="Courier"),
            text_color=_CLR_ITER_TEXT,
            width=64,
            anchor="e",
        )
        self._lbl_iters.pack(side="left", padx=(3, 0))

        # Errors
        err_frame = ctk.CTkFrame(metrics, fg_color="transparent")
        err_frame.grid(row=0, column=2, sticky="e")
        ctk.CTkLabel(
            err_frame,
            text="ERR",
            font=ctk.CTkFont(size=9),
            text_color=_CLR_TEXT_DIM,
        ).pack(side="left")
        self._lbl_errors = ctk.CTkLabel(
            err_frame,
            text="0",
            font=ctk.CTkFont(size=11, family="Courier"),
            text_color=_CLR_TEXT_DIM,
            width=36,
            anchor="e",
        )
        self._lbl_errors.pack(side="left", padx=(3, 0))

        # ── Row 3: last error message (hidden when no errors) ──────────────
        self._lbl_error_msg = ctk.CTkLabel(
            card,
            text="",
            font=ctk.CTkFont(size=9),
            text_color=_CLR_ERROR_TEXT,
            anchor="w",
            wraplength=200,
        )
        self._lbl_error_msg.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 6))

        return card

    # ─────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────

    @property
    def thread_name(self) -> str:
        return self._thread_name

    def refresh(self, health: ThreadHealth) -> None:
        """Update the widget to reflect a new ThreadHealth snapshot.

        Performs differential updates only — skips .configure() calls when
        the value has not changed since the last refresh. Called from the
        Tk main thread every 100 ms.

        Args:
            health: Fresh ThreadHealth from ThreadManager.health_snapshot().
        """
        now = time.monotonic()

        # ── State badge ────────────────────────────────────────────────────
        if health.state != self._last_state:
            bg, fg = _STATE_BADGE_COLORS.get(
                health.state, ("#2C2C3E", "#8A8A9A")
            )
            self._lbl_state.configure(
                text=health.state.name,
                fg_color=bg,
                text_color=fg,
            )
            # Also update the card border on terminal/error states
            if health.state == ThreadState.CRASHED:
                self.widget.configure(border_color="#5A1A1A")
            elif health.state == ThreadState.ERROR:
                self.widget.configure(border_color="#4A3000")
            elif health.state == ThreadState.RUNNING:
                self.widget.configure(border_color="#1A3A1A")
            else:
                self.widget.configure(border_color=_CLR_CARD_BORDER)

            self._last_state = health.state

        # ── Heartbeat age ──────────────────────────────────────────────────
        hb_age = health.heartbeat_age_s(now=now)
        # Round to 1 decimal to avoid jittery label updates every frame
        hb_age_rounded = round(hb_age, 1) if hb_age is not None else None

        if hb_age_rounded != self._last_hb_age:
            if hb_age_rounded is None:
                hb_text  = "—"
                hb_color = _CLR_TEXT_DIM
            elif hb_age_rounded > _HEARTBEAT_STALE_S:
                hb_text  = f"{hb_age_rounded:.1f}s!"
                hb_color = "#E74C3C"     # red — stale
            elif hb_age_rounded > 2.0:
                hb_text  = f"{hb_age_rounded:.1f}s"
                hb_color = "#F39C12"     # amber — slow
            else:
                hb_text  = f"{hb_age_rounded:.1f}s"
                hb_color = "#27AE60"     # green — fresh
            self._lbl_heartbeat.configure(text=hb_text, text_color=hb_color)
            self._last_hb_age = hb_age_rounded

        # ── Iteration count ────────────────────────────────────────────────
        if health.iteration_count != self._last_iter_count:
            self._lbl_iters.configure(text=f"{health.iteration_count:,}")
            self._last_iter_count = health.iteration_count

        # ── Error count ────────────────────────────────────────────────────
        if health.error_count != self._last_error_count:
            if health.error_count == 0:
                self._lbl_errors.configure(
                    text="0", text_color=_CLR_TEXT_DIM
                )
            else:
                self._lbl_errors.configure(
                    text=str(health.error_count), text_color=_CLR_ERROR_TEXT
                )
            self._last_error_count = health.error_count

        # ── Last error message ─────────────────────────────────────────────
        # Only show when errors are present; truncate long messages.
        msg = health.last_error_message or ""
        if len(msg) > _MAX_ERROR_MSG_LEN:
            msg = msg[:_MAX_ERROR_MSG_LEN - 1] + "…"

        if msg != self._last_error_msg:
            self._lbl_error_msg.configure(text=msg)
            self._last_error_msg = msg

    def flash_alert(self) -> None:
        """Briefly flash the card background red to signal a watchdog alert.

        Safe to call multiple times — ignores the call while already flashing.
        Restores the normal background after 800 ms via after().
        """
        if self._is_flashing:
            return
        self._is_flashing = True
        self.widget.configure(fg_color=_CLR_ALERT_FLASH)
        self.widget.after(800, self._restore_background)

    def mark_crashed(self) -> None:
        """Permanently style the card to show a crashed thread.

        Called by DashboardView when WATCHDOG_ALERT identifies this thread.
        Unlike flash_alert(), this styling persists until the next full refresh.
        """
        self.widget.configure(
            fg_color="#250000",
            border_color="#5A1A1A",
        )
        self._lbl_state.configure(
            text="CRASHED",
            fg_color="#3A1A1A",
            text_color="#E74C3C",
        )

    # ─────────────────────────────────────────────
    # INTERNAL
    # ─────────────────────────────────────────────

    def _restore_background(self) -> None:
        """Restore card background after flash_alert() timeout."""
        self._is_flashing = False
        try:
            self.widget.configure(fg_color=_CLR_CARD_BG)
        except Exception:  # noqa: BLE001 — widget may be destroyed
            pass

    def __repr__(self) -> str:
        return (
            f"HealthIndicator("
            f"thread={self._thread_name!r}, "
            f"state={self._last_state})"
        )