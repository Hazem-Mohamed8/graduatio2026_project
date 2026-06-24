"""
ivf_system/gui/main_window.py
==============================
Root CustomTkinter window for the IVF Sperm Selection System GUI.

RESPONSIBILITY
--------------
  1. Own the CTk root window and the Tkinter mainloop().
  2. Construct and compose all views into a tabbed layout.
  3. Drive the single 100 ms refresh tick that polls thread health,
     session state, and the result_queue — keeping the GUI reactive
     without spawning any background threads of its own.
  4. Subscribe to EventBus events and marshal them safely onto the
     Tk main thread before updating any widget.
  5. Handle graceful shutdown: signal the ApplicationManager and wait
     for workers to stop before destroying the window.

THREADING CONTRACT
------------------
  - run() calls mainloop() and must be called from the OS main thread.
  - Every EventBus callback receives events on the PUBLISHER's thread.
    All such callbacks immediately call self._root.after(0, fn) to
    defer the actual widget update to the Tk main thread. The lambda
    captures all data by value at subscription time — no shared mutable
    state is read between the callback and the deferred execution.
  - The _tick() method runs exclusively on the Tk main thread (after()
    guarantees this). It only reads lock-protected snapshots from
    ThreadManager and SessionManager — it never writes to them.

DEPENDENCIES (all injected — none imported at module level)
-----------------------------------------------------------
  event_bus      : EventBus
  thread_manager : ThreadManager
  session_manager: SessionManager
  database       : Database          (read-only)
  result_queue   : TypedQueue[Any]   (AI → GUI; DROP_OLDEST)
  app_manager    : Any               — must expose request_shutdown()
  logger         : logging.Logger
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable, Optional

import customtkinter as ctk

# ── EventTypes (verified against event_types.py) ──────────────────────────
from ivf_system.events.event_types import EventType
from ivf_system.gui.dashboard_view import DashboardView
from ivf_system.gui.history_view import HistoryView
from ivf_system.gui.live_feed_view import LiveFeedView
from ivf_system.gui.session_view import SessionView
from ivf_system.gui.status_bar import StatusBar
from ivf_system.gui.control_panel import ControlPanel

# ── Appearance constants ────────────────────────────────────────────────────
_APP_TITLE       = "IVF Sperm Selection System"
_WINDOW_GEOMETRY = "1280x800"
_TICK_MS         = 100          # 10 Hz GUI refresh
_THEME           = "dark"
_COLOR_THEME     = "blue"
_SHUTDOWN_TIMEOUT_S = 5.0       # seconds to wait for workers before force-close


class MainWindow:
    """Root CustomTkinter window — the only GUI class the ApplicationManager touches.

    All views are owned here and receive injected dependencies — they never
    import or construct dependencies themselves.

    Args:
        event_bus:       Application EventBus for subscribing to system events.
        thread_manager:  For health_snapshot() polling on the tick.
        session_manager: For current_info() polling and lifecycle calls.
        database:        For history_view read queries. Read-only.
        result_queue:    AI-to-GUI queue (TypedQueue). Drained every tick.
        app_manager:     ApplicationManager. Must have .request_shutdown().
        logger:          logging.Logger from get_logger("gui").
    """

    def __init__(
        self,
        *,
        event_bus:       Any,
        thread_manager:  Any,
        session_manager: Any,
        database:        Any,
        result_queue:    Any,
        app_manager:     Any,
        logger:          Optional[Any] = None,
    ) -> None:
        self._bus            = event_bus
        self._thread_manager = thread_manager
        self._session_manager = session_manager
        self._db             = database
        self._result_queue   = result_queue
        self._app_manager    = app_manager
        self._log            = logger

        # Shutdown coordination
        self._shutdown_requested = False
        self._shutdown_lock      = threading.Lock()

        # Build the window
        ctk.set_appearance_mode(_THEME)
        ctk.set_default_color_theme(_COLOR_THEME)

        self._root = ctk.CTk()
        self._root.title(_APP_TITLE)
        self._root.geometry(_WINDOW_GEOMETRY)
        self._root.minsize(1024, 680)

        # Allow the window to expand gracefully
        self._root.grid_rowconfigure(0, weight=1)
        self._root.grid_rowconfigure(1, weight=0)   # status bar
        self._root.grid_columnconfigure(0, weight=1)

        # Build sub-components (order matters — status_bar is built first
        # so views can reference it for status updates)
        self._status_bar = StatusBar(
            parent=self._root,
            session_manager=session_manager,
            logger=logger,
        )

        self._tab_view = ctk.CTkTabview(self._root, corner_radius=6)
        self._tab_view.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 4))

        # Add tabs
        for tab_name in ("Dashboard", "Live Feed", "Session", "Control", "History"):
            self._tab_view.add(tab_name)

        # Construct views and inject into their tabs
        self._dashboard_view = DashboardView(
            parent=self._tab_view.tab("Dashboard"),
            thread_manager=thread_manager,
            session_manager=session_manager,
            logger=logger,
        )
        self._live_feed_view = LiveFeedView(
            parent=self._tab_view.tab("Live Feed"),
            result_queue=result_queue,
            logger=logger,
        )
        self._session_view = SessionView(
            parent=self._tab_view.tab("Session"),
            session_manager=session_manager,
            logger=logger,
        )
        self._control_panel = ControlPanel(
            parent=self._tab_view.tab("Control"),
            app_manager=app_manager,
            session_manager=session_manager,
            event_bus=event_bus,
            logger=logger,
        )
        self._history_view = HistoryView(
            parent=self._tab_view.tab("History"),
            database=database,
            logger=logger,
        )

        # Place status bar below tabs
        self._status_bar.widget.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))

        # Wire window close protocol
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Subscribe to EventBus — every callback marshals to Tk thread
        self._subscribe_to_bus()

        if self._log:
            self._log.info("MainWindow constructed")

    # ─────────────────────────────────────────────
    # PUBLIC ENTRY POINT
    # ─────────────────────────────────────────────

    def run(self) -> None:
        """Start the Tk mainloop.

        MUST be called from the OS main thread.
        Blocks until the window is closed.
        """
        if self._log:
            self._log.info("GUI mainloop starting")

        # Kick off the refresh tick
        self._root.after(_TICK_MS, self._tick)

        # Enter Tkinter event loop — this blocks until destroy() is called
        self._root.mainloop()

        if self._log:
            self._log.info("GUI mainloop exited")

    # ─────────────────────────────────────────────
    # REFRESH TICK  (runs exclusively on Tk thread)
    # ─────────────────────────────────────────────

    def _tick(self) -> None:
        """100 ms GUI refresh cycle.

        Runs on the Tk main thread only (scheduled by after()).
        Reads lock-protected snapshots — never blocks, never waits.
        """
        if self._shutdown_requested:
            return   # Stop rescheduling during shutdown

        try:
            # 1. Poll thread health → update dashboard
            health = self._thread_manager.health_snapshot()
            self._dashboard_view.update_thread_health(health)
            self._status_bar.update_thread_count(
                total=len(health),
                unhealthy=sum(
                    1 for h in health.values()
                    if h.state.name in ("CRASHED", "ERROR")
                ),
            )

            # 2. Poll session state → update session view + status bar
            session_info = self._session_manager.current_info()
            self._session_view.update_session_info(session_info)
            self._status_bar.update_session(
                state=self._session_manager.state.name,
                session_id=session_info.get("session_id"),
                duration_s=session_info.get("duration_s", 0.0),
            )

            # 3. Drain result_queue (non-blocking) — update live feed
            self._drain_result_queue()

        except Exception:  # noqa: BLE001 — tick must never crash the GUI
            if self._log:
                self._log.error(
                    "GUI tick raised an exception",
                    exc_info=True,
                )
        finally:
            # Always reschedule unless we're shutting down
            if not self._shutdown_requested:
                self._root.after(_TICK_MS, self._tick)

    def _drain_result_queue(self) -> None:
        """Non-blocking drain of the AI result queue.

        Drains up to 5 items per tick to avoid starving the Tk event loop
        if the AI thread is producing results faster than 10 Hz.
        """
        for _ in range(5):
            try:
                result = self._result_queue.get_nowait()
                self._live_feed_view.update_result(result)
                self._dashboard_view.update_last_result(result)
            except queue.Empty:
                break
            except Exception:  # noqa: BLE001
                if self._log:
                    self._log.error("Error processing AI result", exc_info=True)
                break

    # ─────────────────────────────────────────────
    # EVENT BUS SUBSCRIPTIONS
    # ─────────────────────────────────────────────

    def _subscribe_to_bus(self) -> None:
        """Register all EventBus subscriptions.

        Only subscribes to EventTypes confirmed to exist in event_types.py.
        Every callback marshals to the Tk thread via after(0, ...).
        """
        if self._bus is None:
            return

        _subs: list[tuple[EventType, Callable]] = [
            # Session lifecycle
            (EventType.SESSION_STARTED,   self._on_session_started),
            (EventType.SESSION_PAUSED,    self._on_session_paused),
            (EventType.SESSION_RESUMED,   self._on_session_resumed),
            (EventType.SESSION_COMPLETED, self._on_session_completed),
            (EventType.SESSION_CANCELLED, self._on_session_cancelled),
            (EventType.SESSION_FAILED,    self._on_session_failed),
            # AI pipeline
            (EventType.PIPELINE_STARTED,  self._on_pipeline_started),
            (EventType.PIPELINE_STOPPED,  self._on_pipeline_stopped),
            (EventType.BEST_SPERM_SELECTED, self._on_best_sperm_selected),
            # Hardware
            (EventType.STAGE_MOVE_COMPLETED,  self._on_stage_move_completed),
            (EventType.STAGE_EMERGENCY_STOP,  self._on_emergency_stop),
            (EventType.LASER_READY,           self._on_laser_ready),
            (EventType.LASER_FIRED,           self._on_laser_fired),
            (EventType.LASER_ERROR,           self._on_laser_error),
            (EventType.HARDWARE_CONNECTED,    self._on_hardware_connected),
            (EventType.HARDWARE_DISCONNECTED, self._on_hardware_disconnected),
            # System
            (EventType.WATCHDOG_ALERT,    self._on_watchdog_alert),
        ]

        for event_type, callback in _subs:
            try:
                self._bus.subscribe(event_type, callback)
            except Exception:  # noqa: BLE001
                if self._log:
                    self._log.error(
                        "Failed to subscribe to event",
                        extra={"event": event_type.name},
                        exc_info=True,
                    )

        if self._log:
            self._log.info(
                "GUI subscribed to EventBus",
                extra={"subscriptions": len(_subs)},
            )

    # ─────────────────────────────────────────────
    # EVENT CALLBACKS  (called on publisher's thread)
    # All marshal to Tk thread via after(0, ...).
    # Capture all values by value in the lambda to
    # avoid late-binding closure bugs.
    # ─────────────────────────────────────────────

    def _on_session_started(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._handle_session_started(d))

    def _on_session_paused(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._handle_session_paused(d))

    def _on_session_resumed(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._handle_session_resumed(d))

    def _on_session_completed(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._handle_session_completed(d))

    def _on_session_cancelled(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._handle_session_cancelled(d))

    def _on_session_failed(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._handle_session_failed(d))

    def _on_pipeline_started(self, event: Any) -> None:
        self._root.after(0, lambda: self._status_bar.set_pipeline_state(True))

    def _on_pipeline_stopped(self, event: Any) -> None:
        self._root.after(0, lambda: self._status_bar.set_pipeline_state(False))

    def _on_best_sperm_selected(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: (
            self._live_feed_view.mark_selected_sperm(d),
            self._dashboard_view.update_best_sperm(d),
        ))

    def _on_stage_move_completed(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._status_bar.update_stage_position(
            x_mm=d.get("x_mm", 0.0),
            y_mm=d.get("y_mm", 0.0),
        ))

    def _on_emergency_stop(self, event: Any) -> None:
        self._root.after(0, self._handle_emergency_stop)

    def _on_laser_ready(self, event: Any) -> None:
        self._root.after(0, lambda: self._control_panel.set_laser_state("READY"))

    def _on_laser_fired(self, event: Any) -> None:
        self._root.after(0, lambda: self._control_panel.set_laser_state("FIRED"))

    def _on_laser_error(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: (
            self._control_panel.set_laser_state("ERROR"),
            self._status_bar.add_alert(f"Laser error: {d.get('error', 'unknown')}"),
        ))

    def _on_hardware_connected(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._status_bar.set_hardware_state(
            device=d.get("device", "unknown"), connected=True,
        ))

    def _on_hardware_disconnected(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: self._status_bar.set_hardware_state(
            device=d.get("device", "unknown"), connected=False,
        ))

    def _on_watchdog_alert(self, event: Any) -> None:
        data = dict(event.data)
        self._root.after(0, lambda d=data: (
            self._dashboard_view.show_watchdog_alert(d),
            self._status_bar.add_alert(
                f"WATCHDOG: {d.get('thread', '?')} — {d.get('reason', '?')}"
            ),
        ))

    # ─────────────────────────────────────────────
    # Tk-thread event handlers
    # (called only after after(0, ...) dispatch)
    # ─────────────────────────────────────────────

    def _handle_session_started(self, data: dict) -> None:
        self._session_view.on_session_started(data)
        self._status_bar.add_alert(
            f"Session started — patient: {data.get('patient_id', '—')}"
        )
        self._tab_view.set("Live Feed")   # switch to live feed on start

    def _handle_session_paused(self, data: dict) -> None:
        self._session_view.on_session_paused(data)
        self._status_bar.add_alert("Session paused")

    def _handle_session_resumed(self, data: dict) -> None:
        self._session_view.on_session_resumed(data)
        self._status_bar.add_alert("Session resumed")

    def _handle_session_completed(self, data: dict) -> None:
        self._session_view.on_session_completed(data)
        self._history_view.refresh()
        self._status_bar.add_alert("Session completed successfully")
        self._tab_view.set("History")

    def _handle_session_cancelled(self, data: dict) -> None:
        self._session_view.on_session_cancelled(data)
        self._status_bar.add_alert(
            f"Session cancelled — {data.get('reason', '')}"
        )

    def _handle_session_failed(self, data: dict) -> None:
        self._session_view.on_session_failed(data)
        reason = data.get("failure_reason", "unknown fault")
        self._status_bar.add_alert(f"SESSION FAILED: {reason}", critical=True)
        self._show_error_dialog(
            title="Session Failed",
            message=f"The session was terminated due to a system fault.\n\n{reason}",
        )

    def _handle_emergency_stop(self) -> None:
        self._control_panel.set_estop_state(True)
        self._status_bar.add_alert("EMERGENCY STOP ACTIVATED", critical=True)
        self._show_error_dialog(
            title="Emergency Stop",
            message="The emergency stop was activated.\n\nAll stage motion has halted.\n"
                    "Please check the system before resuming.",
        )

    # ─────────────────────────────────────────────
    # SHUTDOWN
    # ─────────────────────────────────────────────

    def _on_close(self) -> None:
        """Handle the window close button (WM_DELETE_WINDOW).

        1. Check for an active session — ask for confirmation.
        2. Signal ApplicationManager to shut down workers.
        3. Wait briefly for graceful shutdown.
        4. Destroy the window.
        """
        with self._shutdown_lock:
            if self._shutdown_requested:
                return
            self._shutdown_requested = True

        # Warn if a session is active
        if self._session_manager.is_active:
            confirmed = self._ask_confirm(
                title="Active Session",
                message="A session is currently active.\n\n"
                        "Closing the application will cancel the session.\n\n"
                        "Close anyway?",
            )
            if not confirmed:
                with self._shutdown_lock:
                    self._shutdown_requested = False
                return

        if self._log:
            self._log.info("GUI shutdown requested by user")

        # Publish shutdown to notify all subsystems (event_types.py confirms this exists)
        try:
            if self._bus:
                self._bus.publish(
                    EventType.SHUTDOWN_REQUESTED,
                    data={"source": "gui"},
                    source="gui",
                )
        except Exception:  # noqa: BLE001
            pass

        # Ask ApplicationManager to stop workers
        try:
            if self._app_manager is not None:
                self._app_manager.request_shutdown()
        except Exception:  # noqa: BLE001
            if self._log:
                self._log.error("Error during app_manager.request_shutdown()", exc_info=True)

        # Defer destroy to let the Tk event loop flush pending callbacks
        self._root.after(200, self._root.destroy)

    # ─────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────

    def _show_error_dialog(self, title: str, message: str) -> None:
        """Display a non-blocking modal error dialog."""
        try:
            dialog = ctk.CTkToplevel(self._root)
            dialog.title(title)
            dialog.geometry("480x220")
            dialog.resizable(False, False)
            dialog.grab_set()   # modal

            ctk.CTkLabel(
                dialog,
                text=title,
                font=ctk.CTkFont(size=16, weight="bold"),
                text_color="#FF6B6B",
            ).pack(pady=(20, 8), padx=24)

            ctk.CTkLabel(
                dialog,
                text=message,
                wraplength=440,
                justify="left",
            ).pack(pady=(0, 16), padx=24)

            ctk.CTkButton(
                dialog,
                text="Acknowledge",
                width=120,
                command=dialog.destroy,
            ).pack(pady=(0, 20))

        except Exception:  # noqa: BLE001
            if self._log:
                self._log.error("Could not show error dialog", exc_info=True)

    def _ask_confirm(self, title: str, message: str) -> bool:
        """Synchronous yes/no confirmation dialog. Returns True if confirmed."""
        result: list[bool] = [False]

        dialog = ctk.CTkToplevel(self._root)
        dialog.title(title)
        dialog.geometry("420x200")
        dialog.resizable(False, False)
        dialog.grab_set()

        ctk.CTkLabel(
            dialog,
            text=message,
            wraplength=390,
            justify="left",
        ).pack(pady=(20, 16), padx=20)

        btn_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_frame.pack(pady=(0, 20))

        def _yes() -> None:
            result[0] = True
            dialog.destroy()

        ctk.CTkButton(btn_frame, text="Close Anyway", width=130,
                      fg_color="#C0392B", hover_color="#A93226",
                      command=_yes).pack(side="left", padx=8)
        ctk.CTkButton(btn_frame, text="Keep Session", width=130,
                      command=dialog.destroy).pack(side="left", padx=8)

        # Wait for the dialog to close
        self._root.wait_window(dialog)
        return result[0]

    def __repr__(self) -> str:
        return (
            f"MainWindow("
            f"shutdown={self._shutdown_requested})"
        )