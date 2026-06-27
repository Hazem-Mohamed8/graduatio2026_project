"""
ivf_system/gui/gui_thread.py
==============================
GUIThread — Tkinter-safe GUI lifecycle wrapper for the IVF system.

LOCATION: ivf_system/gui/  (NOT ivf_system/threads/)
------------------------------------------------------
GUIThread owns MainWindow construction and the Tkinter mainloop.
It is a GUI lifecycle component, not a domain worker thread.
Placing it in threads/ would also create a circular import:
    threads/ → gui/ (for MainWindow) while gui/ → threads/ (for ThreadHealth).
Placing it in gui/ keeps the dependency arrow one-directional: gui/ → threads/.

WHY THIS CLASS EXISTS
---------------------
Tkinter's mainloop() MUST run on the OS main thread. This is a CPython
constraint — Tk's C internals use thread-local storage in ways that make
cross-thread widget access undefined behavior on Linux (the Jetson target).

BaseThread subclasses run on daemon threads. A GUIThread that called
mainloop() from a daemon thread would silently corrupt Tk state or crash
with cryptic Tcl errors on the Jetson. This is why base_thread.py
already documents:

    "GUIThread is the one exception... Tkinter's mainloop must own
    the OS main thread, so GUIThread does NOT subclass this class."

ARCHITECTURE
------------
GUIThread is NOT a BaseThread subclass. It is a lifecycle wrapper with
two distinct operating modes:

  1.  MAIN THREAD — run_on_main_thread()
        Called by main.py on the OS main thread.
        Constructs MainWindow lazily (late import — see below), then
        blocks in Tkinter's mainloop(). Returns only when the operator
        closes the window or request_stop() is called from another thread.

  2.  CROSS-THREAD SAFE — request_stop()
        Called by ApplicationManager.stop() / signal handlers from any
        thread. Schedules root.destroy() via after(0, ...) — the only
        safe Tkinter call from a non-Tk thread.

THREADMANAGER INTEGRATION
--------------------------
ThreadManager.register() / stop_all() call .name, .health,
.request_stop(), .is_alive(), .start(), and .join() on every registered
object. GUIThread exposes all six via _GUIThreadAdapter without inheriting
BaseThread. ThreadManager.health_snapshot() therefore includes the GUI
as a tracked component alongside all worker threads.

LATE IMPORT RATIONALE
---------------------
_build_main_window() imports MainWindow at call time, not at module level.
customtkinter opens a Tcl/Tk display connection at import time. If
gui_thread.py imported MainWindow at the top, every unit test that imports
ApplicationManager (which imports GUIThread) would fail on headless CI
servers with:
    _tkinter.TclError: no display name and no $DISPLAY environment variable
The late import confines the display connection to run_on_main_thread(),
which is only ever called on the OS main thread with a real display.

CONSTRUCTION ORDER
------------------
GUIThread.__init__() must be called AFTER:
    EventBus, ThreadManager, SessionManager, QueueRegistry, Database.

MainWindow construction is deferred to run_on_main_thread() — ctk.CTk()
must be called on the same thread that will run mainloop().

SHUTDOWN SEQUENCES
------------------
Normal (operator closes window):
    mainloop() exits → run_on_main_thread() returns → main.py → app.stop()

Signal / remote stop:
    SIGINT/SIGTERM → request_stop() → after(0, root.destroy)
    → mainloop() exits → run_on_main_thread() returns → app.stop()

ApplicationManager.request_shutdown() (ControlPanel shutdown button):
    ControlPanel._on_shutdown() → app_manager.request_shutdown()
    → gui_thread.request_stop() → after(0, root.destroy) → mainloop() exits

All three paths are clean. No thread is leaked. No widget is touched from
a non-Tk thread.

DEPENDENCIES (all injected — nothing constructed here)
------------------------------------------------------
  event_bus:       EventBus
  thread_manager:  ThreadManager
  session_manager: SessionManager
  database:        Database (read-only access inside MainWindow → HistoryView)
  result_queue:    TypedQueue[AIResult]  (AI→GUI; drained by MainWindow tick)
  app_manager:     ApplicationManager   (duck-typed; only .request_shutdown())
  logger:          logging.Logger
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from ivf_system.threads.thread_state import ThreadHealth, ThreadState


class GUIThread:
    """Tkinter-safe GUI lifecycle wrapper.

    NOT a BaseThread subclass — see module docstring for why.

    Constructs MainWindow lazily on the OS main thread and blocks in
    Tkinter's mainloop(). Provides cross-thread safe shutdown via
    request_stop(). Exposes a ThreadHealth surface compatible with
    ThreadManager via _GUIThreadAdapter.

    Args:
        event_bus:       Application EventBus.
        thread_manager:  ThreadManager (passed to MainWindow for health polling).
        session_manager: SessionManager (passed to MainWindow).
        database:        Database instance (passed to MainWindow; read-only).
        result_queue:    AI-to-GUI queue (TypedQueue). Drained by MainWindow tick.
        app_manager:     ApplicationManager (duck-typed; only .request_shutdown()
                         is called, from ControlPanel via MainWindow).
        logger:          Optional logging.Logger.
    """

    #: Name reported to ThreadManager, structured logs, and HealthIndicator cards.
    NAME = "GUIThread"

    def __init__(
        self,
        *,
        event_bus:        Any,
        thread_manager:   Any,
        session_manager:  Any,
        database:         Any,
        result_queue:     Any,
        app_manager:      Any,
        logger:           Optional[Any] = None,
    ) -> None:
        self._bus             = event_bus
        self._thread_manager  = thread_manager
        self._session_manager = session_manager
        self._db              = database
        self._result_queue    = result_queue
        self._app_manager     = app_manager
        self._log             = logger

        # ── Internal state (mirrors BaseThread conventions) ───────────────
        # Mutations are always under _state_lock so _GUIThreadAdapter can
        # read .health from any thread without races.
        self._state:          ThreadState     = ThreadState.CREATED
        self._state_lock:     threading.Lock  = threading.Lock()
        self._started_at:     Optional[float] = None
        self._last_heartbeat: Optional[float] = None
        self._error_count:    int             = 0
        self._last_error:     Optional[str]   = None
        self._last_error_at:  Optional[float] = None

        # MainWindow is constructed lazily in run_on_main_thread().
        # NEVER access _main_window from any thread other than the OS main thread.
        self._main_window: Optional[Any] = None

        # Set when mainloop() returns (window closed normally) or when a
        # fatal error occurs during construction / mainloop. Allows join()
        # to block without busy-polling.
        self._done_event: threading.Event = threading.Event()

        if self._log:
            self._log.info(
                "GUIThread constructed — mainloop deferred to OS main thread"
            )

    # ─────────────────────────────────────────────
    # MAIN THREAD ENTRY POINT
    # ─────────────────────────────────────────────

    def run_on_main_thread(self) -> None:
        """Construct MainWindow and enter Tkinter mainloop.

        MUST be called from the OS main thread (enforced by Tkinter, not
        by this method — calling from another thread is undefined behavior).

        Blocks until the window is closed by the operator or request_stop()
        schedules root.destroy() from another thread.

        After this method returns:
            - _done_event is set
            - state is STOPPED or CRASHED
            - main.py can safely call app.stop()

        Never raises — all exceptions are caught and reflected in the
        health surface as CRASHED state with last_error_message populated.
        """
        self._transition(ThreadState.STARTING)
        self._started_at = time.monotonic()

        # ── Construct MainWindow (must happen on OS main thread) ──────────
        try:
            self._build_main_window()
        except Exception as exc:
            self._record_error(exc)
            self._transition(ThreadState.CRASHED)
            if self._log:
                self._log.error(
                    "GUIThread: MainWindow construction failed — GUI will not start",
                    exc_info=True,
                )
            self._done_event.set()
            return

        self._transition(ThreadState.RUNNING)
        # Record one heartbeat to mark "alive" for ThreadManager stall detection.
        self._last_heartbeat = time.monotonic()

        if self._log:
            self._log.info("GUIThread: entering Tkinter mainloop")

        # ── Block in mainloop ─────────────────────────────────────────────
        try:
            # MainWindow.run() calls self._root.mainloop() internally.
            # Blocks until root.destroy() is called — either by the operator
            # closing the window (MainWindow._on_close) or by request_stop()
            # scheduling root.destroy() via after(0, ...).
            self._main_window.run()
        except Exception as exc:
            self._record_error(exc)
            self._transition(ThreadState.CRASHED)
            if self._log:
                self._log.error(
                    "GUIThread: mainloop raised an exception",
                    exc_info=True,
                )
            self._done_event.set()
            return

        # ── mainloop() returned cleanly ───────────────────────────────────
        self._transition(ThreadState.STOPPED)
        self._done_event.set()

        if self._log:
            self._log.info("GUIThread: mainloop exited — GUI is fully down")

    # ─────────────────────────────────────────────
    # CROSS-THREAD SAFE STOP
    # ─────────────────────────────────────────────

    def request_stop(self) -> None:
        """Signal the Tkinter window to close.

        Safe to call from ANY thread. Uses after(0, root.destroy) to
        schedule window destruction on the Tk event loop — the ONLY
        correct way to stop Tkinter from a non-Tk thread. Direct calls
        to root.destroy() from another thread are undefined behavior.

        Idempotent: safe to call multiple times or before the GUI starts.
        """
        with self._state_lock:
            current = self._state

        if current not in (ThreadState.RUNNING, ThreadState.STARTING):
            # Already stopped, crashed, or never started. Nothing to do.
            return

        if self._main_window is None:
            # Started but _build_main_window() hasn't completed yet.
            # Set done so join() doesn't hang indefinitely.
            self._done_event.set()
            return

        try:
            root = getattr(self._main_window, "_root", None)
            if root is not None:
                # after(0, fn) places fn on the Tk event queue to be
                # executed at the next idle moment inside mainloop().
                # This is documented as the correct cross-thread Tk call.
                root.after(0, root.destroy)
                if self._log:
                    self._log.info(
                        "GUIThread: root.destroy() scheduled via after(0, ...)"
                    )
            else:
                if self._log:
                    self._log.warning(
                        "GUIThread: request_stop() — _root not found on MainWindow; "
                        "marking done"
                    )
                self._done_event.set()
        except Exception as exc:
            # Defensive: after() itself can raise if the Tk interpreter has
            # already been destroyed (e.g. operator closed the window at the
            # exact same moment as request_stop() fired).
            if self._log:
                self._log.warning(
                    "GUIThread: request_stop() scheduling failed — marking done",
                    extra={"error": str(exc)},
                )
            self._done_event.set()

    def join(self, timeout: Optional[float] = None) -> None:
        """Block until mainloop has fully exited.

        Uses threading.Event — no busy-polling, no GIL contention.
        Compatible with threading.Thread.join() duck-type contract
        expected by ThreadManager.stop_all().

        Args:
            timeout: Maximum seconds to wait. None = wait forever.
                     ThreadManager passes timeout_per_thread_s (default 2.0).
        """
        self._done_event.wait(timeout=timeout)

    def is_alive(self) -> bool:
        """True if the mainloop is currently running.

        Returns False if the GUI has not yet been started (CREATED state)
        OR if it has finished (STOPPED / CRASHED).
        Returns True only while mainloop() is blocking (RUNNING state).

        Compatible with threading.Thread.is_alive() duck-type contract
        used by ThreadManager.stop_all() to detect threads that did not
        exit within their join timeout.
        """
        return not self._done_event.is_set()

    # ─────────────────────────────────────────────
    # THREADMANAGER-COMPATIBLE HEALTH SURFACE
    # ─────────────────────────────────────────────

    @property
    def name(self) -> str:
        """Thread name. Must match ThreadManager's registration key."""
        return self.NAME

    @property
    def health(self) -> ThreadHealth:
        """Thread-safe ThreadHealth snapshot.

        Consumed by ThreadManager.health_snapshot() every 100ms tick and
        displayed by DashboardView's HealthIndicator cards alongside all
        worker threads.

        iteration_count is always 0 — Tkinter is event-driven, not a
        counted iteration loop. The heartbeat_age_s() / is_stale() methods
        on ThreadHealth still work correctly: last_heartbeat is set once
        when RUNNING is entered, and max_heartbeat_age_s=30.0 is registered
        with ThreadManager so normal GUI idle time never trips stall detection.
        """
        with self._state_lock:
            return ThreadHealth(
                name=self.NAME,
                state=self._state,
                started_at=self._started_at,
                last_heartbeat=self._last_heartbeat,
                iteration_count=0,
                error_count=self._error_count,
                last_error_message=self._last_error,
                last_error_at=self._last_error_at,
            )

    @property
    def state(self) -> ThreadState:
        """Current lifecycle state. Thread-safe read."""
        with self._state_lock:
            return self._state

    # ─────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────

    def _build_main_window(self) -> None:
        """Import and construct MainWindow on the OS main thread.

        Late import rationale:
            customtkinter imports tkinter which opens a Tcl/Tk interpreter
            at import time. If gui_thread.py imported MainWindow at module
            level, every import of gui_thread (transitive through
            ApplicationManager) would open a display connection — crashing
            on headless CI servers with TclError: no display.

            The late import here confines the display connection to the
            moment run_on_main_thread() is called on the OS main thread
            with a real display attached.

        Raises:
            Any exception from ctk.CTk() or MainWindow.__init__() — caller
            (run_on_main_thread) catches and transitions to CRASHED.
        """
        from ivf_system.gui.main_window import MainWindow  # noqa: PLC0415

        self._main_window = MainWindow(
            event_bus=self._bus,
            thread_manager=self._thread_manager,
            session_manager=self._session_manager,
            database=self._db,
            result_queue=self._result_queue,
            app_manager=self._app_manager,
            logger=self._log,
        )

        if self._log:
            self._log.info(
                "GUIThread: MainWindow constructed on OS main thread"
            )

    def _transition(self, new_state: ThreadState) -> None:
        """Update internal state under the lock. Unconditional — no state
        machine enforcement. GUIThread follows one linear path and is never
        recovered or restarted, so enforcement adds complexity with no
        safety benefit.
        """
        with self._state_lock:
            old_state = self._state
            self._state = new_state

        if self._log:
            self._log.debug(
                "GUIThread state transition",
                extra={"from": old_state.name, "to": new_state.name},
            )

    def _record_error(self, exc: Exception) -> None:
        """Record an exception in the health surface, thread-safely."""
        with self._state_lock:
            self._error_count += 1
            self._last_error = str(exc)
            self._last_error_at = time.monotonic()

    def __repr__(self) -> str:
        with self._state_lock:
            state_name = self._state.name
        return f"GUIThread(state={state_name})"


# ─────────────────────────────────────────────
# THREADMANAGER ADAPTER
# ─────────────────────────────────────────────

class _GUIThreadAdapter:
    """Thin adapter presenting GUIThread to ThreadManager as a BaseThread.

    ThreadManager.register() accepts any object satisfying this protocol:
        .name            → str
        .health          → ThreadHealth
        .request_stop()  → None
        .is_alive()      → bool
        .start()         → None
        .join(timeout)   → None

    This adapter satisfies all six without GUIThread inheriting BaseThread.
    Instantiated by ApplicationManager.start() and passed directly to
    ThreadManager.register().

    .start() is intentionally a no-op: GUIThread starts via
    run_on_main_thread() which is called by main.py AFTER
    ThreadManager.start_all() returns. ThreadManager.start_all() calls
    .start() on every registered object — this no-op lets it do so without
    breaking the uniform call pattern.

    Args:
        gui_thread: The GUIThread instance to adapt.
    """

    def __init__(self, gui_thread: GUIThread) -> None:
        self._gui = gui_thread

    # ── Protocol surface ──────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._gui.name

    @property
    def health(self) -> ThreadHealth:
        return self._gui.health

    def request_stop(self) -> None:
        self._gui.request_stop()

    def is_alive(self) -> bool:
        return self._gui.is_alive()

    def start(self) -> None:
        """No-op. GUIThread starts via run_on_main_thread() in main.py.

        ThreadManager.start_all() calls .start() uniformly on every
        registered object. This no-op satisfies that call without
        spawning a thread or touching Tkinter from the wrong thread.
        """

    def join(self, timeout: Optional[float] = None) -> None:
        self._gui.join(timeout=timeout)

    def __repr__(self) -> str:
        return f"_GUIThreadAdapter(gui={self._gui!r})"