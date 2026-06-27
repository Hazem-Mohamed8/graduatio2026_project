"""
main.py
========
Process entry point for the IVF Sperm Selection System.

RESPONSIBILITY:
  1. Load AppSettings via the config loader.
  2. Construct ApplicationManager (composition root).
  3. Register OS signal handlers for graceful shutdown.
  4. Call app.start() to launch all worker threads.
  5. Call app.gui_thread.run_on_main_thread() — this constructs MainWindow
     and enters Tkinter's mainloop() on the OS main thread. Blocks until
     the operator closes the window or a SIGINT/SIGTERM arrives.
  6. Call app.stop() in the finally block after mainloop exits.

PHASE 15 CHANGE:
  The old placeholder shutdown_event.wait() is replaced by:
      app.gui_thread.run_on_main_thread()

  This is the correct architecture for Tkinter applications:
    - Worker threads start in app.start() and run on daemon threads.
    - The GUI runs on the OS main thread via run_on_main_thread().
    - When the operator closes the window (or SIGINT/SIGTERM fires),
      mainloop() exits, run_on_main_thread() returns, and app.stop()
      cleans up worker threads in the finally block.

SIGNAL HANDLING:
  SIGINT  (Ctrl+C)  → gui_thread.request_stop() → after(0, root.destroy)
  SIGTERM (systemd) → gui_thread.request_stop() → after(0, root.destroy)

  Both signals schedule root.destroy() on the Tk event loop via after(0,...).
  They do NOT call app.stop() directly — stop() runs in the finally block
  after run_on_main_thread() returns, which is the correct sequencing.

RULES:
  - Zero business logic here.
  - If this file grows beyond config loading + start/stop + signals, that
    logic belongs in ApplicationManager or a dedicated module, not here.
"""

from __future__ import annotations

import signal
import sys
from typing import Any

from ivf_system.application import ApplicationManager
from ivf_system.config.loader import ConfigurationError, load_settings
from ivf_system.logging import get_logger


def main() -> int:
    """Entry point. Returns exit code (0 = clean shutdown, 1 = config error)."""
    log = get_logger("main")

    # ── Load configuration ─────────────────────────────────────────────────
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        # Config errors are fatal before logging is fully configured —
        # print directly to stderr so the operator sees the message.
        print(f"[FATAL] Configuration error: {exc}", file=sys.stderr)
        return 1

    # ── Construct application (composition root) ───────────────────────────
    # All subsystems are wired here. Heavy AI asset loading happens during
    # ApplicationManager.__init__() — failures are immediately visible
    # before any thread starts.
    app = ApplicationManager(settings=settings)

    # ── Signal handlers ────────────────────────────────────────────────────
    # Both SIGINT and SIGTERM delegate to gui_thread.request_stop() which
    # schedules root.destroy() via after(0, ...) — the only cross-thread
    # safe Tk call. After mainloop() exits, the finally block runs app.stop().
    #
    # We do NOT call app.stop() inside the signal handler:
    #   (a) Signal handlers must be fast and non-blocking.
    #   (b) app.stop() calls ThreadManager.stop_all() which joins threads —
    #       joining from inside a signal handler can deadlock.
    def _handle_signal(signum: int, _frame: Any) -> None:
        if log:
            log.info(
                "Shutdown signal received",
                extra={"signal": signal.Signals(signum).name},
            )
        # Schedule Tk window destruction on the Tk event loop.
        # After root.destroy(), mainloop() exits, run_on_main_thread()
        # returns, and the finally block below calls app.stop().
        app.gui_thread.request_stop()

    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # ── Start worker threads ───────────────────────────────────────────────
    # Starts CameraThread, AIThread, StageThread, DatabaseThread.
    # GUIThread's adapter .start() is a no-op — GUI starts below.
    app.start()

    # ── Run GUI on OS main thread (BLOCKING) ───────────────────────────────
    try:
        # Constructs MainWindow (late import inside GUIThread._build_main_window)
        # then enters Tkinter's mainloop(). This call blocks until:
        #   (a) The operator closes the window  (MainWindow._on_close)
        #   (b) request_stop() fires root.destroy() via after(0, ...)
        #       triggered by SIGINT, SIGTERM, or ControlPanel shutdown button.
        app.gui_thread.run_on_main_thread()
    finally:
        # mainloop() has exited. Worker threads are still running — stop them.
        # stop_all() calls request_stop() + join() on each thread in
        # ascending stop_priority order (Camera → AI → Stage → Database).
        if log:
            log.info("GUI mainloop exited — stopping worker threads")
        app.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())