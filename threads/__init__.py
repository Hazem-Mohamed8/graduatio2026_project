"""
ivf_system/threads
==================
Thread lifecycle infrastructure for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from base_thread, thread_manager, or thread_state.

    from ivf_system.threads import (
        BaseThread,
        ThreadManager,
        ThreadState,
        ThreadHealth,
        ThreadStateError,
        ThreadManagerError,
        ACTIVE_STATES,
        TERMINAL_STATES,
    )

Package responsibilities
------------------------
This package provides infrastructure only — it has zero knowledge of
cameras, AI models, serial ports, or any IVF domain concept.  It answers
exactly one question: "how do managed threads start, run, report health,
and stop in a disciplined way?"

Concrete thread subclasses (CameraThread, AIThread, UARTThread,
DatabaseThread) live in their own packages and inherit BaseThread from
here.  They are NOT exported from this package — each will export from its
own __init__ when it is built.

Thread map (for reference — built in later phases):
    CameraThread   → ivf_system.camera_thread    (Phase 9)
    AIThread       → ivf_system.ai_thread        (Phase 10)
    UARTThread     → ivf_system.uart_thread      (Phase 13)
    DatabaseThread → ivf_system.database_thread  (Phase 12)

GUI is NOT a BaseThread subclass.
    The CustomTkinter mainloop must own the OS main thread.
    A GUIThreadAdapter will expose the same ThreadHealth surface
    (Phase 15) so ThreadManager can track it uniformly without
    requiring Tkinter to run on a daemon thread.

Boot sequence (ApplicationManager only):
    manager = ThreadManager(logger=get_logger("app"), event_bus=bus)
    manager.register(camera_thread,   start_priority=10)
    manager.register(ai_thread,       start_priority=20)
    manager.register(uart_thread,     start_priority=30)
    manager.register(database_thread, start_priority=40)
    manager.start_all()
    ...
    stuck = manager.stop_all(timeout_per_thread_s=2.0)

Subclass contract:
    class CameraThread(BaseThread):
        def on_setup(self) -> None:
            self._camera.connect()

        def on_iteration(self) -> None:
            frame = self._camera.read_frame()
            self._frame_queue.put_nowait_or_drop(frame)

        def on_teardown(self) -> None:
            self._camera.disconnect()

State machine (enforced by BaseThread on every transition):
    CREATED → STARTING → RUNNING → STOPPING → STOPPED
    STARTING → CRASHED              (on_setup raised)
    RUNNING  → ERROR                (recoverable iteration failure)
    ERROR    → RUNNING              (self-healing on next success)
    RUNNING / ERROR → CRASHED       (consecutive error threshold exceeded)

Exception vocabulary:
    ThreadStateError    — illegal state transition attempted (bug in subclass)
    ThreadManagerError  — registry misuse (double-register, start-after-start)

Health monitoring (polled by GUI refresh tick, Phase 15):
    snapshot = manager.health_snapshot()   # Dict[str, ThreadHealth]
    stalled  = manager.check_for_stalled() # List[str] of thread names
"""

from ivf_system.threads.base_thread import BaseThread
from ivf_system.threads.thread_manager import ThreadManager, ThreadManagerError
from ivf_system.threads.thread_state import (
    ACTIVE_STATES,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    ThreadHealth,
    ThreadState,
    ThreadStateError,
)

__all__ = [
    # Core ABC — subclass this to build any managed thread
    "BaseThread",
    # Orchestrator — one instance per application, owned by ApplicationManager
    "ThreadManager",
    # State machine types
    "ThreadState",
    "ThreadHealth",
    "ALLOWED_TRANSITIONS",
    "ACTIVE_STATES",
    "TERMINAL_STATES",
    # Exceptions — catch these in the application layer
    "ThreadStateError",
    "ThreadManagerError",
]