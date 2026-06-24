"""
ivf_system/queues/registry.py
==============================
Centralized construction and ownership of all inter-thread queues.

RESPONSIBILITY:
  1. Read ``AppSettings.queues`` once at boot.
  2. Construct each named TypedQueue with the correct size and drop policy.
  3. Hand the same queue object references to both producers and consumers.
  4. Provide a typed accessor for each queue so subsystems receive
     ``TypedQueue[FrameData]`` (not a bare TypedQueue) for static analysis.

RULES:
  - QueueRegistry is constructed ONCE by the ApplicationManager.
  - Injected into every thread/subsystem that needs a queue.
  - No subsystem may construct its own queue independently.
  - Queue names are string constants defined here — no magic strings elsewhere.
  - Data types flowing through queues are declared via TYPE COMMENTS ONLY.
    The actual data classes (FrameData, AIResult, etc.) are created in later
    phases.  The registry uses TypedQueue[Any] until those types exist,
    then each accessor is updated to the concrete type — zero other changes.

USAGE:
    # At boot (application_manager.py):
    registry = QueueRegistry(settings)

    # Injection into threads:
    camera_thread = CameraThread(frame_queue=registry.frame_queue)
    ai_thread     = AIThread(
        frame_queue=registry.frame_queue,
        result_queue=registry.result_queue,
        command_queue=registry.command_queue,
        db_queue=registry.db_queue,
    )
    gui_thread    = GUIThread(result_queue=registry.result_queue)
    stage_thread  = StageThread(command_queue=registry.command_queue)
    db_thread     = DBThread(db_queue=registry.db_queue)
"""

from __future__ import annotations

from typing import Any

from ivf_system.queues.typed_queue import DropPolicy, TypedQueue

# ─────────────────────────────────────────────
# QUEUE NAME CONSTANTS
# (single source of truth — no magic strings)
# ─────────────────────────────────────────────

QUEUE_FRAME   = "frame_queue"    # Camera  → AI Thread
QUEUE_RESULT  = "result_queue"   # AI      → GUI Thread
QUEUE_COMMAND = "command_queue"  # AI      → Stage Thread
QUEUE_DB      = "db_queue"       # AI      → DB Thread


# ─────────────────────────────────────────────
# QUEUE REGISTRY
# ─────────────────────────────────────────────

class QueueRegistry:
    """Owns and provides all inter-thread queues for the IVF system.

    Constructed once at boot from AppSettings.  All thread constructors
    receive their queues by injection from this registry.

    Queue ownership:
        frame_queue   : Producer = CameraThread,  Consumer = AIThread
        result_queue  : Producer = AIThread,       Consumer = GUIThread
        command_queue : Producer = AIThread,       Consumer = StageThread
        db_queue      : Producer = AIThread,       Consumer = DBThread

    Drop policies:
        frame_queue   : DROP_OLDEST — stale frames are worthless; always use latest
        result_queue  : DROP_OLDEST — GUI always shows the latest AI result
        command_queue : BLOCK       — move commands must not be silently dropped
        db_queue      : BLOCK       — every DB record must be persisted

    Type annotations use Any until FrameData / AIResult / CommandPacket /
    DBRecord data classes are introduced in Phase 8 / Phase 9.
    """

    def __init__(self, queue_sizes: "QueueSizes") -> None:
        """
        Args:
            queue_sizes:  A duck-typed object with four integer attributes:
                          frame_queue_size, result_queue_size,
                          command_queue_size, db_queue_size.
                          Accepts AppSettings.queues (QueueConfig) directly.
        """
        self._frame_queue: TypedQueue[Any] = TypedQueue(
            name=QUEUE_FRAME,
            maxsize=queue_sizes.frame_queue_size,
            drop_policy=DropPolicy.DROP_OLDEST,
        )
        self._result_queue: TypedQueue[Any] = TypedQueue(
            name=QUEUE_RESULT,
            maxsize=queue_sizes.result_queue_size,
            drop_policy=DropPolicy.DROP_OLDEST,
        )
        self._command_queue: TypedQueue[Any] = TypedQueue(
            name=QUEUE_COMMAND,
            maxsize=queue_sizes.command_queue_size,
            drop_policy=DropPolicy.BLOCK,
        )
        self._db_queue: TypedQueue[Any] = TypedQueue(
            name=QUEUE_DB,
            maxsize=queue_sizes.db_queue_size,
            drop_policy=DropPolicy.BLOCK,
        )

    # ── Typed accessors ───────────────────────────────────────────────────
    # These will be narrowed to concrete types (TypedQueue[FrameData], etc.)
    # in Phase 8 without changing any consumer code.

    @property
    def frame_queue(self) -> TypedQueue[Any]:
        """Camera → AI.  DROP_OLDEST.  Size from config."""
        return self._frame_queue

    @property
    def result_queue(self) -> TypedQueue[Any]:
        """AI → GUI.  DROP_OLDEST.  Size from config."""
        return self._result_queue

    @property
    def command_queue(self) -> TypedQueue[Any]:
        """AI → Stage.  BLOCK.  Size from config."""
        return self._command_queue

    @property
    def db_queue(self) -> TypedQueue[Any]:
        """AI → DB.  BLOCK.  Size from config."""
        return self._db_queue

    # ── Bulk access ───────────────────────────────────────────────────────

    def all_queues(self) -> dict[str, TypedQueue[Any]]:
        """Return all queues keyed by name.  Used by watchdog / monitoring."""
        return {
            QUEUE_FRAME:   self._frame_queue,
            QUEUE_RESULT:  self._result_queue,
            QUEUE_COMMAND: self._command_queue,
            QUEUE_DB:      self._db_queue,
        }

    def stats_snapshot(self) -> dict[str, dict]:
        """Return a stats snapshot of all queues.

        Called by the watchdog thread to emit periodic performance metrics.

        Returns:
            {
                "frame_queue":   {"puts": N, "gets": N, "drops": N, ...},
                "result_queue":  {...},
                "command_queue": {...},
                "db_queue":      {...},
            }
        """
        return {
            name: q.stats.as_dict()
            for name, q in self.all_queues().items()
        }

    def drain_all(self) -> dict[str, list]:
        """Drain every queue and return discarded items by name.

        Called during controlled shutdown to flush in-flight data before
        threads are joined.  Items are discarded — not processed.
        """
        return {
            name: q.drain()
            for name, q in self.all_queues().items()
        }

    def __repr__(self) -> str:
        sizes = ", ".join(
            f"{name}={q.qsize()}/{q.maxsize}"
            for name, q in self.all_queues().items()
        )
        return f"QueueRegistry({sizes})"


# ─────────────────────────────────────────────
# TYPE ALIAS  (for type annotations in other modules)
# ─────────────────────────────────────────────

# Modules that need to annotate a queue parameter can import this:
#   from ivf_system.queues.registry import AnyQueue
AnyQueue = TypedQueue[Any]