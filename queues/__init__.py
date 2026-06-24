"""
ivf_system/queues
=================
Inter-thread communication queues for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import from typed_queue or registry submodules directly.

    from ivf_system.queues import QueueRegistry, TypedQueue, DropPolicy

Boot sequence (application_manager.py only):
    registry = QueueRegistry(settings.queues)

Thread injection pattern:
    camera_thread = CameraThread(frame_queue=registry.frame_queue)
    ai_thread     = AIThread(
        frame_queue=registry.frame_queue,
        result_queue=registry.result_queue,
        command_queue=registry.command_queue,
        db_queue=registry.db_queue,
    )

Queue map:
    frame_queue   (size=2,   DROP_OLDEST)  Camera   → AI
    result_queue  (size=2,   DROP_OLDEST)  AI       → GUI
    command_queue (size=5,   BLOCK)        AI       → Stage
    db_queue      (size=100, BLOCK)        AI       → Database

Queue name constants:
    QUEUE_FRAME, QUEUE_RESULT, QUEUE_COMMAND, QUEUE_DB
"""

from ivf_system.queues.typed_queue import DropPolicy, TypedQueue, QueueStats
from ivf_system.queues.registry import (
    AnyQueue,
    QueueRegistry,
    QUEUE_FRAME,
    QUEUE_RESULT,
    QUEUE_COMMAND,
    QUEUE_DB,
)

__all__ = [
    # Core queue class
    "TypedQueue",
    "DropPolicy",
    "QueueStats",
    # Registry
    "QueueRegistry",
    "AnyQueue",
    # Name constants
    "QUEUE_FRAME",
    "QUEUE_RESULT",
    "QUEUE_COMMAND",
    "QUEUE_DB",
]