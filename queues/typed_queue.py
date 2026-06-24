"""
ivf_system/queues/typed_queue.py
=================================
Generic typed, bounded, thread-safe queue for inter-thread communication.

RESPONSIBILITY:
  Wrap stdlib ``queue.Queue`` with:
    1. Generic type parameter — enforces data contract at the call site.
    2. Configurable drop policy — DROP_OLDEST or BLOCK for full-queue behavior.
    3. Instrumentation — tracks put/get/drop counts for performance monitoring.
    4. Named identity — every queue has a name for structured log output.

RULES:
  - Zero IVF domain knowledge.  Pure infrastructure.
  - Never import from any other ivf_system package (no circular deps).
  - Thread-safe: all state mutations go through stdlib queue locks.
  - TypedQueue[T] is generic but not enforced at runtime (Python erasure).
    The generic annotation exists for static analysis (mypy) only.

USAGE:
    from ivf_system.queues.typed_queue import TypedQueue, DropPolicy

    q: TypedQueue[FrameData] = TypedQueue(
        name="frame_queue",
        maxsize=2,
        drop_policy=DropPolicy.DROP_OLDEST,
    )

    q.put_nowait_or_drop(frame)      # camera thread: never blocks
    frame = q.get(timeout=0.05)      # AI thread: blocks up to 50 ms
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


# ─────────────────────────────────────────────
# DROP POLICY
# ─────────────────────────────────────────────

class DropPolicy(Enum):
    """Behavior when the queue is full and a producer calls put_nowait_or_drop().

    DROP_OLDEST:
        Discard the oldest item in the queue to make room for the newest.
        Use for real-time data streams (frames, AI results) where staleness
        is worse than loss.

    BLOCK:
        Block until space is available or timeout expires, then raise QueueFull.
        Use for command or database queues where every item must be delivered.
    """
    DROP_OLDEST = auto()
    BLOCK       = auto()


# ─────────────────────────────────────────────
# QUEUE STATISTICS  (lock-free reads, lock-protected writes)
# ─────────────────────────────────────────────

@dataclass
class QueueStats:
    """Cumulative counters for a single TypedQueue.

    All writes are atomic integer increments, safe without additional locks
    on CPython (GIL protects integer increments).
    """
    puts:   int = 0   # Total successful put operations
    gets:   int = 0   # Total successful get operations
    drops:  int = 0   # Items discarded due to full queue (DROP_OLDEST policy)
    timeouts: int = 0 # get() calls that timed out with no item available

    def reset(self) -> None:
        """Reset all counters.  Used between sessions; not called in production."""
        self.puts = self.gets = self.drops = self.timeouts = 0

    def as_dict(self) -> dict:
        return {
            "puts": self.puts,
            "gets": self.gets,
            "drops": self.drops,
            "timeouts": self.timeouts,
            "drop_rate": (
                round(self.drops / max(self.puts, 1), 4)
            ),
        }


# ─────────────────────────────────────────────
# TYPED QUEUE
# ─────────────────────────────────────────────

class TypedQueue(Generic[T]):
    """Generic bounded queue with drop policy and instrumentation.

    Type parameter T is enforced by mypy/pyright at static analysis time.
    At runtime, Python erases generics — no isinstance checks are performed.

    Args:
        name:        Human-readable identifier for logging and monitoring.
        maxsize:     Maximum number of items.  Must be >= 1.
        drop_policy: What to do when the queue is full on put.
    """

    def __init__(
        self,
        name: str,
        maxsize: int,
        drop_policy: DropPolicy = DropPolicy.DROP_OLDEST,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"Queue '{name}': maxsize must be >= 1, got {maxsize}")

        self._name        = name
        self._maxsize     = maxsize
        self._drop_policy = drop_policy
        self._q: queue.Queue[T] = queue.Queue(maxsize=maxsize)
        self._stats       = QueueStats()
        self._drop_lock   = threading.Lock()   # Serialises check-then-act for DROP_OLDEST

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._name

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def drop_policy(self) -> DropPolicy:
        return self._drop_policy

    @property
    def stats(self) -> QueueStats:
        return self._stats

    # ── Size queries ──────────────────────────────────────────────────────

    def qsize(self) -> int:
        """Approximate number of items currently in the queue."""
        return self._q.qsize()

    def empty(self) -> bool:
        return self._q.empty()

    def full(self) -> bool:
        return self._q.full()

    # ── Producer API ─────────────────────────────────────────────────────

    def put_nowait_or_drop(self, item: T) -> bool:
        """Put item without blocking.

        DROP_OLDEST policy:
            If full, remove the oldest item first, then put the new one.
            The dropped item is discarded and the drop counter is incremented.
            Uses a lock to make the check-then-evict-then-put atomic.

        BLOCK policy:
            Calls queue.put_nowait().  Raises queue.Full if the queue is full.
            Caller is responsible for catching queue.Full if needed.

        Returns:
            True  — item was placed in the queue.
            False — item was rejected (BLOCK policy, queue full, caller chose
                    not to raise; this path is not used by the built-in BLOCK
                    behavior — BLOCK raises instead).

        Raises:
            queue.Full: Only when drop_policy=BLOCK and the queue is full.
        """
        if self._drop_policy == DropPolicy.DROP_OLDEST:
            with self._drop_lock:
                if self._q.full():
                    try:
                        self._q.get_nowait()   # Evict oldest
                        self._stats.drops += 1
                    except queue.Empty:
                        pass   # Race: queue drained between full() and get_nowait()
                self._q.put_nowait(item)
                self._stats.puts += 1
            return True

        else:  # BLOCK
            self._q.put_nowait(item)   # Raises queue.Full if full
            self._stats.puts += 1
            return True

    def put(self, item: T, timeout: Optional[float] = None) -> None:
        """Blocking put with optional timeout.

        Respects both drop policies:
            DROP_OLDEST — same as put_nowait_or_drop (drop first, never blocks).
            BLOCK       — blocks until space is available or timeout expires.

        Raises:
            queue.Full: BLOCK policy + timeout expired.
        """
        if self._drop_policy == DropPolicy.DROP_OLDEST:
            self.put_nowait_or_drop(item)
        else:
            self._q.put(item, block=True, timeout=timeout)
            self._stats.puts += 1

    # ── Consumer API ─────────────────────────────────────────────────────

    def get(self, timeout: Optional[float] = None) -> T:
        """Block until an item is available or timeout expires.

        Args:
            timeout: Seconds to wait.  None = wait forever.

        Returns:
            The next item from the queue.

        Raises:
            queue.Empty: Timeout expired with no item available.
        """
        try:
            item = self._q.get(block=True, timeout=timeout)
            self._stats.gets += 1
            return item
        except queue.Empty:
            self._stats.timeouts += 1
            raise

    def get_nowait(self) -> T:
        """Non-blocking get.

        Raises:
            queue.Empty: Queue is empty.
        """
        item = self._q.get_nowait()
        self._stats.gets += 1
        return item

    def task_done(self) -> None:
        """Signal that a previously dequeued task is complete.

        Required by join() semantics.  Call after processing each get().
        """
        self._q.task_done()

    def join(self) -> None:
        """Block until all items have been processed (task_done called for each)."""
        self._q.join()

    # ── Drain ─────────────────────────────────────────────────────────────

    def drain(self) -> list[T]:
        """Remove and return all items currently in the queue.

        Non-blocking.  Used at shutdown to flush pending items.
        """
        items: list[T] = []
        while True:
            try:
                items.append(self._q.get_nowait())
            except queue.Empty:
                break
        return items

    # ── Repr ─────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"TypedQueue(name={self._name!r}, "
            f"maxsize={self._maxsize}, "
            f"policy={self._drop_policy.name}, "
            f"size={self.qsize()})"
        )