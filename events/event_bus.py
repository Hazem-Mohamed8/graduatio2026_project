"""
ivf_system/events/event_bus.py
================================
Thread-safe publish/subscribe event bus for the IVF system.

RESPONSIBILITY:
  1. Allow any subsystem to subscribe a callback to any EventType.
  2. Allow any subsystem to publish an EventType (with optional small payload).
  3. Deliver published events synchronously to all registered subscribers.
  4. Never block the publisher for longer than the slowest subscriber call.
  5. Log every published event at DEBUG level; HIGH_PRIORITY_EVENTS at WARNING.

RULES:
  - Zero IVF domain knowledge.  Pure infrastructure.
  - Callbacks are called on the PUBLISHER'S thread.
    Subscribers that need async processing must enqueue work themselves.
  - Subscriber list is copied before dispatch (copy-on-read).
    The lock is NOT held while calling subscribers — eliminates deadlock risk.
  - subscribe() / unsubscribe() are expected to be called at boot only,
    before threads start.  They are still thread-safe for late registration.
  - EventBus is injected by ApplicationManager.  Never constructed globally.
  - A single EventBus instance is shared across the entire application.

USAGE:
    # Boot:
    bus = EventBus(logger=get_logger("app"))

    # Subscribe:
    bus.subscribe(EventType.BEST_SPERM_SELECTED, stage_thread.on_sperm_selected)
    bus.subscribe(EventType.BEST_SPERM_SELECTED, gui_thread.on_sperm_selected)

    # Publish (from AI thread):
    bus.publish(EventType.BEST_SPERM_SELECTED, data={"track_id": 42, "x_mm": 12.3, "y_mm": 8.7})

    # Unsubscribe (at shutdown):
    bus.unsubscribe(EventType.BEST_SPERM_SELECTED, stage_thread.on_sperm_selected)
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ivf_system.events.event_types import (
    EventType,
    HIGH_PRIORITY_EVENTS,
)


# ─────────────────────────────────────────────
# TYPES
# ─────────────────────────────────────────────

#: Signature for all event subscriber callbacks.
#: ``event_type`` is always the EventType that was published.
#: ``data`` is the optional payload dict passed by the publisher.
EventCallback = Callable[["Event"], None]


# ─────────────────────────────────────────────
# EVENT  (the published message object)
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class Event:
    """Immutable event object passed to every subscriber callback.

    Fields:
        event_type:   The signal that was fired.
        data:         Optional small payload dict.  Never use for bulk data.
        published_at: Monotonic timestamp (seconds) when publish() was called.
        source:       Optional string identifying the publishing subsystem.
    """
    event_type:   EventType
    data:         Dict[str, Any]        = field(default_factory=dict)
    published_at: float                 = field(default_factory=time.monotonic)
    source:       Optional[str]         = None

    def get(self, key: str, default: Any = None) -> Any:
        """Convenience accessor for payload fields."""
        return self.data.get(key, default)


# ─────────────────────────────────────────────
# BUS STATISTICS
# ─────────────────────────────────────────────

@dataclass
class BusStats:
    """Cumulative event bus metrics."""
    published:    int = 0
    delivered:    int = 0   # sum of (events × subscribers per event)
    errors:       int = 0   # subscriber callbacks that raised exceptions

    def as_dict(self) -> dict:
        return {
            "published": self.published,
            "delivered": self.delivered,
            "errors":    self.errors,
        }


# ─────────────────────────────────────────────
# EVENT BUS
# ─────────────────────────────────────────────

class EventBus:
    """Thread-safe publish/subscribe event bus.

    One instance is shared across the entire application.
    Injected into every subsystem that needs to publish or subscribe.

    Thread safety model:
        - ``_lock`` protects mutations to ``_subscribers`` (subscribe/unsubscribe).
        - publish() snapshots the subscriber list while holding the lock,
          then releases the lock before calling any callback.
          This means callbacks can safely call subscribe()/unsubscribe()
          without deadlocking.

    Args:
        logger:  A ``logging.Logger`` instance.  If None, no logging occurs.
                 Pass ``get_logger("app")`` from the logging factory.
    """

    def __init__(self, logger: Optional[Any] = None) -> None:
        # {EventType: [callback, ...]}
        self._subscribers: Dict[EventType, List[EventCallback]] = defaultdict(list)
        self._lock = threading.Lock()
        self._stats = BusStats()
        self._log = logger

    # ── Subscription management ───────────────────────────────────────────

    def subscribe(self, event_type: EventType, callback: EventCallback) -> None:
        """Register a callback for an event type.

        Idempotent: subscribing the same callback twice for the same event
        results in it being called twice on publish.  Callers are responsible
        for not double-subscribing.

        Args:
            event_type: The event to listen for.
            callback:   Callable that accepts a single ``Event`` argument.

        Raises:
            TypeError: If callback is not callable.
        """
        if not callable(callback):
            raise TypeError(
                f"EventBus.subscribe: callback must be callable, got {type(callback)}"
            )
        with self._lock:
            self._subscribers[event_type].append(callback)

        if self._log:
            self._log.debug(
                "Event subscriber registered",
                extra={
                    "event_type": event_type.name,
                    "callback": getattr(callback, "__qualname__", repr(callback)),
                    "total_subscribers": len(self._subscribers[event_type]),
                },
            )

    def unsubscribe(self, event_type: EventType, callback: EventCallback) -> bool:
        """Remove a previously registered callback.

        Args:
            event_type: The event type to unsubscribe from.
            callback:   The exact callback object that was passed to subscribe().

        Returns:
            True if the callback was found and removed; False if not found.
        """
        with self._lock:
            listeners = self._subscribers.get(event_type, [])
            try:
                listeners.remove(callback)
                return True
            except ValueError:
                return False

    def unsubscribe_all(self, event_type: Optional[EventType] = None) -> None:
        """Remove all subscribers for a given event type, or ALL subscribers.

        Args:
            event_type: If given, clears only that event's subscribers.
                        If None, clears the entire registry (used in tests).
        """
        with self._lock:
            if event_type is None:
                self._subscribers.clear()
            else:
                self._subscribers.pop(event_type, None)

    def subscriber_count(self, event_type: EventType) -> int:
        """Return number of registered subscribers for an event type."""
        with self._lock:
            return len(self._subscribers.get(event_type, []))

    # ── Publishing ────────────────────────────────────────────────────────

    def publish(
        self,
        event_type: EventType,
        data: Optional[Dict[str, Any]] = None,
        source: Optional[str] = None,
    ) -> int:
        """Publish an event to all registered subscribers.

        Subscribers are called synchronously on the caller's thread, in
        registration order.  Exceptions in a subscriber are caught, logged,
        and do NOT prevent other subscribers from being called.

        Args:
            event_type: The signal to fire.
            data:       Optional small payload dict (IDs, flags, scalars).
                        Never pass frame buffers or large arrays here.
            source:     Optional name of the publishing subsystem (for logging).

        Returns:
            Number of subscribers that were successfully called.
        """
        event = Event(
            event_type=event_type,
            data=data or {},
            published_at=time.monotonic(),
            source=source,
        )

        # ── Snapshot subscriber list (lock held briefly) ──────────────────
        with self._lock:
            listeners = list(self._subscribers.get(event_type, []))

        self._stats.published += 1

        # ── Log the event ─────────────────────────────────────────────────
        if self._log:
            log_fn = (
                self._log.warning
                if event_type in HIGH_PRIORITY_EVENTS
                else self._log.debug
            )
            log_fn(
                f"Event published: {event_type.name}",
                extra={
                    "event_type": event_type.name,
                    "source": source or "unknown",
                    "subscribers": len(listeners),
                    "data": data or {},
                },
            )

        # ── Dispatch (lock NOT held — no deadlock risk) ────────────────────
        delivered = 0
        for callback in listeners:
            try:
                callback(event)
                delivered += 1
                self._stats.delivered += 1
            except Exception as exc:  # noqa: BLE001
                self._stats.errors += 1
                if self._log:
                    self._log.error(
                        f"Event subscriber raised exception",
                        extra={
                            "event_type": event_type.name,
                            "callback": getattr(callback, "__qualname__", repr(callback)),
                            "error": str(exc),
                        },
                        exc_info=True,
                    )
                # Continue dispatching to remaining subscribers

        return delivered

    # ── Monitoring ────────────────────────────────────────────────────────

    @property
    def stats(self) -> BusStats:
        return self._stats

    def stats_snapshot(self) -> dict:
        """Return bus statistics for watchdog / monitoring."""
        snapshot = self._stats.as_dict()
        with self._lock:
            snapshot["registered_event_types"] = len(self._subscribers)
            snapshot["total_subscribers"] = sum(
                len(v) for v in self._subscribers.values()
            )
        return snapshot

    def registered_events(self) -> List[EventType]:
        """Return list of event types that have at least one subscriber."""
        with self._lock:
            return [et for et, cbs in self._subscribers.items() if cbs]

    def __repr__(self) -> str:
        with self._lock:
            n_types = len(self._subscribers)
            n_subs  = sum(len(v) for v in self._subscribers.values())
        return f"EventBus(event_types={n_types}, subscribers={n_subs})"