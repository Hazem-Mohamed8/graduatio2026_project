"""
ivf_system/events
=================
Publish/subscribe event system for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from event_types or event_bus submodules.

    from ivf_system.events import EventBus, EventType, Event

Boot sequence (application_manager.py only):
    bus = EventBus(logger=get_logger("app"))

Subscription (at boot, before threads start):
    bus.subscribe(EventType.BEST_SPERM_SELECTED, stage_thread.on_sperm_selected)
    bus.subscribe(EventType.BEST_SPERM_SELECTED, gui_thread.on_sperm_selected)
    bus.subscribe(EventType.SHUTDOWN_REQUESTED, camera_thread.on_shutdown)
    bus.subscribe(EventType.SHUTDOWN_REQUESTED, ai_thread.on_shutdown)

Publishing (from any thread, any time):
    bus.publish(
        EventType.BEST_SPERM_SELECTED,
        data={"track_id": 42, "x_mm": 12.3, "y_mm": 8.7},
        source="ai",
    )

Accessing event payload in a subscriber:
    def on_sperm_selected(self, event: Event) -> None:
        track_id = event.get("track_id")
        x_mm     = event.get("x_mm")

Queues vs Events (critical distinction):
    Queues  → bulk data streams, 1 producer : 1 consumer, backpressure
    Events  → lightweight signals, 1 publisher : N subscribers, fire-and-forget

Key enumerations and filters:
    HARDWARE_EVENTS       — events that require hardware to be connected
    HIGH_PRIORITY_EVENTS  — events logged at WARNING level or above
"""

from ivf_system.events.event_types import (
    EventType,
    HARDWARE_EVENTS,
    HIGH_PRIORITY_EVENTS,
)
from ivf_system.events.event_bus import (
    Event,
    EventBus,
    EventCallback,
    BusStats,
)

__all__ = [
    # Event taxonomy
    "EventType",
    "HARDWARE_EVENTS",
    "HIGH_PRIORITY_EVENTS",
    # Bus
    "EventBus",
    "Event",
    "EventCallback",
    "BusStats",
]