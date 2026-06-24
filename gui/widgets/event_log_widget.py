"""
ivf_system/gui/widgets/event_log_widget.py
============================================
Scrollable system event log widget for the IVF system GUI.

RESPONSIBILITY
--------------
  Display a timestamped, colour-coded, scrollable log of system events
  received from the EventBus. Designed to be embedded in any view that
  needs a live event stream — currently used in the Dashboard tab and
  optionally in the Control panel.

  The widget subscribes to a configurable set of EventTypes at
  construction time. All subscriptions are registered via the injected
  EventBus. All callbacks marshal to the Tk main thread via after(0, ...)
  — the widget never modifies any Tk widget from a non-Tk thread.

SUBSCRIPTION PATTERN
--------------------
  EventBus callbacks are called on the PUBLISHER'S thread, which may be
  any worker thread (AIThread, DatabaseThread, etc.). The only safe
  action inside a callback is:

    self._root.after(0, lambda d=captured_data: self._append_entry(d))

  The lambda captures all data by value (d=captured_data) to prevent
  late-binding closure bugs when the callback fires.

  The widget stores a reference to the Tk root window (obtained via
  winfo_toplevel() at construction time) for the after() call.

VERIFIED EventTypes USED (all confirmed in event_types.py):
  SESSION_STARTED, SESSION_PAUSED, SESSION_RESUMED,
  SESSION_COMPLETED, SESSION_CANCELLED, SESSION_FAILED,
  PIPELINE_STARTED, PIPELINE_STOPPED, PIPELINE_ERROR,
  FRAME_PROCESSED, TRACK_LOST, BEST_SPERM_SELECTED,
  CANDIDATE_SCORED, STAGE_MOVE_REQUESTED, STAGE_MOVE_COMPLETED,
  STAGE_MOVE_FAILED, STAGE_HOMED, STAGE_EMERGENCY_STOP,
  LASER_FIRED, LASER_ERROR, DB_WRITE_COMPLETED, DB_ERROR,
  WATCHDOG_ALERT, HARDWARE_CONNECTED, HARDWARE_DISCONNECTED,
  SHUTDOWN_REQUESTED

THREADING CONTRACT
------------------
  _append_entry() is ALWAYS called via after(0, ...) — Tk main thread only.
  subscribe() and unsubscribe() are called at construction/destruction,
  which happens on the Tk main thread.
  No locking required within this class.

USAGE
-----
  # Minimal (subscribes to all default events):
  log = EventLogWidget(
      parent=frame,
      event_bus=bus,
      root=root_window,
  )
  log.widget.pack(fill="both", expand=True)

  # Custom subscription set:
  log = EventLogWidget(
      parent=frame,
      event_bus=bus,
      root=root_window,
      event_types=[EventType.WATCHDOG_ALERT, EventType.SESSION_FAILED],
  )

  # Manual cleanup at shutdown:
  log.unsubscribe_all()
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import customtkinter as ctk

from ivf_system.events.event_types import EventType

# ── Colour palette ─────────────────────────────────────────────────────────
_CLR_BG          = "#12121E"
_CLR_PANEL       = "#1A1A2E"
_CLR_BORDER      = "#2E2E4E"
_CLR_TEXT_DIM    = "#7A7A9A"
_CLR_TIMESTAMP   = "#4A4A6A"    # muted purple-grey for timestamps
_CLR_SOURCE      = "#5BB3F0"    # blue for source labels

# Event category → text colour
_EVENT_COLORS: Dict[str, str] = {
    # Session lifecycle — greens/ambers/reds
    "SESSION_STARTED":   "#27AE60",
    "SESSION_PAUSED":    "#F39C12",
    "SESSION_RESUMED":   "#2ECC71",
    "SESSION_COMPLETED": "#27AE60",
    "SESSION_CANCELLED": "#95A5A6",
    "SESSION_FAILED":    "#E74C3C",
    # Pipeline
    "PIPELINE_STARTED":  "#3498DB",
    "PIPELINE_STOPPED":  "#7F8C8D",
    "PIPELINE_ERROR":    "#E74C3C",
    "FRAME_PROCESSED":   "#2C3E50",    # very dim — high frequency
    # AI detection/selection
    "TRACK_LOST":        "#7F8C8D",
    "CANDIDATE_SCORED":  "#5BB3F0",
    "BEST_SPERM_SELECTED": "#00E5C0",
    # Stage
    "STAGE_MOVE_REQUESTED":  "#3498DB",
    "STAGE_MOVE_COMPLETED":  "#27AE60",
    "STAGE_MOVE_FAILED":     "#E74C3C",
    "STAGE_HOMED":           "#2ECC71",
    "STAGE_EMERGENCY_STOP":  "#FF2D55",
    # Laser
    "LASER_FIRED":       "#F39C12",
    "LASER_ERROR":       "#E74C3C",
    # Database
    "DB_WRITE_COMPLETED": "#5D6D7E",
    "DB_ERROR":           "#E74C3C",
    # System
    "WATCHDOG_ALERT":         "#FF2D55",
    "HARDWARE_CONNECTED":     "#27AE60",
    "HARDWARE_DISCONNECTED":  "#E74C3C",
    "SHUTDOWN_REQUESTED":     "#F39C12",
}

# Default colour for any event not in the map above
_DEFAULT_EVENT_COLOR = "#8A8A9A"

# Maximum log entries kept in memory and displayed
_MAX_LOG_ENTRIES = 200

# High-frequency events filtered by default to avoid flooding the log
# (FRAME_PROCESSED fires at 20-40 Hz)
_HIGH_FREQ_EVENTS: frozenset[EventType] = frozenset({
    EventType.FRAME_PROCESSED,
    EventType.CANDIDATE_SCORED,
})

# Default event set to subscribe to (excludes high-frequency unless opted in)
_DEFAULT_SUBSCRIPTIONS: List[EventType] = [
    EventType.SESSION_STARTED,
    EventType.SESSION_PAUSED,
    EventType.SESSION_RESUMED,
    EventType.SESSION_COMPLETED,
    EventType.SESSION_CANCELLED,
    EventType.SESSION_FAILED,
    EventType.PIPELINE_STARTED,
    EventType.PIPELINE_STOPPED,
    EventType.PIPELINE_ERROR,
    EventType.TRACK_LOST,
    EventType.BEST_SPERM_SELECTED,
    EventType.STAGE_MOVE_REQUESTED,
    EventType.STAGE_MOVE_COMPLETED,
    EventType.STAGE_MOVE_FAILED,
    EventType.STAGE_HOMED,
    EventType.STAGE_EMERGENCY_STOP,
    EventType.LASER_FIRED,
    EventType.LASER_ERROR,
    EventType.DB_WRITE_COMPLETED,
    EventType.DB_ERROR,
    EventType.WATCHDOG_ALERT,
    EventType.HARDWARE_CONNECTED,
    EventType.HARDWARE_DISCONNECTED,
    EventType.SHUTDOWN_REQUESTED,
]


class EventLogWidget:
    """Scrollable, colour-coded system event log.

    Subscribes to EventBus at construction. All callbacks marshal to the
    Tk thread before any widget mutation. Unsubscribes on explicit
    unsubscribe_all() call (e.g. during shutdown).

    Args:
        parent:       Parent CTkFrame that will contain this widget.
        event_bus:    Application EventBus. May be None (unit-test path).
        root:         The Tk root window (CTk). Required for after() calls.
                      Pass the result of any_widget.winfo_toplevel().
        event_types:  List of EventTypes to subscribe to. Defaults to
                      _DEFAULT_SUBSCRIPTIONS if None.
        show_header:  If True, renders a "System Event Log" section header.
        max_entries:  Override the default 200-entry cap.
        logger:       Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        event_bus: Any,
        root: Any,
        event_types: Optional[List[EventType]] = None,
        show_header: bool = True,
        max_entries: int = _MAX_LOG_ENTRIES,
        logger: Optional[Any] = None,
    ) -> None:
        self._bus         = event_bus
        self._root        = root
        self._log         = logger
        self._max_entries = max_entries
        self._show_header = show_header

        # Monotonic reference for relative timestamps
        self._start_time = time.monotonic()

        # Entry storage: list of _LogEntry (newest at end)
        self._entries: List[_LogEntry] = []

        # Widget label cache (parallel to _entries for destruction)
        self._entry_labels: List[ctk.CTkLabel] = []

        # Registered callbacks: event_type → callback fn
        # Kept so we can unsubscribe exactly what we subscribed
        self._subscriptions: Dict[EventType, Callable] = {}

        # Pause state — operator can freeze scrolling without missing events
        self._paused = False

        # Build the widget tree
        self.widget = self._build(parent)

        # Subscribe to EventBus
        subscriptions = event_types if event_types is not None else _DEFAULT_SUBSCRIPTIONS
        self._subscribe(subscriptions)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> ctk.CTkFrame:
        """Build and return the root frame of this widget."""
        root_frame = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        root_frame.rowconfigure(2, weight=1)
        root_frame.columnconfigure(0, weight=1)

        if self._show_header:
            # Section header
            ctk.CTkLabel(
                root_frame,
                text="System Event Log",
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color="#A0A0C0",
                anchor="w",
            ).grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 2))

            ctk.CTkFrame(
                root_frame, height=1, fg_color=_CLR_BORDER
            ).grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))

        # Toolbar row: entry count + pause + clear
        toolbar = ctk.CTkFrame(root_frame, fg_color="transparent")
        toolbar.grid(
            row=0 if not self._show_header else 2,
            column=0,
            sticky="ew",
            padx=8,
            pady=(0, 4),
        )
        toolbar.columnconfigure(0, weight=1)

        self._lbl_count = ctk.CTkLabel(
            toolbar,
            text="0 events",
            font=ctk.CTkFont(size=9),
            text_color=_CLR_TEXT_DIM,
            anchor="w",
        )
        self._lbl_count.grid(row=0, column=0, sticky="w")

        self._btn_pause = ctk.CTkButton(
            toolbar,
            text="⏸ Pause",
            width=70,
            height=22,
            font=ctk.CTkFont(size=10),
            fg_color="#1A3A6B",
            hover_color="#142D5C",
            command=self._toggle_pause,
        )
        self._btn_pause.grid(row=0, column=1, padx=(4, 2))

        ctk.CTkButton(
            toolbar,
            text="✕ Clear",
            width=64,
            height=22,
            font=ctk.CTkFont(size=10),
            fg_color="#2A1A1A",
            hover_color="#3A2020",
            command=self.clear,
        ).grid(row=0, column=2)

        # Scrollable log area
        log_row = 1 if not self._show_header else 3
        root_frame.rowconfigure(log_row, weight=1)

        self._scroll_frame = ctk.CTkScrollableFrame(
            root_frame,
            fg_color="transparent",
            scrollbar_button_color="#2E2E4E",
        )
        self._scroll_frame.grid(
            row=log_row, column=0,
            sticky="nsew", padx=6, pady=(0, 6),
        )

        # Empty-state label
        self._lbl_empty = ctk.CTkLabel(
            self._scroll_frame,
            text="No events yet.",
            font=ctk.CTkFont(size=11),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_empty.pack(pady=16)

        return root_frame

    # ─────────────────────────────────────────────
    # EVENTBUS SUBSCRIPTION
    # ─────────────────────────────────────────────

    def _subscribe(self, event_types: List[EventType]) -> None:
        """Register one callback per EventType.

        Each callback is a distinct bound method (one per event type) so
        we can unsubscribe exactly by reference later.
        """
        if self._bus is None:
            return

        for et in event_types:
            # Create a closure capturing `et` by value
            callback = self._make_callback(et)
            try:
                self._bus.subscribe(et, callback)
                self._subscriptions[et] = callback
            except Exception as exc:  # noqa: BLE001
                if self._log:
                    self._log.error(
                        "EventLogWidget: subscribe failed",
                        extra={"event": et.name, "error": str(exc)},
                    )

    def _make_callback(self, event_type: EventType) -> Callable:
        """Return a unique callback closure for the given EventType.

        The closure captures event_type by value (et=event_type) to avoid
        the classic late-binding closure bug in Python loops.
        """
        def _callback(event: Any, _et: EventType = event_type) -> None:
            # Called on the PUBLISHER'S thread — must not touch widgets.
            # Capture all data here; after() will execute on Tk thread.
            entry = _LogEntry(
                event_type=_et,
                elapsed_s=time.monotonic() - self._start_time,
                source=event.source or "unknown",
                summary=_summarise(event),
            )
            # Marshal to Tk main thread — value captured by entry=entry
            self._root.after(0, lambda e=entry: self._append_entry(e))

        return _callback

    def unsubscribe_all(self) -> None:
        """Unsubscribe all registered callbacks from the EventBus.

        Call during application shutdown to prevent callbacks firing after
        the widget is destroyed.
        """
        if self._bus is None:
            return
        for et, callback in self._subscriptions.items():
            try:
                self._bus.unsubscribe(et, callback)
            except Exception:  # noqa: BLE001
                pass
        self._subscriptions.clear()

    # ─────────────────────────────────────────────
    # LOG ENTRY APPEND  (Tk main thread only)
    # ─────────────────────────────────────────────

    def _append_entry(self, entry: "_LogEntry") -> None:
        """Add one log entry to the display.

        Called exclusively via after(0, ...) — guaranteed Tk main thread.
        If paused, the entry is stored but not rendered until unpaused.
        """
        self._entries.append(entry)

        # Evict oldest if at capacity (memory bound)
        if len(self._entries) > self._max_entries:
            evicted = self._entries.pop(0)
            # Remove the corresponding label if it exists
            if self._entry_labels:
                oldest_lbl = self._entry_labels.pop(0)
                try:
                    oldest_lbl.destroy()
                except Exception:  # noqa: BLE001
                    pass

        self._update_count_label()

        if self._paused:
            return   # stored, not rendered while paused

        self._render_entry(entry)

    def _render_entry(self, entry: "_LogEntry") -> None:
        """Create and pack a label for one log entry."""
        # Hide empty-state label on first entry
        if len(self._entries) == 1:
            self._lbl_empty.pack_forget()

        color = _EVENT_COLORS.get(entry.event_type.name, _DEFAULT_EVENT_COLOR)

        # Format: [T+  12.3s] [SOURCE       ] EVENT_TYPE — summary
        ts_str  = f"T+{entry.elapsed_s:7.2f}s"
        src_str = (entry.source or "?")[:14].ljust(14)
        text    = f"[{ts_str}] [{src_str}] {entry.event_type.name}"
        if entry.summary:
            text += f"  {entry.summary}"

        lbl = ctk.CTkLabel(
            self._scroll_frame,
            text=text,
            font=ctk.CTkFont(size=9, family="Courier"),
            text_color=color,
            anchor="w",
            justify="left",
        )
        lbl.pack(fill="x", padx=4, pady=1)
        self._entry_labels.append(lbl)

        # Auto-scroll to bottom
        try:
            self._scroll_frame._parent_canvas.yview_moveto(1.0)
        except Exception:  # noqa: BLE001
            pass   # scroll may not be available on first render

    # ─────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────

    def clear(self) -> None:
        """Clear all log entries from memory and display.

        Called from Tk main thread (toolbar button command).
        """
        self._entries.clear()
        for lbl in self._entry_labels:
            try:
                lbl.destroy()
            except Exception:  # noqa: BLE001
                pass
        self._entry_labels.clear()
        self._lbl_empty.pack(pady=16)
        self._update_count_label()

    def append_system_message(self, message: str, *, color: str = "#7A7A9A") -> None:
        """Append a synthetic system message not tied to an EventBus event.

        Used by the host view to inject status messages (e.g. "GUI ready",
        "Connection established") into the log without requiring a fake
        EventBus publish.

        Args:
            message: Plain-text message to display.
            color:   Text colour. Defaults to dim grey.
        """
        ts_str = f"T+{(time.monotonic() - self._start_time):7.2f}s"
        text   = f"[{ts_str}] [system        ] {message}"

        if self._entries:
            pass
        else:
            self._lbl_empty.pack_forget()

        lbl = ctk.CTkLabel(
            self._scroll_frame,
            text=text,
            font=ctk.CTkFont(size=9, family="Courier"),
            text_color=color,
            anchor="w",
        )
        lbl.pack(fill="x", padx=4, pady=1)
        self._entry_labels.append(lbl)

    @property
    def entry_count(self) -> int:
        """Number of events currently stored (including paused-not-rendered)."""
        return len(self._entries)

    # ─────────────────────────────────────────────
    # INTERNAL
    # ─────────────────────────────────────────────

    def _toggle_pause(self) -> None:
        """Toggle log scrolling pause state."""
        self._paused = not self._paused
        if self._paused:
            self._btn_pause.configure(text="▶ Resume", fg_color="#5C3A00")
        else:
            self._btn_pause.configure(text="⏸ Pause", fg_color="#1A3A6B")
            # Render any entries that arrived while paused
            # We track which entries have labels: len(labels) < len(entries)
            unrendered_count = len(self._entries) - len(self._entry_labels)
            if unrendered_count > 0:
                for entry in self._entries[-unrendered_count:]:
                    self._render_entry(entry)

    def _update_count_label(self) -> None:
        """Refresh the entry count label."""
        n = len(self._entries)
        paused_suffix = " (paused)" if self._paused else ""
        self._lbl_count.configure(text=f"{n} event{'s' if n != 1 else ''}{paused_suffix}")

    def __repr__(self) -> str:
        return (
            f"EventLogWidget("
            f"entries={len(self._entries)}, "
            f"subscriptions={len(self._subscriptions)}, "
            f"paused={self._paused})"
        )


# ─────────────────────────────────────────────
# LOG ENTRY  (immutable data carrier)
# ─────────────────────────────────────────────

class _LogEntry:
    """Immutable record of one logged event.

    Created in the EventBus callback (publisher thread) and consumed
    on the Tk thread via after(). All fields are value types — no shared
    mutable state.
    """
    __slots__ = ("event_type", "elapsed_s", "source", "summary")

    def __init__(
        self,
        event_type: EventType,
        elapsed_s: float,
        source: str,
        summary: str,
    ) -> None:
        self.event_type = event_type
        self.elapsed_s  = elapsed_s
        self.source     = source
        self.summary    = summary


# ─────────────────────────────────────────────
# SUMMARY FORMATTER  (called on publisher's thread)
# ─────────────────────────────────────────────

def _summarise(event: Any) -> str:
    """Extract a one-line summary from an event's data payload.

    Called on the PUBLISHER'S thread inside the callback — must be fast,
    must not raise, must not touch any Tk widget.

    Returns a short human-readable string (max 80 chars) or empty string.
    """
    try:
        data = event.data
        if not data:
            return ""

        et_name = event.event_type.name

        if et_name == "SESSION_STARTED":
            patient = data.get("patient_id") or "—"
            return f"patient={patient}"

        if et_name in ("SESSION_COMPLETED", "SESSION_CANCELLED", "SESSION_FAILED"):
            dur  = data.get("duration_s", 0)
            sel  = data.get("selection_count")
            fail = data.get("failure_reason")
            if fail:
                return f"reason={str(fail)[:40]}"
            if sel is not None:
                return f"duration={dur:.0f}s  selections={sel}"
            return f"duration={dur:.0f}s"

        if et_name == "BEST_SPERM_SELECTED":
            score = data.get("combined_score")
            tid   = data.get("track_id")
            if score is not None:
                return f"track={tid}  score={score:.4f}"

        if et_name in ("STAGE_MOVE_REQUESTED", "STAGE_MOVE_COMPLETED"):
            x = data.get("x_mm")
            y = data.get("y_mm")
            if x is not None and y is not None:
                return f"x={x:.3f}mm  y={y:.3f}mm"

        if et_name == "STAGE_MOVE_FAILED":
            return str(data.get("reason", ""))[:60]

        if et_name == "WATCHDOG_ALERT":
            thread = data.get("thread", "?")
            reason = data.get("reason", "?")
            return f"thread={thread}  reason={reason}"

        if et_name in ("HARDWARE_CONNECTED", "HARDWARE_DISCONNECTED"):
            return str(data.get("device", ""))[:40]

        if et_name in ("LASER_FIRED",):
            pulse = data.get("pulse_duration_ms")
            if pulse is not None:
                return f"pulse={pulse}ms"

        if et_name == "PIPELINE_ERROR":
            return str(data.get("error", ""))[:60]

        if et_name == "DB_ERROR":
            return str(data.get("error", ""))[:60]

        if et_name == "TRACK_LOST":
            return f"track_id={data.get('track_id', '?')}"

        return ""
    except Exception:  # noqa: BLE001
        return ""