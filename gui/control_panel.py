"""
ivf_system/gui/control_panel.py
=================================
Control Panel — operator hardware controls for the IVF system GUI.

RESPONSIBILITY
--------------
  Provide the operator interface for manual hardware control:

  1. Stage (XY) control
       Manual XY position entry and move commands.
       Homing button.
       Emergency stop button (always enabled).
       Move history display (last 5 commanded positions).

  2. Laser control
       Fire button (with interlock confirmation).
       Laser state indicator.
       Configurable pulse duration display.

  3. System control
       Request graceful shutdown via app_manager.request_shutdown().
       Dry-run mode indicator.

  4. Live event feedback
       Displays the last hardware event received from EventBus.
       set_laser_state(str) and set_estop_state(bool) are called
       by MainWindow after EventBus dispatch.

HARDWARE INTERACTION DESIGN
-----------------------------
  This class NEVER calls hardware drivers directly.
  No StageController, no LaserController, no UART methods.

  All hardware commands are sent as EventBus events:
    STAGE_MOVE_REQUESTED  — data: {x_mm, y_mm}
    LASER_FIRE_REQUESTED  — data: {pulse_duration_ms}
    STAGE_EMERGENCY_STOP  — data: {source: "gui"}

  These EventTypes are all verified in event_types.py.

  The hardware layer (Phase 13/14) subscribes to these events and
  executes them. The GUI is fully decoupled from hardware drivers.

  This is the correct architecture for a medical robotics system:
  the GUI publishes intent; hardware fulfils intent. Neither knows
  the other's implementation.

SAFETY INTERLOCKS
------------------
  - LASER FIRE: requires explicit operator confirmation dialog before
    publishing LASER_FIRE_REQUESTED. Cannot be fired accidentally.
  - EMERGENCY STOP: always enabled, no confirmation required, published
    immediately. Red button, clearly labelled.
  - MOVE: validates that X/Y are valid floats within [0, 50] mm before
    publishing. Shows inline error if out of range.
  - All interlock logic is in the GUI only — the hardware layer also
    has its own safety checks (two-layer safety architecture).

E-STOP STATE
--------------
  When set_estop_state(True) is called:
    - E-stop button changes to RESET appearance
    - Move and laser controls are DISABLED until reset
    - Operator must click "Reset E-Stop" to re-enable
  When set_estop_state(False) is called:
    - Controls re-enabled
    - E-stop button returns to normal red appearance

THREADING CONTRACT
------------------
  All widget interactions on Tk main thread.
  set_laser_state() and set_estop_state() called from MainWindow
  after(0, ...) callbacks — guaranteed Tk main thread.
  No locking required.

DEPENDENCIES (injected)
-----------------------
  app_manager   : Any — duck-typed; only .request_shutdown() is called
  session_manager: Any — duck-typed; only .is_active is read
  event_bus     : EventBus — publish only
  logger        : logging.Logger
"""

from __future__ import annotations

from typing import Any, Optional

import customtkinter as ctk

from ivf_system.events.event_types import EventType

# ── Palette ────────────────────────────────────────────────────────────────
_CLR_BG          = "#12121E"
_CLR_PANEL       = "#1A1A2E"
_CLR_PANEL_ALT   = "#16213E"
_CLR_BORDER      = "#2E2E4E"
_CLR_TEXT        = "#E0E0E0"
_CLR_TEXT_DIM    = "#7A7A9A"
_CLR_INPUT_BG    = "#0D0D1A"
_CLR_INPUT_BORDER = "#3E3E5E"
_CLR_OK          = "#27AE60"
_CLR_WARN        = "#F39C12"
_CLR_ERROR       = "#E74C3C"
_CLR_CRITICAL    = "#FF2D55"

# Button colours
_BTN_MOVE     = ("#1A3A6B", "#142D5C")
_BTN_HOME     = ("#1A3A3A", "#143030")
_BTN_LASER    = ("#6B1A1A", "#5C1515")
_BTN_ESTOP    = ("#8B0000", "#6B0000")
_BTN_RESET    = ("#5C4000", "#4A3200")
_BTN_SHUTDOWN = ("#2A1A2A", "#221422")
_BTN_DISABLED = ("#2A2A3A", "#2A2A3A")

# Stage limits (mm) — UI-side validation
# Hard limits come from StageConfig; these are display-only defaults
_STAGE_MIN_MM = 0.0
_STAGE_MAX_MM = 50.0

# Default laser pulse (ms) — matches LaserConfig default
_DEFAULT_PULSE_MS = 50


class ControlPanel:
    """Hardware control panel — publishes EventBus commands only.

    Composed into the 'Control' tab of MainWindow's CTkTabview.

    Args:
        parent:          CTkFrame of the Control tab.
        app_manager:     ApplicationManager (duck-typed). Only
                         .request_shutdown() is called.
        session_manager: SessionManager (read-only .is_active check).
        event_bus:       Application EventBus (publish only).
        logger:          Optional logging.Logger.
    """

    def __init__(
        self,
        parent: Any,
        app_manager: Any,
        session_manager: Any,
        event_bus: Any,
        logger: Optional[Any] = None,
    ) -> None:
        self._app_manager    = app_manager
        self._session_manager = session_manager
        self._bus            = event_bus
        self._log            = logger

        # E-stop state
        self._estop_active   = False

        # Laser state cache
        self._laser_state    = "UNKNOWN"

        # Move history (last 5 commanded positions)
        self._move_history: list[str] = []

        self._build(parent)

    # ─────────────────────────────────────────────
    # WIDGET CONSTRUCTION
    # ─────────────────────────────────────────────

    def _build(self, parent: Any) -> None:
        """Construct the control panel layout."""
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        parent.rowconfigure(1, weight=0)

        # ── Left: Stage control ────────────────────────────────────────────
        stage_col = ctk.CTkFrame(
            parent,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        stage_col.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        stage_col.columnconfigure(0, weight=1)

        self._build_stage_panel(stage_col)

        # ── Right: Laser + system ─────────────────────────────────────────
        right_col = ctk.CTkFrame(parent, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        right_col.rowconfigure(0, weight=1)
        right_col.rowconfigure(1, weight=0)
        right_col.columnconfigure(0, weight=1)

        laser_panel = ctk.CTkFrame(
            right_col,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        laser_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        self._build_laser_panel(laser_panel)

        system_panel = ctk.CTkFrame(
            right_col,
            fg_color=_CLR_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=_CLR_BORDER,
        )
        system_panel.grid(row=1, column=0, sticky="ew")
        self._build_system_panel(system_panel)

        # ── Bottom: E-Stop strip ──────────────────────────────────────────
        estop_strip = ctk.CTkFrame(
            parent,
            fg_color="#1A0000",
            corner_radius=8,
            border_width=2,
            border_color="#4A0000",
            height=64,
        )
        estop_strip.grid(
            row=1, column=0, columnspan=2,
            sticky="ew", padx=8, pady=(0, 8),
        )
        estop_strip.grid_propagate(False)
        self._build_estop_strip(estop_strip)

    def _build_stage_panel(self, parent: Any) -> None:
        """Build the XY stage control panel."""
        _section_label(parent, "Stage Control (XY)")

        form = ctk.CTkFrame(parent, fg_color="transparent")
        form.pack(fill="x", padx=12, pady=(0, 8))
        form.columnconfigure(1, weight=1)

        # X entry
        ctk.CTkLabel(
            form, text="X (mm)",
            font=ctk.CTkFont(size=11), text_color=_CLR_TEXT_DIM, anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)

        self._entry_x = ctk.CTkEntry(
            form,
            placeholder_text="0.000",
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            height=30,
            width=100,
        )
        self._entry_x.grid(row=0, column=1, sticky="ew", pady=4)

        # Y entry
        ctk.CTkLabel(
            form, text="Y (mm)",
            font=ctk.CTkFont(size=11), text_color=_CLR_TEXT_DIM, anchor="w",
        ).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)

        self._entry_y = ctk.CTkEntry(
            form,
            placeholder_text="0.000",
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            height=30,
            width=100,
        )
        self._entry_y.grid(row=1, column=1, sticky="ew", pady=4)

        # Move + Home buttons
        btn_row = ctk.CTkFrame(parent, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 6))
        btn_row.columnconfigure((0, 1), weight=1)

        self._btn_move = ctk.CTkButton(
            btn_row,
            text="▶  Move To",
            fg_color=_BTN_MOVE[0],
            hover_color=_BTN_MOVE[1],
            font=ctk.CTkFont(size=12, weight="bold"),
            height=34,
            command=self._on_move,
        )
        self._btn_move.grid(row=0, column=0, padx=(0, 3), sticky="ew")

        self._btn_home = ctk.CTkButton(
            btn_row,
            text="⌂  Home",
            fg_color=_BTN_HOME[0],
            hover_color=_BTN_HOME[1],
            font=ctk.CTkFont(size=12, weight="bold"),
            height=34,
            command=self._on_home,
        )
        self._btn_home.grid(row=0, column=1, padx=(3, 0), sticky="ew")

        # Inline feedback label
        self._lbl_stage_feedback = ctk.CTkLabel(
            parent,
            text="",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_ERROR,
            anchor="w",
            wraplength=280,
        )
        self._lbl_stage_feedback.pack(fill="x", padx=12, pady=(0, 6))

        # Move history
        _section_label(parent, "Move History")

        self._move_history_scroll = ctk.CTkScrollableFrame(
            parent,
            fg_color="transparent",
            height=120,
            scrollbar_button_color="#2E2E4E",
        )
        self._move_history_scroll.pack(fill="x", padx=6, pady=(0, 8))
        self._move_history_scroll.columnconfigure(0, weight=1)

        self._lbl_no_history = ctk.CTkLabel(
            self._move_history_scroll,
            text="No moves commanded yet.",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_no_history.pack(pady=8)
        self._move_history_labels: list[ctk.CTkLabel] = []

    def _build_laser_panel(self, parent: Any) -> None:
        """Build the laser control panel."""
        _section_label(parent, "Laser Control")

        # State indicator
        state_row = ctk.CTkFrame(parent, fg_color="transparent")
        state_row.pack(fill="x", padx=12, pady=(0, 8))

        ctk.CTkLabel(
            state_row, text="State:",
            font=ctk.CTkFont(size=11), text_color=_CLR_TEXT_DIM,
        ).pack(side="left")

        self._lbl_laser_state = ctk.CTkLabel(
            state_row,
            text="UNKNOWN",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_CLR_TEXT_DIM,
        )
        self._lbl_laser_state.pack(side="left", padx=(8, 0))

        # Pulse duration entry
        pulse_row = ctk.CTkFrame(parent, fg_color="transparent")
        pulse_row.pack(fill="x", padx=12, pady=(0, 8))
        pulse_row.columnconfigure(1, weight=1)

        ctk.CTkLabel(
            pulse_row, text="Pulse (ms)",
            font=ctk.CTkFont(size=11), text_color=_CLR_TEXT_DIM, anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))

        self._entry_pulse_ms = ctk.CTkEntry(
            pulse_row,
            placeholder_text=str(_DEFAULT_PULSE_MS),
            fg_color=_CLR_INPUT_BG,
            border_color=_CLR_INPUT_BORDER,
            text_color=_CLR_TEXT,
            height=28,
            width=80,
        )
        self._entry_pulse_ms.grid(row=0, column=1, sticky="ew")
        self._entry_pulse_ms.insert(0, str(_DEFAULT_PULSE_MS))

        # Fire button
        self._btn_fire = ctk.CTkButton(
            parent,
            text="⚡  Fire Laser",
            fg_color=_BTN_LASER[0],
            hover_color=_BTN_LASER[1],
            font=ctk.CTkFont(size=13, weight="bold"),
            height=40,
            command=self._on_fire_laser,
        )
        self._btn_fire.pack(fill="x", padx=12, pady=(0, 12))

        # Laser feedback
        self._lbl_laser_feedback = ctk.CTkLabel(
            parent,
            text="",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_WARN,
            anchor="w",
            wraplength=240,
        )
        self._lbl_laser_feedback.pack(fill="x", padx=12, pady=(0, 8))

    def _build_system_panel(self, parent: Any) -> None:
        """Build the system controls panel."""
        _section_label(parent, "System")

        self._btn_shutdown = ctk.CTkButton(
            parent,
            text="⏻  Shutdown System",
            fg_color=_BTN_SHUTDOWN[0],
            hover_color=_BTN_SHUTDOWN[1],
            font=ctk.CTkFont(size=12),
            height=34,
            command=self._on_shutdown,
        )
        self._btn_shutdown.pack(fill="x", padx=12, pady=(0, 12))

    def _build_estop_strip(self, parent: Any) -> None:
        """Build the always-visible E-Stop control strip."""
        parent.columnconfigure(1, weight=1)

        # Warning label
        ctk.CTkLabel(
            parent,
            text="⚠  EMERGENCY",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#FF4444",
        ).grid(row=0, column=0, padx=(12, 8), pady=12, sticky="w")

        # Spacer / status text
        self._lbl_estop_status = ctk.CTkLabel(
            parent,
            text="Stage motion enabled",
            font=ctk.CTkFont(size=10),
            text_color=_CLR_TEXT_DIM,
            anchor="w",
        )
        self._lbl_estop_status.grid(row=0, column=1, sticky="ew", padx=4)

        # E-Stop button (always visible and enabled)
        self._btn_estop = ctk.CTkButton(
            parent,
            text="■  STOP",
            fg_color=_BTN_ESTOP[0],
            hover_color=_BTN_ESTOP[1],
            font=ctk.CTkFont(size=14, weight="bold"),
            height=44,
            width=120,
            command=self._on_estop,
        )
        self._btn_estop.grid(row=0, column=2, padx=(4, 10), pady=10, sticky="e")

    # ─────────────────────────────────────────────
    # PUBLIC API  (called by MainWindow)
    # ─────────────────────────────────────────────

    def set_laser_state(self, state: str) -> None:
        """Update the laser state display.

        Called from MainWindow after(0, ...) when laser events fire.

        Args:
            state: One of "READY", "FIRED", "ERROR", "UNKNOWN".
        """
        self._laser_state = state

        color_map = {
            "READY":   _CLR_OK,
            "FIRED":   _CLR_WARN,
            "ERROR":   _CLR_ERROR,
            "UNKNOWN": _CLR_TEXT_DIM,
        }
        color = color_map.get(state, _CLR_TEXT_DIM)
        self._lbl_laser_state.configure(text=state, text_color=color)

        if state == "ERROR":
            self._lbl_laser_feedback.configure(
                text="Laser fault — check hardware.",
                text_color=_CLR_ERROR,
            )
        elif state == "FIRED":
            self._lbl_laser_feedback.configure(
                text="Laser fired successfully.",
                text_color=_CLR_OK,
            )
        else:
            self._lbl_laser_feedback.configure(text="")

    def set_estop_state(self, active: bool) -> None:
        """Update the E-Stop visual state and disable/enable hardware controls.

        Called from MainWindow after(0, ...) when STAGE_EMERGENCY_STOP fires.

        Args:
            active: True when E-Stop is active (stage halted).
        """
        self._estop_active = active

        if active:
            self._btn_estop.configure(
                text="↺  RESET",
                fg_color=_BTN_RESET[0],
                hover_color=_BTN_RESET[1],
            )
            self._lbl_estop_status.configure(
                text="⚠  EMERGENCY STOP ACTIVE — all motion halted",
                text_color=_CLR_CRITICAL,
            )
            self._btn_move.configure(state="disabled", fg_color=_BTN_DISABLED[0])
            self._btn_home.configure(state="disabled", fg_color=_BTN_DISABLED[0])
            self._btn_fire.configure(state="disabled", fg_color=_BTN_DISABLED[0])
        else:
            self._btn_estop.configure(
                text="■  STOP",
                fg_color=_BTN_ESTOP[0],
                hover_color=_BTN_ESTOP[1],
            )
            self._lbl_estop_status.configure(
                text="Stage motion enabled",
                text_color=_CLR_TEXT_DIM,
            )
            self._btn_move.configure(state="normal", fg_color=_BTN_MOVE[0])
            self._btn_home.configure(state="normal", fg_color=_BTN_HOME[0])
            self._btn_fire.configure(state="normal", fg_color=_BTN_LASER[0])

    # ─────────────────────────────────────────────
    # BUTTON HANDLERS
    # ─────────────────────────────────────────────

    def _on_move(self) -> None:
        """Validate and publish STAGE_MOVE_REQUESTED."""
        self._lbl_stage_feedback.configure(text="")

        x_str = self._entry_x.get().strip()
        y_str = self._entry_y.get().strip()

        try:
            x_mm = float(x_str)
            y_mm = float(y_str)
        except ValueError:
            self._lbl_stage_feedback.configure(
                text="Invalid coordinates — enter numeric values.",
                text_color=_CLR_ERROR,
            )
            return

        if not (_STAGE_MIN_MM <= x_mm <= _STAGE_MAX_MM):
            self._lbl_stage_feedback.configure(
                text=f"X must be in [{_STAGE_MIN_MM}, {_STAGE_MAX_MM}] mm.",
                text_color=_CLR_ERROR,
            )
            return

        if not (_STAGE_MIN_MM <= y_mm <= _STAGE_MAX_MM):
            self._lbl_stage_feedback.configure(
                text=f"Y must be in [{_STAGE_MIN_MM}, {_STAGE_MAX_MM}] mm.",
                text_color=_CLR_ERROR,
            )
            return

        self._publish(
            EventType.STAGE_MOVE_REQUESTED,
            {"x_mm": x_mm, "y_mm": y_mm},
        )

        move_str = f"X={x_mm:+.3f}  Y={y_mm:+.3f} mm"
        self._lbl_stage_feedback.configure(
            text=f"Move requested: {move_str}",
            text_color=_CLR_OK,
        )
        self._add_move_history(move_str)

        if self._log:
            self._log.info(
                "Stage move requested via GUI",
                extra={"x_mm": x_mm, "y_mm": y_mm},
            )

    def _on_home(self) -> None:
        """Publish STAGE_HOMED intent — the hardware layer handles the sequence."""
        self._publish(
            EventType.STAGE_MOVE_REQUESTED,
            {"x_mm": 0.0, "y_mm": 0.0, "home": True},
        )
        self._lbl_stage_feedback.configure(
            text="Homing sequence requested.",
            text_color=_CLR_OK,
        )
        self._add_move_history("HOME (0.000, 0.000)")

        if self._log:
            self._log.info("Stage home requested via GUI")

    def _on_fire_laser(self) -> None:
        """Show confirmation dialog, then publish LASER_FIRE_REQUESTED."""
        pulse_str = self._entry_pulse_ms.get().strip()
        try:
            pulse_ms = int(pulse_str)
            if not (1 <= pulse_ms <= 1000):
                raise ValueError("out of range")
        except ValueError:
            self._lbl_laser_feedback.configure(
                text=f"Pulse duration must be 1–1000 ms.",
                text_color=_CLR_ERROR,
            )
            return

        # Safety confirmation — mandatory for laser fire
        confirmed = self._ask_confirm(
            "Confirm Laser Fire",
            f"Fire laser for {pulse_ms} ms?\n\n"
            "Ensure the specimen dish is correctly positioned and "
            "no personnel are in the beam path.",
        )
        if not confirmed:
            return

        self._publish(
            EventType.LASER_FIRE_REQUESTED,
            {"pulse_duration_ms": pulse_ms},
        )

        self._lbl_laser_feedback.configure(
            text=f"Laser fire requested ({pulse_ms} ms).",
            text_color=_CLR_WARN,
        )

        if self._log:
            self._log.info(
                "Laser fire requested via GUI",
                extra={"pulse_duration_ms": pulse_ms},
            )

    def _on_estop(self) -> None:
        """Toggle E-Stop state.

        If active: reset (no confirmation needed — reset is safe).
        If inactive: activate (no confirmation needed — speed is critical).
        """
        if self._estop_active:
            # Reset E-Stop
            self.set_estop_state(False)
            if self._log:
                self._log.info("E-Stop reset via GUI")
        else:
            # Fire E-Stop immediately — no confirmation dialog
            self._publish(
                EventType.STAGE_EMERGENCY_STOP,
                {"source": "gui"},
            )
            self.set_estop_state(True)
            if self._log:
                self._log.warning("EMERGENCY STOP activated via GUI")

    def _on_shutdown(self) -> None:
        """Request graceful system shutdown."""
        confirmed = self._ask_confirm(
            "Shutdown System",
            "Shut down the IVF system?\n\n"
            "All threads will be stopped gracefully.\n"
            "Any active session will be cancelled.",
        )
        if not confirmed:
            return

        if self._log:
            self._log.info("System shutdown requested via ControlPanel")

        try:
            if self._app_manager is not None:
                self._app_manager.request_shutdown()
        except Exception as exc:  # noqa: BLE001
            if self._log:
                self._log.error(
                    "ControlPanel: request_shutdown() failed",
                    extra={"error": str(exc)},
                )

    # ─────────────────────────────────────────────
    # MOVE HISTORY
    # ─────────────────────────────────────────────

    def _add_move_history(self, move_str: str) -> None:
        """Add an entry to the move history display (max 5 entries)."""
        self._move_history.insert(0, move_str)
        self._move_history = self._move_history[:5]

        # Rebuild history labels
        for lbl in self._move_history_labels:
            lbl.destroy()
        self._move_history_labels.clear()

        if self._move_history:
            self._lbl_no_history.pack_forget()

        for i, entry in enumerate(self._move_history):
            lbl = ctk.CTkLabel(
                self._move_history_scroll,
                text=f"{i + 1}. {entry}",
                font=ctk.CTkFont(size=10, family="Courier"),
                text_color=_CLR_TEXT if i == 0 else _CLR_TEXT_DIM,
                anchor="w",
            )
            lbl.pack(fill="x", padx=4, pady=1)
            self._move_history_labels.append(lbl)

    # ─────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────

    def _publish(self, event_type: EventType, data: dict) -> None:
        """Publish an event if a bus is available. Never raises."""
        if self._bus is None:
            return
        try:
            self._bus.publish(event_type, data=data, source="control_panel")
        except Exception as exc:  # noqa: BLE001
            if self._log:
                self._log.error(
                    "ControlPanel: event publish failed",
                    extra={"event": event_type.name, "error": str(exc)},
                )

    def _ask_confirm(self, title: str, message: str) -> bool:
        """Synchronous yes/no confirmation dialog. Returns True if confirmed."""
        result: list[bool] = [False]

        # Traverse widget hierarchy to find the Tk root window
        try:
            root = self._btn_estop.winfo_toplevel()
        except Exception:  # noqa: BLE001
            return False

        dialog = ctk.CTkToplevel(root)
        dialog.title(title)
        dialog.geometry("400x200")
        dialog.resizable(False, False)
        dialog.grab_set()

        ctk.CTkLabel(
            dialog,
            text=message,
            wraplength=370,
            justify="left",
            font=ctk.CTkFont(size=12),
            text_color=_CLR_TEXT,
        ).pack(pady=(20, 16), padx=16)

        btn_row = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_row.pack(pady=(0, 20))

        def _yes() -> None:
            result[0] = True
            dialog.destroy()

        ctk.CTkButton(
            btn_row,
            text="Confirm",
            width=120,
            fg_color="#6B1A1A",
            hover_color="#5C1515",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=_yes,
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=100,
            command=dialog.destroy,
        ).pack(side="left", padx=8)

        root.wait_window(dialog)
        return result[0]

    def __repr__(self) -> str:
        return (
            f"ControlPanel("
            f"estop={self._estop_active}, "
            f"laser={self._laser_state})"
        )


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _section_label(parent: Any, text: str) -> ctk.CTkLabel:
    """Create a section header label."""
    lbl = ctk.CTkLabel(
        parent,
        text=text,
        font=ctk.CTkFont(size=12, weight="bold"),
        text_color="#A0A0C0",
        anchor="w",
    )
    lbl.pack(fill="x", padx=10, pady=(8, 4))
    ctk.CTkFrame(parent, height=1, fg_color="#2E2E4E").pack(
        fill="x", padx=8, pady=(0, 4)
    )
    return lbl