#!/usr/bin/env bash
# =============================================================================
# IVF Sperm Selection System — Repository Scaffold
# Run once from the repo root: bash scaffold.sh
# =============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Scaffolding repository at: $ROOT"

# ── Helper ────────────────────────────────────────────────────────────────────
mkpkg() {
    # Creates a directory and adds an __init__.py so Python treats it as a package
    mkdir -p "$1"
    touch "$1/__init__.py"
}

# =============================================================================
# TOP-LEVEL DIRS
# =============================================================================
mkdir -p "$ROOT"/{requirements,assets,tests,scripts,docs,data}

# assets (non-code runtime resources)
mkdir -p "$ROOT"/assets/{icons,sounds,fonts}

# model weights — never committed to git (see .gitignore)
mkdir -p "$ROOT"/assets/weights

# data — SQLite databases, calibration files, session exports — never committed
mkdir -p "$ROOT"/data/{db,sessions,exports,calibration}

# scripts — one-shot utilities (calibration, TensorRT export, benchmarking)
mkdir -p "$ROOT"/scripts

# docs — architecture diagrams, API reference
mkdir -p "$ROOT"/docs

# =============================================================================
# SOURCE TREE  (src/ layout keeps the package importable via pip install -e .)
# =============================================================================
SRC="$ROOT/src/ivf"
mkpkg "$SRC"

# ── config ───────────────────────────────────────────────────────────────────
# All settings in one place. Never hardcode values anywhere else.
mkpkg "$SRC/config"

# ── logging ──────────────────────────────────────────────────────────────────
# Structured, thread-safe logging. All layers use this; none call print().
mkpkg "$SRC/logging"

# ── queues ───────────────────────────────────────────────────────────────────
# Typed, bounded inter-thread queues. The only communication channel
# between threads — no shared mutable state anywhere else.
mkpkg "$SRC/queues"

# ── events ───────────────────────────────────────────────────────────────────
# Publish/subscribe event bus for decoupled layer communication.
# GUI subscribes to events; AI publishes them. Neither knows the other exists.
mkpkg "$SRC/events"

# ── hal ───────────────────────────────────────────────────────────────────────
# Hardware Abstraction Layer.
# Everything hardware-specific lives here and ONLY here.
mkpkg "$SRC/hal"
mkpkg "$SRC/hal/camera"      # Camera backends (GStreamer, OpenCV, RTSP, file)
mkpkg "$SRC/hal/stage"       # XY stage abstraction
mkpkg "$SRC/hal/laser"       # Laser control abstraction
mkpkg "$SRC/hal/serial"      # UART / serial port abstraction

# ── ai ────────────────────────────────────────────────────────────────────────
# AI Layer — detection, segmentation, tracking, scoring, prediction.
# No hardware calls. No GUI calls. Pure inference logic.
mkpkg "$SRC/ai"
mkpkg "$SRC/ai/detection"    # YOLOv8 / TensorRT detector
mkpkg "$SRC/ai/segmentation" # Segmentation model
mkpkg "$SRC/ai/tracking"     # ByteTrack
mkpkg "$SRC/ai/scoring"      # WHO scorer + motion features
mkpkg "$SRC/ai/prediction"   # Kalman filter + LSTM predictor

# ── tasks ─────────────────────────────────────────────────────────────────────
# Task layer — orchestrates one unit of work (e.g. "run AI pipeline on frame").
# Tasks are called by threads; threads only schedule, never implement logic.
mkpkg "$SRC/tasks"

# ── threads ───────────────────────────────────────────────────────────────────
# Thread layer — lifecycle management only. Each thread owns one task loop.
mkpkg "$SRC/threads"

# ── robotics ──────────────────────────────────────────────────────────────────
# Robotics layer — pixel→mm conversion, move planning, safety checks.
# Sits between AI (pixel space) and HAL (mm/UART space).
mkpkg "$SRC/robotics"

# ── session ───────────────────────────────────────────────────────────────────
# Session lifecycle — patient data, procedure state, report generation.
mkpkg "$SRC/session"

# ── database ──────────────────────────────────────────────────────────────────
# Persistence layer — SQLite wrapper, schema, migrations.
mkpkg "$SRC/database"

# ── gui ───────────────────────────────────────────────────────────────────────
# GUI layer — CustomTkinter views. Zero business logic here.
mkpkg "$SRC/gui"
mkpkg "$SRC/gui/views"       # Individual screen views
mkpkg "$SRC/gui/widgets"     # Reusable custom widgets
mkpkg "$SRC/gui/controllers" # View controllers (bridge GUI ↔ session/events)

# ── app ───────────────────────────────────────────────────────────────────────
# Application layer — bootstraps every layer, wires dependencies.
# main.py calls exactly one function from here.
mkpkg "$SRC/app"

# =============================================================================
# TEST TREE (mirrors src/ structure)
# =============================================================================
TESTS="$ROOT/tests"
mkpkg "$TESTS/unit"
mkpkg "$TESTS/unit/config"
mkpkg "$TESTS/unit/logging"
mkpkg "$TESTS/unit/queues"
mkpkg "$TESTS/unit/events"
mkpkg "$TESTS/unit/ai"
mkpkg "$TESTS/unit/robotics"
mkpkg "$TESTS/integration"
mkpkg "$TESTS/hardware"       # Run only on Jetson with real hardware

# =============================================================================
# TOP-LEVEL ENTRY POINTS
# =============================================================================
# main.py — production entry point
touch "$ROOT/main.py"

# pyproject.toml — modern Python packaging (replaces setup.py)
touch "$ROOT/pyproject.toml"

echo ""
echo "✅  Scaffold complete."
echo ""
echo "Next steps:"
echo "  1. pip install -e .[dev]      (laptop)"
echo "  2. pip install -r requirements/jetson.txt  (Jetson)"
echo "  3. Review .gitignore before first commit"
echo ""
tree "$ROOT" -I '__pycache__|*.pyc|.git' --dirsfirst 2>/dev/null || find "$ROOT" -type d | sort
