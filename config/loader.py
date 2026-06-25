"""
config/loader.py
================
Single I/O boundary for configuration.

RESPONSIBILITY:
  1. Read defaults.yaml  (shipped with the system)
  2. Deep-merge an optional site-local override file (e.g. jetson.yaml)
  3. Validate the merged dict against AppSettings (Pydantic v2)
  4. Return one frozen, immutable AppSettings instance

RULES:
  - Called ONCE at application boot.  Result passed by injection everywhere.
  - No other module may read YAML or environment variables for config.
  - Raises ConfigurationError (not generic exceptions) on failure so the
    application layer can catch and display a clear startup-failure message.
  - Thread-safe: the returned AppSettings is frozen (immutable Pydantic model).

USAGE:
    from config.loader import load_settings
    settings = load_settings()                          # uses defaults only
    settings = load_settings(override="jetson.yaml")    # merges override on top
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import ValidationError

from ivf_system.config.schema import AppSettings


# ─────────────────────────────────────────────
# CUSTOM EXCEPTION
# ─────────────────────────────────────────────

class ConfigurationError(RuntimeError):
    """Raised when configuration cannot be loaded or validated.

    Catching this specific type lets the application layer display a clear
    medical-device-appropriate startup failure without swallowing bugs.
    """


# ─────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────

_DEFAULTS_PATH = Path(__file__).parent / "defaults.yaml"


def _read_yaml(path: Path) -> Dict[str, Any]:
    """Read and parse a single YAML file.

    Raises:
        ConfigurationError: if the file is missing or contains invalid YAML.
    """
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"YAML parse error in {path}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Configuration file must contain a YAML mapping at the top level: {path}"
        )
    return data


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* on top of *base*.

    - dict values are merged recursively (nested sections survive).
    - All other types are replaced outright by the override value.
    - Neither input dict is mutated.

    Example:
        base     = {"camera": {"fps": 30, "width": 1280}}
        override = {"camera": {"fps": 60}}
        result   = {"camera": {"fps": 60, "width": 1280}}
    """
    result = copy.deepcopy(base)
    for key, override_val in override.items():
        base_val = result.get(key)
        if isinstance(base_val, dict) and isinstance(override_val, dict):
            result[key] = _deep_merge(base_val, override_val)
        else:
            result[key] = copy.deepcopy(override_val)
    return result


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply environment-variable overrides for CI / Docker / Jetson systemd.

    Convention:  IVF__<SECTION>__<KEY>=<value>
    Example:     IVF__CAMERA__BACKEND=gstreamer
                 IVF__DEBUG_MODE=true

    Only pre-existing keys are overridden (no key injection from env).
    Values are kept as strings; Pydantic will coerce them during validation.
    """
    result = copy.deepcopy(config)
    prefix = "IVF__"

    for env_key, env_val in os.environ.items():
        if not env_key.startswith(prefix):
            continue

        # Strip prefix and split on double-underscore
        parts = env_key[len(prefix):].lower().split("__")

        # Navigate to the target dict node
        node = result
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                break  # Unknown path — ignore silently
            node = node[part]
        else:
            leaf = parts[-1]
            if isinstance(node, dict) and leaf in node:
                # Preserve type hints by keeping the string; Pydantic coerces.
                node[leaf] = env_val

    return result


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def load_settings(
    override: Optional[str | Path] = None,
    *,
    apply_env: bool = True,
) -> AppSettings:
    """Load, merge, validate, and return the application configuration.

    Args:
        override:   Path to a site-local YAML file whose values are merged
                    on top of defaults.yaml.  Pass ``None`` (default) to use
                    only the shipped defaults.
        apply_env:  Whether to apply ``IVF__*`` environment variable overrides
                    after YAML merging.  Set to ``False`` in unit tests to
                    guarantee deterministic inputs.

    Returns:
        A frozen :class:`AppSettings` instance.

    Raises:
        ConfigurationError: on I/O failure or schema validation failure.
    """
    # 1. Load defaults
    merged = _read_yaml(_DEFAULTS_PATH)

    # 2. Deep-merge site-local override if supplied
    if override is not None:
        override_path = Path(override)
        override_data = _read_yaml(override_path)
        merged = _deep_merge(merged, override_data)

    # 3. Apply environment overrides
    if apply_env:
        merged = _apply_env_overrides(merged)

    # 4. Validate against Pydantic schema
    try:
        settings = AppSettings(**merged)
    except ValidationError as exc:
        # Format Pydantic errors into a human-readable startup message
        lines = ["Configuration validation failed:"]
        for error in exc.errors():
            location = " → ".join(str(loc) for loc in error["loc"])
            lines.append(f"  [{location}]  {error['msg']}")
        raise ConfigurationError("\n".join(lines)) from exc

    return settings


def load_settings_from_dict(data: Dict[str, Any]) -> AppSettings:
    """Construct AppSettings directly from a dictionary.

    Intended for unit tests that need precise control over every value
    without touching the file system.

    Raises:
        ConfigurationError: on schema validation failure.
    """
    try:
        return AppSettings(**data)
    except ValidationError as exc:
        lines = ["Configuration validation failed:"]
        for error in exc.errors():
            location = " → ".join(str(loc) for loc in error["loc"])
            lines.append(f"  [{location}]  {error['msg']}")
        raise ConfigurationError("\n".join(lines)) from exc