"""Load a flat INI-style ``config.txt`` into the dict shape consumed by the
pipeline (mirrors what the old ``build_config()`` returned).

Format
------
- ``key = value`` lines, optional ``[section]`` headers.
- Top-level (pre-section) keys live under ``[default]``.
- ``#`` and ``;`` start a comment; blank lines ignored.
- Values are parsed with ``ast.literal_eval`` so ``True``, ``0.3``, ``None``,
  ``(3, 6, 9)`` etc. work without quoting hacks. If literal_eval fails the raw
  string is kept (paths, ``offset1-model``, ``cosine``, ...).
- ``channels`` is special: comma-split into a list of strings.
- ``fallback_channels`` is special: comma-split entries of the form
  ``missing: replacement`` -> ``dict[str, str]``.
- ``n_jobs = auto`` falls back to ``$SLURM_CPUS_PER_TASK`` (or ``-1``).
- ``data_dir``, ``output_dir``, ``cache_dir`` are resolved relative to the
  txt file's directory if they aren't absolute, so the config is portable.
"""

from __future__ import annotations

import ast
import configparser
import os
from typing import Any, Dict


_TOP_LEVEL_SECTION = "default"


def _default_n_jobs() -> int:
    val = os.environ.get("SLURM_CPUS_PER_TASK")
    if val and val.isdigit() and int(val) > 0:
        return int(val)
    return -1


def _coerce(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _coerce_channels(value: str) -> list[str]:
    return [c.strip() for c in value.split(",") if c.strip()]


def _coerce_fallback_channels(value: str) -> dict[str, str]:
    """Parse ``missing: replacement, missing2: replacement2`` -> dict.

    Channel names may contain parentheses (``EEG(sec)``) but no colons or
    commas, which is what this format relies on. Empty/whitespace entries
    are dropped silently.
    """
    out: dict[str, str] = {}
    for entry in value.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(
                f"fallback_channels entry {entry!r} must be 'missing: replacement'"
            )
        miss, repl = entry.split(":", 1)
        miss, repl = miss.strip(), repl.strip()
        if miss and repl:
            out[miss] = repl
    return out


def _coerce_modalities(value: str) -> dict[str, str]:
    """Parse ``channel: modality, channel2: modality2`` -> dict.

    Modality is lower-cased and validated against the known set
    (``eeg|eog|emg|ecg``). Same ``name: value`` grammar as
    ``fallback_channels`` — channel names may contain parens but no colons.
    """
    from ..preprocessing.modalities import MODALITIES

    out: dict[str, str] = {}
    for entry in value.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(
                f"channel_modalities entry {entry!r} must be 'channel: modality'"
            )
        ch, mod = entry.split(":", 1)
        ch, mod = ch.strip(), mod.strip().lower()
        if not ch:
            continue
        if mod not in MODALITIES:
            raise ValueError(
                f"channel_modalities[{ch!r}] = {mod!r} is not one of {MODALITIES}"
            )
        out[ch] = mod
    return out


def _coerce_modality_bands(value: str) -> dict[str, tuple[float, float]]:
    """Parse ``modality: low-high, modality2: low-high`` -> dict of (l, h) Hz.

    e.g. ``emg: 10-60, eog: 0.3-35``. Modality is lower-cased; the band is
    ``low-high`` in Hz (decimals allowed).
    """
    out: dict[str, tuple[float, float]] = {}
    for entry in value.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(
                f"modality_bands entry {entry!r} must be 'modality: low-high'"
            )
        mod, band = entry.split(":", 1)
        mod, band = mod.strip().lower(), band.strip()
        if "-" not in band:
            raise ValueError(
                f"modality_bands[{mod!r}] band {band!r} must be 'low-high' (Hz)"
            )
        lo_s, hi_s = band.split("-", 1)
        out[mod] = (float(lo_s.strip()), float(hi_s.strip()))
    return out


def _resolve_path(value: Any, base_dir: str) -> Any:
    if not isinstance(value, str) or not value:
        return value
    if os.path.isabs(value):
        return value
    return os.path.normpath(os.path.join(base_dir, value))


def load_config(path: str) -> Dict[str, Any]:
    """Parse ``path`` and return the config dict consumed by the pipeline."""
    base_dir = os.path.dirname(os.path.abspath(path))

    parser = configparser.ConfigParser(
        inline_comment_prefixes=("#", ";"),
        interpolation=None,
    )
    parser.optionxform = str  # preserve case in keys

    # Inject a [default] header so flat top-level keys work without one.
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    parser.read_string(f"[{_TOP_LEVEL_SECTION}]\n" + text)

    config: Dict[str, Any] = {}

    for key, raw in parser.items(_TOP_LEVEL_SECTION):
        if key == "channels":
            config[key] = _coerce_channels(raw)
        elif key == "fallback_channels":
            config[key] = _coerce_fallback_channels(raw)
        elif key == "channel_modalities":
            config[key] = _coerce_modalities(raw)
        elif key == "modality_bands":
            config[key] = _coerce_modality_bands(raw)
        elif key == "n_jobs" and raw.strip().lower() == "auto":
            config[key] = _default_n_jobs()
        else:
            config[key] = _coerce(raw)

    for section in parser.sections():
        if section == _TOP_LEVEL_SECTION:
            continue
        config[section] = {k: _coerce(v) for k, v in parser.items(section)}

    for key in ("data_dir", "output_dir", "cache_dir"):
        if key in config:
            config[key] = _resolve_path(config[key], base_dir)

    return config
