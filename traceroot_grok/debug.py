"""Opt-in debug log at STATE_ROOT/debug.log. Never raises."""

from __future__ import annotations

import time
import traceback

from . import state as _state
from .config import load_config


def debug_log(msg: str) -> None:
    try:
        if not load_config().debug:
            return
        root = _state.ensure_root()
        with open(root / "debug.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")
    except Exception:
        pass


def debug_exc(msg: str) -> None:
    debug_log(f"{msg}\n{traceback.format_exc()}")
