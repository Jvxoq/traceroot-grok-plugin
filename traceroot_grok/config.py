"""Plugin config, read for the folders a turn runs in.

The more a setting is about the app, the more it counts: its own env vars
(TRACEROOT_GROK_*), then its own traceroot.json, then the
TRACEROOT_* env vars. Those last ones are shared with the app being built, whose
key must not pull the agent's turns into the app's project. For the same reason,
TRACEROOT_HOST_URL counts only together with TRACEROOT_API_KEY.

A folder can hold its own settings file (.grok/traceroot.json). It can
switch tracing and label traces, nothing else: a cloned repo must not decide where
prompts are sent.

"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import app

CONFIG_FILE = app.home() / "traceroot.json"


@dataclass
class Config:
    api_key: str
    host_url: str
    max_chars: int
    debug: bool
    enabled: bool = True
    user_id: str = ""
    environment: str = ""


def _read(path) -> dict | None:
    """The settings in a file: {} without a file, None if it cannot be read."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _folder_values(folders) -> list[dict]:
    """Settings files of the open folders and the folders above them, nearest first."""
    own = os.path.realpath(CONFIG_FILE)
    paths: dict[str, None] = {}  # a dict, to keep the order and read each file once
    for folder in folders if isinstance(folders, list) else []:
        if not isinstance(folder, str) or not os.path.isabs(folder):
            continue
        # A link can lead into a private repo, so the real folders above it count too.
        for start in (Path(folder), Path(os.path.realpath(folder))):
            for place in (start, *start.parents):
                paths[os.path.realpath(place / app.HOME / "traceroot.json")] = None
    found = (_read(path) for path in paths if path != own)
    # A file nobody can read may have said "off", so it counts as that.
    return [{"enabled": False} if data is None else data for data in found]


def _first(*values) -> str:
    """The first value that is set, as text."""
    # "replace": half an emoji is not valid UTF-8, and a label that cannot be sent blocks the turn.
    texts = (
        str(v).strip().encode(errors="replace").decode()
        for v in values
        if v and isinstance(v, (str, int))
    )
    return next(filter(None, texts), "")


def load_config(folders=None) -> Config:
    """folders is the app's workspace_roots. Without it, only what holds everywhere is read."""
    own = _read(CONFIG_FILE)
    f = own or {}
    near = _folder_values(folders)
    env = os.environ.get
    prefix = app.ENV_PREFIX

    try:
        max_chars = int(_first(env("TRACEROOT_PLUGIN_MAX_CHARS"), f.get("max_chars"), "20000"))
    except ValueError:
        max_chars = 20000

    # Same values traceroot-py reads: false, 0, no or off turns tracing off.
    def is_off(value) -> bool:
        return str(value).strip().lower() in ("false", "0", "no", "off")

    def is_on(value) -> bool:
        return str(value).strip().lower() in ("true", "1", "yes", "on")

    switches = [v.get("enabled") for v in near]
    # Off wins. Only the user's own file is a default that a folder can turn back on,
    # and not if it cannot be read: its key is gone too, and the app's would be used.
    off = own is None or any(map(is_off, [*switches, env("TRACEROOT_ENABLED")]))
    own_key = _first(env(f"{prefix}API_KEY"), f.get("api_key"))
    return Config(
        api_key=own_key or _first(env("TRACEROOT_API_KEY")),
        host_url=_first(
            env(f"{prefix}HOST_URL"),
            f.get("host_url"),
            None if own_key else env("TRACEROOT_HOST_URL"),
            "https://app.traceroot.ai",
        ),
        max_chars=max_chars,
        debug=_first(env("TRACEROOT_PLUGIN_DEBUG"), f.get("debug")).lower() in ("1", "true", "yes"),
        enabled=not off and (any(map(is_on, switches)) or not is_off(f.get("enabled"))),
        user_id=_first(
            env(f"{prefix}USER_ID"), *(v.get("user_id") for v in near), f.get("user_id")
        ),
        environment=_first(
            *(v.get("environment") for v in near),
            f.get("environment"),
            env("TRACEROOT_ENVIRONMENT"),
        ),
    )
