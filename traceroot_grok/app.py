"""Grok settings and span labels."""

import os
from pathlib import Path

HOME = ".grok"
ENV_PREFIX = "TRACEROOT_GROK_"
TURN = "Grok Turn"
SUBAGENT = "Grok Subagent"
TAG = "grok"
AGENT = "grok-agent"
TRACER = "traceroot.grok"


def home() -> Path:
    """GROK_HOME replaces ~/.grok for user config and state."""
    override = os.environ.get("GROK_HOME")
    return Path(override).expanduser() if override else Path.home() / HOME
