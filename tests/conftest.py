import os

import pytest

from traceroot_grok import config, state


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Keep state, config and API key away from the real machine."""
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "nope.json")
    for name in [n for n in os.environ if n.startswith("TRACEROOT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setenv("GROK_HOME", str(tmp_path / "grok-home"))
    return tmp_path
