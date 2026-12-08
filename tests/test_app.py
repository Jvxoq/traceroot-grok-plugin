"""Grok home and configuration paths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from traceroot_grok import app, config

CODE = (
    "from traceroot_grok import config, state; print(config.CONFIG_FILE); print(state.STATE_ROOT)"
)


def test_home_defaults_to_grok(monkeypatch):
    monkeypatch.delenv("GROK_HOME", raising=False)
    assert app.home() == Path.home() / ".grok"


def test_grok_home_expands_a_leading_tilde(monkeypatch):
    """GROK_HOME=~/x must mean the home folder, not a "~" folder under the current one."""
    monkeypatch.setenv("GROK_HOME", "~/x")
    assert app.home() == Path.home() / "x"


def test_shared_switch_turns_tracing_off(isolated, monkeypatch):
    monkeypatch.setenv("TRACEROOT_ENABLED", "false")
    assert config.load_config().enabled is False


def test_grok_home_does_not_replace_a_folder_s_own_settings(isolated, tmp_path, monkeypatch):
    """GROK_HOME moves the home folder; a repo's own .grok file still counts."""
    monkeypatch.setenv("GROK_HOME", str(tmp_path / "grok-home"))
    path = tmp_path / "repo" / ".grok" / "traceroot.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"enabled": False}))
    assert config.load_config([str(tmp_path / "repo")]).enabled is False


@pytest.mark.parametrize("grok_home", [None, "grok-home"], ids=["default", "GROK_HOME"])
def test_real_import_order_gives_grok_its_folders(tmp_path, grok_home):
    home = tmp_path / grok_home if grok_home else tmp_path / ".grok"
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRACEROOT_")}
    env.pop("GROK_HOME", None)
    env["HOME"] = str(tmp_path)
    if grok_home:
        env["GROK_HOME"] = str(home)
    proc = subprocess.run(
        [sys.executable, "-c", CODE], capture_output=True, text=True, env=env, timeout=30
    )
    assert proc.returncode == 0
    assert proc.stdout.splitlines() == [
        str(home / "traceroot.json"),
        str(home / "state" / "traceroot"),
    ]
