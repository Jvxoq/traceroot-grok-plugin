import json
import tomllib
from pathlib import Path

from traceroot_grok.spans import SDK_VERSION

ROOT = Path(__file__).resolve().parent.parent


def test_grok_manifest_has_the_same_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    plugin = json.loads((ROOT / ".grok-plugin" / "plugin.json").read_text())["version"]

    assert plugin == project == SDK_VERSION
