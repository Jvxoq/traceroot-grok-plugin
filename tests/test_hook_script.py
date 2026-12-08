import io
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from traceroot_grok import emit

HOOK = Path(__file__).resolve().parents[1] / "hooks" / "traceroot_hook.py"


def _run(stdin: str, home: Path, *flags: str, **extra_env: str) -> subprocess.CompletedProcess:
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("TRACEROOT_") and k != "GROK_HOME"
    }
    return subprocess.run(
        [sys.executable, *flags, str(HOOK)],
        input=stdin,
        capture_output=True,
        text=True,
        env={**env, "HOME": str(home), **extra_env},
        timeout=30,
    )


def test_prompt_without_api_key_exits_quietly(tmp_path):
    payload = {
        "hook_event_name": "UserPromptSubmit",
        "sessionId": "c1",
        "promptId": "g1",
        "prompt": "hi",
    }
    proc = _run(json.dumps(payload), tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""


# ---------------------------------------------------------------------------
# Hook entry point
# ---------------------------------------------------------------------------


@pytest.fixture
def hook_main(monkeypatch, capsys):
    """Run the real hook script's main() in this process, with its own argv and stdin."""
    ns = runpy.run_path(str(HOOK))

    def run(argv=(), stdin="{}"):
        monkeypatch.setattr(sys, "argv", ["traceroot_hook.py", *argv])
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        assert ns["main"]() == 0
        return capsys.readouterr().out

    return run


def test_recover_runs_worker(hook_main, monkeypatch):
    seen = []
    monkeypatch.setattr(emit, "run_recovery", lambda: seen.append("recovered"))

    assert hook_main(("--recover",)) == ""
    assert seen == ["recovered"]


def test_grok_hook_prints_nothing(hook_main, isolated):
    out = hook_main((), '{"hook_event_name": "PostToolUse", "sessionId": "s1"}')

    assert out == ""


def test_grok_broken_payload_prints_nothing(hook_main):
    assert hook_main((), "not json") == ""


# ---------------------------------------------------------------------------
# The real folders, read in a fresh process like the hook does
# ---------------------------------------------------------------------------


def _folders(tmp_path, *extra: str, home="") -> list[str]:
    code = (
        "from traceroot_grok import config, state;"
        "print(config.CONFIG_FILE); print(state.STATE_ROOT)"
    )
    env = {**os.environ, "HOME": str(tmp_path / home) if home else str(tmp_path)}
    for name in [n for n in env if n.startswith("TRACEROOT_") or n == "GROK_HOME"]:
        del env[name]
    env.update(dict(pair.split("=", 1) for pair in extra))
    return subprocess.check_output([sys.executable, "-c", code], env=env, text=True).splitlines()


def test_grok_modules_read_the_grok_folders(tmp_path):
    assert _folders(tmp_path) == [
        str(tmp_path / ".grok" / "traceroot.json"),
        str(tmp_path / ".grok" / "state" / "traceroot"),
    ]


def test_grok_home_replaces_the_home_folder(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    assert _folders(tmp_path, f"GROK_HOME={elsewhere}") == [
        str(elsewhere / "traceroot.json"),
        str(elsewhere / "state" / "traceroot"),
    ]


def test_grok_hooks_file_uses_only_cli_events():
    """afterAgentThought and afterAgentResponse map to PostToolUse in the CLI,
    so listing them would run one tool call three times."""
    hooks = json.loads((HOOK.parent / "grok-hooks.json").read_text())["hooks"]

    assert set(hooks) == {
        "UserPromptSubmit",
        "PostToolUse",
        "PostToolUseFailure",
        "SubagentStart",
        "SubagentStop",
        "Stop",
        "StopFailure",
        "StopCancelled",
        "SessionEnd",
    }
    # The CLI wants the command inside a group. One flat entry makes it drop the whole file.
    command = {
        "type": "command",
        "command": 'python3 "${GROK_PLUGIN_ROOT}/hooks/traceroot_hook.py"',
        "timeout": 5,
    }
    assert all(groups == [{"hooks": [command]}] for groups in hooks.values())


def test_recording_hook_works_without_third_party_packages(tmp_path):
    # -S drops site-packages, so this fails if the prompt path imports them.
    # A fake shell keeps the detached worker and uv out of this subprocess test.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    shell = fake_bin / "sh"
    shell.write_text("#!/bin/sh\nexit 0\n")
    shell.chmod(0o755)
    payload = {
        "hook_event_name": "UserPromptSubmit",
        "sessionId": "c1",
        "promptId": "g1",
        "prompt": "hi",
    }
    proc = _run(
        json.dumps(payload),
        tmp_path,
        "-S",
        TRACEROOT_API_KEY="test-key",
        PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    )
    assert (proc.returncode, proc.stdout) == (0, "")
    note_file = tmp_path / ".grok" / "state" / "traceroot" / "c1" / "notes.jsonl"
    assert [
        (row["turn"], row["prompt"]) for row in map(json.loads, note_file.read_text().splitlines())
    ] == [("g1", "hi")]
