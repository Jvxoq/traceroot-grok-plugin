"""The setup command that runs when the image is built, not in the job."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "hooks" / "traceroot_setup.py"


def run_setup(tmp_path, *, uv: str | None, home: Path | None = None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    if uv is not None:
        script = bin_dir / "uv"
        script.write_text(uv)
        script.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRACEROOT_")}
    env.pop("GROK_HOME", None)
    env.update(
        HOME=str(tmp_path),
        GROK_HOME=str(home or tmp_path / ".grok"),
        PATH=str(bin_dir),
    )
    return subprocess.run(
        [sys.executable, str(SETUP)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


READY_UV = "#!/bin/sh\necho ready\nexit 0\n"


def test_setup_is_ready_with_uv(tmp_path):
    proc = run_setup(tmp_path, uv=READY_UV)

    assert (proc.returncode, proc.stderr) == (0, "")
    assert "ready" in proc.stdout
    assert "GROK_SESSION_END_HOOKS_TIMEOUT_MS=10000" in proc.stdout


def test_setup_says_what_uv_could_not_install(tmp_path):
    proc = run_setup(tmp_path, uv="#!/bin/sh\necho 'the network is down' >&2\nexit 2\n")

    assert proc.returncode == 1
    assert "missing" in proc.stderr
    assert "the network is down" in proc.stderr


def load_setup():
    spec = importlib.util.spec_from_file_location("traceroot_setup", SETUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_without_uv_checks_the_packages_with_this_python(monkeypatch):
    setup = load_setup()
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="ready\n", stderr="")

    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    monkeypatch.setattr(setup.subprocess, "run", fake_run)

    assert setup._packages({}) == (True, "ready")
    assert seen[0][0] == sys.executable
    assert seen[0][-1] == "--setup"


def test_setup_without_uv_says_what_the_package_check_said(monkeypatch):
    setup = load_setup()
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, stdout="missing ImportError: no traceroot\n", stderr=""
        ),
    )

    ready, said = setup._packages({})

    assert not ready
    assert "missing ImportError: no traceroot" in said


def test_setup_reports_an_unwritable_state_folder(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a folder")

    proc = run_setup(tmp_path, uv=READY_UV, home=blocked)

    assert proc.returncode == 1
    assert "not writable" in proc.stderr


def test_real_hook_answers_setup_with_ready():
    """The setup command reads this answer, so run the hook itself, not a fake uv."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "hooks" / "traceroot_hook.py"), "--setup"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert (proc.returncode, proc.stdout.strip(), proc.stderr) == (0, "ready", "")
