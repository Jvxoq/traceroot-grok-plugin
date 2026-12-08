"""The setup command that runs when the image is built, not in the job."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "hooks" / "traceroot_setup.py"


def run_setup(tmp_path, *, uv: str | None, home: Path | None = None, python: str | None = None):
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
        [python or sys.executable, str(SETUP)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


READY_UV = "#!/bin/sh\necho ready\nexit 0\n"


def fake_python(tmp_path, *, answer: str = "ready", code: int = 0) -> Path:
    """An interpreter that answers the package check, so the test needs no packages.

    It runs the setup script itself with the real interpreter, but keeps its own path
    as argv[0]. So the script's sys.executable is this fake, and its package check
    gets the canned answer instead of importing traceroot for real.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python3").symlink_to(sys.executable)
    fake = bin_dir / "python"
    fake.write_text(
        f"""#!/usr/bin/env python3
import os, sys
if sys.argv[1:2] == [{str(SETUP)!r}]:
    os.execv(os.path.realpath(sys.executable), [sys.argv[0], *sys.argv[1:]])
print({answer!r}, end="")
sys.exit({code})
"""
    )
    fake.chmod(0o755)
    return fake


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


def test_setup_without_uv_still_checks_the_packages(tmp_path):
    python = fake_python(tmp_path)

    proc = run_setup(tmp_path, uv=None, python=str(python))

    assert (proc.returncode, proc.stderr) == (0, "")


def test_setup_without_uv_says_what_the_package_check_said(tmp_path):
    python = fake_python(tmp_path, answer="missing ImportError: no traceroot", code=1)

    proc = run_setup(tmp_path, uv=None, python=str(python))

    assert proc.returncode == 1
    assert "missing ImportError: no traceroot" in proc.stderr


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
