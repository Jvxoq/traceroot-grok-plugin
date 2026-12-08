#!/usr/bin/env python3
"""Prepare a machine before a headless Grok run. Run this when the image is built.

It installs the worker's packages into the plugin's own cache, checks that the
state folder takes writes, and says what is missing. Exit code 1 means the image
is not ready, so a build fails early instead of the first run running out of time.

A hook never runs this, and it needs no API key.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
HOOK = PLUGIN / "hooks" / "traceroot_hook.py"
sys.path.insert(0, str(PLUGIN))

_PACKAGE_TIMEOUT_S = 600


def _packages(env: dict) -> tuple[bool, str]:
    """Install and import the worker's packages the same way the worker will."""
    if shutil.which("uv"):
        command = ["uv", "run", "--quiet", "--script", str(HOOK), "--setup"]
        hint = "uv could not install the worker's packages"
    elif sys.version_info >= (3, 11):  # noqa: UP036 - the hooks run on 3.9 too
        command = [sys.executable, str(HOOK), "--setup"]
        hint = "traceroot is not installed for python3"
    else:
        return False, "uv is not installed and python3 is older than 3.11"
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=_PACKAGE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"{hint}: {e}"
    if proc.returncode == 0 and proc.stdout.strip() == "ready":
        return True, "ready"
    said = (proc.stdout.strip() or proc.stderr.strip()).splitlines()
    return False, f"{hint}: {said[-1] if said else f'exit code {proc.returncode}'}"


def main() -> int:
    from traceroot_grok import state

    problems = []
    if sys.version_info < (3, 9):  # noqa: UP036 - the hooks run on 3.9 too
        problems.append(f"python3 is {sys.version.split()[0]}, and the hooks need 3.9 or newer")
    try:
        state.ensure_root()
        probe = state.STATE_ROOT / ".setup-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        problems.append(f"the state folder {state.STATE_ROOT} is not writable: {e}")
    # The sandbox blocks uv's usual cache, so the worker keeps its own beside the state.
    env = {**os.environ, "UV_CACHE_DIR": str(state.STATE_ROOT.parent / "traceroot-uv")}
    ready, said = _packages(env)
    if not ready:
        problems.append(said)
    if problems:
        for problem in problems:
            print(f"missing: {problem}", file=sys.stderr)
        return 1
    print("ready: the hooks can run, the state folder is writable and the worker's packages are in")
    print(
        "set GROK_SESSION_END_HOOKS_TIMEOUT_MS=10000 in the job, "
        "so SessionEnd can send the last turn"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
