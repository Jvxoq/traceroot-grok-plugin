#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["traceroot>=0.5.1"]
# ///
"""Read Grok hook JSON from stdin. Always exit 0 without printing a reply.

Only `--setup` prints: the setup command runs it to check the worker's packages.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    try:
        if "--setup" in sys.argv[1:]:
            from traceroot_grok.setup import packages_status

            print(packages_status(), flush=True)  # os._exit below skips the flush
            return 0
        if "--recover" in sys.argv[1:]:
            from traceroot_grok.emit import run_recovery

            run_recovery()
            return 0
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        from traceroot_grok.emit import dispatch

        dispatch(payload)
    except Exception:
        try:
            from traceroot_grok.debug import debug_exc

            debug_exc("hook failed")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    main()
    # Skip atexit handlers: a send that timed out still runs on a daemon thread,
    # and the app waits on this process until it exits.
    os._exit(0)
