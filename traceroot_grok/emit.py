"""Run the recovery worker and send the pending trace queue."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from . import state as _state
from . import transcript as _t
from .config import load_config
from .debug import debug_log
from .text import TOKEN_ATTRS

_SEND_TIMEOUT_S = 5.0
_RETRY_PER_STOP = 3
_WORKER_BUDGET_S = 120.0
_SUBAGENT_WAIT_NS = 60 * 10**9
_WORKER_MAX_DELAY_S = 15.0
_WORKER_START_GRACE_S = 10.0
_HOOK = Path(__file__).resolve().parents[1] / "hooks" / "traceroot_hook.py"


def _exporter(cfg):
    # Imported here, like traceroot below: recording hooks run without them.
    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return OTLPSpanExporter(
        endpoint=f"{cfg.host_url.rstrip('/')}/api/v1/public/traces",
        headers={"Authorization": f"Bearer {cfg.api_key}"},
        timeout=_SEND_TIMEOUT_S,
        compression=Compression.Gzip,
    )


def _git(root: str, *args: str) -> str:
    """Output of a git command run in root, or "" if it fails."""
    import subprocess  # stop hook only, like traceroot

    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=2
        ).strip()
    except Exception:
        return ""


def _resolve_git(payload: dict, st) -> tuple:
    # Read on every stop: the commit moves when the agent or user commits mid-conversation.
    roots = payload.get("workspace_roots") or []
    ctx: dict = {}
    try:
        from traceroot import git_context

        if roots:  # with no folder open, the hook's own folder is not the user's repo
            ctx = git_context.git_context_from_files(roots[0])
            st.git_repo = ctx.get("git_repo") or st.git_repo
            st.git_ref = ctx.get("git_ref")
    except Exception:
        pass
    # traceroot reads only <root>/.git. In a worktree that is a file, and in a
    # subfolder of a repo it is missing, so ask git itself.
    if roots and not ctx.get("git_ref"):
        st.git_ref = _git(roots[0], "rev-parse", "HEAD") or st.git_ref
    if roots and not st.git_repo:
        url = _git(roots[0], "remote", "get-url", "origin")
        m = re.search(r"github\.com[:/](.+?)(?:\.git)?/?$", url)
        st.git_repo = m.group(1) if m else None
    # The workspace has no usable .git: fall back to what traceroot-py reads.
    env = os.environ
    repo = st.git_repo or env.get("TRACEROOT_GIT_REPO") or env.get("GITHUB_REPOSITORY") or None
    ref = st.git_ref or env.get("TRACEROOT_GIT_REF") or env.get("GITHUB_SHA") or None
    return repo, ref


def _dest(cfg) -> str:
    """Which project a turn belongs to, without storing the key itself."""
    return hashlib.sha256(f"{cfg.host_url.rstrip('/')}\n{cfg.api_key}".encode()).hexdigest()[:16]


def _export(cfg, spans) -> bool:
    """Post spans; True only if the server accepted them.

    The exporter's own timeout does not cover DNS, so the post runs on a daemon
    thread and a post still running after _SEND_TIMEOUT_S counts as failed.
    """
    from opentelemetry.sdk.trace.export import SpanExportResult

    # The exporter logs each retry to stderr; failures go to debug.log below instead.
    logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
    result: list = []
    # Log once per send when the key and traces would cross the network unencrypted.
    try:
        url = urlsplit(cfg.host_url)
        if url.scheme.lower() == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            debug_log("send: host_url is not https, so the API key and traces are sent unencrypted")
    except ValueError:
        pass

    def post():
        exp = _exporter(cfg)
        try:
            result.append(exp.export(spans))
        except Exception as e:
            debug_log(f"stop: export raised {type(e).__name__}: {e}")
        finally:
            exp.shutdown()

    th = threading.Thread(target=post, daemon=True)
    th.start()
    th.join(_SEND_TIMEOUT_S + 1)
    return result == [SpanExportResult.SUCCESS]


def dispatch(payload: dict) -> dict:
    from . import grok

    grok.handle_hook(payload)
    return {}


class _Pace:
    """Worker only: when each chat may be looked at again.

    A long run takes seconds to read, so it gets at most a tenth of the worker's time.
    """

    def __init__(self):
        self._next: dict = {}

    def due(self, what: tuple) -> bool:
        return time.monotonic() >= self._next.get(what, 0)

    def done(self, what: tuple, began: float, at_least_s: float = 0) -> None:
        now = time.monotonic()
        self._next[what] = now + max(at_least_s, 10 * (now - began))


def _worker_lock(cfg):
    return _state.try_lock(_state.STATE_ROOT / f".recovery-{_dest(cfg)}.lock")


def _spawn_hook(command: str, *args: str, env: dict | None = None) -> None:
    import subprocess

    extra = {"env": {**os.environ, **env}} if env else {}
    subprocess.Popen(
        ["sh", "-c", command, "sh", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        **extra,
    )


def _uv_env() -> dict:
    """The Grok sandbox blocks uv's usual cache, so the plugin keeps its own."""
    return {"UV_CACHE_DIR": str(_state.STATE_ROOT.parent / "traceroot-uv")}


def _start_recovery(cfg) -> None:
    """Keep dependency startup and recovery outside the app's hook process."""
    try:
        with _worker_lock(cfg) as available:
            if not available:
                return
            starting = _state.STATE_ROOT / f".recovery-{_dest(cfg)}.starting"
            if (
                starting.exists()
                and time.time_ns() - starting.stat().st_mtime_ns < _WORKER_START_GRACE_S * 10**9
            ):
                return
            _spawn_hook(
                'uv run --quiet --script "$1" --recover || python3 "$1" --recover',
                str(_HOOK),
                env=_uv_env(),
            )
            starting.touch()
    except OSError as e:
        debug_log(f"stop: could not start recovery: {type(e).__name__}")


_WAKE_POLL_S = 0.25


def _wake_time(wake: Path) -> int:
    """When an end hook last touched the wake file, 0 if never."""
    try:
        return wake.stat().st_mtime_ns
    except OSError:
        return 0


def _worker_sleep(seconds: float, wake: Path, seen: int) -> bool:
    """Sleep, but stop early and return True when an end hook touched the wake file.

    seen is the wake time from before the last pass, so a touch during that pass counts.
    """
    end = time.monotonic() + seconds
    while _wake_time(wake) == seen:
        left = end - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(_WAKE_POLL_S, left))
    return True


def run_recovery() -> None:
    # Whether tracing is on is up to each turn's folder, so it is checked per turn.
    cfg = load_config()
    if not cfg.api_key:
        return
    dest = _dest(cfg)
    with _worker_lock(cfg) as acquired:
        if not acquired:
            return
        deadline = time.monotonic() + _WORKER_BUDGET_S
        delay = 1.0
        pace = _Pace()
        more = False
        # A tool hook or the end hook touches the wake file, so a sleeping worker looks again at once.
        wake = _state.STATE_ROOT / ".wake"
        while deadline - time.monotonic() >= _SEND_TIMEOUT_S + 1:
            # A config file can change while the worker waits.
            current = load_config()
            if _dest(current) != dest:
                return
            seen = _wake_time(wake)
            _recover_lost(time.time_ns(), deadline - (_SEND_TIMEOUT_S + 1), pace)
            more = _send_pending(current, None, deadline, pace)
            _state.drop_stale_everywhere()
            woken = _worker_sleep(min(delay, max(0, deadline - time.monotonic())), wake, seen)
            delay = 1.0 if woken else min(delay * 2, _WORKER_MAX_DELAY_S)
        unfinished = _recover_lost(time.time_ns(), time.monotonic() + _SEND_TIMEOUT_S)
    # A parent can stop, or a turn can lose its stop, near the end of this worker's
    # lifetime, and a long turn can need more than one worker to send. Give it a fresh
    # worker, without restarting the clock for ordinary failures.
    recent = time.time_ns() - _SUBAGENT_WAIT_NS
    if (
        unfinished
        or more
        or any(
            max(rec["stop_ns"], rec.get("subagent_wait", {}).get("until", 0)) >= recent
            for rec in _pending_for(dest)
        )
    ):
        _start_recovery(cfg)


_WARM_RETRY_S = 600  # a warm-up still running (or killed) is not started again sooner


def _warm_uv() -> None:
    """Build the worker's uv environment in the background.

    uv downloads traceroot before the worker starts. The done marker is named
    after the hook script, so a plugin update that
    changes its dependencies warms again, and it is written only when uv
    succeeds, so a warm-up that failed (offline) is retried later.
    """
    hook = os.path.join(os.path.dirname(os.path.dirname(__file__)), "hooks", "traceroot_hook.py")
    try:
        with open(hook, "rb") as fh:
            tag = hashlib.sha256(fh.read()).hexdigest()[:12]
        done = _state.STATE_ROOT / f".uv-warmed-{tag}"
        started = _state.STATE_ROOT / f".uv-warming-{tag}"
        if done.exists() or (
            started.exists() and time.time() - started.stat().st_mtime < _WARM_RETRY_S
        ):
            return

        _state.ensure_root()
        started.touch()
        _spawn_hook(
            'uv run --quiet --script "$1" && touch "$2"',
            hook,
            str(done),
            env=_uv_env(),
        )
    except Exception as e:
        # The shell runs detached, so a missing uv or a failed download does not raise here.
        # Only errors like a missing sh or an unwritable state folder do. The worker
        # installs on its own or falls back to python3.
        debug_log(f"warm: could not start uv: {type(e).__name__}: {e}")


class _OutOfTimeError(Exception):
    """The turn is too big for the time left. The next hook or worker goes on with it."""


def _send(cfg, rec: dict, start_until: float, live: bool = False, running: bool = False) -> bool:
    """Send what the server does not have yet of a turn. Call with the send lock held.

    Each accepted request is written down, so a turn too big for one hook or worker
    goes on where the last one stopped. No request but the first starts after start_until.
    live: some of the turn is still going on, so its root stays back.
    """
    from . import send as _send_mod  # imports opentelemetry; stop hook only
    from . import spans as _s

    cid, key = rec["conversation_id"], rec["key"]
    dest = _dest(cfg)
    spans = _send_mod.collect_spans(
        f"{cid}:{key}",
        tuple(rec["git"]),
        rec.get("labels") or {},  # like usage, absent in turns stored by older versions
        lambda tracer, ids: _s.build_turn_spans(
            tracer,
            ids,
            _t.turn_from_dict(rec["turn"]),
            rec["events"],
            session_id=cid,
            model=rec["model"],
            status=rec["status"],
            stop_ns=rec["stop_ns"],
            max_chars=cfg.max_chars,
            usage=rec.get("usage"),
            live=live,
            running=running,
            exact=rec.get("exact_zeros", False),
            cost=rec.get("cost_total"),
        ),
        _state.load_sent(cid, key, dest),
    )
    batches = list(_send_mod.split_requests(spans))
    for i, batch in enumerate(batches):
        if i and time.monotonic() > start_until:
            raise _OutOfTimeError
        if running and _state.has_pending(cid, key):
            return False  # its stop came and waits for the send lock
        if not _export(cfg, batch):
            kept = "will try again" if live else "kept pending"
            debug_log(f"stop: send failed for turn {key}, {kept}, conversation={cid}")
            return False
        if live or i < len(batches) - 1 or rec.get("lost") or "revision" in rec:
            _state.add_sent(cid, key, dest, [_send_mod.sent_entry(s) for s in batch])
    if live:
        if spans:
            debug_log(f"live: sent {len(spans)} spans of turn {key}, conversation={cid}")
        return True
    if "revision" in rec:
        # A later Stop can replace the pending revision while this one is sending.
        with _state.conversation_lock(cid):
            if _state.pending_matches(cid, key, rec):
                if not rec.get("lost"):
                    st = _state.load_state(cid)
                    if key not in st.emitted_keys:
                        st.emitted_keys = (st.emitted_keys + [key])[-500:]
                        _state.save_state(cid, st)
                _state.drop_pending(cid, key)
        return True
    if rec.get("lost"):
        # The turn can go on after its lost send. Keep its key free and its sent list,
        # so the new steps add to the same trace instead of being dropped.
        with _state.conversation_lock(cid):
            _state.drop_pending(cid, key)
        debug_log(f"stop: sent lost turn {key} so far, {len(spans)} spans, conversation={cid}")
        return True
    with _state.conversation_lock(cid):
        st = _state.load_state(cid)
        if key not in st.emitted_keys:
            st.emitted_keys = (st.emitted_keys + [key])[-500:]
            _state.save_state(cid, st)
        _state.drop_pending(cid, key)
        _state.drop_sent(cid, key, dest)
    debug_log(f"stop: sent turn {key} with {len(spans)} spans, conversation={cid}")
    return True


def _finish_subagents(cfg, rec: dict, start_until: float, pace: _Pace | None) -> bool:
    """Refresh a deferred trace before its root goes out and freeze it for retries.

    Until then the worker sends what its background subagents have finished.
    """
    if not rec.get("subagent_wait"):
        return True
    from . import grok

    return grok.finish_subagents(cfg, rec, start_until, pace)


def _pending_for(dest: str):
    return (rec for rec in _state.list_pending() if rec.get("dest") == dest)


def _send_pending(cfg, first: dict | None, deadline: float, pace: _Pace | None = None) -> bool:
    """Send this turn, then up to _RETRY_PER_STOP older ones. Stop at the first failure.

    Only turns stored under this API key and host are retried. A failed turn moves
    to the back of the line, so one the server always rejects cannot block the rest.
    Older turns start only while a full send still fits before the deadline.
    Returns True if only time ran out.
    """
    dest = _dest(cfg)
    start_until = deadline - (_SEND_TIMEOUT_S + 1)
    first_key = first and (first["conversation_id"], first["key"])
    older = [r for r in _pending_for(dest) if (r["conversation_id"], r["key"]) != first_key]
    retries = 0
    for rec in ([first] if first else []) + older:
        is_retry = rec is not first
        if retries >= _RETRY_PER_STOP:
            return False
        if is_retry and not load_config(rec.get("workspace_roots")).enabled:
            continue  # switched off since
        if is_retry and time.monotonic() > start_until:
            debug_log("stop: out of time, older unsent turns wait for the next stop")
            return True
        ok = False
        try:
            cid, key = rec["conversation_id"], rec["key"]
            # The worker can be in the middle of sending this turn's last finished steps.
            with _state.send_lock(cid, 0 if is_retry else _SEND_TIMEOUT_S + 1) as acquired:
                if not acquired:
                    continue
                with _state.conversation_lock(cid):
                    rec = _state.load_pending(cid, key)
                    if rec and "revision" not in rec and key in _state.load_state(cid).emitted_keys:
                        continue
                if not rec or rec.get("dest") != dest:
                    continue
                if not _finish_subagents(cfg, rec, start_until, pace):
                    continue
                retries += is_retry
                try:
                    ok = _send(cfg, rec, start_until)
                finally:
                    if not ok:
                        with _state.conversation_lock(cid):
                            if _state.pending_matches(cid, key, rec):
                                _state.requeue_pending(cid, key, time.time_ns())
        except _OutOfTimeError:
            debug_log(f"stop: out of time, the rest of turn {rec['key']} goes out later")
            return True
        except ImportError as e:
            debug_log(f"stop: cannot send, {e.name} is not installed; install uv (see README)")
        except Exception as e:
            debug_log(f"stop: could not build turn {rec.get('key')}: {type(e).__name__}: {e}")
        if not ok:
            return False  # likely offline; the next stop tries again
    return False


def _turn_record(cfg, cid, key, turn, events, payload, stop_ns, git) -> dict:
    # Attributes for every span, so a trace is labelled before its root arrives.
    labels = {
        "traceroot.trace.user_id": cfg.user_id,
        "traceroot.environment": cfg.environment,
    }
    return {
        "conversation_id": cid,
        "key": key,
        "turn": asdict(turn),
        "events": events,
        "model": payload.get("model_id") or payload.get("model") or "",
        "status": payload.get("status") or "",
        "stop_ns": stop_ns,
        "git": list(git),
        "labels": {k: v for k, v in labels.items() if v},
        "workspace_roots": payload.get("workspace_roots"),
        "dest": _dest(cfg),
    }


def _queue_turn(cfg, cid, st, key, turn, events, payload, stop_ns, git) -> dict | None:
    """Store the trace before attempting a send. Call with the conversation lock held."""
    if key in st.emitted_keys or _state.has_pending(cid, key):
        return None
    rec = _turn_record(cfg, cid, key, turn, events, payload, stop_ns, git)
    for field in TOKEN_ATTRS:
        if field in payload:
            rec.setdefault("usage", {})[field] = payload[field]
    for old in _state.save_pending(cid, key, rec):
        debug_log(f"stop: dropped turn {old}, over {_state.PENDING_MAX} unsent")
    return rec


def _recover_lost(now_ns: int, deadline: float, pace: _Pace | None = None) -> bool:
    from . import grok

    return grok.collect(now_ns, deadline, pace)
