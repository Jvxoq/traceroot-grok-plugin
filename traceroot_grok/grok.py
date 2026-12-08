"""Grok CLI hooks, notes, subagents, and the worker's pass over the notes.

The CLI's hooks write a note per turn. A background worker reads the note and
the CLI transcript, builds the finished turn, saves it as pending and sends it.
Only turn_completed ends a turn: an end hook alone proves nothing, because
another plugin's hook can keep the agent working.

The Send half lives in emit.py, send.py, and spans.py. This module is
the CLI's Collect half: what a turn is, when it is over, and what its tokens are.
No third-party imports: hooks run under plain python3.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

from . import app
from . import grok_transcript as _gt
from . import state as _state
from .config import load_config
from .debug import debug_log
from .subagents import is_spawn_name
from .text import TOKEN_ATTRS, head
from .transcript import Step, Turn

PROMPT_EVENT = "UserPromptSubmit"
END_EVENTS = ("Stop", "StopFailure", "StopCancelled")
SESSION_END = "SessionEnd"
TOOL_EVENTS = ("PostToolUse", "PostToolUseFailure", "SubagentStop")
SUBAGENT_START = "SubagentStart"
_HOOK_NAMES = {
    name.replace("_", "").lower(): name
    for name in (PROMPT_EVENT, *END_EVENTS, SESSION_END, *TOOL_EVENTS, SUBAGENT_START)
}
# A turn that is over gets a quiet minute: a late turn_completed can still bring tokens.
LOST_QUIET_NS = 60 * 10**9
# Nothing says it is over, like a long silent build: this long without data ends it.
SILENT_NS = 30 * 60 * 10**9
# Finished steps go out after every tool call. The worker's own pacing limits its load.
LIVE_EVERY_S = 0.0
# The last hook may wait 8 s. Its own limit is 1.5 s unless the job sets the env var.
SESSION_END_WAIT_S = 8.0
SESSION_END_DEFAULT_S = 1.5
# The hook stops waiting this long before its own limit, so it can finish.
SESSION_END_MARGIN_S = 1.0
SESSION_END_TIMEOUT_ENV = "GROK_SESSION_END_HOOKS_TIMEOUT_MS"
DAEMON_USAGE_WAIT_NS = 2 * 10**9
TICKS_PER_USD = 10_000_000_000
TOTAL_KEYS = tuple(TOKEN_ATTRS)
_ERROR_REASONS = ("error", "rate_limit", "refusal")
WAKE = ".wake"
# What a subagent that still works needs to be read again.
_META_KEYS = (
    "subagent_id",
    "child_session_id",
    "subagent_type",
    "effective_model_id",
    "model",
    "prompt",
    "started_at",
    "file",
)


def _turn_id(payload: dict) -> str:
    return str(payload.get("promptId") or "")


def _session(payload: dict) -> str:
    return str(payload.get("sessionId") or "")


def _folders(source: dict) -> list:
    """The folder of a hook payload or a note, for its settings and git."""
    cwd = source.get("cwd")
    return [str(cwd)] if cwd else []


def _find_transcript(session: str) -> str:
    """A session's transcript, "" if it has none yet.

    The CLI names the folder above it after the working folder, in its own encoding.
    The session id is unique, so that name is not needed.
    """
    if not re.fullmatch(r"[\w.-]*\w[\w.-]*", session):
        return ""  # not a plain folder name
    found = (app.home() / "sessions").glob(f"*/{session}/updates.jsonl")
    return str(max(found, key=_mtime, default=""))


def _daemon_path(path: str) -> bool:
    return bool(path and Path(path).suffix == ".jsonl" and Path(path).name != "updates.jsonl")


def _find_daemon(session: str) -> str:
    if not re.fullmatch(r"[\w.-]*\w[\w.-]*", session):
        return ""
    projects = app.home() / "agent-host" / "projects"
    found = projects.glob(f"*/agent-transcripts/{session}/{session}.jsonl")
    return str(max(found, key=_mtime, default=""))


def _hook_daemon_path(payload: dict) -> str:
    path = str(payload.get("transcriptPath") or payload.get("transcript_path") or "")
    if path:
        return path if _daemon_path(path) else ""
    return _find_daemon(_session(payload))


def _size(path: str) -> int | None:
    if path:
        try:
            return Path(path).stat().st_size
        except OSError:
            pass
    return None


def _usage_file(session: str) -> Path | None:
    if re.fullmatch(r"[\w.-]*\w[\w.-]*", session):
        return app.home() / "agent-host" / "sessions" / session / "usage.json"
    return None


# ---------------------------------------------------------------------------
# Notes: one per turn, saved from the hooks
# ---------------------------------------------------------------------------


def _find(notes: list[dict], turn: str) -> dict | None:
    return next((n for n in notes if str(n.get("turn")) == turn), None)


def _put(notes: list[dict], note: dict) -> None:
    old = _find(notes, str(note.get("turn")))
    if old is not None:
        notes[notes.index(old)] = note
    else:
        notes.append(note)


def _save_note(cid: str, note: dict) -> None:
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        _put(notes, note)
        _state.write_notes(cid, notes)


def _drop_note(cid: str, turn: str) -> None:
    """Remove a note whose turn is complete. Call without the conversation lock."""
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        kept = [n for n in notes if str(n.get("turn")) != turn]
        if len(kept) != len(notes):
            _state.write_notes(cid, kept)


def _change(cid: str, turn: str, change) -> dict | None:
    """Update one note under the conversation lock. None if there is no such note."""
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        note = _find(notes, turn)
        if note is None:
            return None
        change(note)
        _state.write_notes(cid, notes)
        return note


def _touch_wake() -> None:
    try:
        _state.ensure_root()
        (_state.STATE_ROOT / WAKE).touch()
    except OSError:
        pass


def _start_worker(cfg) -> None:
    from . import emit  # emit imports grok lazily, so not at load time

    emit._start_recovery(cfg)


def _warm() -> None:
    from . import emit

    emit._warm_uv()


def _on_prompt(payload: dict) -> None:
    from .emit import _dest

    cfg = load_config(_folders(payload))
    cid, tid = _session(payload), _turn_id(payload)
    if not cfg.api_key or not cfg.enabled or not cid or not tid:
        return
    now = time.time_ns()
    daemon = _hook_daemon_path(payload)
    note = {
        "session": cid,
        "turn": tid,
        "start_ns": now,
        "prompt": str(payload.get("prompt") or ""),
        "cwd": str(payload.get("cwd") or ""),
        # Missing on a session's first prompt, when the file is not there yet.
        "transcript": str(payload.get("transcriptPath") or ""),
        "updated_ns": now,
        "daemon_start": _size(daemon) or 0,
        "dest": _dest(cfg),
    }
    if daemon:
        note["transcript"] = daemon
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        old = _find(notes, tid)
        if old:
            note["start_ns"] = old.get("start_ns") or now
            note["read"] = old.get("read", 0)
            note["daemon_start"] = old.get("daemon_start", note["daemon_start"])
            note["dest"] = old.get("dest", note["dest"])
            if "revision" in old:
                return
        _put(notes, note)
        _state.write_notes(cid, notes)
    _warm()
    _start_worker(cfg)


def _on_end(payload: dict, event: str) -> None:
    cfg = load_config(_folders(payload))
    cid, tid = _session(payload), _turn_id(payload)
    if not cid or not tid:
        return
    now = time.time_ns()
    status = {"Stop": "completed", "StopFailure": "error", "StopCancelled": "cancelled"}[event]
    # A normal Stop has a reason too ("end_turn"), which is no error.
    why = {"StopFailure": "error", "StopCancelled": "reason"}.get(event, "")
    error = str(payload.get(why) or "")
    answer = str(payload.get("lastAssistantMessage") or "")
    daemon = _hook_daemon_path(payload)
    if daemon:
        if cfg.api_key and cfg.enabled:
            _on_daemon_end(payload, daemon, cfg, status, error, answer, now)
        return
    git = _git(payload)

    def change(note):
        note["status"] = status
        note["error"] = error
        note["answer"] = answer
        note["git"] = git or note.get("git") or []
        note["updated_ns"] = now

    if _change(cid, tid, change):
        _touch_wake()
        _start_worker(cfg)


def _on_daemon_end(payload, path, cfg, status, error, answer, now) -> None:
    from .emit import _dest

    cid, tid = _session(payload), _turn_id(payload)
    dest = _dest(cfg)
    end = _size(path)
    git = _git(payload)
    active = payload.get("stopHookActive") is True or payload.get("stop_hook_active") is True
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        note = _find(notes, tid)
        if note is None:
            if _state.has_pending(cid, tid) or tid in _state.load_state(cid).emitted_keys:
                return
            preceding = [
                n
                for n in notes
                if n.get("transcript") == path and isinstance(n.get("daemon_end"), int)
            ]
            if not preceding or end is None:
                return
            last = max(preceding, key=lambda n: n.get("start_ns", 0))
            if last["daemon_end"] >= end or last.get("dest") != dest:
                return
            note = {
                "session": cid,
                "turn": tid,
                "cwd": str(payload.get("cwd") or ""),
                "start_ns": now,
                "events_from_ns": last["updated_ns"],
                "daemon_start": last["daemon_end"],
                "dest": dest,
                "inferred": True,
            }
            notes.append(note)
        if note.get("dest", dest) != dest:
            return
        if (
            note.get("revision")
            and note.get("daemon_end") == end
            and note.get("status") == status
            and note.get("answer") == answer
            and note.get("error") == error
            and note.get("stop_active") == active
        ):
            return
        note.update(
            transcript=path,
            status=status,
            error=error,
            answer=answer,
            git=git or note.get("git") or [],
            daemon_end=end,
            updated_ns=now,
            revision=max(now, int(note.get("revision") or 0) + 1),
            stop_active=active,
            dest=dest,
        )
        _state.write_notes(cid, notes)
    _touch_wake()
    _start_worker(cfg)


def _record_daemon_event(payload: dict, event: str, cfg) -> None:
    cid = _session(payload)
    path = _hook_daemon_path(payload)
    if not cid or not path:
        return
    from . import grok_daemon
    from .emit import _dest

    now = time.time_ns()
    if event in ("PostToolUse", "PostToolUseFailure"):
        saved = grok_daemon.tool_event(
            payload, failed=event == "PostToolUseFailure", ts_ns=now, max_chars=cfg.max_chars
        )
        if saved is None:
            return
    elif event in (SUBAGENT_START, "SubagentStop"):
        child = payload.get("subagentId")
        if not isinstance(child, str) or not re.fullmatch(r"[\w-]+", child):
            return
        saved = {
            "event": event,
            "ts_ns": now,
            "subagent_id": child,
            "turn": _turn_id(payload),
            "type": str(payload.get("subagentType") or ""),
        }
    else:
        return
    with _state.conversation_lock(cid):
        _state.append_event(cid, {**saved, "dest": _dest(cfg)})


def _git(payload: dict) -> list:
    from . import emit

    try:
        # The CLI gives the folder as cwd, not workspace_roots.
        roots = {"workspace_roots": _folders(payload)}
        repo, ref = emit._resolve_git(roots, _state.ConversationState())
        return [repo, ref]
    except Exception:
        return []


def _session_end_budget() -> float:
    """How long the last hook may wait: 8 s, or less than its own limit by a margin."""
    raw = os.environ.get(SESSION_END_TIMEOUT_ENV, "")
    try:
        given = int(raw) / 1000 if raw else 0
    except ValueError:
        given = 0
    limit = given or SESSION_END_DEFAULT_S
    return max(0.0, min(SESSION_END_WAIT_S, limit - SESSION_END_MARGIN_S))


def _on_session_end(payload: dict) -> None:
    """The last chance to send: mark the session ended, save, and wait briefly."""
    began = time.monotonic()
    cfg = load_config(_folders(payload))
    cid = _session(payload)
    if not cid:
        return
    now = time.time_ns()
    budget = _session_end_budget()
    # Tokens get up to 2 s from now. A budget that is too short skips that wait.
    waits = budget > DAEMON_USAGE_WAIT_NS / 10**9
    daemon = _hook_daemon_path(payload)
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        for note in notes:
            note["session_end"] = True  # not a sign of life: the turn's own times stay
            note["session_end_ns"] = now if waits else now - DAEMON_USAGE_WAIT_NS
            if daemon and not note.get("transcript"):
                note["transcript"] = daemon
        _state.write_notes(cid, notes)
        for rec in _state.list_pending():
            if rec.get("conversation_id") == cid:
                rec["session_end"] = True  # a subagent that still works is closed as it is
                _state.replace_pending(cid, rec["key"], rec)
    _touch_wake()
    _start_worker(cfg)
    if not cfg.api_key or not cfg.enabled:
        return
    until = began + budget
    # Save finished turns as pending, no packages here. A turn that waits for its tokens
    # is looked at again until its 2 s are over.
    while collect(time.time_ns(), until, None, send=False) and time.monotonic() < until:
        time.sleep(0.1)
    _touch_wake()  # again, for a worker that looked before they were saved
    while time.monotonic() < until and _session_pending(cid):
        time.sleep(0.1)


def _session_closed(note: dict, now_ns: int) -> bool:
    """The session ended. A turn that had its Stop first gets 2 s for its tokens."""
    if not note.get("session_end"):
        return False
    waited = now_ns - int(note.get("session_end_ns") or 0)
    return waited >= (DAEMON_USAGE_WAIT_NS if note.get("status") else 0)


def _session_pending(cid: str) -> bool:
    return _state.session_pending(cid)


def handle_hook(payload: dict) -> None:
    """One CLI hook. Never raises: the hook script always exits 0."""
    event = _HOOK_NAMES.get(str(payload.get("hook_event_name") or "").replace("_", "").lower())
    if event is None:
        event = _HOOK_NAMES.get(str(payload.get("hookEventName") or "").replace("_", "").lower())
    try:
        # A hook from inside a subagent has the subagent's own session and turn id. It can
        # start the worker, but never starts or ends a turn.
        inside = bool(payload.get("subagentType"))
        if event in (*TOOL_EVENTS, SUBAGENT_START) or (
            inside and event in (PROMPT_EVENT, SESSION_END, *END_EVENTS)
        ):
            cfg = load_config(_folders(payload))
            if cfg.api_key:
                if cfg.enabled:
                    _record_daemon_event(payload, event, cfg)
                    _touch_wake()  # the worker sends the steps that are finished
                _start_worker(cfg)
        elif event == PROMPT_EVENT:
            _on_prompt(payload)
        elif event == SESSION_END:
            _on_session_end(payload)
        elif event in END_EVENTS:
            _on_end(payload, event)
    except Exception as e:
        debug_log(f"grok: hook {event} failed: {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# The worker: collect notes into traces
# ---------------------------------------------------------------------------


def _mtime(path) -> int:
    if not path:
        return 0  # Path("") is the current folder
    try:
        return Path(path).stat().st_mtime_ns
    except (OSError, TypeError):
        return 0


def collect(now_ns: int, deadline: float, pace=None, send: bool = True) -> bool:
    """One worker pass over the notes. True while a turn still waits for an end.

    send=False only saves finished turns as pending: the hook has no packages.
    """
    unfinished = False
    for note in _state.list_notes():
        if time.monotonic() >= deadline:
            break
        key = ("note", note.get("session"), note.get("turn"))
        if pace and not pace.due(key):
            continue
        began = time.monotonic()
        try:
            unfinished |= _collect_note(note, now_ns, deadline, pace, send)
        except Exception as e:
            debug_log(f"grok: collect failed for {key}: {type(e).__name__}: {e}")
        if pace:
            pace.done(key, began)
    return unfinished


def _collect_note(note: dict, now_ns: int, deadline: float, pace, send: bool) -> bool:
    cfg = load_config(_folders(note))
    cid, tid = str(note.get("session") or ""), str(note.get("turn") or "")
    if not cfg.api_key or not cfg.enabled or not cid or not tid:
        return False
    path = note.get("transcript") or ""
    mtime = _mtime(path)
    if not mtime:
        path = note["transcript"] = _find_daemon(cid) or (
            path if _daemon_path(path) else _find_transcript(cid)
        )
        mtime = _mtime(path)
    if _daemon_path(path):
        return _collect_daemon(cfg, note, now_ns, deadline, pace, send)
    # A lost turn was already sent up to this file. Only new lines can add to it,
    # and a later hook starts a worker then. Reading it again every pass is waste.
    if note.get("lost_ns") and mtime <= int(note.get("read_mtime") or 0):
        return False
    start_ns = int(note.get("start_ns") or 0)
    upd = _gt.read_updates(path, tid, note.get("prompt") or "", start_ns)
    base = max(upd.last_ns, int(note.get("updated_ns") or 0))
    if upd.newer_working and upd.newer_ns:
        # A newer turn writing says nothing about ours: bound ours by its start.
        last = min(base, upd.newer_ns) if base else upd.newer_ns
    elif upd.newer_working:
        last = base
    else:
        last = max(base, mtime)
    quiet = now_ns - last
    over = upd.complete or upd.newer_working or bool(note.get("session_end"))
    if not over and quiet >= SILENT_NS:
        # The parent writes nothing while it waits for a subagent that works.
        ids = [str(m.get("child_session_id") or "") for m in _metas(note, upd).values()]
        quiet = now_ns - max([last, *(_mtime(_find_transcript(i)) for i in ids)])
    lost = not upd.complete and (
        _session_closed(note, now_ns) or (over and quiet >= LOST_QUIET_NS) or quiet >= SILENT_NS
    )

    if upd.complete or lost:
        note["read_mtime"] = mtime  # what was read, not what landed while reading
        return _build(cfg, note, upd, now_ns, deadline, pace, send, lost)
    if note.get("status"):
        return True  # an end hook came; the worker still waits for turn_completed
    if send and upd.turn:
        _live(cfg, note, upd, now_ns, deadline, pace)
    return False


def _collect_daemon(cfg, note: dict, now_ns: int, deadline: float, pace, send: bool) -> bool:
    from . import emit, grok_daemon

    cid, tid = note["session"], note["turn"]
    dest = emit._dest(cfg)
    revision = note.get("revision", 0)
    if note.get("dest", dest) != dest or note.get("built_revision") == revision:
        return False
    if note.get("status") == "cancelled" and note.get("error") == "hook_blocked":
        _commit_daemon(note, None)
        return False
    path = note["transcript"]
    start = note.get("daemon_start", 0)
    end = _size(path) or 0
    if note.get("daemon_end") is not None:
        end = min(end, note["daemon_end"])
    notes = _state.read_notes(cid)
    newer = [
        n
        for n in notes
        if n.get("start_ns", 0) > note["start_ns"]
        and n.get("transcript") in ("", path)
        and n.get("daemon_start", 0) > start
    ]
    limit = min((n["daemon_start"] for n in newer), default=None)
    if limit is not None:
        end = min(end, limit)
    ended = bool(revision)
    mtime = _mtime(path)
    last = max(mtime, int(note.get("updated_ns") or 0))
    if limit is not None:
        following = min(n["start_ns"] for n in newer)
        last = min(last, following)
    quiet = now_ns - last
    over = note.get("session_end") or limit is not None
    lost = not ended and (
        _session_closed(note, now_ns) or (over and quiet >= LOST_QUIET_NS) or quiet >= SILENT_NS
    )
    if not (ended or lost or send):
        return bool(over)
    events = [e for e in _state.read_events(cid) if e.get("dest") == dest]
    upd = grok_daemon.read_updates(
        path,
        start,
        end,
        events=events,
        usage_path=_usage_file(cid) if not lost else None,
        turn_id=tid,
        ended=ended,
    )
    if note.get("inferred") and (not upd.turn or not upd.turn.user_text):
        _commit_daemon(note, None)
        return False
    # The tokens get 2 s after the Stop, or after the session end if that came later.
    since = int(note.get("session_end_ns") or 0) or note["updated_ns"]
    if ended and not upd.usage and now_ns - since < DAEMON_USAGE_WAIT_NS:
        return True
    if note.get("status") in ("error", "cancelled"):
        upd.status = note["status"]
        upd.error = note.get("error") or "" if upd.status == "error" else ""
        upd.cancel = note.get("error") or "" if upd.status == "cancelled" else ""
    turn = upd.turn
    if turn is None and note.get("status"):
        turn = Turn(0, note.get("prompt") or "")
    if turn is None:
        if lost:
            _commit_daemon(note, None)
        return False
    turn.user_text = note.get("prompt") or turn.user_text
    if (ended or lost) and (
        not turn.steps or (note.get("answer") and not any(s.text for s in turn.steps))
    ):
        turn.steps.append(Step(note.get("answer") or ""))
    children = _daemon_subagents(note, upd, turn, events, dest, now_ns)
    stop_ns = note["updated_ns"] if ended else last
    rec = emit._turn_record(
        cfg,
        cid,
        tid,
        turn,
        _events(note, upd),
        {"model": upd.model, "status": note.get("status"), "workspace_roots": _folders(note)},
        stop_ns,
        note.get("git") or _git(note),
    )
    rec.update(revision=revision, usage=upd.usage, exact_zeros=bool(upd.usage), lost=lost)
    rec["session_end"] = bool(note.get("session_end"))
    rec["labels"].update(_labels(upd, note, lost))
    waiting = any(not child["over"] for child in children)
    if waiting:
        rec["subagent_wait"] = {"until": now_ns + LOST_QUIET_NS}
    if ended or lost:
        if _commit_daemon(note, rec) and send:
            emit._send_pending(cfg, rec, deadline, pace)
    elif not pace or pace.due(("live", cid, tid)):
        began = time.monotonic()
        with _state.send_lock(cid) as acquired:
            if acquired and not _state.has_pending(cid, tid):
                emit._send(cfg, rec, deadline, live=True, running=True)
        if pace:
            pace.done(("live", cid, tid), began, LIVE_EVERY_S)
    return waiting


def _commit_daemon(note: dict, rec: dict | None) -> bool:
    """Save a revision only if a newer hook or another worker has not overtaken it."""
    cid, tid = note["session"], note["turn"]
    revision = note.get("revision", 0)
    with _state.conversation_lock(cid):
        notes = _state.read_notes(cid)
        current = _find(notes, tid)
        if (
            current is None
            or current.get("revision", 0) != revision
            or current.get("built_revision") == revision
        ):
            return False
        if rec is None:
            notes.remove(current)
        else:
            pending = _state.load_pending(cid, tid)
            if pending:
                _state.replace_pending(cid, tid, rec)
            else:
                for old in _state.save_pending(cid, tid, rec):
                    debug_log(f"grok: dropped turn {old}, over {_state.PENDING_MAX} unsent")
            current["built_revision"] = revision
            current["transcript"] = note["transcript"]
            # Keep the newest finished turn for a second Stop or an automatic follow-up.
            finished = [n for n in notes if n.get("built_revision") == n.get("revision", 0)]
            newest = max(
                finished,
                key=lambda n: n.get("start_ns", 0),
            )
            notes = [n for n in notes if n is newest or n not in finished]
            first = min(n.get("events_from_ns", n.get("start_ns", 0)) for n in notes)
            events = _state.read_events(cid)
            kept = [e for e in events if e.get("ts_ns", 0) >= first]
            if len(kept) != len(events):
                _state.write_events(cid, kept)
        _state.write_notes(cid, notes)
    return rec is not None


def _daemon_subagents(note, upd, turn, events, dest, now_ns) -> list[dict]:
    by_call = {
        e["tool_use_id"]: e["subagent_id"]
        for e in upd.events
        if e.get("tool_use_id") and e.get("subagent_id")
    }
    starts = {
        e["subagent_id"]: e
        for e in events
        if e.get("event") == SUBAGENT_START and e.get("turn") == note["turn"]
    }
    children = []

    def take(sid: str) -> dict:
        event = starts.pop(sid, {})
        meta = {
            "daemon": True,
            "parent": note["session"],
            "path": note["transcript"],
            "dest": dest,
            "id": sid,
            "type": event.get("type", ""),
            "start_ns": event.get("ts_ns", note["start_ns"]),
        }
        child = _daemon_child(meta, now_ns)
        children.append(child)
        return child

    for step in turn.steps:
        for call in step.tool_calls:
            sid = by_call.get(call.get("id"))
            if (
                is_spawn_name(call.get("name"))
                and isinstance(sid, str)
                and re.fullmatch(r"[\w-]+", sid)
            ):
                call["subagent"] = take(sid)
    turn.subagents = [take(sid) for sid in list(starts)]
    return children


def _daemon_child(meta: dict, now_ns: int) -> dict:
    from . import grok_daemon

    sid = meta["id"]
    path = Path(meta["path"]).parent / "subagents" / sid / f"{sid}.jsonl"
    events = [e for e in _state.read_events(sid) if e.get("dest") == meta["dest"]]
    stop = max(
        (e["ts_ns"] for e in events if e.get("event") == "SubagentStop"),
        default=0,
    )
    upd = grok_daemon.read_updates(
        path, events=events, usage_path=_usage_file(meta["parent"]), turn_id=sid, ended=bool(stop)
    )
    over = bool(stop and (upd.usage or now_ns - stop >= DAEMON_USAGE_WAIT_NS))
    return {
        "id": sid,
        "type": meta["type"],
        "model": upd.model,
        "meta": meta,
        "over": over,
        "usage": upd.usage,
        "exact_zeros": bool(upd.usage),
        "turn": asdict(upd.turn or Turn(0, "")),
        "events": upd.events,
        "stop": {"status": "completed" if stop else "", "ts_ns": stop},
        "end_ns": max(stop, _mtime(path), upd.last_ns),
    }


def _status(upd) -> str:
    if not upd.complete:
        return ""
    if upd.status in ("cancelled", "max_turn_requests"):
        return "cancelled"
    # An error can also come with another stop reason, like an answer that was cut.
    return "error" if upd.error or upd.status in _ERROR_REASONS else "completed"


def _reply_turn(note: dict, upd) -> Turn | None:
    """The turn to send. None for a prompt that another hook blocked, or that never ran."""
    if upd.blocked:
        return None
    answer = note.get("answer") or ""
    if not upd.turn:
        return Turn(0, note.get("prompt") or "", [Step(answer)]) if answer else None
    if not upd.turn.steps and answer:
        upd.turn.steps = [Step(answer)]
    return upd.turn


def _events(note: dict, upd) -> list[dict]:
    """The turn's hook events as the span builder knows them: its start and tool results."""
    start = {"event": "beforeSubmitPrompt", "ts_ns": int(note.get("start_ns") or 0)}
    return [start, *upd.events]


def _payload(cfg, note: dict, upd, lost: bool) -> dict:
    out = {
        "model": upd.model,
        "status": _status(upd) or note.get("status") or "",
        "workspace_roots": _folders(note),
    }
    if not lost:
        out.update(upd.usage)
    return out


def _labels(upd, note: dict, lost: bool) -> dict:
    tag = app.TAG
    out = {}
    status, saved = _status(upd) or note.get("status"), str(note.get("error") or "")
    if status == "cancelled":
        out[f"{tag}.cancel_reason"] = upd.cancel or saved or "cancelled"
    elif status == "error":
        out[f"{tag}.error_kind"] = upd.error or saved or upd.status or "error"
    if upd.incomplete:
        out[f"{tag}.incomplete"] = True
    if lost:
        out[f"{tag}.lost"] = True
    return out


def _stop_ns(note: dict, upd, lost: bool) -> int:
    """When the turn ended: its last line or hook. A lost turn ends at its last saved line."""
    if upd.complete and upd.last_ns:
        return upd.last_ns  # later lines, like a subagent's end, are not this turn's
    last = max(upd.last_ns, int(note.get("updated_ns") or 0))
    if lost or upd.newer_ns:
        return last  # a newer turn's file time is not this turn's end
    return max(last, _mtime(note.get("transcript")))


def _decorate(rec: dict, note: dict, upd, waiting: bool, lost: bool) -> None:
    rec["labels"] = {**rec.get("labels", {}), **_labels(upd, note, lost)}
    rec["usage"] = dict(rec.get("usage") or {})
    if not lost:
        rec["usage"].update({k: v for k, v in upd.usage.items() if k not in rec["usage"]})
    rec["exact_zeros"] = any(True for _ in _children(rec.get("turn") or {}))
    known_cost = not (lost or upd.incomplete)
    rec["cost_ticks"] = (upd.cost or None) if known_cost else None
    rec["cost_total"] = _gt.cost_usd(upd.cost) if rec["cost_ticks"] else None
    rec["incomplete"] = upd.incomplete
    rec["session_end"] = bool(note.get("session_end"))
    if waiting:
        rec["subagent_wait"] = {"until": time.time_ns() + 60 * 10**9}
    if lost:
        rec["lost"] = True


def _build(
    cfg, note: dict, upd, now_ns: int, deadline: float, pace, send: bool, lost: bool
) -> bool:
    from . import emit

    cid, tid = note["session"], note["turn"]
    read_before = int(note.get("read") or 0)
    turn = _reply_turn(note, upd)
    waiting, rec = False, None
    if turn is not None:
        subs = _subagents(note, upd, turn, now_ns)
        waiting = any(not s.get("over") for s in subs)
        payload = _payload(cfg, note, upd, lost)
        stop_ns = _stop_ns(note, upd, lost)
        git = note.get("git") or _git(note)
        with _state.conversation_lock(cid):
            st = _state.load_state(cid)
            events = _events(note, upd)
            rec = emit._queue_turn(cfg, cid, st, tid, turn, events, payload, stop_ns, git)
            if rec:
                _decorate(rec, note, upd, waiting, lost)
                if subs and not waiting:
                    _split(rec)
                _state.replace_pending(cid, tid, rec)
            _state.save_state(cid, st)
    # A note lives until its turn has a turn_completed. A lost turn stays, because
    # it can go on, but only new lines move its time, so the 7-day prune reaches it.
    note["read"] = upd.lines
    if upd.lines > read_before:
        note["updated_ns"] = max(int(note.get("updated_ns") or 0), upd.last_ns)
    if lost:
        note["lost_ns"] = now_ns
    if upd.complete:
        _drop_note(cid, tid)
    else:
        _save_note(cid, note)
    if rec and send:
        emit._send_pending(cfg, rec, deadline, pace)
    return waiting or (bool(note.get("status")) and not upd.complete and not lost)


def _live(cfg, note: dict, upd, now_ns: int, deadline: float, pace) -> None:
    from . import emit

    key = ("live", note.get("session"), note.get("turn"))
    if pace and not pace.due(key):
        return
    turn = upd.turn
    if turn is None:
        return
    _subagents(note, upd, turn, now_ns)  # links the children into the turn
    payload = _payload(cfg, note, upd, lost=False)
    rec = emit._turn_record(
        cfg,
        note["session"],
        note["turn"],
        turn,
        _events(note, upd),
        payload,
        max(upd.last_ns, int(note.get("updated_ns") or 0)),
        note.get("git") or [],
    )
    _decorate(rec, note, upd, waiting=False, lost=False)
    began = time.monotonic()
    with _state.send_lock(note["session"]) as acquired:
        if not acquired:
            return
        if not _state.has_pending(note["session"], note["turn"]):
            try:
                emit._send(cfg, rec, deadline, live=True, running=True)
            except Exception as e:
                debug_log(f"grok: live send failed: {type(e).__name__}: {e}")
    if pace:
        pace.done(key, began, LIVE_EVERY_S)


# ---------------------------------------------------------------------------
# Subagents: find each run, link it to its spawn_subagent call, split the tokens
# ---------------------------------------------------------------------------


def _read_json(path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _call_prompt(call: dict) -> str:
    args = call.get("input")
    return head(args.get("prompt")) if isinstance(args, dict) else ""


def _metas(note: dict, upd) -> dict[str, dict]:
    """The subagents this turn started: id -> what the CLI saved about it.

    The parent's transcript names the turn that started each one. The result of a
    spawn call proves it too. meta.json adds the prompt, the times and the status.
    """
    out = {sid: dict(line) for sid, line in upd.spawned.items()}
    for event in upd.events:
        if event.get("subagent_id"):
            out.setdefault(event["subagent_id"], {})
    path = note.get("transcript")
    files = Path(path).parent.glob("subagents/*/meta.json") if path else ()
    for file in files:
        meta = _read_json(file)
        sid = str(meta.get("subagent_id") or file.parent.name)
        if sid in out:
            out[sid].update(meta, file=str(file))
    return {sid: {**meta, "subagent_id": sid} for sid, meta in out.items()}


def _child(meta: dict, now_ns: int) -> dict:
    """Read one subagent. It is a session of its own, in its own folder."""
    since = _gt.ns(meta.get("started_at"))
    upd = _gt.read_run(_find_transcript(str(meta.get("child_session_id") or "")), since)
    prompt = str(meta.get("prompt") or "")
    turn = upd.turn or Turn(0, prompt, [])
    turn.user_text = turn.user_text or prompt
    saved = str(meta.get("status") or "")
    if saved in ("", "running"):
        # With no saved status, its transcript is all there is.
        over = upd.complete and not saved
    else:
        # Its last lines can still be on their way. A cancelled one may never write an end.
        last = max(upd.last_ns, since, _gt.ns(meta.get("completed_at")))
        over = upd.complete or now_ns - last >= LOST_QUIET_NS
    status = {"failed": "error", "running": ""}.get(saved, saved) or _status(upd)
    return {
        "id": meta["subagent_id"],
        "type": str(meta.get("subagent_type") or ""),
        "model": str(meta.get("effective_model_id") or meta.get("model") or upd.model),
        "meta": {k: v for k, v in meta.items() if k in _META_KEYS},
        "over": over,
        "error": str(meta.get("error") or "") or upd.error,
        "usage": upd.usage if upd.complete else {},
        "cost": upd.cost,
        "finished_ns": upd.last_ns if upd.complete else 0,
        "turn": asdict(turn),
        "events": upd.events,
        "stop": {"status": status},
        "end_ns": upd.last_ns,
    }


def _refresh(sub: dict, now_ns: int) -> None:
    """Read a subagent that still works again: its new steps, its end and its tokens."""
    saved = sub.get("meta") or {"subagent_id": sub["id"]}
    if saved.get("daemon"):
        new = _daemon_child(saved, now_ns)
        if new["end_ns"] >= int(sub.get("end_ns") or 0):
            sub.update(new)
        return
    meta = {**saved, **(_read_json(saved["file"]) if saved.get("file") else {})}
    # A later turn can wake the same subagent, which starts a new run. Ours began here.
    meta["started_at"] = saved.get("started_at") or meta.get("started_at")
    new = _child(meta, now_ns)
    if new["end_ns"] >= int(sub.get("end_ns") or 0):  # else its session was deleted
        sub.update(new)


def _subagents(note: dict, upd, turn: Turn, now_ns: int) -> list[dict]:
    """Find this turn's subagent runs, hang known ones on their call, return all."""
    metas = _metas(note, upd)
    spawns = [c for s in turn.steps for c in s.tool_calls if is_spawn_name(c.get("name"))]
    ids = {e.get("tool_use_id"): e.get("subagent_id") for e in upd.events}
    left = dict(metas)
    children = []

    def take(sid: str) -> dict:
        children.append(_child(left.pop(sid), now_ns))
        return children[-1]

    for call in spawns:
        sid = ids.get(call.get("id"))
        if sid in left:
            call["subagent"] = take(sid)
    for call in spawns:
        prompt = _call_prompt(call)
        if call.get("subagent") or not prompt:
            continue
        # A failed call has no id. Only one call and one run with that prompt is sure.
        same_calls = [c for c in spawns if _call_prompt(c) == prompt]
        same = [sid for sid, m in metas.items() if head(m.get("prompt")) == prompt]
        if len(same_calls) == 1 and len(same) == 1 and same[0] in left:
            call["subagent"] = take(same[0])
    turn.subagents = [take(sid) for sid in list(left)]
    return children


def _children(turn: dict):
    """Every subagent stored in a turn, attached to a call or under the turn."""
    for step in turn.get("steps") or []:
        for call in step.get("tool_calls") or []:
            child = call.get("subagent")
            if child:
                yield child
                yield from _children(child.get("turn") or {})
    for child in turn.get("subagents") or []:
        yield child
        yield from _children(child.get("turn") or {})


def finish_subagents(cfg, rec: dict, start_until: float, pace) -> bool:
    """True when the root can go. Splits tokens once, when every subagent is over."""
    subs = list(_children(rec.get("turn") or {}))
    for sub in subs:
        if not sub.get("over"):
            _refresh(sub, time.time_ns())
    if any(not s.get("over") for s in subs):
        # A background child gets 30 quiet minutes. One never seen at work gets a minute.
        still = [s for s in subs if not s.get("over")]
        seen = [s.get("end_ns") or 0 for s in still]
        last = max(seen) if any(seen) else int(rec.get("stop_ns") or 0)
        until = last + (SILENT_NS if any(seen) else LOST_QUIET_NS)
        wait = rec.get("subagent_wait") or {}
        if time.time_ns() < until and not rec.get("session_end"):
            if until - int(wait.get("until") or 0) > LOST_QUIET_NS:
                wait["until"] = until
                rec["subagent_wait"] = wait
                _save(rec)
            live_key = ("live", rec["conversation_id"], rec["key"])
            if pace and pace.due(live_key):
                # Send the child's finished steps while the parent waits for it.
                began = time.monotonic()
                try:
                    from . import emit

                    emit._send(cfg, rec, start_until, live=True)
                except Exception as e:
                    debug_log(f"grok: live subagent send failed: {type(e).__name__}: {e}")
                pace.done(live_key, began, LIVE_EVERY_S)
            return False
        for sub in still:
            sub["over"] = True  # its wait is over: send what we have and close the trace
    _close(rec)
    _save(rec, _close)
    return True


def _close(rec: dict) -> None:
    """Mark every child over, split once, and let the root go. Safe to run again."""
    for sub in _children(rec.get("turn") or {}):
        sub["over"] = True
    if "revision" not in rec and not rec.get("split"):
        _split(rec)
    rec.pop("subagent_wait", None)


def _save(rec: dict, apply=None) -> bool:
    """Save rec if it is still the newest copy, else retry on the copy on disk.

    A worker can save a newer revision between our read and this write. Writing our
    stale copy would undo it, and giving up would lose our change: a closed child
    would wait again for its 30 quiet minutes, which a throwaway CI machine never
    reaches. So on a mismatch, apply our change to the fresh copy instead.
    """
    cid, key = rec["conversation_id"], rec["key"]
    with _state.conversation_lock(cid):
        if _state.pending_matches(cid, key, rec):
            _state.replace_pending(cid, key, rec)
            return True
        fresh = _state.load_pending(cid, key)
        if fresh is None or apply is None:
            return False
        apply(fresh)
        _state.replace_pending(cid, key, fresh)
        return True


def _split(rec: dict) -> None:
    """Take each subagent's counts off the parent's total once, and the cost too."""
    total = dict(rec.get("usage") or {})
    subs = list(_children(rec.get("turn") or {}))
    incomplete = bool(rec.get("incomplete"))
    done_ns = int(rec.get("stop_ns") or 0)
    for sub in subs if total else ():  # a lost turn has no total to take from
        if incomplete and int(sub.get("finished_ns") or 0) > done_ns:
            continue  # it finished after the total was made, so it is not in it
        own = dict(sub.get("usage") or {})
        if not own or any(total.get(k, 0) - v < 0 for k, v in own.items()):
            # No count, or more than the parent has: it stays on the parent.
            sub["usage"] = dict.fromkeys(TOTAL_KEYS, 0)
            continue
        for k, v in own.items():
            total[k] = total.get(k, 0) - v

    cost = rec.get("cost_ticks")
    shares = [s.get("cost") or 0 for s in subs]
    known = cost is not None and all(shares) and sum(shares) <= cost
    for sub, share in zip(subs, shares):
        sub["cost_total"] = share / TICKS_PER_USD if known else None  # None sends no cost
    rec["usage"] = total
    rec["cost_total"] = (cost - sum(shares)) / TICKS_PER_USD if known else None
    rec["exact_zeros"] = True
    rec["split"] = True
