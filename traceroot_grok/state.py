"""Per-conversation state on disk.

Layout: STATE_ROOT/<conversation_id>/
  .lock         flock target; every hook of one conversation takes turns
  .send-lock    flock target; one process at a time sends this conversation's turns
  state.json    which turns were already sent, cached git info
  events.jsonl  saved hook events
  notes.jsonl   Grok CLI turns being recorded, one note per turn
  pending/      one <turn key>.json per turn the server has not accepted yet
  sent-*.jsonl  spans of an unfinished turn the server already has, one line each
"""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import app
from .transcript import read_records

try:
    import fcntl
except ImportError:  # Windows: run without a lock rather than fail
    fcntl = None

STATE_ROOT = app.home() / "state" / "traceroot"

_DAY_NS = 24 * 3600 * 10**9
# Notes whose Stop never came (crash, killed process) are dropped once their chat and
# its subagents have been silent for this long. One turn can run for days.
# Turns the server never accepted are dropped after the same time.
EVENT_TTL_NS = 7 * _DAY_NS
# Unsent turns kept per conversation; the oldest goes first.
PENDING_MAX = 50
# A conversation's folder is removed after this long without a write.
UNUSED_TTL_NS = 30 * _DAY_NS
_LOCK_POLL_S = 0.1


@dataclass
class ConversationState:
    emitted_keys: list = field(default_factory=list)
    git_repo: str | None = None
    git_ref: str | None = None


def _safe(conversation_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", conversation_id)[:128] or "unknown"


def ensure_root() -> Path:
    """Create STATE_ROOT so only its owner can open it. This covers every file inside."""
    root = STATE_ROOT
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        if root.stat().st_mode & 0o077:  # a folder made by an earlier version
            os.chmod(root, 0o700)
    except OSError:
        pass  # tracing must not stop over this
    return root


def _dir(conversation_id: str) -> Path:
    d = ensure_root() / _safe(conversation_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _replace(f: Path, text: str) -> None:
    """Write a file in one step, so a killed hook never leaves half of it."""
    tmp = f.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, f)


@contextmanager
def conversation_lock(conversation_id: str):
    with open(_dir(conversation_id) / ".lock", "a+") as fh:  # closing the file unlocks it
        if fcntl:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield


@contextmanager
def send_lock(conversation_id: str, wait_s: float = 0):
    """Skip a chat another process is exporting, without blocking recording hooks."""
    with try_lock(_dir(conversation_id) / ".send-lock", wait_s) as acquired:
        yield acquired


@contextmanager
def try_lock(path: Path, wait_s: float = 0):
    give_up = time.monotonic() + wait_s
    with path.open("a+") as fh:
        while fcntl:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= give_up:
                    yield False
                    return
            time.sleep(_LOCK_POLL_S)
        yield True


def load_state(conversation_id: str) -> ConversationState:
    try:
        data = json.loads((_dir(conversation_id) / "state.json").read_text())
        known = {k: v for k, v in data.items() if k in ConversationState.__dataclass_fields__}
        return ConversationState(**known)
    except Exception:
        return ConversationState()


def save_state(conversation_id: str, st: ConversationState) -> None:
    _replace(_dir(conversation_id) / "state.json", json.dumps(asdict(st)))


def append_event(conversation_id: str, event: dict) -> None:
    """Append one event. Call with the conversation lock held."""
    with open(_dir(conversation_id) / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def read_events(conversation_id: str) -> list[dict]:
    return read_records(_dir(conversation_id) / "events.jsonl")


def write_events(conversation_id: str, events: list[dict]) -> None:
    """Replace the event file. Call with the conversation lock held."""
    text = "".join(json.dumps(e, default=str) + "\n" for e in events)
    _replace(_dir(conversation_id) / "events.jsonl", text)


def _notes_file(conversation_id: str) -> Path:
    return _dir(conversation_id) / "notes.jsonl"


def read_notes(conversation_id: str) -> list[dict]:
    return read_records(_notes_file(conversation_id))


def write_notes(conversation_id: str, notes: list[dict]) -> None:
    """Replace the note file. Call with the conversation lock held."""
    text = "".join(json.dumps(n, default=str) + "\n" for n in notes)
    _replace(_notes_file(conversation_id), text)


def list_notes() -> list[dict]:
    """Every saved note of every chat."""
    return [n for f in STATE_ROOT.glob("*/notes.jsonl") for n in read_records(f)]


def prune_notes(now_ns: int) -> None:
    """Drop notes with no sign of life for EVENT_TTL_NS."""
    for f in STATE_ROOT.glob("*/notes.jsonl"):
        cid = f.parent.name
        with conversation_lock(cid):
            notes = read_notes(cid)
            kept = [n for n in notes if now_ns - int(n.get("updated_ns") or 0) < EVENT_TTL_NS]
            if len(kept) != len(notes):
                write_notes(cid, kept)


def _sent_file(conversation_id: str, key: str, dest: str) -> Path:
    # A run that switches to another project starts over there.
    return _dir(conversation_id) / f"sent-{_safe(key)}-{dest}.jsonl"


def load_sent(conversation_id: str, key: str, dest: str) -> dict[str, dict]:
    records = read_records(_sent_file(conversation_id, key, dest))
    return {r["id"]: r for r in records if "id" in r and type(r.get("start")) is int}


def add_sent(conversation_id: str, key: str, dest: str, entries: list[dict]) -> None:
    # The newline goes first: a killed write leaves half a line, and it must not eat the next.
    text = "".join("\n" + json.dumps(e) for e in entries)
    with open(_sent_file(conversation_id, key, dest), "a", encoding="utf-8") as fh:
        fh.write(text)


def drop_sent(conversation_id: str, key: str, dest: str) -> None:
    _sent_file(conversation_id, key, dest).unlink(missing_ok=True)


def _remove_if_unused(d: Path) -> None:
    """Remove a conversation's folder, unless it was used lately or pending/ holds a file."""
    try:
        with conversation_lock(d.name):
            if time.time_ns() - max(f.stat().st_mtime_ns for f in d.iterdir()) < UNUSED_TTL_NS:
                return
            pending = d / "pending"
            if pending.exists():
                # A hook killed in the middle of save_pending leaves a .tmp file with a prompt in it.
                for tmp in pending.glob("*.tmp"):
                    tmp.unlink(missing_ok=True)
                pending.rmdir()  # fails if a turn is still in it, which keeps the folder
            # A hook killed in the middle of a write leaves a .tmp file.
            names = (
                "events.jsonl",
                "events.tmp",
                "notes.jsonl",
                "notes.tmp",
                "state.json",
                "state.tmp",
                ".send-lock",
                ".lock",
            )
            for f in [*(d / name for name in names), *d.glob("sent-*.jsonl")]:
                f.unlink(missing_ok=True)
            d.rmdir()
    except OSError:
        pass


def drop_stale_everywhere() -> None:
    """Drop expired notes, saved events and unused session folders."""
    for lock in STATE_ROOT.glob("*/.lock"):
        _remove_if_unused(lock.parent)
    now_ns = time.time_ns()
    prune_notes(now_ns)
    for file in STATE_ROOT.glob("*/events.jsonl"):
        cid = file.parent.name
        with conversation_lock(cid):
            events = read_events(cid)
            kept = [e for e in events if now_ns - int(e.get("ts_ns") or 0) < EVENT_TTL_NS]
            if len(kept) != len(events):
                write_events(cid, kept)
    # A pending write killed halfway leaves a .tmp file that no later write replaces.
    for file in [*STATE_ROOT.glob("*/sent-*.jsonl"), *STATE_ROOT.glob("*/pending/*.tmp")]:
        try:
            if now_ns - file.stat().st_mtime_ns >= EVENT_TTL_NS:
                file.unlink(missing_ok=True)
        except FileNotFoundError:
            pass


def _pending_dir(conversation_id: str) -> Path:
    d = _dir(conversation_id) / "pending"
    d.mkdir(exist_ok=True)
    return d


_PENDING_NAME = re.compile(r"\d{20}-(.+)")  # the stop time is zero-padded to 20 digits


def _key_of(f: Path) -> str | None:
    """The turn key in "<stop time>-<key>.json", or None for a name not in that shape."""
    m = _PENDING_NAME.fullmatch(f.stem)
    return m.group(1) if m else None


def _pending_file(conversation_id: str, key: str) -> Path | None:
    # Match the key part exactly: a glob on "*-1.json" also finds "...-turn-1.json".
    want = _safe(key)
    files = _pending_dir(conversation_id).glob("*.json")
    return next((f for f in files if _key_of(f) == want), None)


def save_pending(conversation_id: str, key: str, record: dict) -> list[str]:
    """Store a turn until the server accepts it. Call with the conversation lock held.

    File names start with the zero-padded stop time, so name order is age order.
    Returns the keys dropped to stay within PENDING_MAX.
    """
    d = _pending_dir(conversation_id)
    name = f"{int(record['stop_ns']):020d}-{_safe(key)}.json"
    _replace(d / name, json.dumps(record, default=str))
    dropped = [p for p in sorted(d.glob("*.json")) if _key_of(p)][:-PENDING_MAX]
    for old in dropped:
        old.unlink(missing_ok=True)
    return [_key_of(old) for old in dropped]


def load_pending(conversation_id: str, key: str) -> dict | None:
    f = _pending_file(conversation_id, key)
    return json.loads(f.read_text(encoding="utf-8")) if f else None


def replace_pending(conversation_id: str, key: str, record: dict) -> None:
    f = _pending_file(conversation_id, key)
    if f:
        _replace(f, json.dumps(record, default=str))


def pending_matches(conversation_id: str, key: str, record: dict) -> bool:
    """Check the revision before editing or removing a pending record under lock."""
    current = load_pending(conversation_id, key)
    return bool(current is not None and current.get("revision") == record.get("revision"))


def has_pending(conversation_id: str, key: str) -> bool:
    return _pending_file(conversation_id, key) is not None


def drop_pending(conversation_id: str, key: str) -> None:
    f = _pending_file(conversation_id, key)
    if f:
        f.unlink(missing_ok=True)


def requeue_pending(conversation_id: str, key: str, now_ns: int) -> None:
    """Move a turn to the back of the retry line. Call with the conversation lock held.

    Only the file name changes; the EVENT_TTL_NS limit still counts from the record's stop time.
    """
    f = _pending_file(conversation_id, key)
    if f:
        os.replace(f, f.with_name(f"{now_ns:020d}-{_safe(key)}.json"))


def session_pending(conversation_id: str) -> bool:
    """True if this conversation has an unsent turn."""
    return any(
        p.parent.parent.name == _safe(conversation_id) and _key_of(p)
        for p in STATE_ROOT.glob("*/pending/*.json")
    )


def list_pending(now_ns: int | None = None) -> list[dict]:
    """Every conversation's unsent turns, oldest first. Expired ones are deleted."""
    from .debug import debug_log  # debug imports this module

    now_ns = now_ns or time.time_ns()
    out = []
    for f in sorted(STATE_ROOT.glob("*/pending/*.json"), key=lambda f: f.name):
        if not _key_of(f):
            continue  # not a turn, so not ours to delete
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(rec, dict):
                raise ValueError("not a turn")
        except FileNotFoundError:
            continue  # another stop sent it meanwhile
        except Exception:
            f.unlink(missing_ok=True)
            debug_log(f"stop: dropped turn {f.stem}, its pending file is unreadable")
            continue
        if now_ns - int(rec.get("stop_ns") or 0) >= EVENT_TTL_NS:
            f.unlink(missing_ok=True)
            debug_log(f"stop: dropped turn {rec.get('key')}, unsent for too long")
            continue
        out.append(rec)
    return out
