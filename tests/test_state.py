import json
import os
import time

import pytest

from traceroot_grok import state


def test_old_state_file_still_loads(isolated):
    """A state.json written with only the original fields must keep its sent keys."""
    d = state.STATE_ROOT / "c1"
    d.mkdir(parents=True)
    (d / "state.json").write_text(
        json.dumps({"emitted_keys": ["g1"], "git_repo": "o/r", "git_ref": "abc"})
    )

    st = state.load_state("c1")

    assert st == state.ConversationState(emitted_keys=["g1"], git_repo="o/r", git_ref="abc")


def pending(key, stop_ns, cid="c1"):
    return {"conversation_id": cid, "key": key, "stop_ns": stop_ns}


def test_pending_kept_until_ttl(isolated):
    now = time.time_ns()
    state.save_pending("c1", "old", pending("old", now - state.EVENT_TTL_NS))
    state.save_pending("c1", "new", pending("new", now - state.EVENT_TTL_NS + 10**9))

    assert [r["key"] for r in state.list_pending(now)] == ["new"]
    assert not state.has_pending("c1", "old")


def test_pending_capped_oldest_dropped(isolated, monkeypatch):
    """Offline for days: the store must not grow without end."""
    monkeypatch.setattr(state, "PENDING_MAX", 2)
    now = time.time_ns()
    dropped = [state.save_pending("c1", f"k{n}", pending(f"k{n}", now + n)) for n in range(3)]

    assert (dropped, [r["key"] for r in state.list_pending(now)]) == (
        [[], [], ["k0"]],
        ["k1", "k2"],
    )


def test_pending_listed_oldest_first_across_conversations(isolated):
    now = time.time_ns()
    state.save_pending("c2", "b", pending("b", now + 2, "c2"))
    state.save_pending("c1", "a", pending("a", now + 1))

    assert [r["key"] for r in state.list_pending(now)] == ["a", "b"]


@pytest.mark.parametrize("content", ["{not json", "[]"])
def test_unreadable_pending_file_dropped(isolated, content):
    state.save_pending("c1", "k", pending("k", time.time_ns()))
    next((isolated / "state").glob("*/pending/*.json")).write_text(content)

    assert (state.list_pending(), state.has_pending("c1", "k")) == ([], False)


def test_pending_key_matched_exactly(isolated):
    """Key "1" must not find or delete the file of key "turn-1"."""
    now = time.time_ns()
    state.save_pending("c1", "turn-1", pending("turn-1", now))

    state.drop_pending("c1", "1")

    assert (state.has_pending("c1", "1"), [r["key"] for r in state.list_pending(now)]) == (
        False,
        ["turn-1"],
    )


def test_requeue_moves_turn_to_back(isolated):
    now = time.time_ns()
    state.save_pending("c1", "a", pending("a", now + 1))
    state.save_pending("c1", "b", pending("b", now + 2))

    state.requeue_pending("c1", "a", now + 3)

    assert [r["key"] for r in state.list_pending(now)] == ["b", "a"]


@pytest.fixture
def stray(isolated):
    """A file a user dropped in a conversation's pending/ dir, with no "-" in its name."""
    state.save_pending("c1", "k0", pending("k0", time.time_ns()))
    file = state.STATE_ROOT / "c1" / "pending" / "notes.json"
    file.write_text("{}")
    return file


def test_stray_pending_file_skipped_by_lookups(stray):
    """A file with no "-" in its name must not crash the stop hook's pending checks."""
    state.drop_pending("c1", "k0")

    assert (state.has_pending("c1", "k0"), state.has_pending("c1", "notes")) == (False, False)


def test_stray_pending_file_survives_cap_drop(isolated, stray, monkeypatch):
    """The cap drops old turns only, never a file that is not a turn."""
    monkeypatch.setattr(state, "PENDING_MAX", 1)
    now = time.time_ns()

    dropped = [state.save_pending("c1", f"k{n}", pending(f"k{n}", now + n)) for n in (1, 2)]

    assert (dropped, stray.exists()) == ([["k0"], ["k1"]], True)


def test_stray_pending_file_survives_listing(stray):
    assert ([r["key"] for r in state.list_pending()], stray.exists()) == (["k0"], True)


def age(cid, ns):
    """Make every file of a conversation look last written ns ago."""
    then = time.time_ns() - ns
    for f in (state.STATE_ROOT / cid).rglob("*"):
        os.utime(f, ns=(then, then))


def conversation(cid):
    with state.conversation_lock(cid):
        state.save_state(cid, state.ConversationState())
        state.write_events(cid, [])
        state.has_pending(cid, "k")  # creates pending/
    return state.STATE_ROOT / cid


def test_unused_conversation_folder_removed(isolated):
    old, recent = conversation("old"), conversation("recent")
    age("old", state.UNUSED_TTL_NS)
    age("recent", state.UNUSED_TTL_NS - 60 * 10**9)

    state.drop_stale_everywhere()

    assert (old.exists(), (recent / "state.json").exists()) == (False, True)


def test_unused_folder_with_half_written_files_removed(isolated):
    folder = conversation("old")
    for name in ("state.tmp", "events.tmp"):
        (folder / name).write_text("{")
    age("old", state.UNUSED_TTL_NS)

    state.drop_stale_everywhere()

    assert not folder.exists()


def test_unused_folder_with_pending_file_kept_whole(isolated):
    """An unsent turn, or a file the user put there, keeps its conversation's state."""
    folder = conversation("c1")
    (folder / "pending" / "notes.json").write_text("{}")
    age("c1", state.UNUSED_TTL_NS)

    state.drop_stale_everywhere()

    assert (folder / "pending" / "notes.json").exists() and (folder / "state.json").exists()


def mode(path):
    return path.stat().st_mode & 0o777


@pytest.fixture
def open_umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


def record_note():
    from traceroot_grok import emit

    emit.dispatch(
        {
            "hook_event_name": "UserPromptSubmit",
            "sessionId": "c1",
            "promptId": "g1",
            "prompt": "hi",
        }
    )


def test_new_state_folder_is_owner_only(isolated, open_umask, monkeypatch):
    monkeypatch.setattr(state.os, "chmod", lambda *args, **kwargs: None)

    record_note()

    assert mode(state.STATE_ROOT) == 0o700
    assert [(n["turn"], n["prompt"]) for n in state.read_notes("c1")] == [("g1", "hi")]


def test_old_wide_state_folder_is_tightened_and_files_kept(isolated):
    d = state.STATE_ROOT / "c1"
    d.mkdir(parents=True)
    (d / "state.json").write_text("{}")
    os.chmod(state.STATE_ROOT, 0o755)

    record_note()

    assert mode(state.STATE_ROOT) == 0o700
    assert (d / "state.json").exists()
    assert [(n["turn"], n["prompt"]) for n in state.read_notes("c1")] == [("g1", "hi")]


def test_parent_folders_keep_their_mode(isolated):
    os.chmod(isolated, 0o755)

    state.ensure_root()

    assert mode(isolated) == 0o755


def test_debug_log_first_write_makes_owner_only_folder(isolated, open_umask, monkeypatch):
    from traceroot_grok.debug import debug_log

    monkeypatch.setenv("TRACEROOT_PLUGIN_DEBUG", "1")

    debug_log("hello")

    assert mode(state.STATE_ROOT) == 0o700
    assert "hello" in (state.STATE_ROOT / "debug.log").read_text()


def test_note_still_recorded_when_chmod_fails(isolated, monkeypatch):
    state.STATE_ROOT.mkdir(parents=True)
    os.chmod(state.STATE_ROOT, 0o755)

    def deny(*args, **kwargs):
        raise PermissionError("no")

    monkeypatch.setattr(state.os, "chmod", deny)

    record_note()

    assert [(n["turn"], n["prompt"]) for n in state.read_notes("c1")] == [("g1", "hi")]
