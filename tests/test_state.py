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


@pytest.fixture(params=["notes.json", "backup-old.json", "2026-backup.json"])
def stray(isolated, request):
    """A file a user dropped in a conversation's pending/ dir.

    It has no "-", or a "-" with no 20-digit stop time before it. Neither is a turn.
    """
    state.save_pending("c1", "k0", pending("k0", time.time_ns()))
    file = state.STATE_ROOT / "c1" / "pending" / request.param
    file.write_text("{}")
    return file


def test_stray_pending_file_skipped_by_lookups(stray):
    """A stray file must not count as a turn in the stop hook's pending checks."""
    state.drop_pending("c1", "k0")

    assert (
        state.has_pending("c1", "k0"),
        state.has_pending("c1", stray.stem.split("-")[-1]),
        state.session_pending("c1"),
    ) == (False, False, False)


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


def test_unused_folder_with_killed_pending_write_removed(isolated):
    """A hook killed before its rename leaves a .tmp with the prompt in it. It must not stay."""
    folder = conversation("old")
    state.save_pending("old", "k", pending("k", time.time_ns(), "old"))
    state.drop_pending("old", "k")
    leftover = folder / "pending" / f"{1:020d}-k.tmp"
    leftover.write_text('{"prompt": "secret"}')
    age("old", state.UNUSED_TTL_NS)

    state.drop_stale_everywhere()

    assert not folder.exists()


def test_old_pending_tmp_removed_in_a_live_conversation(isolated):
    """The folder is in use, so only the 7 day rule can remove the leftover."""
    folder = conversation("c1")
    old, fresh = (folder / "pending" / f"{n:020d}-k.tmp" for n in (1, 2))
    old.write_text("{}")
    fresh.write_text("{}")
    then = time.time_ns() - state.EVENT_TTL_NS
    os.utime(old, ns=(then, then))

    state.drop_stale_everywhere()

    assert (old.exists(), fresh.exists(), (folder / "state.json").exists()) == (False, True, True)


def test_prune_notes_drops_notes_silent_for_seven_days(isolated):
    now = time.time_ns()
    day = 24 * 3600 * 10**9
    with state.conversation_lock("c1"):
        state.write_notes(
            "c1",
            [
                {"turn": "old", "updated_ns": now - 7 * day},
                {"turn": "new", "updated_ns": now - 7 * day + 60 * 10**9},
                {"turn": "never-updated"},
            ],
        )

    state.prune_notes(now)

    assert [n["turn"] for n in state.read_notes("c1")] == ["new"]


def test_list_notes_reads_every_conversation(isolated):
    for cid in ("c1", "c2"):
        with state.conversation_lock(cid):
            state.write_notes(cid, [{"turn": cid}])

    assert sorted(n["turn"] for n in state.list_notes()) == ["c1", "c2"]


def test_sent_spans_are_remembered_per_run_and_destination(isolated):
    state.add_sent("c1", "turn-1", "cloud", [{"id": "a", "start": 1}, {"id": "b", "start": 2}])
    state.add_sent("c1", "turn-1", "cloud", [{"id": "c", "start": 3}])

    assert set(state.load_sent("c1", "turn-1", "cloud")) == {"a", "b", "c"}
    assert state.load_sent("c1", "turn-1", "other") == {}
    assert state.load_sent("c1", "turn-2", "cloud") == {}


def test_sent_file_with_half_a_line_still_takes_the_next_entry(isolated):
    """A killed write leaves half a line. The next add must not be eaten by it."""
    state.add_sent("c1", "k", "cloud", [{"id": "a", "start": 1}])
    sent = next((state.STATE_ROOT / "c1").glob("sent-*.jsonl"))
    with open(sent, "a", encoding="utf-8") as fh:
        fh.write('\n{"id": "half", "sta')

    state.add_sent("c1", "k", "cloud", [{"id": "b", "start": 2}])

    assert set(state.load_sent("c1", "k", "cloud")) == {"a", "b"}


def test_sent_entries_without_an_id_or_an_integer_start_are_ignored(isolated):
    entries = [{"id": "ok", "start": 1}, {"start": 2}, {"id": "x", "start": "1"}, {"id": "y"}]
    state.add_sent("c1", "k", "cloud", entries)

    assert set(state.load_sent("c1", "k", "cloud")) == {"ok"}


def test_drop_sent_forgets_the_run(isolated):
    state.add_sent("c1", "k", "cloud", [{"id": "a", "start": 1}])

    state.drop_sent("c1", "k", "cloud")
    state.drop_sent("c1", "k", "cloud")  # already gone is fine

    assert state.load_sent("c1", "k", "cloud") == {}


def test_old_sent_file_removed_by_cleanup(isolated):
    state.add_sent("c1", "k", "cloud", [{"id": "a", "start": 1}])
    age("c1", state.EVENT_TTL_NS)

    state.drop_stale_everywhere()

    assert state.load_sent("c1", "k", "cloud") == {}


def test_send_lock_is_taken_by_one_process_at_a_time(isolated):
    with state.send_lock("c1") as first, state.send_lock("c1") as held_twice:
        pass
    with state.send_lock("c1") as again:
        pass

    assert (first, held_twice, again) == (True, False, True)


def test_try_lock_waits_for_a_lock_that_is_released_in_time(isolated, tmp_path):
    import threading

    path = tmp_path / "x.lock"
    ready, release = threading.Event(), threading.Event()

    def hold():
        with state.try_lock(path):
            ready.set()
            release.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    ready.wait(5)
    threading.Timer(0.3, release.set).start()
    try:
        with state.try_lock(path, wait_s=5) as acquired:
            assert acquired is True
    finally:
        release.set()
        thread.join()


def test_conversation_lock_makes_hooks_take_turns(isolated):
    import threading

    order = []
    inside, release = threading.Event(), threading.Event()

    def first():
        with state.conversation_lock("c1"):
            order.append("first in")
            inside.set()
            release.wait(5)
            order.append("first out")

    def second():
        with state.conversation_lock("c1"):
            order.append("second in")

    t1 = threading.Thread(target=first)
    t1.start()
    inside.wait(5)
    t2 = threading.Thread(target=second)
    t2.start()
    time.sleep(0.2)  # the second hook is now waiting on the lock
    order.append("second waiting")
    release.set()
    t1.join()
    t2.join()

    assert order == ["first in", "second waiting", "first out", "second in"]


def mode(path):
    return path.stat().st_mode & 0o777


@pytest.fixture
def open_umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


def record_note():
    """Save one note the way the hook does: lock the chat, then write its note file."""
    with state.conversation_lock("c1"):
        state.write_notes("c1", [{"turn": "g1", "prompt": "hi"}])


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
