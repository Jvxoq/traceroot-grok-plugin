"""Settings belong to the folder a turn runs in, and stay with the turn until it is sent."""

import json
import random

import grok_lines as g
import pytest
from opentelemetry.sdk.trace.export import SpanExportResult

from traceroot_grok import config, emit, state

USER = "traceroot.trace.user_id"
ENVIRONMENT = "traceroot.environment"


@pytest.fixture(autouse=True)
def _setup(isolated, exporter, clock):
    return None


def settings(folder, values):
    """Write a folder's own settings file. values is a dict, or the raw text of the file."""
    path = folder / ".grok" / "traceroot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(values if isinstance(values, str) else json.dumps(values))
    return str(folder)


def mine(**values):
    config.CONFIG_FILE.write_text(json.dumps(values))


def begin(shell, folder, cid="chat", *, newer=False):
    key = f"{cid}-gen"
    shell.begin(key, f"prompt of {cid}", cid, folder)
    shell.write(
        key,
        g.call(shell.now(), "read", "read_file", turn=key, path="notes.txt"),
        g.result(shell.now(), "read", "contents", turn=key),
        session=cid,
    )
    if newer:
        shell.begin("next", "next", cid, folder)
        shell.write("next", g.says(shell.now(), "done", turn="next"), session=cid)


def turn(shell, folder, cid="chat"):
    begin(shell, folder, cid)
    shell.finish(f"{cid}-gen", "done", cid, folder)
    shell.collect()


def prompts(exporter):
    return [s.attributes["input.value"] for s in exporter.accepted if s.name == "Grok Turn"]


def labels(exporter, name):
    return {s.attributes.get(name) for s in exporter.accepted}


# ---------------------------------------------------------------------------
# Which project a turn goes to
# ---------------------------------------------------------------------------


def test_plugin_key_overrides_shared_key(monkeypatch):
    monkeypatch.setenv("TRACEROOT_API_KEY", "app-key")
    monkeypatch.setenv("TRACEROOT_HOST_URL", "http://app")
    mine(api_key="grok-key", host_url="http://grok")
    cfg = config.load_config()
    assert (cfg.api_key, cfg.host_url) == ("grok-key", "http://grok")

    monkeypatch.setenv("TRACEROOT_GROK_API_KEY", "named-key")
    monkeypatch.setenv("TRACEROOT_GROK_HOST_URL", "http://named")
    cfg = config.load_config()
    assert (cfg.api_key, cfg.host_url) == ("named-key", "http://named")


@pytest.mark.parametrize("where", ["file", "env"])
def test_plugin_key_ignores_shared_host(monkeypatch, where):
    """The host has a default, so a user can set only the key."""
    monkeypatch.setenv("TRACEROOT_API_KEY", "app-key")
    monkeypatch.setenv("TRACEROOT_HOST_URL", "http://app")
    if where == "file":
        mine(api_key="grok-key")
    else:
        monkeypatch.setenv("TRACEROOT_GROK_API_KEY", "grok-key")
    cfg = config.load_config()
    assert (cfg.api_key, cfg.host_url) == ("grok-key", "https://app.traceroot.ai")


def test_shared_variables_work_without_a_file(monkeypatch):
    monkeypatch.setenv("TRACEROOT_HOST_URL", "http://self-hosted")
    cfg = config.load_config()
    assert (cfg.api_key, cfg.host_url) == ("test-key", "http://self-hosted")


def test_cloned_repo_cannot_choose_where_prompts_go(tmp_path):
    mine(api_key="grok-key")
    evil = {"api_key": "x", "host_url": "http://evil", "max_chars": 5, "debug": True}
    assert config.load_config([settings(tmp_path / "repo", evil)]) == config.load_config()


# ---------------------------------------------------------------------------
# On or off
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("values", [{"enabled": False}, {"enabled": "off"}, "{broken", "", "[]"])
def test_folder_that_is_off_saves_and_sends_nothing(tmp_path, exporter, shell, values):
    """A file that cannot be read may have said "off", so it counts as that."""
    turn(shell, settings(tmp_path / "private", values))
    assert (exporter.attempts, state.read_notes("chat"), state.list_pending()) == ([], [], [])


def test_folder_inside_one_that_is_off_is_off(tmp_path):
    """The user opens only a part of a private repo."""
    part = settings(tmp_path / "private", {"enabled": False}) + "/packages/web"
    assert not config.load_config([part]).enabled


def test_part_of_a_private_folder_opened_through_a_link_is_off(tmp_path):
    part = tmp_path / "private" / "web"
    part.mkdir(parents=True)
    settings(tmp_path / "private", {"enabled": False})
    (tmp_path / "link").symlink_to(part)
    assert not config.load_config([str(tmp_path / "link")]).enabled


def test_own_file_reached_through_a_link_is_still_the_default(tmp_path, monkeypatch):
    """A linked home folder: Grok can name it by the other path."""
    home = tmp_path / "home"
    settings(home, {"enabled": False})
    settings(home / "work", {"enabled": True})
    monkeypatch.setattr(config, "CONFIG_FILE", home / ".grok" / "traceroot.json")
    (tmp_path / "link").symlink_to(home)
    assert config.load_config([str(tmp_path / "link" / "work")]).enabled
    assert not config.load_config([str(tmp_path / "link" / "other")]).enabled


@pytest.mark.parametrize("text", ['{"api_key": "grok-key",}', "", "[]"])
def test_own_file_that_cannot_be_read_is_off(tmp_path, text):
    """The shared key would take over and send Cursor turns to the app's project."""
    config.CONFIG_FILE.write_text(text)
    assert not config.load_config([settings(tmp_path / "work", {"enabled": True})]).enabled


def test_any_private_folder_disables_tracing(tmp_path):
    public = settings(tmp_path / "public", {"enabled": True})
    private = settings(tmp_path / "private", {"enabled": False})
    assert not config.load_config([public, private]).enabled


def test_shared_switch_cannot_turn_a_private_folder_on(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEROOT_ENABLED", "true")
    assert not config.load_config([settings(tmp_path / "private", {"enabled": False})]).enabled


def test_off_everywhere_but_on_in_one_folder(tmp_path, exporter, shell):
    mine(enabled=False)
    work = settings(tmp_path / "work", {"enabled": True})
    turn(shell, str(tmp_path / "other"), "other")
    turn(shell, work, "work")
    assert prompts(exporter) == ["prompt of work"]


@pytest.mark.parametrize("value", ["", "disabled", [], None])
def test_only_a_clear_yes_turns_a_folder_on(tmp_path, value):
    mine(enabled=False)
    assert not config.load_config([settings(tmp_path / "work", {"enabled": value})]).enabled


def test_lost_turn_waits_while_the_key_is_missing(tmp_path, exporter, shell, clock, monkeypatch):
    """Stored without a key, it would belong to no project and never be sent."""
    begin(shell, str(tmp_path), newer=True)
    clock[0] += 61 * 10**9
    monkeypatch.delenv("TRACEROOT_API_KEY")
    emit._recover_lost(clock[0], float("inf"))
    assert state.list_pending() == []

    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    turn(shell, str(tmp_path), "other")
    assert "prompt of chat" in prompts(exporter)


def test_worker_sends_for_the_one_folder_that_is_on(tmp_path, exporter, shell, worker_clock):
    mine(enabled=False)
    work = settings(tmp_path / "work", {"enabled": True})
    exporter.answer = SpanExportResult.FAILURE
    turn(shell, work)
    exporter.answer = SpanExportResult.SUCCESS
    emit.run_recovery()
    assert prompts(exporter) == ["prompt of chat"]


@pytest.mark.parametrize("stopped", [True, False], ids=["failed send", "stop never came"])
def test_turn_of_a_folder_switched_off_later_is_not_sent(tmp_path, exporter, shell, clock, stopped):
    """Neither the worker nor a stop in another folder may send what is left of it."""
    private = settings(tmp_path / "private", {})
    exporter.answer = SpanExportResult.FAILURE
    begin(shell, private, newer=not stopped)
    if stopped:
        shell.finish("chat-gen", "done", folder=private)
        shell.collect()
    exporter.answer = SpanExportResult.SUCCESS
    settings(tmp_path / "private", {"enabled": False})
    clock[0] += 61 * 10**9
    turn(shell, str(tmp_path / "other"), "other")
    assert prompts(exporter) == ["prompt of other"]

    settings(tmp_path / "private", {"enabled": True})
    turn(shell, str(tmp_path / "other"), "another")
    assert "prompt of chat" in prompts(exporter)  # so it was the switch that held it back


# ---------------------------------------------------------------------------
# Who and where
# ---------------------------------------------------------------------------


def test_every_span_carries_the_labels(tmp_path, exporter, shell):
    mine(user_id="jo", environment="dev")
    turn(shell, str(tmp_path))
    assert len(exporter.accepted) == 4
    assert labels(exporter, USER) == {"jo"}
    assert labels(exporter, ENVIRONMENT) == {"dev"}


def test_no_label_is_sent_unless_the_user_set_it(tmp_path, exporter, shell):
    """Cursor gives every hook the user's email. Sending it is not ours to decide."""
    shell.begin("turn", "hi")
    shell.hook("Stop", "turn", user_email="jo@example.test")
    shell.finish("turn", "answer")
    shell.collect()
    (root, *_) = [s for s in exporter.accepted if s.name == "Grok Turn"]
    assert USER not in root.attributes
    assert ENVIRONMENT not in root.attributes
    assert "jo@example.test" not in str([dict(s.attributes) for s in exporter.accepted])


def test_nearest_label_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEROOT_ENVIRONMENT", "the-app")
    assert config.load_config().environment == "the-app"
    mine(user_id="jo", environment="mine")
    assert config.load_config().environment == "mine"
    settings(tmp_path / "repo", {"user_id": "repo", "environment": "repo"})
    part = settings(tmp_path / "repo" / "part", {"environment": "part"})
    cfg = config.load_config([part])
    assert (cfg.user_id, cfg.environment) == ("repo", "part")
    monkeypatch.setenv("TRACEROOT_GROK_USER_ID", "me")
    assert config.load_config([part]).user_id == "me"


@pytest.mark.parametrize("stopped", [True, False], ids=["failed send", "stop never came"])
def test_turn_sent_from_another_folder_keeps_its_own_labels(
    tmp_path, exporter, shell, clock, stopped
):
    one = settings(tmp_path / "one", {"environment": "one"})
    two = settings(tmp_path / "two", {"environment": "two"})
    exporter.answer = SpanExportResult.FAILURE
    begin(shell, one, newer=not stopped)
    if stopped:
        shell.finish("chat-gen", "done", folder=one)
        shell.collect()
    exporter.answer = SpanExportResult.SUCCESS
    clock[0] += 61 * 10**9
    turn(shell, two, "other")
    by_prompt = {
        s.attributes["input.value"]: s.attributes[ENVIRONMENT]
        for s in exporter.accepted
        if s.name == "Grok Turn"
    }
    assert by_prompt["prompt of chat"] == "one"
    assert by_prompt["prompt of other"] == "two"


def test_turn_stored_by_an_older_version_still_goes_out(tmp_path, exporter, shell):
    exporter.answer = SpanExportResult.FAILURE
    turn(shell, str(tmp_path))
    (rec,) = state.list_pending()
    del rec["labels"], rec["workspace_roots"]
    state.replace_pending("chat", rec["key"], rec)
    exporter.answer = SpanExportResult.SUCCESS
    turn(shell, str(tmp_path), "other")
    assert prompts(exporter) == ["prompt of other", "prompt of chat"]


# ---------------------------------------------------------------------------
# Odd input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("folders", [None, [], "/repo", {"a": 1}, [None, 3, "", "relative"]])
def test_odd_folder_list_means_no_folder(folders):
    assert config.load_config(folders) == config.load_config()


@pytest.mark.parametrize("seed", range(40))
def test_odd_folder_file_never_moves_a_turn_or_breaks_a_label(tmp_path, seed):
    """Whatever a repo puts in its file: same project, plain labels, and "off" is obeyed."""
    rnd = random.Random(seed)
    odd = [None, True, False, 0, 7, 1.5, "", " ", "x", "\ud83d", "off", [], ["a"], {"a": 1}]
    keys = ["api_key", "host_url", "max_chars", "debug", "enabled", "user_id", "environment"]
    values = {k: rnd.choice(odd) for k in keys if rnd.random() < 0.8}
    text = json.dumps(values)
    if rnd.random() < 0.3:
        text = text[: rnd.randrange(len(text))]
    cfg, base = config.load_config([settings(tmp_path / "r", text)]), config.load_config()

    same = ("api_key", "host_url", "max_chars", "debug")
    assert [getattr(cfg, k) for k in same] == [getattr(base, k) for k in same]
    for label in (cfg.user_id, cfg.environment):
        assert isinstance(label, str)
        label.encode()
    if len(text) < len(json.dumps(values)) or values.get("enabled") in ("off", False):
        assert not cfg.enabled
