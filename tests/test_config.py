"""Settings belong to the folder a turn runs in."""

import json
import random

import pytest

from traceroot_grok import config


@pytest.fixture(autouse=True)
def _setup(isolated):
    return None


def settings(folder, values):
    """Write a folder's own settings file. values is a dict, or the raw text of the file."""
    path = folder / ".grok" / "traceroot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(values if isinstance(values, str) else json.dumps(values))
    return str(folder)


def mine(**values):
    config.CONFIG_FILE.write_text(json.dumps(values))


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


@pytest.mark.parametrize("value", ["", "disabled", [], None])
def test_only_a_clear_yes_turns_a_folder_on(tmp_path, value):
    mine(enabled=False)
    assert not config.load_config([settings(tmp_path / "work", {"enabled": value})]).enabled


# ---------------------------------------------------------------------------
# Who and where
# ---------------------------------------------------------------------------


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
