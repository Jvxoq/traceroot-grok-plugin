import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from traceroot_grok import emit, state

OLD_SHA = "1" * 40
NEW_SHA = "2" * 40


@pytest.fixture(autouse=True)
def no_git_env(monkeypatch):
    for name in ("TRACEROOT_GIT_REPO", "TRACEROOT_GIT_REF", "GITHUB_REPOSITORY", "GITHUB_SHA"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_traceroot(monkeypatch):
    """A stand-in for traceroot.git_context that reads a checkout's .git, as the real one does."""

    def git_context_from_files(root):
        git = Path(root) / ".git"
        url = re.search(r"url = .*github\.com[:/](.+?)(?:\.git)?\n", (git / "config").read_text())
        return {"git_repo": url.group(1), "git_ref": (git / "HEAD").read_text().strip()}

    pkg = types.ModuleType("traceroot")
    mod = types.ModuleType("traceroot.git_context")
    mod.git_context_from_files = git_context_from_files
    pkg.git_context = mod
    monkeypatch.setitem(sys.modules, "traceroot", pkg)
    monkeypatch.setitem(sys.modules, "traceroot.git_context", mod)


@pytest.fixture
def checkout(isolated):
    """A workspace whose HEAD is NEW_SHA, on a github origin."""
    git = isolated / "ws" / ".git"
    git.mkdir(parents=True)
    (git / "config").write_text('[remote "origin"]\n\turl = https://github.com/acme/app.git\n')
    (git / "HEAD").write_text(NEW_SHA + "\n")
    return {"workspace_roots": [str(isolated / "ws")]}


@pytest.mark.parametrize(
    ("repo_var", "repo", "ref_var", "ref"),
    [
        ("TRACEROOT_GIT_REPO", "acme/app", "TRACEROOT_GIT_REF", "deadbeef"),
        ("GITHUB_REPOSITORY", "acme/ci", "GITHUB_SHA", "cafef00d"),
    ],
    ids=["plugin-env", "ci-env"],
)
def test_git_env_used_without_checkout(isolated, monkeypatch, repo_var, repo, ref_var, ref):
    """A workspace with no .git still gets the repo and ref the user set."""
    monkeypatch.setenv(repo_var, repo)
    monkeypatch.setenv(ref_var, ref)

    git = emit._resolve_git({"workspace_roots": [str(isolated)]}, state.ConversationState())

    assert git == (repo, ref)


@pytest.mark.parametrize("known_ref", [OLD_SHA, None], ids=["refresh-old-ref", "read-missing-ref"])
def test_git_ref_refreshes_when_repo_is_known(fake_traceroot, checkout, known_ref):
    """A known repo gets the current commit, whether its old ref is stale or absent."""
    st = state.ConversationState(git_repo="acme/app", git_ref=known_ref)

    git = emit._resolve_git(checkout, st)

    assert git == ("acme/app", NEW_SHA)


def git(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.parametrize("workspace", ["repo", "repo/backend", "worktree"])
def test_resolve_git_with_real_traceroot(tmp_path, workspace):
    """Runs the installed traceroot, so a renamed helper fails here instead of dropping git info.

    It reads only <workspace>/.git, so a subfolder and a worktree need git itself.
    """
    root = tmp_path / "repo"
    (root / "backend").mkdir(parents=True)
    git(root, "init", "-q")
    git(root, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    git(root, "commit", "-q", "--allow-empty", "-m", "init")
    git(root, "worktree", "add", "-q", "--detach", str(tmp_path / "worktree"))
    sha = git(root, "rev-parse", "HEAD")

    payload = {"workspace_roots": [str(tmp_path / workspace)]}
    repo, ref = emit._resolve_git(payload, state.ConversationState())

    assert (repo, ref) == ("acme/widgets", sha)


def test_no_open_folder_ignores_hook_folder(fake_traceroot, checkout, monkeypatch):
    """The hook's own folder can be any repo, such as this plugin's."""
    monkeypatch.chdir(checkout["workspace_roots"][0])

    assert emit._resolve_git({"workspace_roots": []}, state.ConversationState()) == (None, None)
