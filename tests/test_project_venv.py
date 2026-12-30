"""Tests for the project-local .venv created by pyengine startproject."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from engine import cli

ROOT = Path(__file__).resolve().parents[1]


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYENGINE_PURE_PYTHON"] = "1"
    env["PYTHONIOENCODING"] = "cp1252"
    env["PYTHONUTF8"] = "0"
    env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    return env


def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "engine.cli", *args],
        cwd=str(cwd), env=_env(), capture_output=True, text=True,
        encoding="cp1252", errors="replace", timeout=60,
    )


@pytest.fixture
def fake_venv(monkeypatch):
    calls = []

    def fake_setup(project_path):
        venv_dir = Path(project_path) / ".venv"
        venv_dir.mkdir()
        calls.append(Path(project_path))
        return venv_dir

    monkeypatch.setattr(cli, "setup_project_venv", fake_setup)
    return calls


@pytest.mark.parametrize("flags", [
    ("--no-venv", "startproject", "Game"),
    ("startproject", "--no-venv", "Game"),
    ("startproject", "--2d", "--no-venv", "Game"),
    ("--2d", "--no-venv", "startproject", "Game"),
    ("startproject", "--fps", "--no-venv", "Game"),
    ("--fps", "startproject", "--no-venv", "Game"),
])
def test_no_venv_skips_project_environment(tmp_path, flags):
    result = _cli(tmp_path, *flags)
    assert result.returncode == 0, result.stdout + result.stderr
    project = tmp_path / "Game"
    assert not (project / ".venv").exists()
    assert not (project / ".vscode" / "settings.json").exists()
    requirements = (project / "requirements.txt").read_text(encoding="utf-8")
    assert "-e " + ROOT.resolve().as_uri() in requirements
    gitignore = (project / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in gitignore.splitlines()
    assert "python -m venv .venv" in result.stdout
    assert ".venv" in result.stdout
    pyproject = (project / "pyproject.toml").read_text(encoding="utf-8")
    assert "pyengine @ " + ROOT.resolve().as_uri() in pyproject


@pytest.mark.parametrize("kwargs", [
    {},
    {"use_2d": True},
    {"fps": True},
])
def test_startproject_creates_project_venv_by_default(tmp_path, fake_venv, capsys, kwargs):
    project = cli.create_project("Game", target_dir=tmp_path, **kwargs)
    assert fake_venv == [project]
    assert (project / ".venv").is_dir()
    agents = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert "AGENTS.md for Game" in agents
    assert ("Scene2D" in agents) == bool(kwargs.get("use_2d"))
    assert ("fps_player.py" in agents) == bool(kwargs.get("fps"))
    assert (project / "PYENGINE_API.md").is_file()
    assert not (project / ".vscode" / "settings.json").exists()
    out = capsys.readouterr().out
    assert "source .venv/bin/activate" in out
    assert ".venv" + chr(92) + "Scripts" + chr(92) + "activate" in out
    out.encode("cp1252")
    requirements = (project / "requirements.txt").read_text(encoding="utf-8")
    assert "-e " + ROOT.resolve().as_uri() in requirements
    assert ".venv/" in (project / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_cli_default_startproject_requests_venv(tmp_path, fake_venv, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["pyengine", "startproject", "Game"])
    cli.main()
    assert fake_venv == [tmp_path / "Game"]


def test_failed_venv_is_removed(tmp_path, monkeypatch, capsys):
    def boom(project_path):
        venv_dir = Path(project_path) / ".venv"
        venv_dir.mkdir()
        (venv_dir / "partial").write_text("x", encoding="utf-8")
        raise cli.ProjectVenvError("install failed")

    monkeypatch.setattr(cli, "setup_project_venv", boom)
    with pytest.raises(SystemExit) as exc:
        cli.create_project("Game", target_dir=tmp_path)
    assert exc.value.code == 1
    project = tmp_path / "Game"
    assert (project / "requirements.txt").is_file()
    assert not (project / ".venv").exists()
    err = capsys.readouterr().err
    assert "not ready" in err
    err.encode("cp1252")


def test_setup_project_venv_installs_requirements(tmp_path, monkeypatch):
    project = tmp_path / "Game"
    project.mkdir()
    (project / "requirements.txt").write_text("-e file:///engine" + chr(10), encoding="utf-8")
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((list(cmd), dict(kwargs.get("env") or {})))
        if cmd[1:3] == ["-m", "venv"]:
            python = cli._venv_python(Path(cmd[3]))
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="engine", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    cli.setup_project_venv(project)
    assert seen[0][0][1:3] == ["-m", "venv"]
    install = seen[1][0]
    assert install[1:4] == ["-m", "pip", "install"]
    assert "-r" in install
    assert str(project / "requirements.txt") in install
    assert seen[1][1].get("PYENGINE_REUSE_EXTENSIONS") == "1"
    assert "PYTHONPATH" not in seen[1][1]


def test_reuse_extensions_only_for_editable_install(tmp_path):
    project = tmp_path / "Game"
    project.mkdir()
    req = project / "requirements.txt"
    req.write_text("pyengine @ git+https://example.invalid/pyengine.git" + chr(10), encoding="utf-8")
    assert "PYENGINE_REUSE_EXTENSIONS" not in cli._install_env(project)
    req.write_text("-e file:///engine" + chr(10), encoding="utf-8")
    assert cli._install_env(project).get("PYENGINE_REUSE_EXTENSIONS") == "1"


class _FakeDist:
    def __init__(self, root: Path, direct=None, version="0.1.0"):
        self._root = root
        self._direct = direct
        self.version = version
        self.metadata = {"Name": "pyengine"}

    def locate_file(self, item):
        return self._root / str(item)

    def read_text(self, name):
        path = self._root / "pyengine-0.1.0.dist-info" / name
        if name == "direct_url.json":
            return json.dumps(self._direct) if self._direct is not None else None
        if path.is_file():
            return path.read_text(encoding="utf-8")
        return None

    @property
    def files(self):
        found = []
        for path in self._root.rglob("*"):
            if path.is_file():
                found.append(path.relative_to(self._root).as_posix())
        return found


def _fake_installed(tmp_path: Path, direct=None) -> _FakeDist:
    site = tmp_path / "site-packages"
    (site / "engine").mkdir(parents=True)
    (site / "engine" / "__init__.py").write_text("__version__ = '0.1.0'" + chr(10), encoding="utf-8")
    info = site / "pyengine-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1" + chr(10) + "Name: pyengine" + chr(10) + "Version: 0.1.0" + chr(10), encoding="utf-8")
    (info / "WHEEL").write_text("Wheel-Version: 1.0" + chr(10) + "Tag: py3-none-any" + chr(10), encoding="utf-8")
    (info / "RECORD").write_text("", encoding="utf-8")
    if direct is not None:
        (info / "direct_url.json").write_text(json.dumps(direct), encoding="utf-8")
    return _FakeDist(site, direct)


def _as_installed(monkeypatch, dist):
    monkeypatch.setattr(cli, "_project_root", str(dist._root))
    monkeypatch.setattr(cli, "_engine_pkg_dir", str(dist._root / "engine"))
    monkeypatch.setattr(cli, "_installed_pyengine", lambda: dist)


def test_installed_vcs_source_is_pinned(tmp_path, monkeypatch):
    dist = _fake_installed(tmp_path, {
        "url": "https://github.com/Sepuh077/PyEngine.git",
        "vcs_info": {"vcs": "git", "commit_id": "abc123"},
    })
    _as_installed(monkeypatch, dist)
    assert cli.engine_requirement(tmp_path / "Game") == "pyengine @ git+https://github.com/Sepuh077/PyEngine.git@abc123"


def test_installed_local_archive_is_reused(tmp_path, monkeypatch):
    wheel = tmp_path / "pyengine-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    dist = _fake_installed(tmp_path, {"url": wheel.resolve().as_uri(), "archive_info": {}})
    _as_installed(monkeypatch, dist)
    assert cli.engine_requirement(tmp_path / "Game") == "pyengine @ " + wheel.resolve().as_uri()


def test_installed_package_without_source_is_snapshotted(tmp_path, monkeypatch):
    dist = _fake_installed(tmp_path)
    _as_installed(monkeypatch, dist)
    project = tmp_path / "Game"
    project.mkdir()
    requirement = cli.engine_requirement(project)
    assert requirement == ".pyengine/pyengine-0.1.0-py3-none-any.whl"
    cli._materialize_engine_snapshot(project)
    wheel = project / ".pyengine" / "pyengine-0.1.0-py3-none-any.whl"
    assert wheel.is_file()
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "engine/__init__.py" in names
        assert "pyengine-0.1.0.dist-info/METADATA" in names
        assert "pyengine-0.1.0.dist-info/RECORD" in names
    dependency = cli._dependency_requirement(requirement, project)
    assert dependency == "pyengine @ " + wheel.resolve().as_uri()


def test_missing_local_archive_uses_installed_distribution(tmp_path, monkeypatch):
    missing = tmp_path / "gone" / "pyengine-0.1.0-py3-none-any.whl"
    dist = _fake_installed(tmp_path, {"url": missing.resolve().as_uri(), "archive_info": {}})
    _as_installed(monkeypatch, dist)
    project = tmp_path / "Game"
    project.mkdir()
    assert cli.engine_requirement(project) == ".pyengine/pyengine-0.1.0-py3-none-any.whl"
    cli._materialize_engine_snapshot(project)
    assert (project / ".pyengine" / "pyengine-0.1.0-py3-none-any.whl").is_file()


def test_upstream_fallback_pins_matching_tag(tmp_path, monkeypatch):
    dist = _fake_installed(tmp_path)
    _as_installed(monkeypatch, dist)
    monkeypatch.setattr(cli, "_snapshot_name", lambda d: None)
    monkeypatch.setattr(cli, "_upstream_tag", lambda version: "v" + version)
    assert cli.engine_requirement(tmp_path / "Game") == "pyengine @ git+https://github.com/Sepuh077/3D-engine.git@v0.1.0"


def test_local_checkout_is_editable():
    requirement = cli.engine_requirement()
    assert requirement == "-e " + ROOT.resolve().as_uri()
    assert cli._dependency_requirement(requirement) == "pyengine @ " + ROOT.resolve().as_uri()


def test_installed_editable_checkout_is_reused(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    (checkout / "engine").mkdir(parents=True)
    (checkout / "engine" / "__init__.py").write_text("", encoding="utf-8")
    (checkout / "pyproject.toml").write_text('[project]' + chr(10) + 'name = "pyengine"' + chr(10), encoding="utf-8")
    dist = _fake_installed(tmp_path, {
        "url": checkout.resolve().as_uri(),
        "dir_info": {"editable": True},
    })
    _as_installed(monkeypatch, dist)
    assert cli.engine_requirement(tmp_path / "Game") == "-e " + checkout.resolve().as_uri()


def test_snapshot_project_requirements(tmp_path, monkeypatch, fake_venv):
    dist = _fake_installed(tmp_path)
    _as_installed(monkeypatch, dist)
    project = cli.create_project("Game", target_dir=tmp_path)
    requirements = (project / "requirements.txt").read_text(encoding="utf-8")
    assert ".pyengine/pyengine-0.1.0-py3-none-any.whl" in requirements.splitlines()
    assert (project / ".pyengine" / "pyengine-0.1.0-py3-none-any.whl").is_file()
    pyproject = (project / "pyproject.toml").read_text(encoding="utf-8")
    assert "pyengine @ " + (project / ".pyengine" / "pyengine-0.1.0-py3-none-any.whl").resolve().as_uri() in pyproject
    assert fake_venv == [project]


def test_setup_reuse_flag_is_opt_in():
    text = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert 'os.environ.get("PYENGINE_REUSE_EXTENSIONS") == "1"' in text
    copy_file = text.split("def copy_file", 1)[1].split("def build_extensions", 1)[0]
    assert "PYENGINE_REUSE_EXTENSIONS" in copy_file
