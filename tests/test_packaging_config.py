"""Packaging metadata, dependency pins and docs stay consistent."""
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from engine.version import __version__

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def _text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def _config():
    return tomllib.loads(_text("pyproject.toml"))


def _floor(spec):
    m = re.match(r"([A-Za-z0-9_.-]+)\s*(>=|==)\s*([0-9.]+)", spec.strip())
    return (m.group(1).lower(), m.group(2), tuple(int(x) for x in m.group(3).split("."))) if m else None


def test_version_has_one_source():
    cfg = _config()
    assert "version" not in cfg["project"]
    assert cfg["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "engine.version.__version__"
    assert __version__


def test_setuptools_floor_supports_spdx_license():
    cfg = _config()
    specs = list(cfg["build-system"]["requires"])
    for extra in cfg["project"]["optional-dependencies"].values():
        specs += extra
    floors = [f for f in map(_floor, specs) if f and f[0] == "setuptools"]
    assert floors and all(f[2] >= (77,) for f in floors)


def test_dependency_pins_are_in_sync():
    from engine import cli
    core = {f[0]: f[2] for f in map(_floor, _config()["project"]["dependencies"])}
    assert "tomli" in core
    for template in (cli.REQUIREMENTS_TXT_TEMPLATE, cli.PYPROJECT_TEMPLATE):
        found = {f[0]: f[2] for f in (_floor(line.strip().strip('",')) for line in template.splitlines()) if f}
        for name, floor in core.items():
            assert found.get(name) == floor, name
    reqs = {f[0]: f for f in map(_floor, _text("requirements.txt").splitlines()) if f}
    for name, floor in core.items():
        assert name in reqs, name
        assert reqs[name][2] >= floor if reqs[name][1] == "==" else reqs[name][2] == floor, name


def test_wheel_build_settings():
    cfg = _config()["tool"]["cibuildwheel"]
    assert "*-win32" in cfg["skip"].split()
    assert cfg["environment"]["PYENGINE_REQUIRE_CYTHON"] == "1"
    workflow = _text(".github/workflows/wheels.yml")
    assert f'CIBW_SKIP: "{cfg["skip"]}"' in workflow
    assert f'CIBW_BUILD: "{cfg["build"]}"' in workflow


def test_required_cython_fails_the_build(tmp_path):
    pytest.importorskip("setuptools")
    env = dict(os.environ, PYENGINE_REQUIRE_CYTHON="1")
    env.pop("PYENGINE_REUSE_EXTENSIONS", None)
    # An empty folder has no Cython sources.
    r = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--version"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, errors="replace")
    assert r.returncode != 0
    assert "PYENGINE_REQUIRE_CYTHON" in r.stdout + r.stderr


def test_readme_lists_every_example():
    text = _text("README.md")
    missing = [p.name for p in (ROOT / "examples").glob("example_*.py") if p.name not in text]
    assert not missing


@pytest.mark.parametrize("dim", ["3d", "2d"])
def test_particle_reference_values(dim, monkeypatch):
    from engine.component import Time
    monkeypatch.setattr(Time, "delta_time", Time.delta_time)
    monkeypatch.setenv("SDL_VIDEODRIVER", os.environ.get("SDL_VIDEODRIVER", "offscreen"))
    spec = importlib.util.spec_from_file_location("verify_particles", ROOT / "benchmarks" / "verify_particles.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["verify_particles.py", dim])
    assert mod.main() == 0


def test_async_load_error_reaches_callback(tmp_path):
    from engine.scene import SceneManager
    manager, errors = SceneManager(), []
    manager.load_scene_async(str(tmp_path / "missing.scene"), on_error=errors.append)
    manager._current_load.join(10)
    manager.poll()
    assert len(errors) == 1 and errors[0] is manager.get_loading_error()


def test_readme_images_exist():
    text = _text("README.md")
    refs = re.findall(r'<img[^>]+src="(images/[^"]+)"', text)
    assert refs
    for ref in refs:
        assert (ROOT / ref).is_file(), ref
        assert f"include {ref}" in _text("MANIFEST.in")


def test_logo_set_is_complete():
    folder = ROOT / "images" / "logo"
    for prefix in ("logo", "logo-with-name"):
        for variant in ("transparent-for-dark-bg", "transparent-for-light-bg", "navy", "white"):
            assert (folder / f"{prefix}-{variant}.png").is_file()
    for png in folder.rglob("*.png"):
        # A Git LFS pointer would start with "version https://git-lfs".
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", png.name
    assert "images/logo/**/*.png -filter" in _text(".gitattributes")
