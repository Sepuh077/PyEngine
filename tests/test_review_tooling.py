"""Regression tests for review findings: CI window tests, screen rays, packaging, examples."""
import importlib.util
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from engine.d3 import Camera3D, GameObject, Scene3D, Viewport, create_cube
from engine.testing import GameHarness
from tests import conftest, window_support

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Sepuh077/PyEngine"


def _text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# PYENGINE_REQUIRE_WINDOW_TESTS
# ---------------------------------------------------------------------------

@pytest.fixture
def no_display(monkeypatch):
    monkeypatch.delenv("PYENGINE_SKIP_WINDOW_TESTS", raising=False)
    monkeypatch.delenv("PYENGINE_REQUIRE_WINDOW_TESTS", raising=False)
    monkeypatch.setattr(window_support, "prepare_for_gl_window", lambda: None)
    monkeypatch.setattr(window_support, "probe_display", lambda **kw: (False, "no GL here"))
    monkeypatch.setattr(window_support, "safe_close", lambda win: None)
    return monkeypatch


def test_missing_display_skips_by_default(no_display):
    with pytest.raises(pytest.skip.Exception, match="no GL here"):
        window_support.require_display()


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_missing_display_fails_when_required(no_display, value):
    no_display.setenv("PYENGINE_REQUIRE_WINDOW_TESTS", value)
    with pytest.raises(pytest.fail.Exception, match="no GL here"):
        window_support.require_display()


def test_require_flag_off_values(no_display):
    no_display.setenv("PYENGINE_REQUIRE_WINDOW_TESTS", "0")
    assert not window_support.window_tests_required()
    with pytest.raises(pytest.skip.Exception):
        window_support.skip_or_fail("nope")


def test_working_display_passes_when_required(no_display):
    no_display.setenv("PYENGINE_REQUIRE_WINDOW_TESTS", "1")
    no_display.setattr(window_support, "probe_display", lambda **kw: (True, ""))
    window_support.require_display()


@pytest.mark.parametrize("kind", ["3D", "2D"])
def test_window_fixture_honors_require_flag(no_display, kind):
    def broken():
        raise RuntimeError("shader did not link")

    no_display.setattr(window_support, "probe_display", lambda **kw: (True, ""))
    no_display.setattr(window_support, f"make_window{kind.lower()}", broken)
    with pytest.raises(pytest.skip.Exception, match="shader did not link"):
        next(conftest._open_window(kind))
    no_display.setenv("PYENGINE_REQUIRE_WINDOW_TESTS", "1")
    with pytest.raises(pytest.fail.Exception, match="shader did not link"):
        next(conftest._open_window(kind))


def test_conflicting_window_flags_are_rejected(no_display):
    class Config:
        def addinivalue_line(self, *a):
            pass

    no_display.setenv("PYENGINE_REQUIRE_WINDOW_TESTS", "1")
    no_display.setenv("PYENGINE_SKIP_WINDOW_TESTS", "1")
    with pytest.raises(pytest.UsageError):
        conftest.pytest_configure(Config())


def test_ci_requires_windows_on_linux_and_covers_macos():
    text = _text(".github/workflows/tests.yml")
    assert "macos-latest" in text
    steps = text.split("\n      - ")
    linux = [s for s in steps if "runner.os == 'Linux'" in s and "pytest" in s]
    assert linux
    assert all('PYENGINE_REQUIRE_WINDOW_TESTS: "1"' in s for s in linux)
    windows = [s for s in steps if "runner.os == 'Windows'" in s]
    assert windows and all('PYENGINE_SKIP_WINDOW_TESTS: "1"' in s for s in windows)
    assert any("runner.os == 'macOS'" in s and "pytest" in s for s in steps)
    for s in steps:
        assert not ("PYENGINE_SKIP_WINDOW_TESTS:" in s and "PYENGINE_REQUIRE_WINDOW_TESTS:" in s)


# ---------------------------------------------------------------------------
# Camera3D.screen_ray
# ---------------------------------------------------------------------------

def _camera(position=(3, 4, 8), target=(0, 1, 0), **kw):
    go = GameObject("cam")
    cam = go.add_component(Camera3D(**kw))
    cam.position = position
    cam.look_at(target)
    return cam


def _distance_to_ray(point, origin, direction):
    rel = np.asarray(point, dtype=float) - origin
    along = rel @ direction
    assert along > 0
    return np.linalg.norm(rel - along * direction)


def test_screen_ray_round_trips_project_point():
    with GameHarness(Scene3D(), size=(640, 360), render=False) as game:
        cam = game.scene.camera
        cam.position = (4, 5, 9)
        cam.look_at((0, 1, -1))
        for point in [(0, 1, -1), (2, 0, 1), (-3, 2.5, -4), (1, -1, 3)]:
            x, y, _ = game.window.project_point(point)
            origin, direction = cam.screen_ray(x, y)
            assert np.allclose(origin, (4, 5, 9), atol=1e-4)
            assert np.linalg.norm(direction) == pytest.approx(1.0)
            assert _distance_to_ray(point, origin, direction) < 1e-3
            back = game.window.project_point(origin + direction * 25)
            assert back[0] == pytest.approx(x, abs=0.05)
            assert back[1] == pytest.approx(y, abs=0.05)


def test_screen_ray_pixel_convention():
    cam = _camera((0, 0, 0), (0, 0, -1), fov=90)
    _, center = cam.screen_ray(400, 200, 800, 400)
    assert np.allclose(center, (0, 0, -1), atol=1e-6)
    _, top_right = cam.screen_ray(800, 0, 800, 400)
    expected = np.array([2.0, 1.0, -1.0])
    assert np.allclose(top_right, expected / np.linalg.norm(expected), atol=1e-5)


def test_screen_ray_hits_collider_under_pixel():
    from engine.d3.physics import BoxCollider3D
    with GameHarness(Scene3D(), size=(400, 300), render=False) as game:
        scene = game.scene
        scene.camera.position = (0, 2, 10)
        scene.camera.look_at((0, 0, 0))
        target = create_cube(1.0)
        target.transform.position = (2, 0.5, 0)
        target.add_component(BoxCollider3D())
        scene.add_object(target)
        game.step(2)
        x, y, _ = game.window.project_point((2, 0.5, 0))
        hit = scene.raycast_closest(*scene.camera.screen_ray(x, y), max_distance=50)
        assert hit is not None and hit.collider.game_object is target


def test_screen_ray_uses_world_transform_of_parented_camera():
    parent = GameObject("rig")
    parent.transform.position = (10, 0, 0)
    cam = _camera((0, 1, 0), (0, 1, -5))
    cam.game_object.transform.parent = parent.transform
    origin, _ = cam.screen_ray(50, 50, 100, 100)
    assert np.allclose(origin, tuple(cam.game_object.transform.world_position), atol=1e-4)


def test_screen_ray_orthographic():
    class Ortho(Camera3D):
        def get_projection_matrix(self, aspect):
            h, n, f = 5.0, 1.0, 101.0
            return np.array([[1 / (h * aspect), 0, 0, 0], [0, 1 / h, 0, 0],
                             [0, 0, -2 / (f - n), 0], [0, 0, -(f + n) / (f - n), 1]])

    go = GameObject("ortho")
    cam = go.add_component(Ortho())
    cam.position = (0, 0, 10)
    origin, direction = cam.screen_ray(200, 0, 200, 100)
    assert np.allclose(direction, (0, 0, -1), atol=1e-6)
    assert np.allclose(origin, (10, 5, 9), atol=1e-5)


def test_screen_ray_respects_viewport():
    # Top-right quarter; viewports count from the bottom-left.
    cam = _camera((0, 0, 0), (0, 0, -1), viewport=Viewport(0.5, 0.5, 0.5, 0.5))
    _, direction = cam.screen_ray(600, 100, 800, 400)
    assert np.allclose(direction, (0, 0, -1), atol=1e-6)


def test_screen_ray_default_size_for_window_camera():
    with GameHarness(Scene3D(), size=(320, 200), render=False) as game:
        cam = game.window.camera
        a = cam.screen_ray(10, 20)
        b = cam.screen_ray(10, 20, 320, 200)
        assert np.allclose(a[1], b[1])


def test_screen_ray_errors():
    cam = _camera()
    with pytest.raises(ValueError, match="width and height"):
        cam.screen_ray(1, 1)
    with pytest.raises(ValueError, match="positive"):
        cam.screen_ray(1, 1, 0, 100)
    cam.viewport = Viewport(0, 0, 0, 0)
    with pytest.raises(ValueError, match="viewport"):
        cam.screen_ray(1, 1, 100, 100)


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------

def test_project_urls_point_at_pyengine():
    from engine import cli
    urls = re.findall(r'"(https://github\.com/[^"]+)"', _text("pyproject.toml"))
    assert urls and all(u.startswith(REPO) for u in urls)
    assert cli._UPSTREAM_REPO_URL == REPO + ".git"


def test_requires_python_has_no_upper_bound():
    spec = re.search(r'^requires-python\s*=\s*"([^"]+)"', _text("pyproject.toml"), re.M).group(1)
    assert spec == ">=3.10"


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

def _load_example(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sound_generator_writes_valid_wavs(tmp_path):
    gen = _load_example("generate_test_sounds")
    paths = gen.generate(tmp_path / "out")
    assert sorted(Path(p).name for p in paths) == sorted(gen.SOUND_FILES)
    for p in paths:
        with wave.open(p, "rb") as wf:
            assert wf.getnframes() > 0 and wf.getframerate() == gen.SAMPLE_RATE


def test_audio_example_generates_sounds_outside_repo(monkeypatch):
    audio = _load_example("example_audio")
    gen = audio._load_generator()
    monkeypatch.setattr(gen, "OUTPUT_DIR", str(ROOT / "examples" / "no_such_sounds"))
    monkeypatch.setattr(audio, "_load_generator", lambda: gen)
    folder = audio.sounds_dir().resolve()
    try:
        assert ROOT not in folder.parents
        used = set(re.findall(r'"(\w+\.wav)"', _text("examples/example_audio.py")))
        assert used and all((folder / name).is_file() for name in used)
    finally:
        audio._temp_sounds.cleanup()
    assert not folder.exists()
