"""Startup splash screen: settings, packaging, timing and hand-over to the game."""
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from engine import splash
from engine.build import BuildSystem
from engine.splash import SplashScreen
from tests import window_support

ROOT = Path(__file__).resolve().parents[1]
NAVY = (11, 21, 39)


@pytest.fixture
def enabled(monkeypatch, tmp_path):
    """Let the splash show under pytest, isolated from outside settings."""
    monkeypatch.setattr(splash, "_allow_under_pytest", True)
    monkeypatch.setattr(splash, "_played", False)
    monkeypatch.delenv(splash.ENV_VAR, raising=False)
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _toml(folder, body):
    (folder / "pyproject.toml").write_text(body, encoding="utf-8")


def _attach(spec=None, root="."):
    return splash._attach(spec, root, embedded=False)


# -- settings ---------------------------------------------------------------

def test_defaults():
    s = SplashScreen()
    assert s.to_dict() == splash.DEFAULTS
    assert s.enabled and 2 <= s.duration <= 3


def test_shorthands():
    assert splash._normalize(False) == {"enabled": False}
    assert splash._normalize(4) == {"enabled": True, "duration": 4.0}
    assert splash._normalize(0)["enabled"] is False
    assert splash._normalize({"background": "#fff"})["background"] == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("bad", [{"duration": -1}, {"duration": "3"}, {"duration": 1000},
                                 {"enabled": "no"}, {"background": "navy"},
                                 {"background": (300, 0, 0)}, "yes"])
def test_bad_values_raise(bad):
    with pytest.raises(ValueError):
        splash._normalize(bad)


def test_unknown_setting_suggests():
    with pytest.raises(ValueError, match="duration"):
        SplashScreen().configure(duraton=3)
    with pytest.raises(ValueError):
        SplashScreen().duration = -2


def test_project_config_and_precedence(enabled, monkeypatch):
    assert _attach().active
    _toml(enabled, '[tool.pyengine.splash]\nenabled = false\nduration = 5\nbackground = "#ffffff"\n')
    s = _attach()
    assert not s.active and s.duration == 5 and s.background == (1.0, 1.0, 1.0)
    s = _attach(3)
    assert s.active and s.duration == 3
    monkeypatch.setenv(splash.ENV_VAR, "0")
    s = _attach(3)
    s.enabled = True
    assert not s.active
    monkeypatch.setenv(splash.ENV_VAR, "1.5")
    s = _attach(False)
    assert s.active and s.duration == 1.5


def test_config_found_from_main_script(enabled, monkeypatch):
    game = enabled / "game"
    (game / "src").mkdir(parents=True)
    _toml(game, "[tool.pyengine]\nsplash = false\n")
    sys.modules["__main__"].__file__ = str(game / "src" / "main.py")
    assert not _attach().active


def test_broken_config_is_ignored(enabled):
    _toml(enabled, "[tool.pyengine.splash]\nduration = -4\nskippable = true\n")
    s = _attach()
    assert s.duration == splash.DEFAULTS["duration"] and s.skippable
    _toml(enabled, "not toml [")
    assert _attach().active


def test_suppressed_in_tests_and_editor(monkeypatch):
    monkeypatch.setattr(splash, "_played", False)
    monkeypatch.setenv(splash.ENV_VAR, "on")
    assert not _attach(3).active
    monkeypatch.setattr(splash, "_allow_under_pytest", True)
    assert not splash._attach(3, ".", embedded=True).active
    from engine.testing import GameHarness
    with GameHarness(render=False):
        assert not _attach(3).active


def test_harness_window_has_settings():
    from engine.d3 import Window3D
    from engine.testing import GameHarness

    def make():
        win = Window3D(320, 240, "t", splash=4, auto_load_scriptable_assets=False)
        win.splash.configure(skippable=True)
        return win

    with GameHarness(make, render=False) as game:
        s = game.window.splash
        assert s.duration == 4 and s.skippable and not s.active
        game.window.splash = False
        assert not s.enabled
        game.step(2)


# -- picture and packaging --------------------------------------------------

@pytest.mark.parametrize("size", [(320, 240), (1280, 720), (3840, 2160), (400, 800), (2000, 200), (1, 1)])
def test_layout_fits_and_centers(size):
    x, y, w, h = splash._layout(*size, 2.6)
    assert 0 <= x and 0 <= y and x + w <= size[0] and y + h <= size[1]
    assert abs(x - (size[0] - x - w)) <= 1 and abs(y - (size[1] - y - h)) <= 1


def test_assets_are_packaged():
    for bg in ((0, 0, 0), (1, 1, 1)):
        logo = splash._load_logo(bg)
        assert logo is not None and logo.mode == "RGBA"
    for name in splash.ASSET_FILES:
        data = (splash.ASSET_DIR / name).read_bytes()
        assert data[:4] == b"\x89PNG" and len(data) < 300_000
    cfg = splash._read_toml(ROOT / "pyproject.toml")
    assert "assets/splash/*" in cfg["tool"]["setuptools"]["package-data"]["engine"]
    assert "engine/assets/splash" in (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "engine/assets/splash/*.png -filter" in (ROOT / ".gitattributes").read_text(encoding="utf-8")


def test_missing_or_broken_logo(monkeypatch, tmp_path):
    monkeypatch.setattr(splash, "ASSET_DIR", tmp_path)
    assert splash._load_logo((0, 0, 0)) is None
    (tmp_path / splash.ASSET_FILES[0]).write_bytes(b"version https://git-lfs")
    assert splash._load_logo((0, 0, 0)) is None


def test_template_matches_defaults():
    from engine import cli
    text = cli._render_template(cli.PYPROJECT_TEMPLATE, "demo", "pyengine")
    assert splash._section(_loads(text)) == splash.DEFAULTS


def _loads(text):
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    return tomllib.loads(text)


def _fake_pyinstaller(monkeypatch):
    calls = []
    pkg, main = types.ModuleType("PyInstaller"), types.ModuleType("PyInstaller.__main__")
    main.run = calls.append
    pkg.__main__ = main
    monkeypatch.setitem(sys.modules, "PyInstaller", pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.__main__", main)
    return calls


def test_build_ships_settings_and_logo(enabled, monkeypatch):
    import os
    calls = _fake_pyinstaller(monkeypatch)
    _toml(enabled, "[tool.pyengine.splash]\nduration = 4\n")
    assert BuildSystem(enabled).build()
    data = [calls[0][i + 1] for i, a in enumerate(calls[0]) if a == "--add-data"]
    for name in splash.ASSET_FILES:
        assert f"{splash.ASSET_DIR / name}{os.pathsep}engine/assets/splash" in data
    baked = enabled / "build" / "pyengine" / splash.BUILT_CONFIG
    assert f"{baked.resolve()}{os.pathsep}." in data
    assert json.loads(baked.read_text(encoding="utf-8"))["settings"] == {"duration": 4.0}

    # The built game reads the baked copy, not a pyproject.toml nearby.
    _toml(enabled, "[tool.pyengine.splash]\nduration = 9\n")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(baked.parent), raising=False)
    assert _attach().duration == 4


def test_nuitka_build_and_cli_flags(enabled, monkeypatch):
    from engine import build, cli
    runs = []
    monkeypatch.setattr(build.subprocess, "run", lambda args, **kw: runs.append(args))
    (enabled / "main.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pyengine", "build", "--backend", "nuitka", "--no-splash",
                                      "--project-path", str(enabled)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    args = runs[-1]
    assert any(a.endswith("=" + splash.BUILT_CONFIG) for a in args)
    assert any(a.endswith("=engine/assets/splash/" + splash.ASSET_FILES[0]) for a in args)
    monkeypatch.setattr(splash, "_is_frozen", lambda: True)
    monkeypatch.setattr(splash, "_bundle_dirs", lambda: [enabled / "build" / "pyengine"])
    assert not _attach(5).active


def test_build_rejects_bad_settings(tmp_path, monkeypatch, capsys):
    calls = _fake_pyinstaller(monkeypatch)
    _toml(tmp_path, "[tool.pyengine.splash]\nduration = -1\n")
    assert not BuildSystem(tmp_path).build()
    assert not calls and "duration" in capsys.readouterr().out


# -- timeline, without a GPU ------------------------------------------------

class _Fake:
    """A _Player on a fake clock that records what it draws."""

    def __init__(self, monkeypatch, **settings):
        import pygame
        self.pg, self.t, self.frames, self.queue = pygame, 100.0, [], []
        monkeypatch.setattr(splash, "_now", lambda: self.t)
        monkeypatch.setattr(pygame.event, "pump", lambda: None)
        monkeypatch.setattr(pygame.event, "get", self._get)
        p = self.p = splash._Player.__new__(splash._Player)
        p.pg, p.screen = pygame, SplashScreen(**settings)
        p.window = types.SimpleNamespace(_use_pygame_events=True, _current_scene=None)
        p.quit = p.skip = False
        p.held_keys, p.held_buttons = set(), set()
        p.prepare = lambda: True
        p.draw = lambda a, present=True: self.frames.append(a)
        p._wait = lambda start: setattr(self, "t", self.t + 0.02)
        p.begin()

    def _get(self):
        out, self.queue = self.queue, []
        return out

    def post(self, kind, **kw):
        self.queue.append(self.pg.event.Event(kind, **kw))


def test_timeline_counts_loading(monkeypatch):
    f = _Fake(monkeypatch, duration=2.0, fade=0.4)
    rise = f.frames[:]
    assert rise[0] == 0 and rise[-1] == 1 and rise == sorted(rise) and len(rise) > 5
    f.t += 1.0
    f.frames.clear()
    assert f.p.finish()
    assert f.t - f.p.started == pytest.approx(2.0, abs=0.05)
    assert f.frames == sorted(f.frames, reverse=True) and f.frames[-1] == 0


def test_slow_loading_still_fades_out(monkeypatch):
    f = _Fake(monkeypatch, duration=1.0, fade=0.2)
    f.t += 5
    before = f.t
    assert f.p.finish()
    assert f.t - before == pytest.approx(0.2, abs=0.05)


def test_skip_and_quit(monkeypatch):
    import pygame
    f = _Fake(monkeypatch, duration=5.0, fade=0.2)
    f.post(pygame.KEYDOWN, key=pygame.K_SPACE)
    assert f.p.finish() and f.t - f.p.started >= 5.0
    assert f.p.held_keys == {pygame.K_SPACE}

    f = _Fake(monkeypatch, duration=5.0, fade=0.2, skippable=True)
    f.post(pygame.MOUSEBUTTONDOWN, button=1, pos=(1, 1))
    assert f.p.finish() and f.t - f.p.started < 1.0

    f = _Fake(monkeypatch, duration=5.0, fade=0.0)
    f.post(pygame.QUIT)
    assert not f.p.finish()


def test_held_release_is_swallowed():
    import pygame
    win = types.SimpleNamespace(_splash_held=({pygame.K_a}, {1}))
    assert not splash._swallow(win, pygame.event.Event(pygame.KEYUP, key=pygame.K_b))
    assert splash._swallow(win, pygame.event.Event(pygame.KEYUP, key=pygame.K_a))
    assert splash._swallow(win, pygame.event.Event(pygame.MOUSEBUTTONUP, button=1))
    assert win._splash_held is None


# -- real windows -----------------------------------------------------------

def _window(kind="3d", **kw):
    window_support.require_display()
    if kind == "3d":
        from engine.d3 import Window3D as W
    else:
        from engine.d2 import Window2D as W
    return W(320, 240, "splash test", auto_load_scriptable_assets=False, manage_gc=False, **kw)


def _pixels(win, opacity):
    win.splash._player.draw(opacity, present=False)
    w, h, _ = win.splash._player.key
    raw = win._ctx.screen.read(viewport=(0, 0, w, h), components=3, alignment=1)
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(int)


@pytest.mark.window
@pytest.mark.parametrize("kind", ["3d", "2d"])
def test_window_plays_splash_then_game(enabled, kind):
    import pygame
    from engine.component import Time
    from engine.input import Input
    win = _window(kind, splash={"duration": 0.5, "fade": 0.1})
    try:
        player = win.splash._player
        assert player is not None and player.opacity == 1.0  # up before run()
        img = _pixels(win, 1.0)
        assert np.abs(img[2, 2] - NAVY).max() <= 2
        lit = np.abs(img - NAVY).max(axis=2) > 40
        ys, xs = np.nonzero(lit)
        assert len(xs) > 500
        assert abs((xs.min() + xs.max()) / 2 - img.shape[1] / 2) < 8
        assert abs((ys.min() + ys.max()) / 2 - img.shape[0] / 2) < 8
        assert np.abs(_pixels(win, 0.0) - NAVY).max() <= 2

        seen, log = [], []
        win.setup = lambda: log.append("setup")
        win.on_key_press = lambda k, m: seen.append(k)
        win.on_key_release = lambda k, m: seen.append(k)
        win.on_mouse_press = lambda *a: seen.append(a)
        win.on_mouse_motion = lambda x, y, dx, dy: seen.append("motion") if (dx, dy) == (37, 41) else None

        def update():
            log.append(("update", time.perf_counter() - player.started, Time.unscaled_delta_time,
                        Input.get_key(pygame.K_w)))
            if len(log) == 2:
                pygame.event.post(pygame.event.Event(pygame.KEYUP, key=pygame.K_w, mod=0))
            else:
                win.close()

        win.on_update = update
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w, mod=0))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(9, 9), rel=(37, 41), buttons=(0, 0, 0)))
        win.run(60)
        assert log[0] == "setup"
        _, at, dt, held = log[1]
        assert at >= 0.5 and dt <= 0.1 and not held
        assert seen == []
        assert win.splash._player is None and not _attach().active  # once per process
    finally:
        window_support.safe_close(None)


@pytest.mark.window
def test_window_quit_and_failures(enabled, monkeypatch):
    import pygame
    win = _window("2d", splash=False)
    assert win.splash._player is None
    win.splash = {"enabled": True, "duration": 5, "fade": 0}
    ran = []
    win.on_update = lambda: ran.append(1)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    start = time.perf_counter()
    win.run()
    assert not ran and time.perf_counter() - start < 4

    monkeypatch.setattr(splash, "_played", False)
    monkeypatch.setattr(splash, "ASSET_DIR", enabled / "nowhere")
    win = _window("2d")
    assert not win.splash.active
    win.on_update = lambda: (ran.append(1), win.close())
    win.run()
    assert ran == [1]
    window_support.safe_close(None)
