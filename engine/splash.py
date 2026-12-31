"""Startup splash screen: "Powered by PyEngine" shown while the game loads.

The splash appears as soon as a window is created and stays up while the
scene loads. window.run() waits for whatever is left of the duration,
fades out and then starts the game.

Configure it in the project's pyproject.toml::

    [tool.pyengine.splash]
    enabled = true
    duration = 2.5

or in code::

    window = Window3D(1280, 720, "Game", splash=False)
    window = Window3D(1280, 720, "Game", splash=4)
    window.splash.configure(duration=4, skippable=True)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from engine import errors as _errors
from engine.log import get_logger, log_ignored

__all__ = ["SplashScreen"]

_log = get_logger("splash")

ENV_VAR = "PYENGINE_SPLASH"
ASSET_DIR = Path(__file__).resolve().parent / "assets" / "splash"
ASSET_FILES = ("splash-dark.png", "splash-light.png")
BUILT_CONFIG = "pyengine_splash.json"

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "duration": 2.5,
    "fade": 0.4,
    "background": "#0b1527",
    "skippable": False,
}
_MAX_DURATION = 60.0

# The splash plays once per process, like Unity's.
_played = False
# Tests of the splash itself set this to see it under pytest.
_allow_under_pytest = False

_now = time.perf_counter


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def _bool(name, value) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Splash setting '{name}' must be true or false, got {value!r}.")


def _seconds(name, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or value < 0 or value > _MAX_DURATION:
        raise ValueError(f"Splash setting '{name}' must be a number of seconds from 0 to "
                         f"{_MAX_DURATION:g}, got {value!r}.")
    return float(value)


def _color(value) -> Tuple[float, float, float]:
    bad = ValueError(f"Splash setting 'background' must be a hex color like '#0b1527' or an "
                     f"(r, g, b) tuple in 0..1, got {value!r}.")
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(c * 2 for c in text)
        if len(text) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in text):
            raise bad
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    try:
        rgb = tuple(float(c) for c in value)[:3]
    except (TypeError, ValueError):
        raise bad from None
    if len(rgb) < 3 or not all(0.0 <= c <= 1.0 for c in rgb):
        raise bad
    return rgb


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(c * 255):02x}" for c in rgb)


def _check(name, value):
    if name in ("enabled", "skippable"):
        return _bool(name, value)
    if name in ("duration", "fade"):
        return _seconds(name, value)
    if name == "background":
        return _color(value)
    raise ValueError(_errors.unknown("splash setting", name, DEFAULTS))


def _normalize(spec, strict: bool = True, source: str = "splash") -> Dict[str, Any]:
    """Turn True/False, seconds or a mapping into validated settings."""
    if spec is None:
        return {}
    if isinstance(spec, bool):
        return {"enabled": spec}
    if isinstance(spec, SplashScreen):
        spec = spec.to_dict()
    if isinstance(spec, (int, float)):
        spec = {"enabled": spec > 0, "duration": spec}
    if not isinstance(spec, dict):
        msg = (f"{source} must be true, false, a number of seconds or a table of settings "
               f"({_errors.listing(DEFAULTS)}), got {spec!r}.")
        if strict:
            raise ValueError(msg)
        _errors.warn(msg + " Using the defaults.", "splash")
        return {}
    out = {}
    for key, value in spec.items():
        try:
            out[key] = _check(key, value)
        except ValueError as exc:
            if strict:
                raise
            _errors.warn(f"{source}: {exc} Ignoring it.", "splash")
    return out


def _plain(values: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(values)
    if "background" in out:
        out["background"] = _hex(out["background"])
    return out


def _read_toml(path: Path) -> dict:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib
    with open(path, "rb") as f:
        return tomllib.load(f)


def _section(data: dict):
    tool = data.get("tool", {})
    section = tool.get("pyengine", {}) if isinstance(tool, dict) else {}
    return section.get("splash") if isinstance(section, dict) else None


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False)) or "__compiled__" in globals()


def _bundle_dirs():
    dirs = []
    if getattr(sys, "_MEIPASS", None):
        dirs.append(Path(sys._MEIPASS))
    dirs.append(Path(__file__).resolve().parent.parent)
    dirs.append(Path(sys.executable).resolve().parent)
    return dirs


def _find_pyproject(start) -> Optional[Path]:
    """The nearest pyproject.toml at or a few folders above *start*."""
    try:
        here = Path(start).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    for folder in [here, *list(here.parents)[:4]]:
        candidate = folder / "pyproject.toml"
        if candidate.is_file():
            return candidate
    return None


def _project_settings(project_root=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(settings, forced) from the built game or the project's pyproject.toml."""
    if _is_frozen():
        for folder in _bundle_dirs():
            path = folder / BUILT_CONFIG
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    return (_normalize(data.get("settings"), False, BUILT_CONFIG),
                            _normalize(data.get("overrides"), False, BUILT_CONFIG))
                except (OSError, ValueError, AttributeError) as exc:
                    _errors.warn(f"Could not read {path}: {exc}. Using splash defaults.", "splash")
                    return {}, {}
        return {}, {}

    starts = []
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file:
        starts.append(Path(main_file).parent)
    starts.append(project_root if project_root is not None else ".")
    seen = set()
    for start in starts:
        path = _find_pyproject(start)
        if path is None or path in seen:
            continue
        seen.add(path)
        try:
            section = _section(_read_toml(path))
        except Exception as exc:  # unreadable or invalid TOML, or no TOML parser
            _log.debug("Could not read %s: %s", path, exc)
            continue
        if section is not None:
            return _normalize(section, False, f"{path} [tool.pyengine.splash]"), {}
    return {}, {}


def _env_settings() -> Dict[str, Any]:
    raw = os.environ.get(ENV_VAR, "").strip().lower()
    if not raw:
        return {}
    if raw in ("0", "off", "false", "no"):
        return {"enabled": False}
    if raw in ("on", "true", "yes"):
        return {"enabled": True}
    try:
        seconds = _seconds("duration", float(raw))
    except ValueError:
        _errors.warn(f"Ignoring {ENV_VAR}={raw!r}. Use 0 or off to disable the splash, on to "
                     f"enable it, or a number of seconds up to {_MAX_DURATION:g}.", "splash")
        return {}
    return {"enabled": seconds > 0, "duration": seconds}


def _suppressed() -> bool:
    """True where a splash must never show: test runs and headless drivers."""
    testing = sys.modules.get("engine.testing")
    if testing is not None and getattr(testing, "_session", None) is not None:
        return True
    if not _allow_under_pytest and ("pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ):
        return True
    return os.environ.get("SDL_VIDEODRIVER", "").lower() == "dummy"


class SplashScreen:
    """Settings of the "Powered by PyEngine" screen shown before the game starts.

    Change them on window.splash before window.run().
    """

    enabled: bool = True
    duration: float = 2.5
    fade: float = 0.4
    background: Tuple[float, float, float] = (0.043, 0.082, 0.153)
    skippable: bool = False

    def __init__(self, enabled: bool = True, duration: float = 2.5, fade: float = 0.4,
                 background="#0b1527", skippable: bool = False):
        self.__dict__.update(_forced={}, _player=None, _allowed=False)
        self.configure(enabled=enabled, duration=duration, fade=fade,
                       background=background, skippable=skippable)

    def __setattr__(self, name, value):
        if name in DEFAULTS:
            value = _check(name, value)
            value = self._forced.get(name, value)
        object.__setattr__(self, name, value)

    def __repr__(self):
        return "SplashScreen(" + ", ".join(f"{k}={v!r}" for k, v in self.to_dict().items()) + ")"

    def configure(self, **settings) -> "SplashScreen":
        """Change several settings at once: enabled, duration, fade, background, skippable."""
        for key, value in _normalize(settings).items():
            setattr(self, key, value)
        return self

    def to_dict(self) -> Dict[str, Any]:
        """The settings as plain values, ready for JSON."""
        return _plain({k: getattr(self, k) for k in DEFAULTS})

    @property
    def active(self) -> bool:
        """True when the splash will be shown for this window."""
        return bool(self._allowed and self.enabled and self.duration > 0)

    @classmethod
    def _for_window(cls, spec, project_root, allowed: bool) -> "SplashScreen":
        code = _normalize(spec)  # mistakes in code raise, even in test runs
        screen = cls()
        if not allowed:
            return screen.configure(**code)
        try:
            project, forced = _project_settings(project_root)
            forced = {**forced, **_env_settings()}
        except Exception as exc:
            _log.warning("Could not read splash settings: %s", exc)
            project, forced = {}, {}
        screen.configure(**{**project, **code, **forced})
        screen._forced = forced
        screen._allowed = True
        return screen


# ---------------------------------------------------------------------------
# Picture
# ---------------------------------------------------------------------------
def _is_light(rgb) -> bool:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55


def _load_logo(background):
    """The logo with "Powered by" as an RGBA image, or None when unavailable."""
    path = ASSET_DIR / (ASSET_FILES[1] if _is_light(background) else ASSET_FILES[0])
    try:
        from PIL import Image
        with Image.open(path) as img:
            logo = img.convert("RGBA")
        if logo.width < 1 or logo.height < 1:
            raise ValueError("empty image")
        return logo
    except Exception as exc:
        _log.warning("Skipping the splash screen: cannot load %s (%s).", path, exc)
        return None


def _layout(width: int, height: int, aspect: float) -> Tuple[int, int, int, int]:
    """(x, y, w, h) of the centered logo inside a window."""
    share = 0.46 if width >= height else 0.72
    w = min(width * share, height * 0.42 * aspect, 1400.0)
    w = max(1, min(width, round(w)))
    h = max(1, min(height, round(w / aspect)))
    return (width - w) // 2, (height - h) // 2, w, h


def _compose(logo, size, background):
    from PIL import Image
    scaled = logo.resize(size, Image.LANCZOS)
    base = Image.new("RGBA", size, tuple(round(c * 255) for c in background) + (255,))
    return Image.alpha_composite(base, scaled).convert("RGB")


def _ease(x: float) -> float:
    x = 0.0 if x < 0.0 else 1.0 if x > 1.0 else x
    return x * x * (3.0 - 2.0 * x)


_VS = """
#version 330 core
in vec2 in_pos;
in vec2 in_tex;
uniform vec4 rect;
out vec2 uv;
void main() {
    uv = in_tex;
    gl_Position = vec4(mix(rect.xy, rect.zw, in_pos * 0.5 + 0.5), 0.0, 1.0);
}
"""
_FS = """
#version 330 core
in vec2 uv;
uniform sampler2D tex;
uniform vec3 background;
uniform float opacity;
out vec4 color;
void main() { color = vec4(mix(background, texture(tex, uv).rgb, opacity), 1.0); }
"""


class _Player:
    """Draws and times the splash on one window."""

    def __init__(self, window, screen: SplashScreen):
        import moderngl
        import pygame
        self.gl, self.pg = moderngl, pygame
        self.window, self.screen, self.ctx = window, screen, window._ctx
        self.prog = self.vao = self.tex = None
        self.logo = None
        self.logo_light = None
        self.key = None
        self.started = 0.0
        self.opacity = 0.0
        self.quit = False
        self.skip = False
        self.held_keys, self.held_buttons = set(), set()

    # -- drawing -----------------------------------------------------------
    def _size(self):
        w, h = self.pg.display.get_window_size()
        if w <= 0 or h <= 0:
            w, h = self.window.width, self.window.height
        return max(1, int(w)), max(1, int(h))

    def prepare(self) -> bool:
        bg = self.screen.background
        light = _is_light(bg)
        if self.logo is None or light != self.logo_light:
            self.logo = _load_logo(bg)
            self.logo_light = light
            if self.logo is None:
                return False
        if self.prog is None:
            self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
            self.prog["tex"].value = 0
            self.vao = self.ctx.vertex_array(self.prog, [(self.window._2d_vbo, "2f 2f", "in_pos", "in_tex")])
        w, h = self._size()
        key = (w, h, bg)
        if key != self.key:
            x, y, lw, lh = _layout(w, h, self.logo.width / self.logo.height)
            image = _compose(self.logo, (lw, lh), bg)
            if self.tex is not None:
                self.tex.release()
                self.tex = None
            self.tex = self.ctx.texture((lw, lh), 3, image.tobytes(), alignment=1)
            self.tex.filter = (self.gl.LINEAR, self.gl.LINEAR)
            self.tex.repeat_x = self.tex.repeat_y = False
            self.prog["rect"].value = (x / w * 2 - 1, 1 - (y + lh) / h * 2,
                                       (x + lw) / w * 2 - 1, 1 - y / h * 2)
            self.prog["background"].value = bg
            self.key = key
        return True

    def draw(self, opacity: float, present: bool = True):
        gl, ctx = self.gl, self.ctx
        w, h, bg = self.key
        self.opacity = opacity
        viewport, scissor = ctx.viewport, ctx.scissor
        ctx.screen.use()
        ctx.scissor = None
        ctx.viewport = (0, 0, w, h)
        ctx.disable(gl.DEPTH_TEST | gl.BLEND)
        try:
            ctx.clear(bg[0], bg[1], bg[2], 1.0)
            if opacity > 0.0:
                self.prog["opacity"].value = opacity
                self.tex.use(location=0)
                self.vao.render(gl.TRIANGLES)
            if present:
                self.pg.display.flip()
        finally:
            ctx.enable(gl.DEPTH_TEST | gl.BLEND)
            ctx.viewport = viewport
            ctx.scissor = scissor

    def release(self):
        for name in ("tex", "vao", "prog"):
            res = getattr(self, name)
            if res is not None:
                setattr(self, name, None)
                try:
                    res.release()
                except Exception:
                    log_ignored("splash: release GPU resource")

    # -- input -------------------------------------------------------------
    def _events(self):
        pg = self.pg
        if not getattr(self.window, "_use_pygame_events", True):
            pg.event.pump()
            return
        for e in pg.event.get():
            kind = e.type
            if kind == pg.QUIT:
                self.quit = True
            elif kind == pg.KEYDOWN:
                self.held_keys.add(e.key)
                self.skip = self.skip or self.screen.skippable
            elif kind == pg.KEYUP:
                self.held_keys.discard(e.key)
            elif kind == pg.MOUSEBUTTONDOWN:
                if e.button not in (4, 5):  # 4 and 5 are the wheel
                    self.held_buttons.add(e.button)
                    self.skip = self.skip or self.screen.skippable
            elif kind == pg.MOUSEBUTTONUP:
                self.held_buttons.discard(e.button)
            elif kind == pg.VIDEORESIZE:
                win = self.window
                win.width, win.height = e.w, e.h
                self.ctx.viewport = (0, 0, e.w, e.h)
                if win._current_scene:
                    win._current_scene.on_resize(e.w, e.h)
                win.on_resize(e.w, e.h)

    def _wait(self, frame_start: float):
        rest = 1.0 / 60.0 - (_now() - frame_start)
        if rest > 0:
            time.sleep(rest)

    def _fade(self) -> float:
        return min(self.screen.fade, self.screen.duration / 2.0)

    # -- timeline ----------------------------------------------------------
    def begin(self):
        """Fade in now, so the logo is up while the game loads."""
        self.pg.event.pump()
        self.started = _now()
        fade = self._fade()
        while fade > 0:
            t = _now()
            x = (t - self.started) / fade
            if x >= 1.0:
                break
            self.draw(_ease(x))
            self.pg.event.pump()  # events stay queued for run()
            self._wait(t)
        self.draw(1.0)

    def finish(self) -> bool:
        """Hold for the rest of the duration and fade out. False if the window was closed."""
        fade = self._fade()
        now = _now() - self.started
        # Loading counts toward the duration, but the fade-out always plays.
        end = max(self.screen.duration, now + fade)
        while True:
            t = _now()
            now = t - self.started
            self._events()
            if self.quit:
                return False
            if self.skip:
                self.skip = False
                end = min(end, now + fade)
            if now >= end:
                break
            if self.prepare():
                self.draw(_ease((end - now) / fade) if fade > 0 else 1.0)
            self._wait(t)
        if fade > 0:
            self.draw(0.0)
        self._events()
        return not self.quit


# ---------------------------------------------------------------------------
# Window hooks
# ---------------------------------------------------------------------------
def _attach(spec, project_root, embedded: bool) -> SplashScreen:
    allowed = not embedded and not _played and not _suppressed()
    return SplashScreen._for_window(spec, project_root, allowed)


def _release(screen):
    player = getattr(screen, "_player", None)
    if player is not None:
        screen._player = None
        player.release()


def _fail(screen: SplashScreen, exc: Exception):
    _log.warning("Skipping the splash screen: %s", exc)
    _log.debug("Splash screen error", exc_info=True)
    screen._allowed = False
    _release(screen)


def _show(window):
    """Put the splash on screen right after the window opens."""
    screen = window._splash
    if not screen.active:
        return
    try:
        screen._player = _Player(window, screen)
        if not screen._player.prepare():
            screen._allowed = False
            _release(screen)
            return
        screen._player.begin()
    except Exception as exc:
        _fail(screen, exc)


def _refresh(window):
    """Redraw after the window was resized during loading."""
    player = getattr(getattr(window, "_splash", None), "_player", None)
    if player is None:
        return
    try:
        if player.prepare():
            player.draw(player.opacity)
    except Exception as exc:
        _fail(window._splash, exc)


def _finish(window) -> bool:
    """Play out the splash before the first game frame. False if the user quit."""
    global _played
    screen = getattr(window, "_splash", None)
    if screen is None or not screen._allowed:
        return True
    _played = True
    keep_going = True
    try:
        if screen.active:
            if screen._player is None:  # enabled after the window was created
                _show(window)
            player = screen._player
            if player is not None and player.prepare():
                screen._allowed = False
                keep_going = player.finish()
                _hand_over(window, player)
    except Exception as exc:
        _fail(screen, exc)
        keep_going = True
    finally:
        screen._allowed = False
        _release(screen)
    return keep_going


def _hand_over(window, player: _Player):
    """Start the game with no leftover input and a fresh frame clock."""
    from engine.input import Input
    if getattr(window, "_use_pygame_events", True):
        Input._update_frame_start()
        Input._keys_pressed.clear()
        Input._mouse_buttons.clear()
        window._splash_held = ((player.held_keys, player.held_buttons)
                               if (player.held_keys or player.held_buttons) else None)
        try:
            player.pg.mouse.get_rel()
        except Exception:
            log_ignored("splash: reset mouse motion")
    window._clock.tick()


def _swallow(window, event) -> bool:
    """Drop the release of a key or button that went down during the splash."""
    import pygame
    keys, buttons = window._splash_held
    kind = event.type
    drop = False
    if kind in (pygame.KEYUP, pygame.KEYDOWN) and event.key in keys:
        keys.discard(event.key)
        drop = kind == pygame.KEYUP
    elif kind in (pygame.MOUSEBUTTONUP, pygame.MOUSEBUTTONDOWN) and event.button in buttons:
        buttons.discard(event.button)
        drop = kind == pygame.MOUSEBUTTONUP
    if not keys and not buttons:
        window._splash_held = None
    return drop


def _abandon(window):
    """A custom loop called tick() directly, or the window closed: let go."""
    screen = getattr(window, "_splash", None)
    if screen is not None:
        screen._allowed = False
        _release(screen)
