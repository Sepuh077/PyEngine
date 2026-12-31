"""Run a game headlessly with a fixed timestep and scripted input.

    pyengine test-run game.py --frames 300 --input smoke.json --screenshot out.png --report out.json

    from engine.testing import GameHarness, run_game
    report = run_game("game.py", frames=120, render=False)

    with GameHarness(MyScene(), render=False) as game:
        game.hold("w", frames=60)
        assert game.state["score"] == 0
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import logging
import math
import operator
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from engine import errors as _err

__all__ = ["GameHarness", "run_game", "expose", "is_testing", "load_script"]

_exposed: Dict[str, Any] = {}
_session: Optional["GameHarness"] = None
_probe: Optional[tuple] = None
_real_clock = time.perf_counter


def expose(name: str, value) -> None:
    """Add a value, or a zero-argument function returning one, to the test report's "state"."""
    _exposed[name] = value


def is_testing() -> bool:
    """True while a scripted test run is active."""
    return _session is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _jsonable(v, depth=0):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else str(v)
    if depth > 6:
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_jsonable(x, depth + 1) for x in (sorted(v, key=str) if isinstance(v, (set, frozenset)) else v)]
    d = getattr(v, "__dict__", None)
    if isinstance(d, dict):
        if "components" in d and "name" in d:
            return d["name"]
        if "game_object" in d:
            name = getattr(v, "display_name", None)
            return name if isinstance(name, str) else getattr(d["game_object"], "name", type(v).__name__)
    if hasattr(v, "collider") and hasattr(v, "point"):
        return {"point": _jsonable(v.point, depth + 1), "distance": _jsonable(v.distance, depth + 1)}
    if hasattr(v, "fired") and hasattr(v, "hits"):
        return {"fired": v.fired, "hits": len(v.hits), "damage": _jsonable(v.damage)}
    if hasattr(v, "tolist"):
        return _jsonable(v.tolist(), depth + 1)
    if hasattr(v, "x") and hasattr(v, "y"):
        return _jsonable([v.x, v.y] + ([v.z] if hasattr(v, "z") else []), depth + 1)
    return str(v)


class _Clock:
    def __init__(self, h):
        self.h = h

    def tick(self, fps=0):
        return self.h.dt * 1000.0

    tick_busy_loop = tick

    def get_fps(self):
        return float(self.h.fps)

    def get_time(self):
        return self.h.dt * 1000.0

    get_rawtime = get_time


class _Shim:
    def __init__(self, base, **over):
        self._base = base
        self.__dict__.update(over)

    def __getattr__(self, name):
        return getattr(self._base, name)


class _Keys:
    def __init__(self, pressed):
        self.pressed = pressed

    def __getitem__(self, k):
        return k in self.pressed

    def __len__(self):
        return 512


class _LogCatcher(logging.Handler):
    def __init__(self, h):
        super().__init__(logging.WARNING)
        self.h = h

    def emit(self, record):
        msg = record.getMessage()
        if record.levelno >= logging.ERROR:
            exc = record.exc_info[1] if record.exc_info else None
            self.h._error(exc, context=msg)
        elif msg not in self.h.warnings and len(self.h.warnings) < 50:
            self.h.warnings.append(msg)


_PROBE = """
import os, sys
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame, moderngl
pygame.display.init()
import runpy
runpy.run_path(sys.argv[1])["request_gl_context"](pygame)
pygame.display.set_mode((64, 64), pygame.OPENGL | pygame.DOUBLEBUF | pygame.HIDDEN)
moderngl.create_context(require=330).release()
"""


def display_available():
    """(ok, reason). Probes OpenGL in a subprocess so a broken driver can't crash us."""
    global _probe
    if os.environ.get("PYENGINE_SKIP_WINDOW_TESTS", "").lower() in ("1", "true", "yes"):
        return False, "PYENGINE_SKIP_WINDOW_TESTS is set"
    if os.environ.get("SDL_VIDEODRIVER", "").lower() == "dummy":
        return False, "SDL_VIDEODRIVER=dummy"
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False, "no display (DISPLAY is not set)"
    if _probe is None:
        try:
            helper = str(Path(__file__).with_name("gl_context.py"))
            r = subprocess.run([sys.executable, "-c", _PROBE, helper], capture_output=True, text=True,
                               errors="replace", timeout=30)
            lines = r.stderr.strip().splitlines()
            _probe = (True, "") if r.returncode == 0 else (False, lines[-1] if lines else f"probe exit {r.returncode}")
        except (OSError, subprocess.SubprocessError) as exc:
            _probe = (False, str(exc))
    return _probe


# ---------------------------------------------------------------------------
# Input scripts
# ---------------------------------------------------------------------------
_VERBS = ("key", "action", "click", "look", "move_to", "scroll", "click_ui", "release",
          "screenshot", "expect", "snapshot", "call", "emit")
_STEP_KEYS = ("frame", "time", "hold", "seconds", "value", "at", "args", "data", "comment") + _VERBS
_SCRIPT_KEYS = ("frames", "fps", "seed", "size", "steps", "expect", "args", "comment", "description")
_AFTER = ("screenshot", "expect", "snapshot")
_OPS = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge,
        "<": operator.lt, "<=": operator.le, "in": lambda a, b: a in b,
        "contains": lambda a, b: b in a, "approx": lambda a, b: abs(a - b) <= 0.01}


def load_script(script) -> dict:
    """Read and validate an input script (path, JSON text, list of steps or dict)."""
    if script is None:
        return {"steps": []}
    if isinstance(script, (str, os.PathLike)):
        text = str(script)
        if not text.lstrip().startswith(("[", "{")):
            if not os.path.isfile(text):
                raise FileNotFoundError(f"Input script not found: {text}." + _err.file_hint(text))
            text = Path(text).read_text(encoding="utf-8-sig")
        try:
            script = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"Input script is not valid JSON: {exc}") from None
    if isinstance(script, list):
        script = {"steps": script}
    if not isinstance(script, dict):
        raise ValueError("Input script must be a list of steps or an object with 'steps'.")
    for k in script:
        if k not in _SCRIPT_KEYS:
            raise ValueError(_err.unknown("input script field", k, _SCRIPT_KEYS))
    out = dict(script)
    out["steps"] = list(script.get("steps") or [])
    for i, st in enumerate(out["steps"]):
        if not isinstance(st, dict):
            raise ValueError(f"Step {i} must be an object, got {st!r}.")
        for k in st:
            if k not in _STEP_KEYS:
                raise ValueError(f"Step {i}: " + _err.unknown("step field", k, _STEP_KEYS))
        if sum(v in st for v in _VERBS) != 1:
            raise ValueError(f"Step {i} needs exactly one of: {_err.listing(_VERBS)}.")
    for exp in [out.get("expect")] + [st.get("expect") for st in out["steps"]]:
        if exp is None:
            continue
        if not isinstance(exp, dict):
            raise ValueError("'expect' must be an object mapping paths to expected values.")
        for cond in exp.values():
            if isinstance(cond, dict):
                for op in cond:
                    if op not in _OPS:
                        raise ValueError(_err.unknown("comparison", op, _OPS))
    return out


def _lookup(report, path):
    parts = path.split(".")
    cur = report
    if parts[0] == "events" and len(parts) > 1:
        return report["events"]["counts"].get(".".join(parts[1:]), 0)
    if parts[0] == "errors" and len(parts) == 1:
        return len(report["errors"])
    i = 0
    while i < len(parts):
        if isinstance(cur, dict):
            # Names may contain dots, so try the longest join first.
            for j in range(len(parts), i, -1):
                k = ".".join(parts[i:j])
                if k in cur:
                    cur, i = cur[k], j
                    break
            else:
                raise KeyError(f"'{path}': no '{parts[i]}'." + _err.hint(parts[i], cur, "Available"))
        elif isinstance(cur, list):
            k = parts[i]
            if k == "length":
                cur = len(cur)
            elif k.lstrip("-").isdigit() and -len(cur) <= int(k) < len(cur):
                cur = cur[int(k)]
            else:
                raise KeyError(f"'{path}': '{k}' is not an index into a list of {len(cur)} (or 'length').")
            i += 1
        else:
            raise KeyError(f"'{path}': cannot read '{parts[i]}' from {cur!r}.")
    return cur


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
_TIME_FIELDS = ("delta_time", "unscaled_delta_time", "scale", "time", "maximum_delta_time",
                "fixed_delta_time", "maximum_physics_steps", "fixed_time", "_physics_accumulator")


class GameHarness:
    """Drive a scene, window or game function one fixed step at a time.

    target: a Scene (or subclass), a zero-argument function returning a Scene
    or a Window, or a Window subclass. render: None = auto, True, or False.
    """

    def __init__(self, target=None, *, fps: float = 60, size=None, render: Optional[bool] = None,
                 seed: int = 0, show: bool = False, raise_errors: bool = True,
                 max_objects: int = 100, max_events: int = 100, output_dir=None,
                 reset: bool = True, _start: bool = True):
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.size = tuple(size) if size else None
        self.seed = seed
        self.show = show
        self.raise_errors = raise_errors
        self.max_objects = max_objects
        self.max_events = max_events
        self.output_dir = Path(output_dir) if output_dir else Path.cwd()
        self.frame = 0
        self.closed = False
        self.window = None
        self.errors: List[dict] = []
        self.warnings: List[str] = []
        self.checks: List[dict] = []
        self.screenshots: List[str] = []
        self.snapshots: Dict[str, Any] = {}
        self.event_counts: Dict[str, int] = {}
        self.event_log: List[dict] = []
        self.frame_times: List[float] = []
        self.namespace: Dict[str, Any] = {}
        self.target_name = ""
        self.ran = False
        self._pending: List[Callable] = []
        self._events: list = []
        self._later: Dict[int, list] = {}
        self._after: Dict[int, list] = {}
        self._before: Dict[int, list] = {}
        self._capture: List[str] = []
        self._patches: list = []
        self._final = None
        self._driver = None
        self._active = False
        self._reset = reset
        self.render_reason = ""
        if render is False:
            self.rendering, self.render_reason = False, "disabled"
        else:
            self.rendering, self.render_reason = display_available()
            if not self.rendering:
                self.warnings.append(f"Rendering unavailable ({self.render_reason}); simulating without screenshots.")
        if _start:
            self._begin()
            try:
                if target is not None:
                    self._open(target)
            except BaseException:
                self.close()
                raise

    # -- session -----------------------------------------------------------
    def _patch(self, obj, name, value):
        self._patches.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def _begin(self):
        global _session
        if _session is not None:
            raise RuntimeError("Another GameHarness is active. Close it first.")
        import numpy as np
        import pygame
        from engine import drawing, events, window_base
        from engine.component import Time
        from engine.input import Input
        self._pg, self._ev, self._Time, self._Input = pygame, events, Time, Input
        self._wb = window_base
        self._act = importlib.import_module("engine.input.actions")
        _session = self
        self._active = True
        self._saved_time = {k: getattr(Time, k) for k in _TIME_FIELDS}
        self._saved_rand = random.getstate()
        self._saved_np = np.random.get_state()
        self._saved_window = drawing._current_window
        self._saved_env = {k: os.environ.get(k) for k in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER")}
        self._was_init = pygame.get_init()
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        if not self.rendering:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        if self._reset:
            events.reset()
            self._act.reset()
            _exposed.clear()
        self._act.actions.frame = 0
        self._clear_input()
        Time.delta_time = Time.unscaled_delta_time = Time.time = Time.fixed_time = 0.0
        Time._physics_accumulator = 0.0
        Time.scale = 1.0
        random.seed(self.seed)
        np.random.seed(self.seed % (2 ** 32))
        rng = random.Random(self.seed)

        class _SeededMeta(type):
            def __call__(cls, x=None):
                return random.Random(rng.random() if x is None else x)

            def __instancecheck__(cls, obj):
                return isinstance(obj, random.Random)

        class _Seeded(metaclass=_SeededMeta):
            pass
        shim_r = _Shim(random, Random=_Seeded)
        now = lambda: 1000.0 + self.frame * self.dt  # noqa: E731
        shim_t = _Shim(time, perf_counter=now, monotonic=now, time=now)
        for mod, attr, shim in (("engine.d3.weapon", "random", shim_r), ("engine.d3.particle", "random", shim_r),
                                ("engine.d2.particle", "random", shim_r), ("engine.ui.manager", "time", shim_t),
                                ("engine.ui.html.stats", "time", shim_t)):
            self._patch(importlib.import_module(mod), attr, shim)
        gp = importlib.import_module("engine.input.gamepad").gamepads
        self._patch(gp, "auto_detect", False)

        self._patch(window_base, "_test_session", self)
        self._orig_init = window_base.WindowBase.__init__
        self._patch(pygame.event, "get", self._get_events)
        self._patch(pygame.key, "get_pressed", lambda: _Keys(Input._keys_pressed))
        self._patch(pygame.key, "get_mods", lambda: 0)
        self._patch(pygame.mouse, "get_pos", lambda: tuple(Input._mouse_position))
        self._patch(pygame.mouse, "get_rel", lambda: tuple(Input._mouse_delta))
        self._patch(pygame.mouse, "get_pressed",
                    lambda num_buttons=3: tuple(b in Input._mouse_buttons for b in (1, 2, 3, 6, 7)[:num_buttons]))
        self._patch(pygame.mouse, "set_pos", lambda *a: None)
        self._patch(pygame.mouse, "get_focused", lambda: True)
        self._patch(pygame.key, "get_focused", lambda: True)
        inp = importlib.import_module("engine.input.input")
        self._patch(inp, "_apply_pygame_cursor_visible", lambda v: None)
        self._patch(inp, "_apply_pygame_cursor_locked", lambda v: None)
        self._patch(pygame.display, "flip", self._flip)
        from engine import errors as _errors
        from engine.ui.html import css as _css
        _errors._warned.clear()  # every run reports its own warnings
        _css._warned.clear()
        self._log = _LogCatcher(self)
        logging.getLogger("pyengine").addHandler(self._log)
        self._sub = events.events.on("*", self._on_event, priority=-1000000)

    def _clear_input(self):
        I = self._Input
        I._update_frame_start()
        I._keys_pressed.clear()
        I._mouse_buttons.clear()
        I._mouse_position = (0, 0)
        I._cursor_visible, I._cursor_locked, I._cursor_host_released = True, False, False

    def _open(self, target):
        from engine.scene import Scene
        from engine.window_base import WindowBase
        self.target_name = getattr(target, "__name__", type(target).__name__)
        if isinstance(target, (str, os.PathLike)):
            from engine.scene import SceneManager
            self.target_name = str(target)
            target = SceneManager.load_scene(str(target))
        if callable(target) and not isinstance(target, (Scene, WindowBase)):
            result = target()
            if self.ran:
                return
            if result is not None:
                target = result
            elif self.window is not None:
                target = self.window
        if isinstance(target, Scene):
            if type(target).__module__.startswith("engine.d2") or any(
                    c.__name__ == "Scene2D" for c in type(target).__mro__):
                from engine.d2 import Window2D as W
            else:
                from engine.d3 import Window3D as W
            w, h = self.size or (1280, 720)
            win = W(w, h, "PyEngine test", auto_load_scriptable_assets=False)
            win.show_scene(target)
        elif isinstance(target, WindowBase):
            win = target
        else:
            raise TypeError(f"GameHarness needs a Scene, a Window subclass or a function returning one; "
                            f"got {type(target).__name__}.")
        self._start_window(win)

    def _start_window(self, win):
        win._fps = 0
        win.start()
        win._running = True
        self._Input._mouse_position = (win.width // 2, win.height // 2)

    # -- window hooks ------------------------------------------------------
    def init_window(self, win, a) -> bool:
        pg = self._pg
        if self.window is not None:
            raise RuntimeError("A test run supports one window.")
        width, height = self.size or (a["width"], a["height"])
        if self.rendering:
            orig = pg.display.set_mode

            def hidden(size, flags=0, *args, **kw):
                return orig(size, flags if self.show else flags | pg.HIDDEN)
            pg.display.set_mode = hidden
            self._wb._test_session = None
            try:
                self._orig_init(win, width, height, a["title"], a["resizable"], a["project_root"],
                                a["auto_load_scriptable_assets"], a["background_color"], True, True,
                                vsync=False, manage_gc=False, splash=a.get("splash"))
            finally:
                pg.display.set_mode = orig
                self._wb._test_session = self
        else:
            self._init_headless(win, width, height, a)
        self.window = win
        win._clock = _Clock(self)
        win._fps = 0
        self._real_render = win._render
        win._render = self._render
        return True

    def _init_headless(self, win, width, height, a):
        from engine import drawing
        from engine.gc_control import GCController
        from engine.scriptable_object import ScriptableObject
        pg = self._pg
        win.width, win.height, win.title = width, height, a["title"]
        win.background_color = a["background_color"]
        root = a["project_root"]
        win.project_root = root if isinstance(root, Path) else Path(root).resolve()
        win.auto_load_scriptable_assets = a["auto_load_scriptable_assets"]
        from engine import splash as _splash_mod
        win._splash = _splash_mod._attach(a.get("splash"), win.project_root, embedded=True)
        win._splash_held = None
        win._ensure_project_on_sys_path()
        win._use_pygame_window = win._use_pygame_events = True
        pg.display.init()
        pg.font.init()
        pg.display.set_mode((width, height))
        win._ctx = None
        win._2d_surface = pg.Surface((width, height), pg.SRCALPHA)
        win._2d_dirty = False
        win._fonts, win._image_cache = {}, {}
        win.show_profiler, win.profiler_interval, win._profiler_text = False, 0.25, ""
        win._last_profiler_time, win._caption_base = 0.0, a["title"]
        win.objects, win._current_scene = [], None
        win._running, win._delta_time, win._setup_done = False, 0.0, False
        ScriptableObject.set_project_root(str(win.project_root))
        if win.auto_load_scriptable_assets:
            win._load_scriptable_objects()
        drawing.set_window(win)
        win._gc_controller = GCController(enabled=False, debug=False)
        noop = lambda *args, **kw: None  # noqa: E731
        for name in ("_ensure_mesh", "_release_mesh", "_cleanup_gpu", "build_static_batches",
                     "clear_static_batches", "draw_collider", "_render_2d_overlay"):
            if hasattr(win, name):
                setattr(win, name, noop)

    def run_window(self, win, fps=60):
        if self.ran:
            return
        self.ran = True
        self._start_window(win)
        if self._driver is not None:
            self._driver()

    def _get_events(self, *a, **kw):
        evs, self._events = self._events, []
        return evs

    def _render(self):
        win = self.window
        if self.rendering:
            self._real_render()
            if self._capture:
                self._flip()
            return
        win._2d_surface.fill((0, 0, 0, 0))
        scene = win._current_scene
        if scene is not None:
            scene.on_draw()
            scene._draw_script_overlays(win)
        win.on_draw()
        for path in self._capture:
            self._skip_shot(path)
        self._capture = []

    def _skip_shot(self, path):
        msg = f"Screenshot {path} skipped: rendering is off ({self.render_reason})."
        if msg not in self.warnings:
            self.warnings.append(msg)

    def _flip(self):
        if self._capture and self.rendering:
            from PIL import Image
            fbo = getattr(self.window, "_screen_fbo", None) or self.window._ctx.screen
            img = Image.frombytes("RGB", fbo.size, fbo.read(components=3, alignment=1))
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            for path in self._capture:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                img.save(path)
                self.screenshots.append(str(path))
            self._capture = []
        if self.show and self.rendering:
            for obj, name, orig in self._patches:
                if name == "flip":
                    orig()

    # -- recording ---------------------------------------------------------
    def _on_event(self, e):
        if e.name.startswith("before_"):
            return
        self.event_counts[e.name] = self.event_counts.get(e.name, 0) + 1
        if len(self.event_log) < self.max_events:
            self.event_log.append({"frame": self.frame, "name": e.name, "data": _jsonable(e.data)})

    def _error(self, exc, context=""):
        if exc is not None:
            entry = {"frame": self.frame, "type": type(exc).__name__, "message": str(exc),
                     "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))}
            if context:
                entry["context"] = context
        else:
            entry = {"frame": self.frame, "type": "LogError", "message": context, "traceback": ""}
        for old in self.errors:
            if old["type"] == entry["type"] and old["message"] == entry["message"]:
                old["count"] = old.get("count", 1) + 1
                return
        if len(self.errors) < 20:
            self.errors.append(entry)

    # -- stepping ----------------------------------------------------------
    @property
    def scene(self):
        return self.window.current_scene if self.window is not None else None

    @property
    def running(self) -> bool:
        return self.window is not None and bool(self.window._running) and not self.closed

    def step(self, frames: int = 1) -> "GameHarness":
        """Advance the game by *frames* fixed steps."""
        if self.window is None:
            raise RuntimeError("No window to step. Pass a scene to GameHarness.")
        for _ in range(int(frames)):
            if not self.running:
                break
            try:
                for fn in self._later.pop(self.frame, ()):
                    fn()
                for st in self._before.pop(self.frame, ()):
                    self._apply(st)
                self.window._fps = 0
                t0 = _real_clock()
                self.window.tick()
                self.frame_times.append(_real_clock() - t0)
                for st in self._after.pop(self.frame, ()):
                    self._apply_after(st)
            except SystemExit:
                self.window._running = False
            except Exception as exc:
                if self.raise_errors:
                    raise
                self._error(exc)
                self.window._running = False
            self.frame += 1
        return self

    def wait(self, seconds: float) -> "GameHarness":
        return self.step(max(1, round(seconds * self.fps)))

    def _at(self, frames, fn):
        self._later.setdefault(self.frame + max(1, int(frames)), []).append(fn)

    # -- input -------------------------------------------------------------
    def _post(self, kind, **kw):
        self._events.append(self._pg.event.Event(kind, **kw))

    def _control(self, spec, down):
        pg, c = self._pg, self._act.control(spec)
        pos = tuple(self._Input._mouse_position)
        if c.kind == "key":
            self._post(pg.KEYDOWN if down else pg.KEYUP, key=c.code, mod=0, unicode="", scancode=0)
        elif c.kind == "mouse":
            self._post(pg.MOUSEBUTTONDOWN if down else pg.MOUSEBUTTONUP, button=c.code, pos=pos)
        elif c.kind == "wheelstep":
            if down:
                self.scroll(c.code[1], c.code[0])
        elif c.kind == "wheel":
            if down:
                self.scroll(1)
        else:
            self._act.actions.simulate(c.name, 1.0 if down else 0)

    def press(self, key):
        """Hold a key or control ("w", "space", "mouse:left") until released."""
        self._control(key, True)
        return self

    def release(self, key):
        self._control(key, False)
        return self

    def hold(self, key, frames: int = 1):
        """Hold *key* for *frames* steps, then release it."""
        self.press(key)
        self.step(frames)
        return self.release(key)

    def tap(self, key):
        """Press and release *key* (one step)."""
        return self.hold(key, 1)

    def _action_on(self, name, value=None):
        a = self._act.actions.get(name)
        if value is None and a.type == "button":
            for b in a.bindings:
                if b.control is not None and b.control.kind in ("key", "mouse", "wheelstep"):
                    self._control(b.control, True)
                    return lambda: self._control(b.control, False)
        if value is None:
            if a.type == "vector":
                raise ValueError(f"Action '{name}' is a vector; give a value such as [0, 1].")
            value = 1.0
        if a.type == "vector" and not (isinstance(value, (list, tuple)) and len(value) == 2):
            raise ValueError(f"Action '{name}' needs a [x, y] value, got {value!r}.")
        a.override(value)
        return lambda: a.override(None)

    def hold_action(self, name, value=None, frames: int = 1):
        """Activate an input action for *frames* steps."""
        off = self._action_on(name, value)
        self.step(frames)
        off()
        return self

    def tap_action(self, name, value=None):
        return self.hold_action(name, value, 1)

    def _button(self, button):
        return f"mouse:{button}" if not str(button).startswith("mouse:") else button

    def click(self, button="left", at=None, frames: int = 1):
        """Click a mouse button, optionally moving to *at* first."""
        if at is not None:
            self.move_to(*at)
        return self.hold(self._button(button), frames)

    def look(self, dx, dy=0):
        """Relative mouse motion for the next step."""
        x, y = self._Input._mouse_position
        self._post(self._pg.MOUSEMOTION, pos=(x, y), rel=(int(dx), int(dy)), buttons=(0, 0, 0))
        return self

    def move_to(self, x, y):
        """Move the mouse to window pixel (x, y)."""
        ox, oy = self._Input._mouse_position
        self._Input._mouse_position = (int(x), int(y))
        self._post(self._pg.MOUSEMOTION, pos=(int(x), int(y)), rel=(int(x) - ox, int(y) - oy), buttons=(0, 0, 0))
        return self

    def scroll(self, dy, dx=0):
        self._post(self._pg.MOUSEWHEEL, x=int(dx), y=int(dy))
        return self

    def _docs(self):
        canvas = getattr(self.scene, "_canvas", None)
        return list(getattr(canvas, "html_documents", None) or [])

    def find_ui(self, selector):
        """First element matching *selector* in a visible HTML document."""
        for doc in reversed(self._docs()):
            if doc.visible:
                el = doc.query(selector)
                if el is not None:
                    return el
        return None

    def click_ui(self, selector):
        """Click an HTML element in a visible document."""
        el = self.find_ui(selector)
        if el is None:
            ids = []
            for doc in self._docs():
                if doc.visible:
                    ids += ["#" + e.id for e in doc.root.iter() if getattr(e, "id", "")]
            raise LookupError(f"No visible UI element matches '{selector}'." + _err.hint(selector, ids, "Visible ids"))
        el.click()
        return el

    # -- inspection --------------------------------------------------------
    def find(self, name):
        """First object with this name, or None."""
        return next((o for o in self.window._active_objects() if o.name == name), None)

    def find_all(self, tag):
        return [o for o in self.window._active_objects() if o.tag == tag]

    @property
    def state(self) -> dict:
        """State the game exposes through test_state() and expose()."""
        out: Dict[str, Any] = {}

        def take(owner):
            fn = getattr(owner, "test_state", None)
            if callable(fn):
                val = fn()
                if isinstance(val, dict):
                    out.update(val)
                elif val is not None:
                    out[type(owner).__name__] = val
        fn = self.namespace.get("test_state")
        if callable(fn):
            out.update(fn() or {})
        if self.window is not None:
            take(self.window)
            if self.scene is not None:
                take(self.scene)
            for o in list(self.window._active_objects()):
                for c in getattr(o, "_scripts", ()):
                    take(c)
        for k, v in _exposed.items():
            out[k] = v() if callable(v) else v
        return _jsonable(out)

    def _objects(self):
        from engine.d3.health import Health
        from engine.d3.physics.character import CharacterController3D
        from engine.d3.weapon import Shooter
        objs, player = {}, None
        items = list(self.window._active_objects()) if self.window is not None else []
        # Interesting objects first so the cap drops scenery.
        items.sort(key=lambda o: 0 if (o._scripts or o.tag) else 1)
        for o in items:
            ctrl = o.get_component(CharacterController3D)
            if len(objs) >= self.max_objects and (ctrl is None or player is not None):
                continue
            p = o.transform.position
            info = {"position": _jsonable([float(p[0]), float(p[1]), float(p[2])])}
            if o.tag:
                info["tag"] = o.tag
            hp = o.get_component(Health)
            if hp is not None:
                info["health"] = _jsonable(float(hp.current))
                info["alive"] = bool(hp.is_alive)
            if ctrl is not None and player is None:
                player = dict(info, name=o.name, grounded=bool(ctrl.is_grounded),
                              yaw=_jsonable(float(ctrl.yaw)), pitch=_jsonable(float(ctrl.pitch)))
                sh = o.get_component(Shooter)
                gun = sh.current if sh is not None else None
                if gun is not None:
                    player.update(weapon=gun.display_name, ammo=int(gun.ammo), reserve=int(gun.reserve))
            if len(objs) < self.max_objects:
                key, n = o.name, 2
                while key in objs:
                    key, n = f"{o.name}#{n}", n + 1
                objs[key] = info
        return objs, player

    def _stats(self):
        out = {}
        for doc in self._docs():
            out.update(_jsonable(doc.stats.to_dict()))
        return out

    def report(self) -> dict:
        """The run so far as a JSON-ready dict."""
        if self._final is not None:
            return self._final
        times = sorted(self.frame_times)
        total = sum(times)
        try:
            state = self.state
        except Exception as exc:
            if self.raise_errors:
                raise
            self._error(exc, "test_state failed")
            state = {}
        objs, player = self._objects()
        win = self.window
        cam = None
        if win is not None:
            c = getattr(self.scene, "camera", None) if self.scene is not None else getattr(win, "camera", None)
            if c is not None:
                try:
                    cam = _jsonable([float(v) for v in c.position])
                except Exception:
                    cam = None
        ms = lambda s: round(s * 1000, 3)  # noqa: E731
        return {
            "ok": not self.errors and all(c["passed"] for c in self.checks),
            "target": self.target_name,
            "frames": self.frame,
            "sim_time": round(self.frame * self.dt, 4),
            "fixed_fps": self.fps,
            "seed": self.seed,
            "rendered": self.rendering,
            "exited_early": bool(win is not None and not win._running and not self.errors),
            "timing": {
                "fps": round(len(times) / total, 1) if total > 0 else 0.0,
                "avg_ms": ms(total / len(times)) if times else 0.0,
                "p95_ms": ms(times[min(len(times) - 1, int(len(times) * 0.95))]) if times else 0.0,
                "max_ms": ms(times[-1]) if times else 0.0,
                "total_s": round(total, 3),
            },
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": self.checks,
            "state": state,
            "player": player,
            "stats": self._stats(),
            "events": {"counts": dict(self.event_counts), "log": self.event_log},
            "scene": {
                "type": type(self.scene).__name__ if self.scene is not None else None,
                "object_count": len(win._active_objects()) if win is not None else 0,
                "camera": cam,
                "time_scale": self._Time.scale,
            },
            "objects": objs,
            "screenshots": self.screenshots,
            "snapshots": self.snapshots,
        }

    def save_report(self, path):
        rep = self.report()
        _write_json(path, rep)
        return rep

    def expect(self, expectations: dict) -> bool:
        """Check {"state.score": {">=": 10}, "events.jump": 1}. Results go to the report."""
        rep = self.report()
        good = True
        for path, cond in expectations.items():
            conds = cond if isinstance(cond, dict) else {"==": cond}
            for op, want in conds.items():
                check = {"frame": self.frame, "path": path, "op": op, "expected": want}
                try:
                    got = _lookup(rep, path)
                    check["actual"] = got
                    check["passed"] = bool(_OPS[op](got, want))
                except KeyError as exc:
                    check.update(passed=False, actual=None, error=str(exc.args[0]))
                except TypeError as exc:
                    check.update(passed=False, error=str(exc))
                good &= check["passed"]
                self.checks.append(check)
        return good

    def _shot_path(self, path):
        p = Path(path)
        return str(p if p.is_absolute() else self.output_dir / p)

    def screenshot(self, path) -> Optional[str]:
        """Render the current frame to a PNG. Returns the path, or None without rendering."""
        path = self._shot_path(path)
        if not self.rendering:
            self._skip_shot(path)
            return None
        self._capture.append(path)
        self._render()
        return path

    # -- scripts -----------------------------------------------------------
    def _frame_of(self, st):
        if "time" in st:
            return int(round(float(st["time"]) * self.fps))
        return int(st.get("frame", 0))

    def _hold_of(self, st):
        if "seconds" in st:
            return max(1, int(round(float(st["seconds"]) * self.fps)))
        return max(1, int(st.get("hold", 1)))

    def schedule(self, script) -> int:
        """Queue an input script. Returns the frame after its last step."""
        end = 0
        for st in load_script(script)["steps"]:
            f = self._frame_of(st)
            table = self._after if any(v in st for v in _AFTER) else self._before
            table.setdefault(f, []).append(st)
            end = max(end, f + self._hold_of(st) + 1)
        return end

    def play(self, script, frames: Optional[int] = None):
        """Run an input script to completion."""
        script = load_script(script)
        end = self.schedule(script)
        n = frames if frames is not None else script.get("frames", end)
        self.step(n)
        if script.get("expect"):
            self.expect(script["expect"])
        return self

    def _apply(self, st):
        hold = self._hold_of(st)
        if "key" in st or "click" in st:
            if "click" in st:
                if st.get("at") is not None:
                    self.move_to(*st["at"])
                keys = [self._button(st["click"])]
            else:
                keys = st["key"] if isinstance(st["key"], list) else [st["key"]]
            for k in keys:
                self.press(k)
                self._at(hold, lambda k=k: self.release(k))
        elif "release" in st:
            self.release(st["release"])
        elif "action" in st:
            self._at(hold, self._action_on(st["action"], st.get("value")))
        elif "look" in st:
            dx, dy = st["look"]
            self.look(dx, dy)
            for i in range(1, hold):
                self._at(i, lambda: self.look(dx, dy))
        elif "move_to" in st:
            self.move_to(*st["move_to"])
        elif "scroll" in st:
            self.scroll(st["scroll"])
        elif "click_ui" in st:
            self.click_ui(st["click_ui"])
        elif "emit" in st:
            bus = self.scene.events if self.scene is not None else self._ev.events
            bus.emit(st["emit"], dict(st.get("data") or {}))
        elif "call" in st:
            name = st["call"]
            for owner in (self.scene, self.window):
                fn = getattr(owner, name, None) if owner is not None and not name.startswith("_") else None
                if callable(fn):
                    break
            else:
                fn = self.namespace.get(name)
            if not callable(fn):
                names = [n for n in dir(self.scene) if not n.startswith("_") and callable(getattr(self.scene, n, None))]
                raise LookupError(_err.unknown("method to call", name, names))
            fn(*st.get("args", []))

    def _apply_after(self, st):
        if "screenshot" in st:
            self.screenshot(st["screenshot"])
        elif "expect" in st:
            self.expect(st["expect"])
        elif "snapshot" in st:
            objs, player = self._objects()
            self.snapshots[str(st["snapshot"])] = {"frame": self.frame, "state": self.state,
                                                   "player": player, "stats": self._stats()}

    # -- teardown ----------------------------------------------------------
    def close(self):
        """Shut the window down and restore global engine state."""
        global _session
        if not self._active:
            return
        import numpy as np
        from engine import drawing
        try:
            if self._final is None:
                keep, self.raise_errors = self.raise_errors, False
                try:
                    self._final = self.report()
                except Exception:
                    self._final = None
                self.raise_errors = keep
            win = self.window
            if win is not None:
                try:
                    win._running = False
                    if self.rendering:
                        win._cleanup()
                    else:
                        if win._current_scene is not None:
                            self._ev.unload_scene(win._current_scene)
                        from engine.ui.html.fonts import clear_font_cache
                        from engine.ui.html.render import clear_render_cache
                        clear_font_cache()
                        clear_render_cache()
                except Exception as exc:
                    self.warnings.append(f"cleanup failed: {exc}")
        finally:
            logging.getLogger("pyengine").removeHandler(self._log)
            self._sub.unsubscribe()
            for obj, name, orig in reversed(self._patches):
                setattr(obj, name, orig)
            self._patches = []
            if self._reset:
                self._ev.reset()
                self._act.reset()
                _exposed.clear()
            self._clear_input()
            for k, v in self._saved_time.items():
                setattr(self._Time, k, v)
            random.setstate(self._saved_rand)
            np.random.set_state(self._saved_np)
            drawing.set_window(self._saved_window)
            pg = self._pg
            if not self.rendering and not self._was_init:
                pg.quit()
            elif not self.rendering:
                pg.display.quit()
            for k, v in self._saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            _session = None
            self._active = False
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def resolve_target(target) -> Path:
    """The script or scene file for a path to a .py, .scene or project folder."""
    p = Path(target)
    if p.is_dir():
        if (p / "main.py").is_file():
            return (p / "main.py").resolve()
        found = sorted(f.name for f in p.iterdir() if f.suffix in (".py", ".scene"))
        raise FileNotFoundError(f"No main.py in {p.resolve()}. Pass a script or .scene file. "
                                f"Candidates here: {_err.listing(found)}.")
    if not p.is_file():
        raise FileNotFoundError(f"Test target not found: {target}." + _err.file_hint(p, suffixes=(".py", ".scene")))
    if p.suffix not in (".py", ".scene"):
        raise ValueError(f"Cannot test-run '{p.name}'. Use a .py script, a .scene file or a project folder.")
    return p.resolve()


def run_game(target=".", *, frames: Optional[int] = None, input=None, screenshot=None, report=None,
             fps: Optional[float] = None, seed: Optional[int] = None, size=None,
             render: Optional[bool] = None, args=None, show: bool = False, quiet: bool = True,
             output_dir=None, expect: Optional[dict] = None) -> dict:
    """Run a game script, project folder, .scene file or factory and return its report.

    Errors raised by the game are captured in the report. By default the game
    renders only when a screenshot is wanted; pass render=True to force it.
    """
    script = load_script(input)
    path = resolve_target(target) if isinstance(target, (str, os.PathLike)) else None
    wants_shot = bool(screenshot) or any("screenshot" in s for s in script["steps"])
    if render is None and not wants_shot:
        render = False
    out_dir = Path(output_dir or os.getcwd()).resolve()
    report = Path(report).resolve() if report else None
    shot = Path(screenshot).resolve() if screenshot else None
    h = GameHarness(fps=fps or script.get("fps", 60), seed=seed if seed is not None else script.get("seed", 0),
                    size=size or script.get("size"), render=render, show=show, raise_errors=False,
                    output_dir=out_dir, _start=False)
    h.target_name = str(target) if path else getattr(target, "__name__", "game")
    end = h.schedule(script)
    n = frames if frames is not None else script.get("frames", max(300, end))

    def drive():
        h.step(n)
        if shot is not None:
            h.screenshot(shot)
        for exp in (script.get("expect"), expect):
            if exp:
                h.expect(exp)
        for table in (h._before, h._after):
            if table:
                h.warnings.append(f"{sum(map(len, table.values()))} input step(s) were never reached "
                                  f"(stopped at frame {h.frame}).")
        h._final = h.report()

    h._driver = drive
    sink = io.StringIO()
    cwd, argv, syspath, mods = os.getcwd(), sys.argv, list(sys.path), set(sys.modules)
    h._begin()
    try:
        ctx = contextlib.ExitStack()
        with ctx:
            if quiet:
                ctx.enter_context(contextlib.redirect_stdout(sink))
                ctx.enter_context(contextlib.redirect_stderr(sink))
            try:
                if path is None:
                    h._open(target)
                elif path.suffix == ".scene":
                    h._open(str(path))
                    h.target_name = str(target)
                else:
                    if Path(target).is_dir() or (path.name == "main.py" and (path.parent / "settings.py").is_file()):
                        os.chdir(path.parent)
                    sys.path.insert(0, str(path.parent))
                    sys.argv = [str(path)] + [str(a) for a in (args if args is not None else script.get("args", []))]
                    h.namespace = _exec_main(path)
                if not h.ran:
                    if h.window is None:
                        raise RuntimeError("The game exited without creating a window. "
                                           "Make sure it calls window.run().")
                    h.run_window(h.window)
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    tail = sink.getvalue().strip()[-500:]
                    h._error(RuntimeError(f"The game exited with code {exc.code}. {tail}".strip()))
            except Exception as exc:
                h._error(exc)
    finally:
        h.close()
        os.chdir(cwd)
        sys.argv = argv
        sys.path[:] = syspath
        if path is not None:
            for name in set(sys.modules) - mods:
                mod = sys.modules.get(name)
                f = getattr(mod, "__file__", None) or next(iter(getattr(mod, "__path__", []) or []), None)
                if f and not name.startswith("engine") and Path(f).resolve().is_relative_to(path.parent):
                    del sys.modules[name]
    rep = h._final or {"ok": False, "frames": h.frame, "sim_time": 0, "rendered": h.rendering,
                       "timing": {"fps": 0, "avg_ms": 0}, "errors": h.errors, "warnings": h.warnings,
                       "checks": h.checks, "events": {"counts": {}}, "screenshots": h.screenshots}
    if h.errors:
        rep["ok"] = False
    text = sink.getvalue()
    for line in text.splitlines():
        if line.startswith("Error rendering camera") and len(rep.get("errors", [])) < 20:
            rep["errors"].append({"frame": None, "type": "RenderError", "message": line, "traceback": ""})
            rep["ok"] = False
            break
    rep["output"] = text[-4000:]
    if report:
        _write_json(report, rep)
    return rep


def _exec_main(path: Path) -> dict:
    """Run a script as __main__ while keeping its globals visible to the harness."""
    import types
    mod = types.ModuleType("__main__")
    mod.__file__ = str(path)
    old = sys.modules.get("__main__")
    sys.modules["__main__"] = mod
    _session.namespace = mod.__dict__
    try:
        code = compile(path.read_bytes(), str(path), "exec")
        exec(code, mod.__dict__)
    finally:
        if old is not None:
            sys.modules["__main__"] = old
    return mod.__dict__


def _size(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
        return (w, h)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT such as 1280x720, got '{text}'") from None


def add_arguments(p):
    p.add_argument("target", nargs="?", default=".", help="Game script, project folder or .scene file (default: .)")
    p.add_argument("--frames", type=int, help="Frames to run (default: from the script, else 300)")
    p.add_argument("--input", help="JSON input script")
    p.add_argument("--screenshot", help="PNG to save after the last frame")
    p.add_argument("--report", help="Write the JSON report here ('-' prints it)")
    p.add_argument("--fps", type=float, help="Fixed simulation rate (default 60)")
    p.add_argument("--seed", type=int, help="Random seed (default 0)")
    p.add_argument("--size", type=_size, help="Override window size, e.g. 1280x720")
    p.add_argument("--out", help="Folder for screenshots named in the script")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--render", dest="render", action="store_const", const=True, default=None,
                   help="Render every frame (default: only when screenshots are requested)")
    g.add_argument("--no-render", dest="render", action="store_const", const=False, help="Simulate only")
    p.add_argument("--show", action="store_true", help="Show the window instead of hiding it")
    p.add_argument("--verbose", action="store_true", help="Show the game's console output")
    p.epilog = "Arguments after -- are passed to the game."


def split_args(argv):
    """Separate test-run options from game arguments after '--'."""
    argv = list(argv)
    if "test-run" in argv and "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def command(a) -> int:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    extra = getattr(a, "game_args", [])
    try:
        rep = run_game(a.target, frames=a.frames, input=a.input, screenshot=a.screenshot,
                       report=None if a.report == "-" else a.report, fps=a.fps, seed=a.seed, size=a.size,
                       render=True if a.show and a.render is None else a.render,
                       args=extra or None, show=a.show, quiet=not a.verbose, output_dir=a.out)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if a.report == "-":
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    t = rep["timing"]
    mode = "rendered" if rep["rendered"] else "simulated"
    lines = [f"{'PASS' if rep['ok'] else 'FAIL'}: {rep['frames']} frames ({rep['sim_time']}s game time), "
             f"{mode} at {t['fps']} fps ({t['avg_ms']} ms/frame)"]
    for key in ("state", "player"):
        if rep.get(key):
            lines.append(f"{key}: {json.dumps(rep[key])}")
    if rep["events"]["counts"]:
        lines.append(f"events: {json.dumps(rep['events']['counts'])}")
    lines += [f"screenshot: {s}" for s in rep["screenshots"]]
    lines += [f"warning: {w}" for w in rep["warnings"]]
    for c in rep["checks"]:
        if not c["passed"]:
            lines.append(f"check failed at frame {c['frame']}: {c['path']} {c['op']} {c['expected']!r}, "
                         f"got {c.get('actual')!r}" + (f" ({c['error']})" if c.get("error") else ""))
    for e in rep["errors"]:
        lines.append(f"error at frame {e['frame']}: {e['type']}: {e['message']}")
        if e.get("traceback"):
            lines.append(e["traceback"].rstrip())
    if a.report:
        lines.append(f"report: {a.report}")
    out = "\n".join(lines)
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(out.encode(enc, "replace").decode(enc, "replace"))
    return 0 if rep["ok"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pyengine test-run", description="Run a game headlessly with scripted input.")
    add_arguments(p)
    argv, extra = split_args(["test-run"] + list(sys.argv[1:] if argv is None else argv))
    a = p.parse_args(argv[1:])
    a.game_args = extra
    return command(a)


if __name__ == "__main__":
    # Use the importable module so games share its state.
    sys.exit(importlib.import_module("engine.testing").main())
