"""Named input actions: ask for "jump" instead of a specific key.

    from engine.input import actions

    actions.use_preset("fps")
    if actions.just_pressed("jump"):
        ...
    x, y = actions.vector("move")
    actions.on("interact", open_door)
"""
from __future__ import annotations
from engine import errors as _err

import copy
import json
import math
import os
import sys
import weakref
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pygame

from engine import events as _ev
from engine.log import log_ignored
from . import gamepad as _gp
from .input import Input
from .keys import Keys

BUTTON, AXIS, VECTOR = "button", "axis", "vector"
_TYPES = {"button": BUTTON, "axis": AXIS, "axis1d": AXIS, "1d": AXIS, "float": AXIS,
          "vector": VECTOR, "axis2d": VECTOR, "2d": VECTOR, "vector2": VECTOR}
DEFAULT_DEADZONE = 0.15
PRESS_POINT = 0.5

# ---------------------------------------------------------------------------
# Control names
# ---------------------------------------------------------------------------
_KEY_CODES: Dict[str, int] = {}
_KEY_NAMES: Dict[int, str] = {}
for _n, _c in vars(Keys).items():
    if isinstance(_c, int) and not _n.startswith("_"):
        _name = _n[4:] if _n.startswith("KEY_") else _n.lower()
        _KEY_CODES[_name] = _c
        _KEY_NAMES.setdefault(_c, _name)
for _n, _p in (("insert", "INSERT"), ("home", "HOME"), ("end", "END"), ("pageup", "PAGEUP"),
               ("pagedown", "PAGEDOWN"), ("capslock", "CAPSLOCK"), ("minus", "MINUS"),
               ("equals", "EQUALS"), ("comma", "COMMA"), ("period", "PERIOD"), ("slash", "SLASH"),
               ("semicolon", "SEMICOLON"), ("quote", "QUOTE"), ("backquote", "BACKQUOTE"),
               ("leftbracket", "LEFTBRACKET"), ("rightbracket", "RIGHTBRACKET"),
               ("backslash", "BACKSLASH")):
    _c = getattr(pygame, "K_" + _p, None)
    if _c is not None:
        _KEY_CODES[_n] = _c
        _KEY_NAMES.setdefault(_c, _n)
_KEY_ALIASES = {"esc": "escape", "return": "enter", "shift": "lshift", "ctrl": "lctrl",
                "control": "lctrl", "alt": "lalt", "spacebar": "space", "del": "delete"}
_MOUSE = {"left": 1, "middle": 2, "right": 3, "x1": 6, "x2": 7}
_MOUSE_ALIASES = {"lmb": "left", "rmb": "right", "mmb": "middle", "1": "left", "2": "middle",
                  "3": "right", "4": "x1", "5": "x2", "mouse1": "left", "mouse2": "right",
                  "mouse3": "middle", "mouse4": "x1", "mouse5": "x2"}
_MOUSE_NAMES = {v: k for k, v in _MOUSE.items()}
_WHEEL = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
_COMPOSITES = {
    "wasd": {"up": "w", "down": "s", "left": "a", "right": "d"},
    "arrows": {"up": "up", "down": "down", "left": "left", "right": "right"},
    "ijkl": {"up": "i", "down": "k", "left": "j", "right": "l"},
    "pad:dpad": {"up": "pad:dpad_up", "down": "pad:dpad_down",
                 "left": "pad:dpad_left", "right": "pad:dpad_right"},
}
_PARTS2 = ("up", "down", "left", "right")
_PARTS1 = ("negative", "positive")
_LABELS = {"escape": "Esc", "lshift": "Shift", "rshift": "R-Shift", "lctrl": "Ctrl",
           "rctrl": "R-Ctrl", "lalt": "Alt", "ralt": "R-Alt", "mouse:left": "LMB",
           "mouse:right": "RMB", "mouse:middle": "MMB", "mouse:x1": "Mouse 4",
           "mouse:x2": "Mouse 5", "mouse:delta": "Mouse", "wheel": "Wheel",
           "wheel:up": "Wheel Up", "wheel:down": "Wheel Down", "pageup": "PgUp",
           "pagedown": "PgDn"}


def key_name(code: int) -> str:
    """Canonical control name of a pygame key code."""
    return _KEY_NAMES.get(code) or f"key:{int(code)}"


class Control:
    """One physical input, parsed from a string such as "space" or "pad:rt"."""

    __slots__ = ("name", "device", "kind", "code", "sign")

    def __init__(self, name, device, kind, code, sign=0):
        self.name, self.device, self.kind, self.code, self.sign = name, device, kind, code, sign

    @property
    def digital(self) -> bool:
        return self.kind in ("key", "mouse", "pad")

    @property
    def group(self) -> str:
        return "gamepad" if self.device == "gamepad" else "kbm"

    def __repr__(self):
        return f"Control({self.name})"


_controls: Dict[str, Control] = {}


def control(spec) -> Control:
    """Parse a control name. Raises ValueError for unknown names."""
    if isinstance(spec, Control):
        return spec
    if isinstance(spec, int):
        spec = key_name(spec)
    c = _controls.get(spec)
    if c is not None:
        return c
    c = _parse(str(spec))
    _controls[spec] = c
    _controls[c.name] = c
    return c


def _parse(spec: str) -> Control:
    s = spec.strip().lower().replace(" ", "_")
    dev, _, rest = s.partition(":")
    if not rest:
        dev, rest = "", s
        if s in _MOUSE_ALIASES and not s.isdigit():
            dev = "mouse"
    if dev in ("", "key", "keyboard"):
        k = _KEY_ALIASES.get(rest, rest)
        if k.startswith("key_") and k[4:] in _KEY_CODES:
            k = k[4:]
        if k in _KEY_CODES:
            return Control(k, "keyboard", "key", _KEY_CODES[k])
        if dev and rest.isdigit():
            return Control(key_name(int(rest)), "keyboard", "key", int(rest))
        if s == "wheel":
            return Control("wheel", "mouse", "wheel", "y")
        if "+" in rest.strip("+"):
            raise ValueError(f"unknown key '{spec}'. Key combinations are not supported; bind a single key.")
        extra = ""
        if rest in _MOUSE or rest in ("mouse_left", "mouse_right", "left_mouse", "right_mouse"):
            extra = " For mouse buttons use 'mouse:left' or 'mouse:right'."
        elif rest in _gp.BUTTONS or rest in _gp.AXES:
            extra = f" Did you mean 'pad:{rest}'?"
        elif rest.startswith("num") and rest[-1:].isdigit():
            extra = f" Did you mean '{rest[-1]}'?"
        raise ValueError(f"unknown key '{spec}'." + (extra or _err.did_you_mean(rest, list(_KEY_CODES) + list(_KEY_ALIASES)))
                         + " Use a-z, 0-9, f1-f12, space, enter, escape, tab, lshift, lctrl, lalt, up, down, left, right,"
                         " or 'mouse:left', 'wheel:up', 'pad:a'.")
    if dev == "mouse":
        k = _MOUSE_ALIASES.get(rest, rest)
        if k in _MOUSE:
            return Control("mouse:" + k, "mouse", "mouse", _MOUSE[k])
        if k in ("delta", "move", "motion"):
            return Control("mouse:delta", "mouse", "delta", "xy")
        if k in ("x", "y"):
            return Control("mouse:" + k, "mouse", "delta", k)
        if k in ("wheel", "scroll"):
            return Control("wheel", "mouse", "wheel", "y")
        if k.startswith("wheel_"):
            dev, rest = "wheel", k[6:]
        else:
            raise ValueError(f"unknown mouse control '{spec}'." + _err.hint(k, list(_MOUSE) + ["delta", "x", "y", "wheel"], "Valid mouse: controls"))
    if dev in ("wheel", "scroll"):
        if rest in _WHEEL:
            return Control("wheel:" + rest, "mouse", "wheelstep", _WHEEL[rest])
        if rest in ("x", "y"):
            return Control("wheel" if rest == "y" else "wheel:x", "mouse", "wheel", rest)
        raise ValueError(f"unknown wheel control '{spec}'." + _err.hint(rest, list(_WHEEL) + ["x", "y"], "Valid wheel: controls"))
    if dev in ("pad", "gamepad", "joy"):
        sign = 0
        if rest[-1] in "+-":
            sign, rest = (1 if rest[-1] == "+" else -1), rest[:-1]
        k = _gp.ALIASES.get(rest, rest)
        k = {"leftstick": "left_stick", "rightstick": "right_stick"}.get(k, k)
        if k in _gp.BUTTONS:
            return Control("pad:" + k, "gamepad", "pad", k)
        if k in _gp.AXES:
            suffix = {1: "+", -1: "-", 0: ""}[sign]
            return Control("pad:" + k + suffix, "gamepad", "padaxis", k, sign)
        if k in ("left_stick", "right_stick"):
            return Control("pad:" + k, "gamepad", "stick", k.split("_")[0])
        raise ValueError(f"unknown gamepad control '{spec}'." + _err.hint(k, list(_gp.BUTTONS) + list(_gp.AXES) + ["left_stick", "right_stick"], "Valid pad: controls"))
    raise ValueError(f"unknown input device in '{spec}'." + _err.hint(dev, ["key", "mouse", "wheel", "pad"], "Valid prefixes"))


def label(spec) -> str:
    """Short human-readable name, e.g. "Space", "LMB", "Pad A"."""
    c = control(spec)
    if c.name in _LABELS:
        return _LABELS[c.name]
    if c.device == "gamepad":
        k = c.name[4:]
        return "Pad " + (k.upper() if len(k) <= 2 else k.replace("_", " ").title())
    return c.name.replace(":", " ").replace("_", " ").title()


# ---------------------------------------------------------------------------
# Bindings
# ---------------------------------------------------------------------------
_OPTS = ("scale", "deadzone", "invert", "invert_x", "invert_y", "per_second", "curve")


def _pair(v):
    if isinstance(v, (list, tuple)):
        return (float(v[0]), float(v[1]))
    return (float(v), float(v))


class Binding:
    """A control (or composite of controls) plus how to shape its value."""

    def __init__(self, spec=None, **kw):
        if isinstance(spec, Binding):
            spec = spec.to_dict()
        if isinstance(spec, str) and spec.lower() in _COMPOSITES:
            spec = dict(_COMPOSITES[spec.lower()])
        if isinstance(spec, (str, int, Control)):
            spec = {"input": spec}
        d = dict(spec or {})
        d.update(kw)
        self.parts: Dict[str, Control] = {}
        self.control: Optional[Control] = None
        for p in _PARTS2 + _PARTS1:
            if p in d and d[p] is not None:
                self.parts[p] = control(d.pop(p))
            d.pop(p, None)
        raw = d.pop("input", None)
        if raw is not None:
            self.control = control(raw)
        elif not self.parts:
            raise ValueError(f"binding needs an input or composite parts: {spec!r}. Use 'input', or parts {', '.join(_PARTS2 + _PARTS1)}.")
        unknown = set(d) - set(_OPTS)
        if unknown:
            raise ValueError(f"unknown binding options {sorted(unknown)}." + _err.hint(sorted(unknown)[0], _OPTS))
        self.scale = d.get("scale", 1.0)
        self.deadzone = d.get("deadzone")
        self.invert = bool(d.get("invert", False))
        self.invert_x = bool(d.get("invert_x", False))
        self.invert_y = bool(d.get("invert_y", False))
        self.per_second = bool(d.get("per_second", False))
        self.curve = float(d.get("curve", 1.0))

    @property
    def controls(self) -> List[Control]:
        return [self.control] if self.control is not None else list(self.parts.values())

    @property
    def is_composite(self) -> bool:
        return self.control is None

    @property
    def group(self) -> str:
        return self.controls[0].group

    @property
    def label(self) -> str:
        if self.control is not None:
            return label(self.control)
        order = _PARTS2 if any(p in self.parts for p in _PARTS2) else _PARTS1
        names = [label(self.parts[p]) for p in order if p in self.parts]
        if order is _PARTS2 and len(names) == 4 and all(len(n) == 1 for n in names):
            return "".join(label(self.parts[p]) for p in ("up", "left", "down", "right"))
        return "/".join(names)

    def to_dict(self):
        d: Dict[str, Any] = {}
        if self.control is not None:
            d["input"] = self.control.name
        else:
            d.update({p: c.name for p, c in self.parts.items()})
        defaults = {"scale": 1.0, "deadzone": None, "invert": False, "invert_x": False,
                    "invert_y": False, "per_second": False, "curve": 1.0}
        for k in _OPTS:
            v = getattr(self, k)
            if v != defaults[k]:
                d[k] = list(v) if isinstance(v, tuple) else v
        return d["input"] if list(d) == ["input"] else d

    def copy(self) -> "Binding":
        return Binding(self.to_dict())

    def __repr__(self):
        return f"Binding({self.to_dict()!r})"


def _deadzone1(v, dz):
    a = abs(v)
    if a <= dz:
        return 0.0
    return math.copysign(min(1.0, (a - dz) / max(1e-6, 1.0 - dz)), v)


def _deadzone2(x, y, dz):
    m = math.hypot(x, y)
    if m <= dz or m == 0.0:
        return 0.0, 0.0
    k = min(1.0, (m - dz) / max(1e-6, 1.0 - dz)) / m
    return x * k, y * k


# ---------------------------------------------------------------------------
# Actions and contexts
# ---------------------------------------------------------------------------
_PHASES = {"pressed": "pressed", "started": "pressed", "down": "pressed",
           "released": "released", "up": "released", "canceled": "released",
           "held": "held", "performed": "held", "changed": "changed"}


class ActionCallback:
    __slots__ = ("action", "phase", "fn", "owner", "takes", "active")

    def __init__(self, action, phase, fn, owner):
        self.action, self.phase, self.fn, self.owner = action, phase, fn, owner
        self.takes = _ev._takes_arg(fn)
        self.active = True

    def unsubscribe(self) -> bool:
        if not self.active:
            return False
        self.active = False
        lst = self.action._callbacks.get(self.phase, [])
        if self in lst:
            lst.remove(self)
        if not lst:
            self.action._callbacks.pop(self.phase, None)
        if self.owner is not None:
            owned = _owned_callbacks.get(id(self.owner))
            if owned is not None:
                if self in owned:
                    owned.remove(self)
                if not owned:
                    del _owned_callbacks[id(self.owner)]
            if not _owned_callbacks:
                _ev._active_hooks.pop("input", None)
        return True

    __call__ = unsubscribe


_owned_callbacks: Dict[int, list] = {}


def _release_owner(owner):
    for cb in list(_owned_callbacks.get(id(owner), ())):
        cb.unsubscribe()


_ev._cleanup_hooks.append(_release_owner)


class Action:
    """A named input. Read state through the properties or override it."""

    def __init__(self, name, kind=BUTTON, bindings=(), *, context=None, sensitivity=1.0,
                 deadzone=None, invert=False, invert_x=False, invert_y=False,
                 threshold=PRESS_POINT, clamp=True, label=None, rebindable=True):
        if kind not in _TYPES:
            raise ValueError(f"unknown action type '{kind}' (use button, axis or vector)." + _err.did_you_mean(kind, _TYPES))
        self.name = name
        self.type = _TYPES[kind]
        self.context: Optional[InputContext] = context
        self.bindings: List[Binding] = [Binding(b) for b in _as_list(bindings)]
        self.defaults = [b.to_dict() for b in self.bindings]
        self.sensitivity = sensitivity
        self.deadzone = deadzone
        self.invert, self.invert_x, self.invert_y = bool(invert), bool(invert_x), bool(invert_y)
        self.threshold = float(threshold)
        self.clamp = bool(clamp)
        self.label = label or name.replace("_", " ").capitalize()
        self.rebindable = bool(rebindable)
        self.enabled = True
        # fn(value, action) -> value, applied after all built-in shaping.
        self.processor: Optional[Callable[[Any, "Action"], Any]] = None
        self.device: Optional[str] = None
        self.held_time = 0.0
        self._callbacks: Dict[str, List[ActionCallback]] = {}
        self._prev = False
        self._prev_value = self.zero
        self._override = None
        self._suppress = False
        self._state = None
        self._frame = -1

    @property
    def zero(self):
        return (0.0, 0.0) if self.type == VECTOR else 0.0

    @property
    def path(self) -> str:
        return f"{self.context.name}/{self.name}" if self.context is not None else self.name

    def _eval(self):
        m = self.context.map if self.context is not None else None
        if m is None:
            return (False, False, False, self.zero)
        if m._frozen and self._frame == m.frame:
            return self._state
        return m._evaluate(self)

    @property
    def pressed(self) -> bool:
        return self._eval()[0]

    @property
    def just_pressed(self) -> bool:
        return self._eval()[1]

    @property
    def just_released(self) -> bool:
        return self._eval()[2]

    @property
    def value(self):
        """float for button/axis actions, (x, y) for vector actions."""
        return self._eval()[3]

    @property
    def vector(self) -> Tuple[float, float]:
        v = self._eval()[3]
        return v if self.type == VECTOR else (v, 0.0)

    @property
    def binding_label(self) -> str:
        return self.display()

    def display(self, group: Optional[str] = None) -> str:
        """Label of the first binding, preferring the last used device."""
        if group is None:
            m = self.context.map if self.context is not None else None
            group = "gamepad" if m is not None and m.last_device == "gamepad" else "kbm"
        for b in self.bindings:
            if b.group == group:
                return b.label
        return self.bindings[0].label if self.bindings else "-"

    def on(self, callback, phase="pressed", owner=None) -> ActionCallback:
        """Call callback(action) on "pressed", "released", "held" or "changed"."""
        if isinstance(callback, str) and callable(phase):
            callback, phase = phase, callback
        if phase not in _PHASES:
            raise ValueError(f"unknown phase '{phase}'." + _err.hint(phase, ["pressed", "released", "held", "changed"]))
        if owner is None:
            owner = _ev._infer_owner(callback)
        cb = ActionCallback(self, _PHASES[phase], callback, owner)
        self._callbacks.setdefault(cb.phase, []).append(cb)
        if owner is not None:
            _owned_callbacks.setdefault(id(owner), []).append(cb)
            _ev._active_hooks["input"] = True
        return cb

    def off(self, callback=None):
        for lst in list(self._callbacks.values()):
            for cb in list(lst):
                if callback is None or cb is callback or cb.fn == callback:
                    cb.unsubscribe()

    def _fire(self, phase):
        for cb in list(self._callbacks.get(phase, ())):
            if not cb.active:
                continue
            if _ev._hidden and cb.owner is not None and id(_ev._scene_of(cb.owner)) in _ev._hidden:
                continue
            cb.fn(self) if cb.takes else cb.fn()

    def override(self, value) -> None:
        """Force a value (AI, replays, touch controls). None hands back control."""
        if value is None:
            self._override = None
        elif self.type == VECTOR:
            self._override = (float(value[0]), float(value[1]))
        else:
            self._override = float(value)
        if self.context is not None and self.context.map is not None:
            self.context.map._invalidate(self)

    def reset_bindings(self):
        self.bindings = [Binding(b) for b in self.defaults]

    def to_dict(self):
        d: Dict[str, Any] = {"type": self.type, "bindings": [b.to_dict() for b in self.bindings]}
        defaults = {"sensitivity": 1.0, "deadzone": None, "invert": False, "invert_x": False,
                    "invert_y": False, "threshold": PRESS_POINT, "clamp": True,
                    "label": self.name.replace("_", " ").capitalize(), "rebindable": True}
        for k, dv in defaults.items():
            v = getattr(self, k)
            if v != dv:
                d[k] = list(v) if isinstance(v, tuple) else v
        if d["bindings"] != self.defaults:
            d["defaults"] = copy.deepcopy(self.defaults)
        return d

    def __repr__(self):
        return f"Action({self.path}, {self.type})"


def _as_list(b):
    if b is None:
        return []
    return list(b) if isinstance(b, (list, tuple)) else [b]


_ACTION_OPTS = ("sensitivity", "deadzone", "invert", "invert_x", "invert_y", "threshold",
                "clamp", "label", "rebindable")


class InputContext:
    """A group of actions switched on and off together ("gameplay", "menu").

    block: "all" silences every lower-priority context, "shared" only takes
    the controls this context binds, "none" lets everything through.
    """

    def __init__(self, name, priority=0, enabled=True, block="none", respect_ui=None, map=None):
        self.name = name
        self.priority = priority
        self._enabled = bool(enabled)
        self.block = _block(block)
        # Whether a modal HTML document silences this context.
        self.respect_ui = (self.block != "all") if respect_ui is None else bool(respect_ui)
        self.map: Optional[InputMap] = map
        self.actions: Dict[str, Action] = {}
        self._initial = self._enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, on):
        on = bool(on)
        if on == self._enabled:
            return
        before = self.map._active_set() if self.map is not None else set()
        self._enabled = on
        if self.map is not None:
            self.map._contexts_changed(before)

    def enable(self):
        self.enabled = True
        return self

    def disable(self):
        self.enabled = False
        return self

    @property
    def active(self) -> bool:
        return self.map is None or self.name in self.map._active_set()

    def add(self, name, bindings=(), type=None, **kw) -> Action:
        if type is None:
            type = _guess_type(bindings)
        old = self.actions.get(name)
        bad = [k for k in kw if k not in _ACTION_OPTS]
        if bad:
            raise TypeError(f"Action '{name}': " + _err.unknown("action option", bad[0], _ACTION_OPTS))
        act = Action(name, type, bindings, context=self, **kw)
        if old is not None:
            act._callbacks = old._callbacks
            for lst in act._callbacks.values():
                for cb in lst:
                    cb.action = act
        self.actions[name] = act
        if self.map is not None:
            self.map._changed()
        return act

    def remove(self, name):
        act = self.actions.pop(name, None)
        if act is not None:
            act.off()
            if self.map is not None:
                self.map._changed()

    def __getitem__(self, name) -> Action:
        try:
            return self.actions[name]
        except KeyError:
            raise _err.LookupMessage(f"unknown input action '{name}' in context '{self.name}'."
                                     + _err.hint(name, sorted(self.actions), "Known actions")) from None

    def __contains__(self, name):
        return name in self.actions

    def to_dict(self):
        return {"priority": self.priority, "enabled": self._initial, "block": self.block,
                "respect_ui": self.respect_ui,
                "actions": {n: a.to_dict() for n, a in self.actions.items()}}


def _block(b):
    if b is True:
        return "all"
    if b is False or b is None:
        return "none"
    if b not in ("all", "shared", "none"):
        raise ValueError(f"block must be 'all', 'shared' or 'none', not {b!r}." + _err.did_you_mean(b, ["all", "shared", "none"]))
    return b


def _guess_type(bindings):
    for raw in _as_list(bindings):
        b = Binding(raw)
        if any(p in b.parts for p in _PARTS2):
            return VECTOR
        if b.parts:
            return AXIS
        c = b.control
        if c.kind == "stick" or (c.kind == "delta" and c.code == "xy"):
            return VECTOR
        if c.kind in ("delta", "wheel") or (c.kind == "padaxis" and c.code not in _gp.TRIGGERS):
            return AXIS
    return BUTTON


class Conflict:
    """Another action that already uses a control."""

    __slots__ = ("action", "context", "index", "part", "control")

    def __init__(self, action, context, index, part, control):
        self.action, self.context, self.index, self.part, self.control = action, context, index, part, control

    def __repr__(self):
        where = self.action + (f".{self.part}" if self.part else "")
        return f"Conflict({self.control} -> {self.context}/{where})"


class RebindResult:
    def __init__(self, action, control=None, conflicts=(), applied=False, cancelled=False):
        self.action, self.control = action, control
        self.conflicts = list(conflicts)
        self.applied, self.cancelled = applied, cancelled

    def __bool__(self):
        return self.applied

    def __repr__(self):
        return f"RebindResult({self.action}, {self.control}, applied={self.applied}, conflicts={self.conflicts})"


class Listener:
    """Waits for the next input. Created by InputMap.listen()."""

    def __init__(self, m, callback, devices, cancel, timeout, allow_axes):
        self.map, self.callback = m, callback
        self.devices = set(devices) if devices else {"keyboard", "mouse", "gamepad"}
        if "kbm" in self.devices:
            self.devices |= {"keyboard", "mouse"}
        self.cancel_with = {control(c).name for c in _as_list(cancel)}
        self.timeout = timeout
        self.allow_axes = allow_axes
        self.result: Optional[str] = None
        self.done = False
        self.captured: Optional[str] = None
        self._start_axes = m._pad_axes()

    def cancel(self):
        self._finish(None)

    def _finish(self, name):
        if self.done:
            return
        self.done = True
        self.result = name
        if self.map.listener is self:
            self.map.listener = None
            self.map._after_listen()
        if self.callback is not None:
            self.callback(name)


# ---------------------------------------------------------------------------
# Input map
# ---------------------------------------------------------------------------
_live_maps: List["InputMap"] = []
_ui_scene = None  # weak reference, so a closed window's scene can be freed


def _set_ui_scene(scene):
    global _ui_scene
    _ui_scene = weakref.ref(scene) if scene is not None else None


def _current_ui_scene():
    return _ui_scene() if _ui_scene is not None else None


def _search_roots():
    roots = [os.getcwd()]
    try:
        from engine.drawing import get_window
        root = getattr(get_window(), "project_root", None)
        if root:
            roots.append(str(root))
    except Exception:
        log_ignored("input.actions: project root")
    try:
        from engine.resources import Resources
        roots.append(str(Resources.get_assets_path()))
    except Exception:
        log_ignored("input.actions: assets path")
    if getattr(sys, "_MEIPASS", None):
        roots.append(sys._MEIPASS)
    if sys.argv and sys.argv[0]:
        roots.append(os.path.dirname(os.path.abspath(sys.argv[0])))
    roots.append(os.path.dirname(os.path.abspath(sys.executable)))
    return roots


def find_file(path) -> Optional[str]:
    path = str(path)
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    for root in _search_roots():
        cand = os.path.join(root, path)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


class InputMap:
    """A set of contexts and actions. Most games use the global "actions".

    Create extra maps with gamepad=1 for local multiplayer.
    """

    def __init__(self, preset=None, *, gamepad: Optional[int] = None, keyboard_mouse=True,
                 auto_update=True):
        self.contexts: Dict[str, InputContext] = {}
        self.default_context = "gameplay"
        self.preset: Optional[str] = None
        self.gamepad = gamepad
        self.keyboard_mouse = keyboard_mouse
        self.last_device = "keyboard"
        self.listener: Optional[Listener] = None
        self.frame = 0
        self.dt = 1.0 / 60.0
        self.revision = 0
        self.ui_captured = False
        self.strict = True
        # fn(control) -> float, lets code replace how any control is read.
        self.reader: Optional[Callable[[Control], Any]] = None
        self.on_change: List[Callable[["InputMap"], None]] = []
        self._frozen = False
        self._sim: Dict[str, float] = {}
        self._sim_down: set = set()
        self._sim_up: set = set()
        self._sim_tap: set = set()
        self._sim_next: list = []
        self._drivers: Dict[int, Any] = {}
        self._stack: List[str] = []
        self._lookup: Dict[str, List[Action]] = {}
        self._mute_frame = -1
        if auto_update:
            _live_maps.append(self)
        if preset:
            self.use_preset(preset)

    def dispose(self):
        """Stop updating this map and drop its callbacks."""
        if self in _live_maps:
            _live_maps.remove(self)
        self.clear()

    def clear(self):
        for ctx in self.contexts.values():
            for a in ctx.actions.values():
                a.off()
        self.contexts.clear()
        self._stack.clear()
        self.preset = None
        self.listener = None
        self._sim.clear()
        self._sim_down.clear()
        self._sim_up.clear()
        self._sim_tap.clear()
        self._sim_next.clear()
        self._changed()

    # -- setup -------------------------------------------------------------
    def use_preset(self, name="fps") -> "InputMap":
        """Replace all actions with a built-in preset ("fps", "generic", "topdown")."""
        from .presets import get_preset
        data = get_preset(name)
        self.clear()
        self.load_dict(data)
        self.preset = name
        return self

    def context(self, name, priority=None, enabled=None, block=None, respect_ui=None) -> InputContext:
        """Get a context, creating it when missing."""
        ctx = self.contexts.get(name)
        if ctx is None:
            ctx = InputContext(name, priority or 0, True if enabled is None else enabled,
                               block or "none", respect_ui, self)
            self.contexts[name] = ctx
            self._changed()
            return ctx
        if priority is not None:
            ctx.priority = priority
        if block is not None:
            ctx.block = _block(block)
        if respect_ui is not None:
            ctx.respect_ui = bool(respect_ui)
        if enabled is not None:
            ctx.enabled = enabled
        self._changed()
        return ctx

    def add(self, name, bindings=(), type=None, context=None, **kw) -> Action:
        """Define an action. The type is guessed from the bindings when omitted."""
        return self.context(context or self.default_context).add(name, bindings, type, **kw)

    def _changed(self):
        self.revision += 1
        self._lookup = {}
        for ctx in self._ordered():
            for a in ctx.actions.values():
                self._lookup.setdefault(a.name, []).append(a)
                a._frame = -1
        for fn in list(self.on_change):
            fn(self)

    def _ordered(self) -> List[InputContext]:
        return sorted(self.contexts.values(), key=lambda c: -c.priority)

    def _active_set(self) -> set:
        out = set()
        for ctx in self._ordered():
            if not ctx._enabled:
                continue
            out.add(ctx.name)
            if ctx.block == "all":
                break
        return out

    def _contexts_changed(self, before):
        after = self._active_set()
        for name in after - before:
            for a in self.contexts[name].actions.values():
                # Input already held when a context opens must be released first.
                if a.type == BUTTON and self._raw(a)[0]:
                    a._suppress = self.frame or -1
        for ctx in self.contexts.values():
            for a in ctx.actions.values():
                a._frame = -1

    def _check_context(self, verb, context):
        if context in self.contexts or not self.contexts:
            return
        if context in self._lookup:
            state = "True" if verb == "enable" else "False"
            _err.warn(f"actions.{verb}('{context}') takes an input context, but '{context}' is an action. "
                      f"Use actions['{context}'].enabled = {state}. Contexts: {_err.listing(self.contexts)}.", "input")
        else:
            _err.typo("Input context", context, self.contexts, 0.75, "input")

    def enable(self, context):
        self._check_context("enable", context)
        return self.context(context).enable()

    def disable(self, context):
        self._check_context("disable", context)
        return self.context(context).disable()

    def switch(self, context):
        """Enable only this context."""
        self.context(context)
        before = self._active_set()
        for c in self.contexts.values():
            c._enabled = c.name == context
        self._contexts_changed(before)
        return self.contexts[context]

    def push(self, context):
        self._stack.append(context)
        return self.enable(context)

    def pop(self):
        if self._stack:
            return self.disable(self._stack.pop())
        return None

    def is_active(self, context) -> bool:
        return context in self._active_set()

    # -- lookup ------------------------------------------------------------
    def find(self, name) -> Optional[Action]:
        if "/" in name:
            c, _, n = name.partition("/")
            ctx = self.contexts.get(c)
            return ctx.actions.get(n) if ctx is not None else None
        found = self._lookup.get(name)
        if not found:
            return None
        if len(found) == 1:
            return found[0]
        active = self._active_set()
        for a in found:
            if a.context.name in active:
                return a
        return found[-1]

    def get(self, name) -> Action:
        a = self.find(name)
        if a is None:
            known = ", ".join(sorted(self._lookup)) or "none; call actions.use_preset('fps')"
            raise _err.LookupMessage(f"unknown input action '{name}' (known: {known})." + _err.did_you_mean(name, self._lookup))
        return a

    __getitem__ = get

    def __contains__(self, name):
        return self.find(name) is not None

    def __iter__(self):
        for ctx in self._ordered():
            yield from ctx.actions.values()

    def _q(self, name):
        a = self.find(name)
        if a is None and self.strict:
            return self.get(name)
        return a

    def pressed(self, name) -> bool:
        a = self._q(name)
        return a.pressed if a is not None else False

    def just_pressed(self, name) -> bool:
        a = self._q(name)
        return a.just_pressed if a is not None else False

    def just_released(self, name) -> bool:
        a = self._q(name)
        return a.just_released if a is not None else False

    def value(self, name):
        a = self._q(name)
        return a.value if a is not None else 0.0

    def vector(self, name) -> Tuple[float, float]:
        a = self._q(name)
        return a.vector if a is not None else (0.0, 0.0)

    def display(self, name, group=None) -> str:
        a = self.find(name)
        return a.display(group) if a is not None else "-"

    def on(self, name, callback=None, phase="pressed", owner=None):
        """Register a callback. Usable as @actions.on("jump")."""
        if callback is None:
            def deco(fn):
                self.on(name, fn, phase, owner)
                return fn
            return deco
        if isinstance(callback, str):
            callback, phase = phase, callback
        if "/" in name:
            return self.get(name).on(callback, phase, owner)
        self.get(name)
        found = self._lookup[name]
        handles = [a.on(callback, phase, owner) for a in found]
        return handles[0] if len(handles) == 1 else handles

    def off(self, name, callback=None):
        targets = [self.get(name)] if "/" in name else self._lookup.get(name, [])
        for a in targets:
            a.off(callback)

    def override(self, name, value):
        self.get(name).override(value)

    def _invalidate(self, a):
        a._frame = -1

    # -- raw input ---------------------------------------------------------
    def _pads(self):
        pads = _gp.gamepads.pads
        if not pads:
            return ()
        if self.gamepad is None:
            return pads
        p = _gp.gamepads.get(self.gamepad)
        return (p,) if p is not None else ()

    def _pad_axes(self):
        return {(i, k): v for i, p in enumerate(self._pads()) for k, v in p.axes.items()}

    def _delta(self):
        if Input._cursor_host_released:
            return (0.0, 0.0)
        acc = Input._mouse_delta_total
        dx, dy = acc if acc is not None else Input._mouse_delta
        return (float(dx), -float(dy))

    def _digital(self, c):
        """(held, down, up) for a digital control."""
        k = c.kind
        if self._sim or self._sim_down or self._sim_up:
            n = c.name
            if n in self._sim or n in self._sim_down or n in self._sim_up:
                return (n in self._sim, n in self._sim_down, n in self._sim_up)
        if k == "key":
            if not self.keyboard_mouse:
                return (False, False, False)
            code = c.code
            return (code in Input._keys_pressed, code in Input._keys_down_this_frame,
                    code in Input._keys_up_this_frame)
        if k == "mouse":
            if not self.keyboard_mouse:
                return (False, False, False)
            code = c.code
            return (code in Input._mouse_buttons, code in Input._mouse_down_this_frame,
                    code in Input._mouse_up_this_frame)
        held = down = up = False
        for p in self._pads():
            held = held or c.code in p.buttons
            down = down or c.code in p.down
            up = up or c.code in p.up
        return (held, down, up)

    def _analog(self, c):
        k = c.kind
        if self._sim and c.name in self._sim:
            return self._sim[c.name]
        if k == "padaxis":
            best = 0.0
            for p in self._pads():
                v = p.axes.get(c.code, 0.0)
                if abs(v) > abs(best):
                    best = v
            if c.sign:
                return max(0.0, best * c.sign)
            return best
        if k == "stick":
            best = (0.0, 0.0)
            for p in self._pads():
                v = (p.axes.get(c.code + "_x", 0.0), p.axes.get(c.code + "_y", 0.0))
                if math.hypot(*v) > math.hypot(*best):
                    best = v
            return best
        if not self.keyboard_mouse:
            return (0.0, 0.0) if (k == "delta" and c.code == "xy") else 0.0
        if k == "delta":
            x, y = self._delta()
            return (x, y) if c.code == "xy" else (x if c.code == "x" else y)
        sx, sy = Input._mouse_scroll
        if k == "wheel":
            return float(sy if c.code == "y" else sx)
        wx, wy = c.code
        return max(0.0, float(sx * wx + sy * wy))

    def _scalar(self, c, dz):
        if self.reader is not None:
            v = self.reader(c)
            if v is not None:
                return float(v)
        if c.digital:
            return 1.0 if self._digital(c)[0] else 0.0
        v = self._analog(c)
        if isinstance(v, tuple):
            return math.hypot(*v)
        if c.kind == "padaxis":
            return _deadzone1(v, dz)
        return v

    def _read_binding(self, a, b):
        dz = b.deadzone if b.deadzone is not None else (a.deadzone if a.deadzone is not None else DEFAULT_DEADZONE)
        c = b.control
        if a.type == VECTOR:
            if c is None:
                p = b.parts
                g = lambda n: self._scalar(p[n], dz) if n in p else 0.0
                x, y = g("right") - g("left"), g("up") - g("down")
                m = math.hypot(x, y)
                if m > 1.0:
                    x, y = x / m, y / m
            else:
                v = self.reader(c) if self.reader is not None else None
                if v is None:
                    v = self._analog(c) if not c.digital else (1.0 if self._digital(c)[0] else 0.0)
                if isinstance(v, (tuple, list)):
                    x, y = float(v[0]), float(v[1])
                    if c.kind == "stick":
                        x, y = _deadzone2(x, y, dz)
                else:
                    x, y = float(v), 0.0
            if b.curve != 1.0:
                x = math.copysign(abs(x) ** b.curve, x)
                y = math.copysign(abs(y) ** b.curve, y)
            sx, sy = _pair(b.scale)
            if b.per_second:
                sx, sy = sx * self.dt, sy * self.dt
            x, y = x * sx, y * sy
            if b.invert or b.invert_x:
                x = -x
            if b.invert or b.invert_y:
                y = -y
            return (x, y)
        if c is None:
            p = b.parts
            if "positive" in p or "negative" in p:
                v = (self._scalar(p["positive"], dz) if "positive" in p else 0.0) - \
                    (self._scalar(p["negative"], dz) if "negative" in p else 0.0)
            else:
                v = max(self._scalar(q, dz) for q in p.values())
        else:
            v = self._scalar(c, dz)
        if b.curve != 1.0:
            v = math.copysign(abs(v) ** b.curve, v)
        v *= _pair(b.scale)[0]
        if b.per_second:
            v *= self.dt
        if b.invert:
            v = -v
        return v

    def _blocked_controls(self, ctx):
        blocked = None
        for other in self._ordered():
            if other is ctx:
                break
            if other._enabled and other.block == "shared" and other.priority > ctx.priority:
                blocked = blocked or set()
                for a in other.actions.values():
                    for b in a.bindings:
                        blocked.update(c.name for c in b.controls)
        return blocked

    def _raw(self, a, blocked=None):
        """(pressed, down, up, value) ignoring context state."""
        bindings = a.bindings
        if blocked:
            bindings = [b for b in bindings if not any(c.name in blocked for c in b.controls)]
        if a.type == VECTOR:
            x = y = 0.0
            unbounded = False
            for b in bindings:
                bx, by = self._read_binding(a, b)
                if bx or by:
                    x, y = x + bx, y + by
                    a.device = b.controls[0].device
                    c = b.control
                    if b.per_second or b.scale != 1.0 or (c is not None and c.kind in ("delta", "wheel")):
                        unbounded = True
            if a.clamp and not unbounded:
                m = math.hypot(x, y)
                if m > 1.0:
                    x, y = x / m, y / m
            sx, sy = _pair(a.sensitivity)
            x, y = x * sx, y * sy
            if a.invert or a.invert_x:
                x = -x
            if a.invert or a.invert_y:
                y = -y
            val = (x, y)
            if a.processor is not None:
                val = tuple(a.processor(val, a))
            on = bool(val[0] or val[1])
            return on, on and not a._prev, a._prev and not on, val

        val = 0.0
        on = down = up = held_before = False
        analog = False
        for b in bindings:
            v = self._read_binding(a, b)
            c = b.control
            if a.type == BUTTON and c is not None and self.reader is None and (c.digital or c.kind == "wheelstep"):
                if c.digital:
                    h, d, u = self._digital(c)
                else:
                    h = d = u = v > 0.0
                if h or d:
                    a.device = c.device
                on = on or h
                down = down or d
                up = up or u
                if h and not d:
                    held_before = True
                if h:
                    val = max(val, abs(v))
                continue
            analog = True
            if v:
                a.device = b.controls[0].device
            if a.type == BUTTON:
                val = max(val, abs(v))
            else:
                val += v
        if a.type == BUTTON:
            if analog and val >= a.threshold:
                on = True
            if a.processor is not None:
                val = float(a.processor(val, a))
                on = val >= a.threshold
                down = up = False
                analog = True
            if held_before:
                down = False
            if on:
                up = False
            if analog:
                if on and not a._prev and not held_before:
                    down = True
                if a._prev and not on:
                    up = True
            return on, down, up, val
        val *= _pair(a.sensitivity)[0]
        if a.invert:
            val = -val
        if a.processor is not None:
            val = float(a.processor(val, a))
        on = val != 0.0
        return on, on and not a._prev, a._prev and not on, val

    def _evaluate(self, a):
        ctx = a.context
        live = a.enabled and ctx._enabled and self.listener is None and self._mute_frame != self.frame
        if live and len(self.contexts) > 1:
            live = ctx.name in self._active_set()
        if live and ctx.respect_ui and self._ui_blocks():
            live = False
        if a._override is not None:
            v = a._override
            on = bool(v[0] or v[1]) if a.type == VECTOR else (
                abs(v) >= a.threshold if a.type == BUTTON else v != 0.0)
            return on, on and not a._prev, a._prev and not on, v
        if not live:
            return False, False, a._prev, a.zero
        blocked = self._blocked_controls(ctx) if len(self.contexts) > 1 else None
        st = self._raw(a, blocked)
        if a._suppress:
            # A new press on a later frame means the old hold has ended.
            fresh = st[0] and st[1] and self.frame != a._suppress and self._fresh_press(a)
            if st[0] and not fresh:
                return False, False, False, a.zero
            a._suppress = False
            return st if fresh else (False, False, False, a.zero)
        return st

    def _fresh_press(self, a) -> bool:
        return any(c.digital and self._digital(c)[1] for b in a.bindings for c in b.controls)

    def _ui_blocks(self) -> bool:
        if self._frozen:
            return self.ui_captured
        return _ui_capturing(_current_ui_scene())

    # -- per frame ---------------------------------------------------------
    def update(self, dt: float = 1.0 / 60.0, scene=None, *, poll=True):
        """Advance one frame: poll devices, fire callbacks, drive components.

        The window calls this automatically. Call it yourself in headless loops.
        """
        if poll:
            _gp.gamepads.poll()
        if scene is not None:
            _set_ui_scene(scene)
        self.dt = float(dt)
        self.frame += 1
        self._step_sim()
        self.ui_captured = _ui_capturing(scene if scene is not None else _current_ui_scene())
        self._track_device()
        if self.listener is not None:
            self._poll_listener(self.dt)
        self._frozen = True
        try:
            acts = list(self)
            for a in acts:
                a._state = self._evaluate(a)
                a._frame = self.frame
            for a in acts:
                on, down, up, val = a._state if a._frame == self.frame else self._evaluate(a)
                prev_val = a._prev_value
                a._prev, a._prev_value = on, val
                a.held_time = a.held_time + self.dt if on and not down else 0.0
                if a._callbacks:
                    if down:
                        a._fire("pressed")
                    if val != prev_val:
                        a._fire("changed")
                    if on:
                        a._fire("held")
                    if up:
                        a._fire("released")
            if self._drivers:
                for comp in list(self._drivers.values()):
                    _drive(comp, self)
        finally:
            self._frozen = False

    def _track_device(self):
        if Input._keys_down_this_frame:
            self.last_device = "keyboard"
        elif Input._mouse_down_this_frame:
            self.last_device = "mouse"
        for p in self._pads():
            if p.down or any(abs(v) > 0.5 for v in p.axes.values()):
                self.last_device = "gamepad"

    # -- simulation --------------------------------------------------------
    def simulate(self, spec, value=1.0, tap=False):
        """Hold a control from code (tests, tutorials, replays). 0 releases it."""
        c = control(spec)
        self._sim_next.append((c.name, value, tap))

    def tap(self, spec):
        self.simulate(spec, 1.0, tap=True)

    def _step_sim(self):
        if not (self._sim_next or self._sim_down or self._sim_up or self._sim_tap):
            return
        self._sim_down.clear()
        self._sim_up.clear()
        for n in self._sim_tap:
            self._sim.pop(n, None)
            self._sim_up.add(n)
        self._sim_tap.clear()
        for n, v, tap in self._sim_next:
            if v and v != (0, 0):
                if n not in self._sim:
                    self._sim_down.add(n)
                self._sim[n] = v
                if tap:
                    self._sim_tap.add(n)
            elif n in self._sim:
                del self._sim[n]
                self._sim_up.add(n)
        self._sim_next.clear()

    # -- rebinding ---------------------------------------------------------
    def conflicts(self, spec, action=None, *, index=None, part=None, all_contexts=False) -> List[Conflict]:
        """Other bindings that use the same control."""
        c = control(spec)
        target = self.get(action) if action is not None else None
        out = []
        for a in self:
            if target is not None and not all_contexts and a.context is not target.context:
                continue
            for i, b in enumerate(a.bindings):
                slots = [(None, b.control)] if b.control is not None else list(b.parts.items())
                for p, other in slots:
                    if other.name != c.name:
                        continue
                    if a is target and (index is None or (i == index and p == part)):
                        continue
                    out.append(Conflict(a.name, a.context.name, i, p, c.name))
        return out

    def all_conflicts(self) -> List[Tuple[Conflict, Conflict]]:
        seen, out = {}, []
        for a in self:
            for i, b in enumerate(a.bindings):
                slots = [(None, b.control)] if b.control is not None else list(b.parts.items())
                for p, c in slots:
                    here = Conflict(a.name, a.context.name, i, p, c.name)
                    key = (a.context.name, c.name)
                    if key in seen and seen[key].action != a.name:
                        out.append((seen[key], here))
                    seen.setdefault(key, here)
        return out

    def _slot(self, a, spec, index):
        if index is not None:
            return index
        g = control(spec).group
        for i, b in enumerate(a.bindings):
            if b.group == g and not b.is_composite:
                return i
        return None

    def rebind(self, action, spec, index=None, part=None, on_conflict="allow") -> RebindResult:
        """Replace a binding. on_conflict: "allow", "reject", "swap" or "unbind"."""
        if on_conflict not in ("allow", "reject", "swap", "unbind"):
            raise ValueError(f"on_conflict must be allow, reject, swap or unbind, not {on_conflict!r}." + _err.did_you_mean(on_conflict, ["allow", "reject", "swap", "unbind"]))
        a = self.get(action)
        c = control(spec)
        if part is not None and index is None:
            index = next((i for i, b in enumerate(a.bindings) if part in b.parts), None)
            if index is None:
                parts = sorted({p for b in a.bindings for p in b.parts})
                raise ValueError(f"'{action}' has no composite binding with part '{part}'." + _err.hint(part, parts, "Valid parts"))
        index = self._slot(a, c, index)
        found = self.conflicts(c, a.path, index=index if index is not None else -1, part=part)
        if found and on_conflict == "reject":
            return RebindResult(a.name, c.name, found, applied=False)
        old = None
        if index is not None and 0 <= index < len(a.bindings):
            b = a.bindings[index]
            if part is not None:
                old = b.parts.get(part)
                b.parts[part] = c
            else:
                old = b.control
                b.control, b.parts = c, {}
        else:
            a.bindings.append(Binding(c))
        if found and on_conflict in ("swap", "unbind"):
            for f in sorted(found, key=lambda f: -f.index):
                other = self.contexts[f.context].actions[f.action]
                ob = other.bindings[f.index]
                if on_conflict == "swap" and old is not None:
                    if f.part:
                        ob.parts[f.part] = old
                    else:
                        ob.control = old
                elif f.part:
                    ob.parts.pop(f.part, None)
                    if not ob.parts:
                        other.bindings.pop(f.index)
                else:
                    other.bindings.pop(f.index)
        self._changed()
        return RebindResult(a.name, c.name, found, applied=True)

    def bind(self, action, spec, **kw) -> Binding:
        b = Binding(spec, **kw)
        self.get(action).bindings.append(b)
        self._changed()
        return b

    def unbind(self, action, index=None):
        a = self.get(action)
        if index is None:
            a.bindings.clear()
        else:
            a.bindings.pop(index)
        self._changed()

    def reset_bindings(self, action=None):
        for a in ([self.get(action)] if action else list(self)):
            a.reset_bindings()
        self._changed()

    def listen(self, callback=None, *, devices=None, cancel="escape", timeout=None,
               allow_axes=True) -> Listener:
        """Wait for the next key, button, wheel step or gamepad input.

        callback(name) receives the control name, or None when cancelled.
        Actions stay silent while listening.
        """
        if self.listener is not None:
            self.listener.cancel()
        self.listener = Listener(self, callback, devices, cancel, timeout, allow_axes)
        for a in self:
            a._frame = -1
        return self.listener

    def listen_rebind(self, action, callback=None, *, index=None, part=None,
                      on_conflict="allow", **kw) -> Listener:
        """Listen for the next input and bind it to *action*."""
        a = self.get(action)

        def done(name):
            res = RebindResult(a.name, cancelled=True) if name is None else \
                self.rebind(a.path, name, index, part, on_conflict)
            if callback is not None:
                callback(res)
        return self.listen(done, **kw)

    @property
    def listening(self) -> bool:
        return self.listener is not None

    def _after_listen(self):
        self._mute_frame = self.frame
        for a in self:
            a._frame = -1
            if a.type == BUTTON and self._raw(a)[0]:
                a._suppress = self.frame or -1

    def _candidates(self, lst):
        for n in sorted(self._sim_down):
            yield control(n)
        if lst.captured:
            yield control(lst.captured)
        if self.keyboard_mouse:
            for code in sorted(Input._keys_down_this_frame):
                yield control(code)
            for code in sorted(Input._mouse_down_this_frame):
                if code in _MOUSE_NAMES:
                    yield control("mouse:" + _MOUSE_NAMES[code])
            sx, sy = Input._mouse_scroll
            if sy:
                yield control("wheel:up" if sy > 0 else "wheel:down")
        for i, p in enumerate(self._pads()):
            for b in sorted(p.down):
                yield control("pad:" + b)
            if lst.allow_axes:
                for k, v in p.axes.items():
                    if abs(v) > 0.6 and abs(lst._start_axes.get((i, k), 0.0)) < 0.4:
                        yield control("pad:" + k + ("" if k in _gp.TRIGGERS else ("+" if v > 0 else "-")))

    def _poll_listener(self, dt):
        lst = self.listener
        for c in self._candidates(lst):
            if c.name in lst.cancel_with:
                lst._finish(None)
                return
            if c.device in lst.devices:
                lst._finish(c.name)
                return
        lst.captured = None
        if lst.timeout is not None:
            lst.timeout -= dt
            if lst.timeout <= 0:
                lst._finish(None)

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"pyengine_input": 1, "default_context": self.default_context,
             "contexts": {n: c.to_dict() for n, c in self.contexts.items()}}
        if self.preset:
            d["preset"] = self.preset
        return d

    def overrides(self) -> dict:
        """Only what differs from the defaults; good for player settings."""
        out = {}
        for a in self:
            cur = [b.to_dict() for b in a.bindings]
            entry = {}
            if cur != a.defaults:
                entry["bindings"] = cur
            if entry:
                out[a.path] = entry
        return {"pyengine_input": 1, "overrides": out}

    def load_dict(self, data: dict, merge=False) -> "InputMap":
        """Load a full map or an overrides file.

        With a "preset" key the preset is loaded first and the file's
        contexts and actions are merged over it.
        """
        if not isinstance(data, dict):
            raise ValueError(f"Input map data must be a JSON object, got {type(data).__name__}.")
        for k in data:
            _err.typo("Input map field", k, ("pyengine_input", "preset", "default_context", "contexts", "actions", "overrides"), 0.75, "input")
        if "overrides" in data:
            for path, entry in data["overrides"].items():
                a = self.find(path)
                if a is None:
                    continue
                if isinstance(entry, list):
                    entry = {"bindings": entry}
                if "bindings" in entry:
                    a.bindings = [Binding(b) for b in entry["bindings"]]
                for k in ("sensitivity", "deadzone", "invert", "invert_x", "invert_y"):
                    if k in entry:
                        setattr(a, k, entry[k])
            self._changed()
            return self
        if data.get("preset"):
            self.use_preset(data["preset"])
            merge = True
        elif not merge:
            self.clear()
        self.default_context = data.get("default_context", self.default_context)
        contexts = dict(data.get("contexts", {}))
        if "actions" in data:
            contexts.setdefault(self.default_context, {}).setdefault("actions", {}).update(data["actions"])
        for cname, cd in contexts.items():
            ctx = self.contexts.get(cname)
            if ctx is None:
                ctx = self.context(cname, cd.get("priority", 0), cd.get("enabled", True),
                                   cd.get("block", "none"), cd.get("respect_ui"))
            else:
                if "priority" in cd:
                    ctx.priority = cd["priority"]
                if "block" in cd:
                    ctx.block = _block(cd["block"])
                if "respect_ui" in cd:
                    ctx.respect_ui = bool(cd["respect_ui"])
                if "enabled" in cd:
                    ctx._enabled = ctx._initial = bool(cd["enabled"])
            for aname, ad in cd.get("actions", {}).items():
                if ad is None:
                    ctx.remove(aname)
                    continue
                if not isinstance(ad, dict) or "bindings" not in ad and any(k in ad for k in ("input",) + _PARTS1 + _PARTS2):
                    ad = {"bindings": _as_list(ad)}
                ad = dict(ad)
                old = ctx.actions.get(aname)
                if old is not None:
                    base = old.to_dict()
                    base.pop("defaults", None)
                    base.update(ad)
                    ad = base
                defaults = ad.pop("defaults", None)
                act = ctx.add(aname, **ad)
                if defaults is not None:
                    act.defaults = [Binding(b).to_dict() for b in defaults]
        self._changed()
        return self

    def save(self, path, overrides_only=False):
        path = os.fspath(path)
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.overrides() if overrides_only else self.to_dict(), f, indent=2)
        return path

    def load(self, path, merge=False) -> "InputMap":
        found = find_file(path)
        if found is None:
            raise FileNotFoundError(f"input bindings file not found: {path}." + _err.file_hint(path, [os.path.join(r, str(path)) for r in _search_roots()]))
        with open(found, "r", encoding="utf-8-sig") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(f"invalid JSON in input bindings file {found}: {exc.msg}", exc.doc, exc.pos) from None
            return self.load_dict(data, merge=merge)

    @classmethod
    def from_file(cls, path, **kw) -> "InputMap":
        return cls(**kw).load(path)


# ---------------------------------------------------------------------------
# Engine integration
# ---------------------------------------------------------------------------
def _ui_capturing(scene) -> bool:
    canvas = getattr(scene, "_canvas", None)
    docs = getattr(canvas, "html_documents", None) if canvas is not None else None
    if not docs:
        return False
    for d in docs:
        if d.visible and d.modal:
            return True
    return False


def _drive(comp, m):
    go = comp.game_object
    if go is None or not getattr(comp, "use_actions", False):
        m._drivers.pop(id(comp), None)
        return
    if not getattr(comp, "enabled", True) or not getattr(go, "active", True):
        return
    scene = getattr(go, "_scene", None)
    current = _current_ui_scene()
    if scene is not None and current is not None and scene is not current:
        return
    comp.apply_actions(m)


def attach(comp, m=None, mapping=None):
    """Let a component read actions every frame."""
    detach(comp)
    m = m if m is not None else actions
    if not m.contexts:
        ensure_default(m)
    comp.use_actions = True
    if mapping is not None:
        _mappings[id(comp)] = dict(mapping)
    m._drivers[id(comp)] = comp
    _ev._active_hooks["input_drivers"] = True
    return m


def detach(comp):
    for m in _live_maps:
        m._drivers.pop(id(comp), None)


_mappings: Dict[int, dict] = {}


def mapping_for(comp) -> dict:
    return _mappings.get(id(comp), {})


def map_for(comp):
    for m in _live_maps:
        if id(comp) in m._drivers:
            return m
    return None


def ensure_attached(comp):
    """Called by components whose use_actions flag was set in the inspector."""
    m = map_for(comp)
    return m if m is not None else attach(comp)


def ensure_default(m=None):
    """Load input.json from the project when present, else the FPS preset."""
    m = m if m is not None else actions
    for name in ("input.json", "input_actions.json", "bindings.json"):
        found = find_file(name)
        if found:
            try:
                with open(found, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                if isinstance(data, dict) and ("pyengine_input" in data or "contexts" in data or "preset" in data):
                    m.load_dict(data)
                    return m
            except (OSError, ValueError) as exc:
                from engine.log import get_logger
                get_logger("input").warning("could not load %s: %s", found, exc)
    return m.use_preset("fps")


def _forget(owner):
    detach(owner)
    _mappings.pop(id(owner), None)
    if not any(m._drivers for m in _live_maps):
        _ev._active_hooks.pop("input_drivers", None)


_ev._cleanup_hooks.append(_forget)

actions = InputMap()


def frame(dt, scene=None):
    """Advance every live input map. Called by the window once per frame."""
    _set_ui_scene(scene)
    busy = [m for m in _live_maps if m.contexts or m.listener is not None]
    if not busy:
        return False
    _gp.gamepads.poll()
    for m in busy:
        m.update(dt, scene, poll=False)
    return True


def capture_ui_press(button) -> bool:
    """Let a waiting rebind listener take a mouse press meant for a modal menu."""
    for m in _live_maps:
        lst = m.listener
        if lst is not None and m.keyboard_mouse and "mouse" in lst.devices and button in _MOUSE_NAMES:
            lst.captured = "mouse:" + _MOUSE_NAMES[button]
            return True
    return False


def capture_ui_wheel(dy) -> bool:
    for m in _live_maps:
        lst = m.listener
        if lst is not None and m.keyboard_mouse and "mouse" in lst.devices and dy:
            lst.captured = "wheel:up" if dy > 0 else "wheel:down"
            return True
    return False


def any_listening() -> bool:
    return any(m.listener is not None for m in _live_maps)


def reset():
    """Back to an empty global map (used when editor play mode stops)."""
    global _ui_scene
    actions.clear()
    actions._drivers.clear()
    actions.on_change.clear()
    actions.reader = None
    actions.last_device = "keyboard"
    actions.default_context = "gameplay"
    actions.strict = True
    for m in list(_live_maps):
        if m is not actions:
            m.dispose()
    _mappings.clear()
    _ui_scene = None
