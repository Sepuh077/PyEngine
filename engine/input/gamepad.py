"""Gamepad state for input actions, polled through pygame.

Buttons and axes use the SDL game controller layout, so "a" is always the
bottom face button. Stick Y axes are positive upwards here.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Set

BUTTONS = {
    "a": "A", "b": "B", "x": "X", "y": "Y", "back": "BACK", "guide": "GUIDE",
    "start": "START", "ls": "LEFTSTICK", "rs": "RIGHTSTICK",
    "lb": "LEFTSHOULDER", "rb": "RIGHTSHOULDER",
    "dpad_up": "DPAD_UP", "dpad_down": "DPAD_DOWN",
    "dpad_left": "DPAD_LEFT", "dpad_right": "DPAD_RIGHT",
}
AXES = {
    "left_x": "LEFTX", "left_y": "LEFTY", "right_x": "RIGHTX", "right_y": "RIGHTY",
    "lt": "TRIGGERLEFT", "rt": "TRIGGERRIGHT",
}
TRIGGERS = ("lt", "rt")
ALIASES = {
    "cross": "a", "circle": "b", "square": "x", "triangle": "y", "south": "a", "east": "b",
    "west": "x", "north": "y", "select": "back", "l1": "lb", "r1": "rb", "l2": "lt", "r2": "rt",
    "l3": "ls", "r3": "rs", "left_trigger": "lt", "right_trigger": "rt",
    "left_bumper": "lb", "right_bumper": "rb",
}
# Fallback layout for joysticks SDL has no mapping for.
_RAW_BUTTONS = ("a", "b", "x", "y", "lb", "rb", "back", "start", "ls", "rs")


class Gamepad:
    """State of one gamepad. Also usable on its own for tests and replays."""

    def __init__(self, name: str = "Gamepad", index: int = 0):
        self.name = name
        self.index = index
        self.connected = True
        self.buttons: Set[str] = set()
        self.down: Set[str] = set()
        self.up: Set[str] = set()
        self.axes: Dict[str, float] = {a: 0.0 for a in AXES}
        self._device = None
        self._raw = False

    def begin_frame(self):
        self.down.clear()
        self.up.clear()

    def set_button(self, name: str, pressed: bool):
        name = ALIASES.get(name, name)
        if pressed and name not in self.buttons:
            self.buttons.add(name)
            self.down.add(name)
        elif not pressed and name in self.buttons:
            self.buttons.discard(name)
            self.up.add(name)

    def set_axis(self, name: str, value: float):
        name = ALIASES.get(name, name)
        lo = 0.0 if name in TRIGGERS else -1.0
        self.axes[name] = max(lo, min(1.0, float(value)))

    def rumble(self, low: float = 0.5, high: float = 0.5, duration: float = 0.2) -> bool:
        fn = getattr(self._device, "rumble", None)
        if fn is None:
            return False
        try:
            return bool(fn(low, high, int(duration * 1000)))
        except Exception:
            return False


class GamepadManager:
    """Finds and polls connected gamepads."""

    def __init__(self):
        self.pads: List[Gamepad] = []
        self.auto_detect = True
        self._devices: Dict[int, Gamepad] = {}
        self._next_scan = 0.0
        self._failed = False

    def add(self, pad: Optional[Gamepad] = None) -> Gamepad:
        pad = pad or Gamepad(index=len(self.pads))
        pad.index = len(self.pads)
        self.pads.append(pad)
        return pad

    def remove(self, pad: Gamepad):
        if pad in self.pads:
            self.pads.remove(pad)
            pad.connected = False
            for i, p in enumerate(self.pads):
                p.index = i

    def get(self, index: int = 0) -> Optional[Gamepad]:
        return self.pads[index] if 0 <= index < len(self.pads) else None

    def poll(self):
        for pad in self.pads:
            pad.begin_frame()
        if not self.auto_detect or self._failed:
            return
        now = time.monotonic()
        try:
            import pygame
            if now >= self._next_scan:
                self._next_scan = now + 1.0
                self._scan(pygame)
            if not self._devices:
                return
            if pygame.display.get_init():
                pygame.event.pump()
            for pad in self._devices.values():
                self._read(pygame, pad)
        except Exception:
            self._failed = True

    def _scan(self, pygame):
        if not pygame.joystick.get_init():
            pygame.joystick.init()
            self._devices_reset()
        try:
            from pygame._sdl2 import controller
            if not controller.get_init():
                controller.init()
        except Exception:
            controller = None
        seen = set()
        for i in range(pygame.joystick.get_count()):
            joy = pygame.joystick.Joystick(i)
            iid = joy.get_instance_id()
            seen.add(iid)
            if iid in self._devices:
                continue
            pad = Gamepad(joy.get_name())
            if controller is not None and controller.is_controller(i):
                pad._device = controller.Controller(i)
            else:
                pad._device, pad._raw = joy, True
            self._devices[iid] = self.add(pad)
        for iid in [k for k in self._devices if k not in seen]:
            self.remove(self._devices.pop(iid))

    def _devices_reset(self):
        for pad in self._devices.values():
            self.remove(pad)
        self._devices.clear()

    def _read(self, pygame, pad: Gamepad):
        dev = pad._device
        if not pad._raw:
            for name, const in BUTTONS.items():
                pad.set_button(name, bool(dev.get_button(getattr(pygame, "CONTROLLER_BUTTON_" + const))))
            for name, const in AXES.items():
                v = dev.get_axis(getattr(pygame, "CONTROLLER_AXIS_" + const)) / 32767.0
                pad.set_axis(name, -v if name.endswith("_y") else v)
            return
        for i, name in enumerate(_RAW_BUTTONS[:dev.get_numbuttons()]):
            pad.set_button(name, bool(dev.get_button(i)))
        for i, name in enumerate(("left_x", "left_y", "right_x", "right_y")[:dev.get_numaxes()]):
            v = dev.get_axis(i)
            pad.set_axis(name, -v if name.endswith("_y") else v)
        if dev.get_numhats():
            hx, hy = dev.get_hat(0)
            pad.set_button("dpad_left", hx < 0)
            pad.set_button("dpad_right", hx > 0)
            pad.set_button("dpad_up", hy > 0)
            pad.set_button("dpad_down", hy < 0)

    def reset(self):
        self.pads.clear()
        self._devices.clear()
        self._next_scan = 0.0
        self._failed = False


gamepads = GamepadManager()
