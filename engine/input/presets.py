"""Built-in input presets. Register your own with register_preset()."""
from __future__ import annotations
from engine import errors as _err

import copy

MOUSE_LOOK = 0.003      # radians per pixel
STICK_LOOK = 3.2        # radians per second at full tilt

_MENU = {
    "priority": 100, "enabled": False, "block": "all", "respect_ui": False,
    "actions": {
        "navigate": {"type": "vector", "bindings": ["arrows", "wasd", "pad:dpad", "pad:left_stick"]},
        "confirm": ["enter", "space", "pad:a"],
        "back": ["escape", "backspace", "pad:b", "pad:start"],
    },
}

_FPS = {
    "default_context": "gameplay",
    "contexts": {
        "gameplay": {"priority": 0, "actions": {
            "move": {"type": "vector", "bindings": ["wasd", "arrows", "pad:left_stick"]},
            "look": {"type": "vector", "clamp": False, "rebindable": False, "bindings": [
                {"input": "mouse:delta", "scale": MOUSE_LOOK},
                {"input": "pad:right_stick", "scale": STICK_LOOK, "per_second": True, "curve": 1.6},
            ]},
            "jump": ["space", "pad:a"],
            "sprint": ["lshift", "pad:ls"],
            "crouch": ["c", "lctrl", "pad:b"],
            "interact": ["e", "pad:x"],
            "fire": ["mouse:left", "pad:rt"],
            "aim": ["mouse:right", "pad:lt"],
            "reload": ["r", "pad:rb"],
            "next_weapon": ["wheel:down", "pad:y"],
            "prev_weapon": ["wheel:up", "pad:dpad_left"],
            "weapon_1": ["1"], "weapon_2": ["2"], "weapon_3": ["3"],
            "weapon_4": ["4"], "weapon_5": ["5"],
            "scoreboard": ["tab", "pad:back"],
            "pause": ["escape", "p", "pad:start"],
        }},
        "menu": _MENU,
    },
}

_GENERIC = {
    "default_context": "gameplay",
    "contexts": {
        "gameplay": {"priority": 0, "actions": {
            "move": {"type": "vector", "bindings": ["wasd", "arrows", "pad:left_stick", "pad:dpad"]},
            "look": {"type": "vector", "clamp": False, "rebindable": False, "bindings": [
                {"input": "mouse:delta", "scale": MOUSE_LOOK},
                {"input": "pad:right_stick", "scale": STICK_LOOK, "per_second": True},
            ]},
            "jump": ["space", "pad:a"],
            "primary": ["mouse:left", "pad:rt"],
            "secondary": ["mouse:right", "pad:lt"],
            "interact": ["e", "pad:x"],
            "sprint": ["lshift", "pad:ls"],
            "zoom": {"type": "axis", "bindings": ["wheel", {"negative": "pad:lb", "positive": "pad:rb"}]},
            "pause": ["escape", "pad:start"],
        }},
        "menu": _MENU,
    },
}

_TOPDOWN = copy.deepcopy(_GENERIC)
del _TOPDOWN["contexts"]["gameplay"]["actions"]["look"]
_TOPDOWN["contexts"]["gameplay"]["actions"]["aim_direction"] = {
    "type": "vector", "bindings": ["pad:right_stick", "ijkl"]}

PRESETS = {"fps": _FPS, "generic": _GENERIC, "topdown": _TOPDOWN}


def get_preset(name: str) -> dict:
    try:
        return copy.deepcopy(PRESETS[name.lower()])
    except KeyError:
        raise ValueError(f"unknown input preset '{name}' (use {', '.join(sorted(PRESETS))})." + _err.did_you_mean(name, PRESETS)) from None


def register_preset(name: str, data: dict) -> None:
    PRESETS[name.lower()] = copy.deepcopy(data)
