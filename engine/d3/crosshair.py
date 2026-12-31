"""Reusable first-person crosshair with per-weapon spread and styles.

The crosshair's gap is an angle in degrees. Each weapon has a resting
*base angle*. Firing adds bloom, and bloom recovers back to the base over
time. A center sprite (the style) is drawn in the middle.

Attached to a Shooter::

    from engine.d3 import create_shooter

    player = create_shooter()
    shooter = player.get_component(Shooter)
    shooter.current.set_crosshair(base_angle=0.0, style="sniper")
    # Shooter.draw_hud(window) draws shooter.crosshair.

Standalone::

    crosshair = Crosshair(base_angle=1.25, style="cross")
    crosshair.on_fire()
    crosshair.update(dt)
    crosshair.draw(window)

Custom look::

    from engine.d3 import CrosshairStyle, register_crosshair_style

    register_crosshair_style(CrosshairStyle(
        "laser", sprite="my_dot.png", arm_style="x", color=(1.0, 0.2, 0.2),
    ))
    crosshair.style = "laser"
    crosshair.draw_callback = lambda crosshair, window: ...
"""
from __future__ import annotations
from engine import errors as _err

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from engine.component import Time

CROSSHAIR_ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "crosshairs")

ARM_STYLES = ("cross", "t", "x", "circle", "brackets", "none")

ColorLike = Union[Tuple[float, ...], List[float]]
DrawCallback = Callable[["Crosshair", Any], None]

_UNSET = object()


def _color(value) -> Tuple[float, float, float, float]:
    """Normalize a 3- or 4-component color to 0..1 floats."""
    if value is None:
        return (1.0, 1.0, 1.0, 1.0)
    vals = [float(c) for c in value]
    if len(vals) < 3:
        raise ValueError("color needs at least 3 components")
    scale = 1.0 / 255.0 if max(vals[:3]) > 1.0 else 1.0
    a = vals[3] if len(vals) > 3 else 1.0
    if a > 1.0:
        a *= scale if scale != 1.0 else 1.0 / 255.0
    return (vals[0] * scale, vals[1] * scale, vals[2] * scale, max(0.0, min(1.0, a)))


def _asset(name: str) -> str:
    return os.path.join(CROSSHAIR_ASSET_DIR, name)


@dataclass
class CrosshairStyle:
    """Look of a crosshair: the center sprite plus the arms around it.

    Parameters
    ----------
    name:
        Registry name.
    sprite:
        Center sprite. A file path, a pygame Surface, or None for no sprite.
    center_size:
        Size of the center sprite in pixels.
    color:
        Tint for the center sprite and the arms.
    outline_color:
        Dark edge drawn behind the arms so they stay readable.
    outline:
        Outline width in pixels. 0 disables the outline.
    arm_style:
        "cross", "t", "x", "circle", "brackets" or "none".
    arm_length:
        Length of each arm in pixels.
    thickness:
        Arm thickness in pixels.
    gap:
        Extra pixels added to the angle-driven gap.
    alpha:
        Overall opacity, 0..1.
    hide_arms_when_closed:
        When True, arms are skipped while the crosshair angle is 0.
    custom_draw:
        Optional callback(crosshair, window) that replaces the default drawing.
    """

    name: str = "custom"
    sprite: Any = None
    center_size: float = 18.0
    color: ColorLike = (1.0, 1.0, 1.0)
    outline_color: ColorLike = (0.0, 0.0, 0.0, 0.75)
    outline: float = 1.0
    arm_style: str = "cross"
    arm_length: float = 9.0
    thickness: float = 2.0
    gap: float = 0.0
    alpha: float = 1.0
    hide_arms_when_closed: bool = True
    custom_draw: Optional[DrawCallback] = None

    def __post_init__(self) -> None:
        self.name = str(self.name)
        arm = str(self.arm_style or "cross").lower()
        if arm not in ARM_STYLES:
            raise ValueError(f"Unknown arm_style '{self.arm_style}'. Use: {list(ARM_STYLES)}")
        self.arm_style = arm
        self.center_size = max(0.0, float(self.center_size))
        self.color = _color(self.color)
        self.outline_color = _color(self.outline_color)
        self.outline = max(0.0, float(self.outline))
        self.arm_length = max(0.0, float(self.arm_length))
        self.thickness = max(1.0, float(self.thickness))
        self.gap = float(self.gap)
        self.alpha = max(0.0, min(1.0, float(self.alpha)))

    def copy(self, **changes) -> "CrosshairStyle":
        """Return a copy with some fields replaced."""
        return replace(self, **changes)


_STYLES: Dict[str, CrosshairStyle] = {}
_SPRITE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_SOURCE_CACHE: Dict[str, Any] = {}


def register_crosshair_style(style: CrosshairStyle, name: Optional[str] = None) -> CrosshairStyle:
    """Register *style* so developers can select it by name."""
    if not isinstance(style, CrosshairStyle):
        raise TypeError("style must be a CrosshairStyle")
    key = str(name or style.name).lower()
    if name is not None:
        style.name = key
    _STYLES[key] = style
    return style


def get_crosshair_style(name: str) -> CrosshairStyle:
    """Return a registered style by name."""
    key = str(name).lower()
    try:
        return _STYLES[key]
    except KeyError:
        raise _err.LookupMessage(f"Unknown crosshair style '{name}'.{_err.did_you_mean(name, _STYLES)} Use: {sorted(_STYLES)}") from None


def list_crosshair_styles() -> List[str]:
    """Names of the registered crosshair styles."""
    return sorted(_STYLES)


def _register_builtin_styles() -> None:
    presets = (
        CrosshairStyle("dot", _asset("kenney_dot.png"), center_size=14, arm_style="cross",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("plus", _asset("kenney_plus.png"), center_size=16, arm_style="cross",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("cross", _asset("kenney_cross.png"), center_size=16, arm_style="cross",
                       arm_length=9, thickness=2, gap=1),
        CrosshairStyle("x", _asset("kenney_x.png"), center_size=14, arm_style="x",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("ring", _asset("kenney_ring.png"), center_size=16, arm_style="circle",
                       arm_length=8, thickness=2, gap=0),
        CrosshairStyle("scope", _asset("kenney_scope.png"), center_size=22, arm_style="cross",
                       arm_length=10, thickness=2, gap=1),
        CrosshairStyle("circle_cross", _asset("kenney_circle_cross.png"), center_size=20,
                       arm_style="cross", arm_length=9, thickness=2, gap=1),
        CrosshairStyle("hex", _asset("kenney_hex.png"), center_size=16, arm_style="cross",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("brackets", _asset("kenney_brackets.png"), center_size=18,
                       arm_style="brackets", arm_length=8, thickness=2, gap=0),
        CrosshairStyle("circle", _asset("kenney_circle.png"), center_size=16, arm_style="circle",
                       arm_length=8, thickness=2, gap=0),
        CrosshairStyle("eye", _asset("kenney_eye.png"), center_size=18, arm_style="t",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("diamond", _asset("kenney_diamond.png"), center_size=16, arm_style="x",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("target", _asset("kenney_target.png"), center_size=18, arm_style="brackets",
                       arm_length=8, thickness=2, gap=0),
        CrosshairStyle("chevron", _asset("kenney_chevron.png"), center_size=16, arm_style="t",
                       arm_length=8, thickness=2, gap=1),
        CrosshairStyle("sniper", _asset("kenney_dot.png"), center_size=12, arm_style="cross",
                       arm_length=10, thickness=1, gap=0, hide_arms_when_closed=True),
        CrosshairStyle("reactor_scope", _asset("reactor_scope.png"), center_size=20,
                       arm_style="cross", arm_length=8, thickness=2, gap=1),
        CrosshairStyle("reactor_diamond", _asset("reactor_diamond.png"), center_size=16,
                       arm_style="x", arm_length=8, thickness=2, gap=1),
        CrosshairStyle("reactor_corners", _asset("reactor_corners.png"), center_size=18,
                       arm_style="brackets", arm_length=8, thickness=2, gap=0),
        CrosshairStyle("reactor_star", _asset("reactor_star.png"), center_size=16,
                       arm_style="cross", arm_length=8, thickness=2, gap=1),
        CrosshairStyle("reactor_diamond_dot", _asset("reactor_diamond_dot.png"), center_size=16,
                       arm_style="x", arm_length=8, thickness=2, gap=1),
        CrosshairStyle("reactor_square", _asset("reactor_square.png"), center_size=16,
                       arm_style="brackets", arm_length=8, thickness=2, gap=0),
        CrosshairStyle("none", None, center_size=0, arm_style="none"),
    )
    for style in presets:
        _STYLES[style.name] = style


_register_builtin_styles()


def _resolve_style(style: Any) -> CrosshairStyle:
    if isinstance(style, CrosshairStyle):
        return style
    if style is None:
        return _STYLES["none"]
    if isinstance(style, str):
        key = style.lower()
        found = _STYLES.get(key)
        if found is not None:
            return found
        if os.path.isfile(style) or key.endswith(".png") or os.sep in style or "/" in style:
            return CrosshairStyle(name=style, sprite=style)
        raise _err.LookupMessage(f"Unknown crosshair style '{style}'.{_err.did_you_mean(style, _STYLES)} Use: {sorted(_STYLES)}")
    # A pygame Surface or similar image.
    return CrosshairStyle(name="custom", sprite=style)


def clear_crosshair_sprite_cache() -> None:
    """Drop cached center sprites."""
    _SPRITE_CACHE.clear()
    _SOURCE_CACHE.clear()


def _load_source(sprite: Any):
    import pygame

    if isinstance(sprite, str):
        cached = _SOURCE_CACHE.get(sprite)
        if cached is not None:
            return cached
        surf = pygame.image.load(sprite)
        try:
            surf = surf.convert_alpha()
        except pygame.error:
            pass
        # Bundled sprites have a lot of empty margin. Crop to the glyph so
        # center_size is the visible size of the center mark.
        if os.path.dirname(os.path.abspath(sprite)) == CROSSHAIR_ASSET_DIR:
            bounds = surf.get_bounding_rect(min_alpha=8)
            if bounds.width > 0 and bounds.height > 0:
                side = max(bounds.width, bounds.height)
                cropped = pygame.Surface((side, side), pygame.SRCALPHA)
                cropped.blit(surf, (-(bounds.x - (side - bounds.width) // 2), -(bounds.y - (side - bounds.height) // 2)))
                surf = cropped
                if os.path.basename(sprite).startswith("reactor_"):
                    surf = _whiten_sprite(surf)
        _SOURCE_CACHE[sprite] = surf
        return surf
    return sprite


def _whiten_sprite(surf):
    """Turn a gray bundled sprite into a white glyph with a dark outline."""
    import pygame
    w, h = surf.get_size()
    out = pygame.Surface((w + 2, h + 2), pygame.SRCALPHA)
    mask = pygame.mask.from_surface(surf, 8)
    edge = mask.to_surface(setcolor=(0, 0, 0, 200), unsetcolor=(0, 0, 0, 0))
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            out.blit(edge, (dx, dy))
    white = mask.to_surface(setcolor=(255, 255, 255, 255), unsetcolor=(0, 0, 0, 0))
    out.blit(white, (1, 1))
    return out


def load_crosshair_sprite(sprite: Any, size: float, color=None, alpha: float = 1.0):
    """Return a cached, scaled and tinted center sprite."""
    if sprite is None or size <= 0:
        return None
    import pygame

    col = _color(color)
    px = max(1, int(round(float(size))))
    key = (sprite if isinstance(sprite, str) else id(sprite), px, col, float(alpha))
    cached = _SPRITE_CACHE.get(key)
    if cached is not None:
        return cached
    src = _load_source(sprite)
    if src.get_width() != px or src.get_height() != px:
        # Nearest-neighbor keeps thin sprite strokes solid instead of washing
        # them out when a large source sprite is shrunk to HUD size.
        surf = pygame.transform.scale(src, (px, px))
    else:
        surf = src.copy()
    r, g, b, a = col
    a = a * float(alpha)
    if r < 0.999 or g < 0.999 or b < 0.999 or a < 0.999:
        tint = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        tint.fill((int(r * 255), int(g * 255), int(b * 255), int(max(0.0, min(1.0, a)) * 255)))
        surf.blit(tint, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    _SPRITE_CACHE[key] = surf
    return surf


@dataclass
class CrosshairSettings:
    """Per-weapon crosshair tuning.

    Angles are in degrees. base_angle is the resting spread of the
    crosshair. bloom_per_shot is added on each shot, capped by
    max_bloom. recovery_speed is how fast bloom shrinks, in degrees
    per second.
    """

    base_angle: float = 1.25
    style: Any = "cross"
    bloom_per_shot: float = 0.55
    max_bloom: float = 3.0
    recovery_speed: float = 5.0
    recovery_delay: float = 0.05
    movement_spread: float = 0.6
    jump_spread: float = 1.2
    drive_spread: bool = False
    look: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "CrosshairSettings":
        return replace(self, look=dict(self.look))


# Default per-weapon crosshair settings. Angles are degrees.
WEAPON_CROSSHAIR_PRESETS: Dict[str, Dict[str, Any]] = {
    "sniper": dict(base_angle=0.0, style="sniper", bloom_per_shot=1.6, max_bloom=2.4,
                   recovery_speed=3.2, recovery_delay=0.08, movement_spread=0.0, jump_spread=0.8),
    "pistol": dict(base_angle=0.45, style="plus", bloom_per_shot=1.6, max_bloom=3.4,
                   recovery_speed=4, recovery_delay=0.1, movement_spread=0.45, jump_spread=0.9,
                   look={"arm_length": 11.0}),
    "rifle": dict(base_angle=1.15, style="cross", bloom_per_shot=0.45, max_bloom=2.8,
                  recovery_speed=3.5, recovery_delay=0.1, movement_spread=0.7, jump_spread=1.3),
    "shotgun": dict(base_angle=4.0, style="brackets", bloom_per_shot=1.6, max_bloom=3.5,
                    recovery_speed=3, recovery_delay=0.1, movement_spread=1.0, jump_spread=1.6),
    "rocket": dict(base_angle=1.7, style="target", bloom_per_shot=1.2, max_bloom=3.0,
                   recovery_speed=3, recovery_delay=0.1, movement_spread=0.6, jump_spread=1.2),
}


def _jsonable_look(look: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in dict(look or {}).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, (tuple, list)):
            out[key] = [float(v) for v in value]
        # Surfaces and callbacks are runtime-only.
    return out


def _settings_to_dict(settings: "CrosshairSettings", go_id=None, comp_idx=0) -> Dict[str, Any]:
    style = settings.style
    if not isinstance(style, str):
        style = getattr(style, "name", None) or "cross"
    return {
        "base_angle": float(settings.base_angle),
        "style": style,
        "bloom_per_shot": float(settings.bloom_per_shot),
        "max_bloom": float(settings.max_bloom),
        "recovery_speed": float(settings.recovery_speed),
        "recovery_delay": float(settings.recovery_delay),
        "movement_spread": float(settings.movement_spread),
        "jump_spread": float(settings.jump_spread),
        "drive_spread": bool(settings.drive_spread),
        "look": _jsonable_look(settings.look),
    }


def _settings_from_dict(state: Dict[str, Any], go_registry=None) -> "CrosshairSettings":
    settings = CrosshairSettings()
    for key in _SETTING_KEYS:
        if key in state and state[key] is not None:
            setattr(settings, key, state[key])
    look = dict(state.get("look") or {})
    for key in ("color", "outline_color"):
        if key in look and isinstance(look[key], list):
            look[key] = tuple(look[key])
    settings.look = look
    return settings


def _crosshair_to_dict(ch: "Crosshair", go_id=None, comp_idx=0) -> Dict[str, Any]:
    return {
        "enabled": bool(ch.enabled),
        "visible": bool(ch.visible),
        "follow_weapon": bool(ch.follow_weapon),
        "offset": [float(ch.offset_x), float(ch.offset_y)],
        "fov": ch.fov,
        "recovery_mode": ch.recovery_mode,
        "movement_enabled": bool(ch.movement_enabled),
        "jump_enabled": bool(ch.jump_enabled),
        "tint_hostile": bool(ch.tint_hostile),
        "angle_scale": float(ch.angle_scale),
        "pixel_gap": float(ch.pixel_gap),
        "settings": _settings_to_dict(ch._settings),
        "overrides": _jsonable_look(ch._overrides),
    }


def _crosshair_from_dict(state: Dict[str, Any], go_registry=None) -> "Crosshair":
    ch = Crosshair()
    ch.enabled = bool(state.get("enabled", True))
    ch.visible = bool(state.get("visible", True))
    ch.follow_weapon = bool(state.get("follow_weapon", True))
    off = state.get("offset") or (0.0, 0.0)
    ch.offset_x, ch.offset_y = float(off[0]), float(off[1])
    ch.fov = state.get("fov")
    ch.recovery_mode = state.get("recovery_mode", ch.recovery_mode)
    ch.movement_enabled = bool(state.get("movement_enabled", True))
    ch.jump_enabled = bool(state.get("jump_enabled", True))
    ch.tint_hostile = bool(state.get("tint_hostile", True))
    ch.angle_scale = float(state.get("angle_scale", 1.0))
    ch.pixel_gap = float(state.get("pixel_gap", 0.0))
    ch._settings = _settings_from_dict(state.get("settings") or {})
    overrides = dict(state.get("overrides") or {})
    for key in ("color", "outline_color"):
        if key in overrides and isinstance(overrides[key], list):
            overrides[key] = tuple(overrides[key])
    ch._overrides = overrides
    return ch


def crosshair_preset(weapon_name: str) -> CrosshairSettings:
    """Return a fresh CrosshairSettings for a weapon preset name."""
    key = str(weapon_name).lower()
    data = WEAPON_CROSSHAIR_PRESETS.get(key)
    if data is None:
        data = WEAPON_CROSSHAIR_PRESETS["rifle"]
    settings = CrosshairSettings(**data)
    settings.look = dict(settings.look)
    return settings


def angle_to_pixels(angle_deg: float, height: float, fov_deg: float = 60.0) -> float:
    """Screen-space pixels for a vertical half-angle of angle_deg degrees."""
    fov = max(1.0, min(170.0, float(fov_deg)))
    ang = max(-80.0, min(80.0, float(angle_deg)))
    return math.tan(math.radians(ang)) / math.tan(math.radians(fov) * 0.5) * (float(height) * 0.5)


_SETTING_KEYS = (
    "base_angle", "style", "bloom_per_shot", "max_bloom", "recovery_speed",
    "recovery_delay", "movement_spread", "jump_spread", "drive_spread",
)
_STYLE_KEYS = (
    "color", "outline_color", "center_sprite", "center_size", "arm_style",
    "arm_length", "thickness", "gap", "alpha", "outline",
)
_ALIASES = {
    "base_max_angle": "base_angle",
    "sprite": "center_sprite",
    "size": "center_size",
    "bloom": "bloom_per_shot",
    "recovery": "recovery_speed",
}
_HOSTILE = (1.0, 0.28, 0.22, 1.0)
_CORNERS = ((-1, -1), (1, -1), (-1, 1), (1, 1))


class Crosshair:
    """A reusable weapon crosshair.

    Works attached to a Shooter or Weapon, or standalone.

    The visual gap follows angle, which is base_angle plus bloom
    from firing plus optional movement / jump spread. After a shot the
    angle grows, then recovers back to base_angle.

    Customization
    -------------
    - base_angle: resting spread in degrees
    - style / center_sprite: the sprite in the middle
    - color, outline_color, center_size, arm_style, thickness, gap, arm_length
    - bloom_per_shot, max_bloom, recovery_speed, recovery_delay
    - movement_spread, jump_spread
    - drive_spread: let the visual angle drive the weapon's bullet spread
    - show() / hide()
    - draw_callback or a custom CrosshairStyle
    """

    def __init__(
        self,
        base_angle: Optional[float] = None,
        style: Any = None,
        *,
        weapon: Any = None,
        shooter: Any = None,
        bloom_per_shot: Optional[float] = None,
        max_bloom: Optional[float] = None,
        recovery_speed: Optional[float] = None,
        recovery_delay: Optional[float] = None,
        movement_spread: Optional[float] = None,
        jump_spread: Optional[float] = None,
        drive_spread: Optional[bool] = None,
        color: Any = None,
        outline_color: Any = None,
        center_sprite: Any = _UNSET,
        center_size: Optional[float] = None,
        size: Optional[float] = None,
        arm_style: Optional[str] = None,
        arm_length: Optional[float] = None,
        thickness: Optional[float] = None,
        gap: Optional[float] = None,
        alpha: Optional[float] = None,
        outline: Optional[float] = None,
        visible: bool = True,
        enabled: bool = True,
        follow_weapon: bool = True,
        draw_callback: Optional[DrawCallback] = None,
        offset: Tuple[float, float] = (0.0, 0.0),
        fov: Optional[float] = None,
        base_max_angle: Optional[float] = None,
        **extra,
    ):
        if base_angle is None and base_max_angle is not None:
            base_angle = base_max_angle
        if center_size is None and size is not None:
            center_size = size
        self._weapon = None
        self._shooter = None
        self._settings = CrosshairSettings()
        self._overrides: Dict[str, Any] = {}
        self.follow_weapon = bool(follow_weapon)
        self.enabled = bool(enabled)
        self.visible = bool(visible)
        self.draw_callback = draw_callback
        self.offset_x = float(offset[0])
        self.offset_y = float(offset[1])
        self.fov = None if fov is None else float(fov)
        self.recovery_mode = "linear"
        self.movement_enabled = True
        self.jump_enabled = True
        self.tint_hostile = True
        self.angle_scale = 1.0
        self.pixel_gap = 0.0
        self._bloom = 0.0
        self._move_extra = 0.0
        self._delay = 0.0
        self._bound_weapon = None
        self._manual_move = 0.0
        self._manual_air = False
        self._manual_motion = False
        self._hostile = False
        self._owner_object = None
        self._frame_color = None
        self._prepared = None
        self._prepared_key = None
        self._angle = 0.0

        if weapon is not None or shooter is not None:
            self.attach(shooter if shooter is not None else weapon)
        self.configure(
            base_angle=base_angle,
            style=style,
            bloom_per_shot=bloom_per_shot,
            max_bloom=max_bloom,
            recovery_speed=recovery_speed,
            recovery_delay=recovery_delay,
            movement_spread=movement_spread,
            jump_spread=jump_spread,
            drive_spread=drive_spread,
            color=color,
            outline_color=outline_color,
            center_sprite=center_sprite,
            center_size=center_size,
            arm_style=arm_style,
            arm_length=arm_length,
            thickness=thickness,
            gap=gap,
            alpha=alpha,
            outline=outline,
            **extra,
        )
        self._angle = self.angle

    # -- attachment ---------------------------------------------------------

    def attach(self, target: Any) -> "Crosshair":
        """Bind this crosshair to a Shooter, a Weapon, or a GameObject."""
        self.detach()
        if target is None:
            return self
        if hasattr(target, "current") and hasattr(target, "weapons"):
            self._shooter = target
            self._owner_object = getattr(target, "game_object", None)
            target._crosshair = self
        elif hasattr(target, "crosshair_settings") and hasattr(target, "fire"):
            self._weapon = target
            self._owner_object = getattr(target, "game_object", None)
            listeners = getattr(target, "_crosshair_listeners", None)
            if listeners is None:
                target._crosshair_listeners = []
                listeners = target._crosshair_listeners
            if self not in listeners:
                listeners.append(self)
            target._crosshair = self
        elif hasattr(target, "get_component"):
            from engine.d3.weapon import Shooter, Weapon
            shooter = target.get_component(Shooter)
            if shooter is not None:
                return self.attach(shooter)
            weapon = target.get_component(Weapon)
            if weapon is not None:
                return self.attach(weapon)
            self._owner_object = target
        else:
            raise TypeError("Crosshair.attach expects a Shooter, Weapon, or GameObject")
        self._bind_current_weapon(reset=True)
        return self

    def detach(self) -> None:
        """Stop following a Shooter or Weapon. Settings stay as they are."""
        if self._weapon is not None:
            listeners = getattr(self._weapon, "_crosshair_listeners", None)
            if listeners and self in listeners:
                listeners.remove(self)
            if getattr(self._weapon, "_crosshair", None) is self:
                self._weapon._crosshair = None
        if self._shooter is not None and getattr(self._shooter, "_crosshair", None) is self:
            self._shooter._crosshair = None
        self._weapon = None
        self._shooter = None
        self._owner_object = None
        self._bound_weapon = None

    def _current_weapon(self) -> Any:
        if self._shooter is not None:
            return self._shooter.current
        return self._weapon

    def _bind_current_weapon(self, reset: bool = False) -> None:
        weapon = self._current_weapon()
        if weapon is self._bound_weapon and not reset:
            return
        self._bound_weapon = weapon
        self._bloom = 0.0
        self._delay = 0.0

    def _active_settings(self) -> CrosshairSettings:
        if self.follow_weapon:
            weapon = self._current_weapon()
            settings = getattr(weapon, "crosshair_settings", None) if weapon is not None else None
            if settings is not None:
                return settings
        return self._settings

    def configure(self, **kwargs) -> "Crosshair":
        """Set any crosshair option. Unknown names raise TypeError."""
        for raw_key, value in kwargs.items():
            key = _ALIASES.get(raw_key, raw_key)
            if value is _UNSET:
                continue
            if value is None and key != "center_sprite":
                continue
            if key in _SETTING_KEYS or key in _STYLE_KEYS:
                setattr(self, key, value)
            elif key in ("visible", "enabled", "follow_weapon", "draw_callback", "fov",
                         "recovery_mode", "movement_enabled", "jump_enabled", "tint_hostile",
                         "angle_scale", "pixel_gap"):
                setattr(self, key, value)
            elif key == "offset":
                self.offset_x = float(value[0])
                self.offset_y = float(value[1])
            else:
                opts = sorted(set(_SETTING_KEYS) | set(_STYLE_KEYS) | {"visible", "enabled", "follow_weapon", "draw_callback", "fov", "offset"})
                raise TypeError(f"Unknown crosshair option '{raw_key}'." + _err.hint(raw_key, opts))
        return self

    # -- settings -----------------------------------------------------------

    @property
    def base_angle(self) -> float:
        """Resting spread of the crosshair, in degrees."""
        return float(self._active_settings().base_angle)

    @base_angle.setter
    def base_angle(self, value: float) -> None:
        self._active_settings().base_angle = max(0.0, float(value))

    @property
    def base_max_angle(self) -> float:
        return self.base_angle

    @base_max_angle.setter
    def base_max_angle(self, value: float) -> None:
        self.base_angle = value

    @property
    def bloom_per_shot(self) -> float:
        return float(self._active_settings().bloom_per_shot)

    @bloom_per_shot.setter
    def bloom_per_shot(self, value: float) -> None:
        self._active_settings().bloom_per_shot = max(0.0, float(value))

    @property
    def max_bloom(self) -> float:
        return float(self._active_settings().max_bloom)

    @max_bloom.setter
    def max_bloom(self, value: float) -> None:
        self._active_settings().max_bloom = max(0.0, float(value))

    @property
    def recovery_speed(self) -> float:
        """Degrees per second the bloom shrinks back toward base_angle."""
        return float(self._active_settings().recovery_speed)

    @recovery_speed.setter
    def recovery_speed(self, value: float) -> None:
        self._active_settings().recovery_speed = max(0.0, float(value))

    @property
    def recovery_delay(self) -> float:
        return float(self._active_settings().recovery_delay)

    @recovery_delay.setter
    def recovery_delay(self, value: float) -> None:
        self._active_settings().recovery_delay = max(0.0, float(value))

    @property
    def movement_spread(self) -> float:
        return float(self._active_settings().movement_spread)

    @movement_spread.setter
    def movement_spread(self, value: float) -> None:
        self._active_settings().movement_spread = max(0.0, float(value))

    @property
    def jump_spread(self) -> float:
        return float(self._active_settings().jump_spread)

    @jump_spread.setter
    def jump_spread(self, value: Any) -> None:
        self._active_settings().jump_spread = max(0.0, float(value))

    @property
    def drive_spread(self) -> bool:
        """When True, the visual angle is the weapon's bullet spread."""
        return bool(self._active_settings().drive_spread)

    @drive_spread.setter
    def drive_spread(self, value: bool) -> None:
        self._active_settings().drive_spread = bool(value)

    @property
    def style(self) -> CrosshairStyle:
        return _resolve_style(self._active_settings().style)

    @style.setter
    def style(self, value: Any) -> None:
        style = _resolve_style(value)
        settings = self._active_settings()
        if isinstance(value, str) and value.lower() in _STYLES:
            settings.style = style.name
        else:
            settings.style = style
        # Look overrides set by the developer (color, size, arms, ...) stay.
        self._prepared = None

    def _style_value(self, key: str) -> Any:
        overrides = self._overrides
        if key in overrides:
            return overrides[key]
        look = getattr(self._active_settings(), "look", None)
        if look and key in look:
            return look[key]
        return getattr(self.style, key)

    def _set_override(self, key: str, value: Any) -> None:
        if value is None and key != "sprite":
            self._overrides.pop(key, None)
        else:
            self._overrides[key] = value
        self._prepared = None

    @property
    def center_sprite(self) -> Any:
        return self._style_value("sprite")

    @center_sprite.setter
    def center_sprite(self, value: Any) -> None:
        if isinstance(value, str) and value.lower() in _STYLES:
            value = _STYLES[value.lower()].sprite
        self._set_override("sprite", value)

    def reset_look(self) -> "Crosshair":
        """Drop this crosshair's look overrides so the style shows as designed."""
        self._overrides.clear()
        self._prepared = None
        return self

    @property
    def color(self) -> Any:
        return self._style_value("color")

    @color.setter
    def color(self, value: Any) -> None:
        self._set_override("color", None if value is None else _color(value))

    @property
    def outline_color(self) -> Any:
        return self._style_value("outline_color")

    @outline_color.setter
    def outline_color(self, value: Any) -> None:
        self._set_override("outline_color", None if value is None else _color(value))

    @property
    def center_size(self) -> float:
        return float(self._style_value("center_size"))

    @center_size.setter
    def center_size(self, value: Any) -> None:
        self._set_override("center_size", None if value is None else max(0.0, float(value)))

    @property
    def size(self) -> float:
        return self.center_size

    @size.setter
    def size(self, value: Any) -> None:
        self.center_size = value

    @property
    def arm_style(self) -> str:
        return str(self._style_value("arm_style"))

    @arm_style.setter
    def arm_style(self, value: Any) -> None:
        if value is None:
            self._set_override("arm_style", None)
            return
        arm = str(value).lower()
        if arm not in ARM_STYLES:
            raise ValueError(f"Unknown arm_style '{value}'.{_err.did_you_mean(value, ARM_STYLES)} Use: {list(ARM_STYLES)}")
        self._set_override("arm_style", arm)

    @property
    def arm_length(self) -> float:
        return float(self._style_value("arm_length"))

    @arm_length.setter
    def arm_length(self, value: Any) -> None:
        self._set_override("arm_length", None if value is None else max(0.0, float(value)))

    @property
    def thickness(self) -> float:
        return float(self._style_value("thickness"))

    @thickness.setter
    def thickness(self, value: Any) -> None:
        self._set_override("thickness", None if value is None else max(1.0, float(value)))

    @property
    def gap(self) -> float:
        return float(self._style_value("gap"))

    @gap.setter
    def gap(self, value: Any) -> None:
        self._set_override("gap", None if value is None else float(value))

    @property
    def alpha(self) -> float:
        return float(self._style_value("alpha"))

    @alpha.setter
    def alpha(self, value: Any) -> None:
        self._set_override("alpha", None if value is None else max(0.0, min(1.0, float(value))))

    @property
    def outline(self) -> float:
        return float(self._style_value("outline"))

    @outline.setter
    def outline(self, value: Any) -> None:
        self._set_override("outline", None if value is None else max(0.0, float(value)))

    # -- state --------------------------------------------------------------

    @property
    def bloom(self) -> float:
        """Current extra angle from recent shots, in degrees."""
        return self._bloom

    @property
    def angle(self) -> float:
        """Current visual spread in degrees: base + bloom + movement."""
        return self.base_angle + self._bloom + self._move_extra

    @property
    def spread(self) -> float:
        """Alias of angle."""
        return self.angle

    @property
    def active(self) -> bool:
        """True when this crosshair replaces the old fixed HUD crosshair."""
        return bool(self.enabled)

    def show(self) -> "Crosshair":
        self.visible = True
        self.enabled = True
        return self

    def hide(self) -> "Crosshair":
        self.visible = False
        return self

    def on_fire(self, amount: Optional[float] = None) -> None:
        """Grow the crosshair after a shot."""
        self._sync_weapon()
        add = self.bloom_per_shot if amount is None else max(0.0, float(amount))
        cap = self.max_bloom
        bloom = self._bloom + add
        self._bloom = cap if bloom > cap else bloom
        self._delay = self.recovery_delay
        self._angle = self.angle

    def reset(self) -> None:
        """Drop bloom so the crosshair is back at its base angle."""
        self._bloom = 0.0
        self._delay = 0.0
        self._move_extra = 0.0
        self._angle = self.base_angle

    def set_motion(self, move_amount: float = 0.0, airborne: bool = False) -> None:
        """Manually describe movement for a standalone crosshair.

        move_amount is 0 when standing and 1 at full walking speed.
        """
        self._manual_motion = True
        self._manual_move = max(0.0, float(move_amount))
        self._manual_air = bool(airborne)

    def _sync_weapon(self) -> None:
        weapon = self._current_weapon()
        if weapon is not self._bound_weapon:
            self._bound_weapon = weapon
            self._bloom = 0.0
            self._delay = 0.0

    def _motion_target(self) -> float:
        settings = self._active_settings()
        move_amount = 0.0
        airborne = False
        if self._manual_motion:
            move_amount = self._manual_move
            airborne = self._manual_air
        else:
            go = self._owner_object
            if go is None:
                weapon = self._current_weapon()
                go = getattr(weapon, "game_object", None) if weapon is not None else None
            if go is not None:
                from engine.d3.physics.character import CharacterController3D
                from engine.d3.physics.rigidbody import Rigidbody3D
                ctrl = go.get_component(CharacterController3D)
                if ctrl is not None:
                    rb = go.get_component(Rigidbody3D)
                    if rb is not None:
                        vel = rb.velocity
                        if hasattr(vel, "x"):
                            vx = float(vel.x)
                            vz = float(vel.z)
                        else:
                            vx = float(vel[0])
                            vz = float(vel[2])
                        speed = math.sqrt(vx * vx + vz * vz)
                        walk = max(0.1, float(getattr(ctrl, "walk_speed", 10.0) or 10.0))
                        move_amount = speed / walk
                        if move_amount > 1.5:
                            move_amount = 1.5
                    airborne = not bool(getattr(ctrl, "is_grounded", True))
        extra = 0.0
        if self.movement_enabled:
            extra += float(settings.movement_spread) * move_amount
        if self.jump_enabled and airborne:
            extra += float(settings.jump_spread)
        return extra

    def update(self, dt: Optional[float] = None) -> None:
        """Advance bloom recovery and movement spread."""
        if dt is None:
            dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
        dt = float(dt)
        if dt < 0.0:
            dt = 0.0
        self._sync_weapon()
        bloom_dt = dt
        if self._delay > 0.0:
            if dt <= self._delay:
                self._delay -= dt
                bloom_dt = 0.0
            else:
                bloom_dt = dt - self._delay
                self._delay = 0.0
        if self._bloom > 0.0 and bloom_dt > 0.0:
            rate = self.recovery_speed
            if self.recovery_mode == "exponential":
                self._bloom *= math.exp(-rate * bloom_dt)
                if self._bloom < 1e-3:
                    self._bloom = 0.0
            else:
                self._bloom -= rate * bloom_dt
                if self._bloom < 0.0:
                    self._bloom = 0.0
        self._ease_motion(dt)
        self._angle = self.angle

    def _ease_motion(self, dt: float) -> None:
        target = self._motion_target()
        if dt <= 0.0:
            return
        k = 1.0 - math.exp(-10.0 * dt)
        self._move_extra += (target - self._move_extra) * k
        if abs(self._move_extra - target) < 1e-4:
            self._move_extra = target

    # -- drawing ------------------------------------------------------------

    def _fov(self, window) -> float:
        if self.fov is not None:
            return float(self.fov)
        scene = getattr(window, "_current_scene", None)
        cam = getattr(scene, "camera", None) if scene is not None else None
        fov = getattr(cam, "fov", None)
        try:
            return float(fov) if fov is not None else 70.0
        except (TypeError, ValueError):
            return 70.0

    def gap_pixels(self, window=None) -> float:
        """Distance in pixels from the center to the inner end of the arms."""
        h = float(getattr(window, "height", 720) or 720)
        fov = self._fov(window)
        scale = float(self.angle_scale)
        offsets = self.gap + self.pixel_gap
        ang = self.angle * scale
        gap = angle_to_pixels(ang, h, fov) + offsets
        # Keep the arms outside the center sprite so they do not cover it.
        # When the resting angle is already inside that clearance, bloom and
        # movement are added on top of the resting gap. Otherwise a small
        # base angle, like the pistol's, would hide the expansion.
        if self.center_sprite is not None and self.center_size > 0:
            clearance = self.center_size * 0.5 + 2.0 + offsets
            base = self.base_angle * scale
            base_gap = angle_to_pixels(base, h, fov) + offsets
            if base_gap < clearance:
                extra = angle_to_pixels(ang, h, fov) - angle_to_pixels(base, h, fov)
                gap = clearance + max(0.0, extra)
            else:
                gap = max(gap, clearance)
        return max(0.0, gap)

    def _sprite_surface(self):
        sprite = self.center_sprite
        if sprite is None:
            return None
        color = self._frame_color if self._frame_color is not None else self.color
        size = self.center_size
        alpha = self.alpha
        key = (sprite if isinstance(sprite, str) else id(sprite), size, color, alpha)
        if self._prepared is not None and self._prepared_key == key:
            return self._prepared
        try:
            surf = load_crosshair_sprite(sprite, size, color, alpha)
        except Exception:
            surf = None
        self._prepared = surf
        self._prepared_key = key
        return surf

    def draw_default(self, window=None, x: Optional[float] = None, y: Optional[float] = None) -> None:
        """Draw the built-in crosshair, ignoring any custom draw callback."""
        if window is None:
            from engine.drawing import get_window
            window = get_window()
        if window is None or not self.enabled or not self.visible:
            return
        self._sync_weapon()
        self._draw_default(window, x, y)

    def draw(self, window=None, x: Optional[float] = None, y: Optional[float] = None) -> None:
        """Draw the crosshair on window's HUD."""
        if window is None:
            from engine.drawing import get_window
            window = get_window()
        if window is None or not self.enabled or not self.visible:
            return
        self._sync_weapon()
        cb = self.draw_callback
        if cb is not None:
            cb(self, window)
            return
        style = self.style
        if style.custom_draw is not None:
            style.custom_draw(self, window)
            return
        self._draw_default(window, x, y)

    def _draw_default(self, window, x: Optional[float], y: Optional[float]) -> None:
        mark = getattr(window, "_mark_2d", None)
        if mark is not None:
            mark()
        w = int(getattr(window, "width", 800))
        h = int(getattr(window, "height", 600))
        cx = (w * 0.5 if x is None else float(x)) + self.offset_x
        cy = (h * 0.5 if y is None else float(y)) + self.offset_y
        style = self.style
        color = self.color
        if self._hostile and self.tint_hostile:
            color = (1.0, 0.28, 0.22, color[3] if len(color) > 3 else 1.0)
            self._frame_color = color
        else:
            self._frame_color = None
        alpha = self.alpha
        col = (color[0], color[1], color[2], (color[3] if len(color) > 3 else 1.0) * alpha)
        out = self.outline_color
        ocol = (out[0], out[1], out[2], (out[3] if len(out) > 3 else 1.0) * alpha)
        arm = self.arm_style
        angle = self.angle
        gap = self.gap_pixels(window)
        length = self.arm_length
        thick = max(1.0, self.thickness)
        outline = self.outline
        icx = int(round(cx))
        icy = int(round(cy))

        show_arms = arm != "none" and length > 0.0
        hide_closed = self._style_value("hide_arms_when_closed")
        if show_arms and hide_closed and angle <= 0.05 and self.gap <= 0.0:
            show_arms = False
        if show_arms:
            g = int(round(gap))
            ln = int(round(length))
            t = max(1, int(round(thick)))
            o = int(round(outline))
            if arm == "cross" or arm == "t":
                self._arms_cross(window, icx, icy, g, ln, t, o, col, ocol, arm == "t")
            elif arm == "x":
                self._arms_x(window, icx, icy, g, ln, t, o, col, ocol)
            elif arm == "circle":
                self._arms_circle(window, icx, icy, g, t, o, col, ocol)
            elif arm == "brackets":
                self._arms_brackets(window, icx, icy, g, ln, t, o, col, ocol)

        sprite = self._sprite_surface()
        if sprite is not None:
            sw = sprite.get_width()
            sh = sprite.get_height()
            window.draw_image(sprite, icx - sw // 2, icy - sh // 2, 1.0, 1.0)
        self._frame_color = None

    def _arms_cross(self, window, cx, cy, g, ln, t, o, col, ocol, tee: bool) -> None:
        half = t // 2
        rect = window.draw_rectangle
        left = cx - g - ln
        right = cx + g
        top = cy - g - ln
        bottom = cy + g
        if o > 0:
            rect(left - o, cy - half - o, ln + 2 * o, t + 2 * o, ocol)
            rect(right - o, cy - half - o, ln + 2 * o, t + 2 * o, ocol)
            if not tee:
                rect(cx - half - o, top - o, t + 2 * o, ln + 2 * o, ocol)
            rect(cx - half - o, bottom - o, t + 2 * o, ln + 2 * o, ocol)
        rect(left, cy - half, ln, t, col)
        rect(right, cy - half, ln, t, col)
        if not tee:
            rect(cx - half, top, t, ln, col)
        rect(cx - half, bottom, t, ln, col)

    def _arms_x(self, window, cx, cy, g, ln, t, o, col, ocol) -> None:
        d0 = int(round(g * 0.7071))
        d1 = int(round((g + ln) * 0.7071))
        line = window.draw_line
        if o > 0:
            wt = t + 2 * o
            line((cx - d1, cy - d1), (cx - d0, cy - d0), ocol, wt, False)
            line((cx + d0, cy + d0), (cx + d1, cy + d1), ocol, wt, False)
            line((cx + d0, cy - d0), (cx + d1, cy - d1), ocol, wt, False)
            line((cx - d1, cy + d1), (cx - d0, cy + d0), ocol, wt, False)
        line((cx - d1, cy - d1), (cx - d0, cy - d0), col, t, False)
        line((cx + d0, cy + d0), (cx + d1, cy + d1), col, t, False)
        line((cx + d0, cy - d0), (cx + d1, cy - d1), col, t, False)
        line((cx - d1, cy + d1), (cx - d0, cy + d0), col, t, False)

    def _arms_circle(self, window, cx, cy, g, t, o, col, ocol) -> None:
        radius = max(2, g)
        if o > 0:
            window.draw_circle(cx, cy, radius + o, ocol, t + 2 * o, True)
        window.draw_circle(cx, cy, radius, col, t, True)

    def _arms_brackets(self, window, cx, cy, g, ln, t, o, col, ocol) -> None:
        rect = window.draw_rectangle
        s = max(3, g)
        b = max(3, ln)
        half = t // 2
        for sx, sy in _CORNERS:
            hx = cx + sx * s
            hy = cy + sy * s
            x0 = hx - b if sx > 0 else hx
            y0 = hy - half
            x1 = hx - half
            y1 = hy - b if sy > 0 else hy
            if o > 0:
                rect(x0 - o, y0 - o, b + 2 * o, t + 2 * o, ocol)
                rect(x1 - o, y1 - o, t + 2 * o, b + 2 * o, ocol)
            rect(x0, y0, b, t, col)
            rect(x1, y1, t, b, col)

    def set_hostile(self, hostile: bool) -> None:
        self._hostile = bool(hostile)


def weapon_crosshair_settings(weapon) -> CrosshairSettings:
    """Return the per-weapon settings stored on weapon."""
    settings = getattr(weapon, "crosshair_settings", None)
    if settings is None:
        settings = crosshair_preset(str(getattr(weapon, "display_name", "rifle")))
        weapon.crosshair_settings = settings
    return settings
