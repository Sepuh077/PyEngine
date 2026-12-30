"""Hitscan / projectile weapons for first-person shooters.

Typical setup::

    player = create_shooter(position=(0, 1.2, 0))
    player.get_component(Shooter)  # fire / reload / switch
    player.get_component(Health)

Or piece it together: ``Health`` + one or more ``Weapon`` + ``Shooter``
on the same GameObject as ``CharacterController3D``.
"""
from __future__ import annotations
from engine import errors as _err

import math
import random
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from engine.component import Component, InspectorField, Script, Time
from engine.component_registry import register_component
from engine.events import listening as _listening, emit_from as _emit
from engine.d3.health import Health
from engine.d3.physics.character import (
    CharacterController3D,
    collect_scene_colliders,
    create_character,
    raycast_closest_colliders,
)
from engine.d3.physics.collider import Collider3D
from engine.d3.physics.raycast import RaycastHit
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.crosshair import Crosshair, crosshair_preset
from engine.types import Vector3


class FireMode:
    HITSCAN = "hitscan"
    PROJECTILE = "projectile"


def _as3(v) -> np.ndarray:
    if isinstance(v, np.ndarray):
        return np.asarray(v, dtype=np.float64).reshape(3)
    if hasattr(v, "to_numpy"):
        return np.asarray(v.to_numpy(), dtype=np.float64).reshape(3)
    if hasattr(v, "x"):
        return np.array(
            [float(v.x), float(v.y), float(getattr(v, "z", 0.0))],
            dtype=np.float64,
        )
    return np.asarray(v, dtype=np.float64).reshape(3)


def _norm(v: np.ndarray) -> np.ndarray:
    mag = float(np.linalg.norm(v))
    if mag < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return v / mag


def apply_spread(direction, degrees: float, rng: Optional[random.Random] = None) -> np.ndarray:
    """Unit vector inside a cone of *degrees* around *direction*."""
    d = _norm(_as3(direction))
    deg = float(degrees)
    if deg <= 1e-8:
        return d
    rng = rng or random
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(d[1])) > 0.94:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(d, up)
    rlen = float(np.linalg.norm(right))
    if rlen < 1e-8:
        return d
    right = right / rlen
    up = np.cross(right, d)
    angle = math.radians(deg) * math.sqrt(rng.random())
    theta = 2.0 * math.pi * rng.random()
    return _norm(
        d * math.cos(angle)
        + (right * math.cos(theta) + up * math.sin(theta)) * math.sin(angle)
    )


def hitscan(
    origin,
    direction,
    scene,
    *,
    max_distance: float = 80.0,
    ignore=None,
    spread: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Optional[RaycastHit]:
    """Closest collider hit along a (optionally spread) ray."""
    if scene is None:
        return None
    origin = _as3(origin)
    direction = apply_spread(direction, spread, rng=rng)
    ignore = list(ignore or ())
    get_bvh = getattr(scene, "get_collider_bvh", None)
    if get_bvh is not None:
        return get_bvh().raycast_closest(
            origin, direction, max_distance=float(max_distance),
            ignore=ignore, include_ignore_mode=False,
        )
    colliders = collect_scene_colliders(scene, ignore=ignore)
    return raycast_closest_colliders(
        origin, direction, colliders, max_distance=float(max_distance), ignore=ignore,
    )


def apply_hit(
    hit: RaycastHit,
    damage: float,
    *,
    impulse: float = 0.0,
    direction=None,
    source: Any = None,
) -> float:
    """Damage + optional rigidbody kick at *hit*. Returns damage applied."""
    if hit is None:
        return 0.0
    go = getattr(hit.collider, "game_object", None)
    if go is None:
        return 0.0
    dealt = 0.0
    health = go.get_component(Health)
    if health is not None:
        dealt = health.apply_damage(float(damage), hit=hit, source=source)
    if float(impulse) > 0.0:
        rb = go.get_component(Rigidbody3D)
        if rb is not None and not rb.is_static and not rb.is_kinematic:
            n = _as3(direction) if direction is not None else _as3(hit.normal)
            n = _norm(n)
            # Prefer the shot direction so crates fly away from the shooter.
            rb.add_force((
                float(n[0]) * float(impulse),
                float(n[1]) * float(impulse) + 0.15 * float(impulse),
                float(n[2]) * float(impulse),
            ))
    if _listening and ("hit" in _listening or "*" in _listening):
        from engine.d3 import health as _health_mod
        _emit(go, "hit", target=go, hit=hit, point=hit.point, normal=hit.normal,
              damage=dealt, source=source, health=health,
              projectile=_health_mod._active_projectile)
    return dealt


def apply_explosion(
    center,
    radius: float,
    damage: float,
    scene,
    *,
    impulse: float = 0.0,
    source: Any = None,
    ignore=None,
) -> float:
    """Falloff damage in a sphere. Returns total damage applied."""
    if scene is None or float(radius) <= 1e-6:
        return 0.0
    c = _as3(center)
    r = float(radius)
    skip = set(ignore or ())
    total = 0.0
    for obj in list(getattr(scene, "objects", ()) or ()):
        if obj in skip:
            continue
        health = obj.get_component(Health)
        if health is None or not health.is_alive:
            continue
        pos = _as3(obj.transform.position)
        delta = pos - c
        dist = float(np.linalg.norm(delta))
        if dist > r:
            continue
        falloff = 1.0 - dist / r
        total += health.apply_damage(float(damage) * falloff, source=source)
        if float(impulse) > 0.0:
            rb = obj.get_component(Rigidbody3D)
            if rb is not None and not rb.is_static and not rb.is_kinematic:
                n = _norm(delta) if dist > 1e-6 else np.array([0.0, 1.0, 0.0])
                kick = float(impulse) * falloff
                rb.add_force((float(n[0]) * kick, float(n[1]) * kick + 0.4 * kick, float(n[2]) * kick))
    if _listening and ("explosion" in _listening or "*" in _listening):
        _emit(source, "explosion", scene=scene, center=c, radius=r, damage=total, source=source)
    return total


# Legacy observers (weapon, source, result). Prefer the "fire" event in engine.events.
_fire_observers: list = []


@dataclass
class FireResult:
    fired: bool = False
    hits: List[RaycastHit] = field(default_factory=list)
    damage: float = 0.0
    recoil_pitch: float = 0.0
    recoil_yaw: float = 0.0
    projectile: Any = None


@register_component
class Weapon(Component):
    """One gun. Put several on a GameObject and let :class:`Shooter` switch."""

    display_name = InspectorField(str, default="Rifle")
    fire_mode = InspectorField(str, default=FireMode.HITSCAN)
    automatic = InspectorField(bool, default=True)
    damage = InspectorField(float, default=18.0, min_value=0.0, max_value=1000.0)
    fire_rate = InspectorField(float, default=9.0, min_value=0.1, max_value=30.0)
    magazine_size = InspectorField(int, default=30, min_value=1, max_value=200)
    reserve = InspectorField(int, default=90, min_value=0, max_value=999)
    reload_time = InspectorField(float, default=1.6, min_value=0.1, max_value=8.0)
    spread = InspectorField(float, default=0.7, min_value=0.0, max_value=20.0)
    range = InspectorField(float, default=80.0, min_value=1.0, max_value=400.0)
    impulse = InspectorField(float, default=6.0, min_value=0.0, max_value=80.0)
    recoil_pitch = InspectorField(float, default=0.7, min_value=0.0, max_value=8.0)
    recoil_yaw = InspectorField(float, default=0.18, min_value=0.0, max_value=4.0)
    pellets = InspectorField(int, default=1, min_value=1, max_value=16)
    projectile_speed = InspectorField(float, default=28.0, min_value=1.0, max_value=200.0)
    projectile_life = InspectorField(float, default=3.0, min_value=0.2, max_value=20.0)
    projectile_radius = InspectorField(float, default=0.09, min_value=0.02, max_value=1.0)
    projectile_gravity = InspectorField(bool, default=False)
    explosion_radius = InspectorField(float, default=0.0, min_value=0.0, max_value=20.0)
    muzzle = InspectorField(float, default=0.25, min_value=0.0, max_value=2.0)

    def __init__(self, display_name: str = "Rifle"):
        super().__init__()
        self.display_name = display_name
        self.ammo = int(self.magazine_size)
        self._cooldown = 0.0
        self._reload = 0.0
        self._trigger = False
        self.rng = random.Random()
        self.crosshair_settings = crosshair_preset(display_name)
        self._crosshair = None
        self._crosshair_listeners = []
        self._shot_spread = None

    def _after_deserialize(self) -> None:
        if not isinstance(getattr(self, "rng", None), random.Random):
            self.rng = random.Random()
        if not isinstance(getattr(self, "crosshair_settings", None), type(crosshair_preset("rifle"))):
            self.crosshair_settings = crosshair_preset(getattr(self, "display_name", "rifle"))
        ch = getattr(self, "_crosshair", None)
        if not isinstance(ch, Crosshair):
            self._crosshair = None
        listeners = getattr(self, "_crosshair_listeners", None)
        self._crosshair_listeners = [c for c in (listeners or []) if isinstance(c, Crosshair)]
        self._shot_spread = None

    def set_crosshair(self, base_angle=None, style=None, **kwargs) -> "Weapon":
        """Set this weapon crosshair base angle, style, and bloom options.

        base_angle is the resting crosshair spread in degrees.
        """
        settings = self.crosshair_settings
        from engine.d3.crosshair import _ALIASES, _STYLE_KEYS, _STYLES, _color, ARM_STYLES
        aliases = dict(_ALIASES)
        if base_angle is not None:
            kwargs["base_angle"] = base_angle
        if style is not None:
            kwargs["style"] = style
        for raw_key, value in kwargs.items():
            key = aliases.get(raw_key, raw_key)
            if key in _STYLE_KEYS or key == "hide_arms_when_closed":
                look = settings.look
                field_name = "sprite" if key == "center_sprite" else key
                if value is None and field_name != "sprite":
                    look.pop(field_name, None)
                elif field_name in ("color", "outline_color"):
                    look[field_name] = _color(value)
                elif field_name == "sprite":
                    if isinstance(value, str) and value.lower() in _STYLES:
                        value = _STYLES[value.lower()].sprite
                    look["sprite"] = value
                elif field_name == "arm_style":
                    arm = str(value).lower()
                    if arm not in ARM_STYLES:
                        raise ValueError(f"Unknown arm_style '{value}'.{_err.did_you_mean(value, ARM_STYLES)} Use: {list(ARM_STYLES)}")
                    look["arm_style"] = arm
                elif field_name == "hide_arms_when_closed":
                    look[field_name] = bool(value)
                elif field_name == "alpha":
                    look[field_name] = max(0.0, min(1.0, float(value)))
                elif field_name == "gap":
                    look[field_name] = float(value)
                else:
                    look[field_name] = max(0.0, float(value))
                continue
            if key == "look" or not hasattr(settings, key):
                opts = sorted((set(_STYLE_KEYS) | set(aliases) | {k for k in vars(settings) if k != "look"}))
                raise TypeError(f"Unknown weapon crosshair option '{raw_key}'." + _err.hint(raw_key, opts))
            if key == "style":
                from engine.d3.crosshair import _resolve_style
                resolved = _resolve_style(value)
                value = resolved.name if isinstance(value, str) and resolved.name == value.lower() else resolved
            elif key in ("base_angle", "bloom_per_shot", "max_bloom", "recovery_speed",
                         "recovery_delay", "movement_spread", "jump_spread"):
                value = max(0.0, float(value))
            elif key == "drive_spread":
                value = bool(value)
            setattr(settings, key, value)
        return self

    def _crosshair_spread(self) -> float:
        """Bullet spread in degrees, optionally driven by the active crosshair."""
        spread = float(self.spread)
        ch = self._crosshair
        if ch is None and self.game_object is not None:
            shooter = self.game_object.get_component(Shooter)
            if shooter is not None and shooter.current is self:
                ch = getattr(shooter, "_crosshair", None)
        if ch is not None and getattr(ch, "enabled", False) and getattr(ch, "drive_spread", False):
            return float(ch.angle)
        return spread

    def _notify_crosshair_fire(self) -> None:
        listeners = self._crosshair_listeners
        for ch in listeners:
            ch.on_fire()
        go = self.game_object
        if go is not None:
            shooter = go.get_component(Shooter)
            if shooter is not None and shooter.current is self:
                ch = shooter.crosshair
                if ch is not None and ch not in listeners:
                    ch.on_fire()

    @property
    def is_reloading(self) -> bool:
        return self._reload > 0.0

    @property
    def can_fire(self) -> bool:
        return (
            self._cooldown <= 0.0
            and self._reload <= 0.0
            and int(self.ammo) > 0
        )

    def tick(self, dt: float) -> None:
        listeners = self._crosshair_listeners
        if listeners:
            for ch in listeners:
                ch.update(dt)
        if self._cooldown > 0.0:
            self._cooldown = max(0.0, self._cooldown - float(dt))
        if self._reload > 0.0:
            self._reload = max(0.0, self._reload - float(dt))
            if self._reload <= 0.0:
                self._finish_reload()

    def release_trigger(self) -> None:
        self._trigger = False

    def reload(self) -> bool:
        if self._reload > 0.0:
            return False
        need = int(self.magazine_size) - int(self.ammo)
        if need <= 0 or int(self.reserve) <= 0:
            return False
        duration = float(self.reload_time)
        if _listening and ("before_reload" in _listening or "*" in _listening):
            e = _emit(self, "before_reload", target=self.game_object, weapon=self, duration=duration)
            if e.cancelled:
                return False
            duration = max(1e-3, float(e.duration))
        self._reload = duration
        if _listening and ("reload" in _listening or "*" in _listening):
            _emit(self, "reload", target=self.game_object, weapon=self, duration=duration)
        return True

    def _finish_reload(self) -> None:
        need = int(self.magazine_size) - int(self.ammo)
        take = min(need, int(self.reserve))
        self.ammo = int(self.ammo) + take
        self.reserve = int(self.reserve) - take
        if _listening and ("reload_complete" in _listening or "*" in _listening):
            _emit(self, "reload_complete", target=self.game_object, weapon=self, amount=take)

    def fire(
        self,
        origin,
        direction,
        scene,
        *,
        source: Any = None,
        ignore=None,
        held: bool = False,
    ) -> FireResult:
        """Try to shoot. Semi-auto needs *held=False* between shots."""
        result = FireResult()
        if held and not bool(self.automatic) and self._trigger:
            return result
        if not self.can_fire:
            if int(self.ammo) <= 0 and self._reload <= 0.0:
                self.reload()
            return result
        pre = None
        if _listening and ("before_fire" in _listening or "*" in _listening):
            pre = _emit(self if self.game_object is not None else source, "before_fire", scene=scene,
                        target=self.game_object, weapon=self, source=source,
                        origin=_as3(origin), direction=_norm(_as3(direction)), spread=None)
            if pre.cancelled:
                return result
            origin, direction = pre.origin, pre.direction
        self._trigger = True
        self.ammo = int(self.ammo) - 1
        rate = max(0.05, float(self.fire_rate))
        self._cooldown = 1.0 / rate

        origin = _as3(origin)
        base = _norm(_as3(direction))
        ignore = list(ignore or ())
        yaw_sign = 1.0 if self.rng.random() < 0.5 else -1.0
        result.recoil_pitch = math.radians(float(self.recoil_pitch))
        result.recoil_yaw = math.radians(float(self.recoil_yaw)) * yaw_sign * self.rng.uniform(0.35, 1.0)
        result.fired = True

        spread = self._crosshair_spread()
        if pre is not None and pre.spread is not None:
            spread = float(pre.spread)
        self._shot_spread = spread
        self._notify_crosshair_fire()
        try:
            result = self._fire_resolved(origin, base, scene, source, ignore, spread, result)
        finally:
            self._shot_spread = None
        if _fire_observers:
            for fn in list(_fire_observers):
                if not getattr(fn, "_event_bridge", False):
                    fn(self, source, result)
        if _listening and ("fire" in _listening or "*" in _listening):
            _emit(self if self.game_object is not None else source, "fire", scene=scene,
                  target=self.game_object, weapon=self, source=source, result=result,
                  origin=origin, direction=base)
        return result

    def _fire_resolved(self, origin, base, scene, source, ignore, spread, result) -> FireResult:
        mode = str(self.fire_mode)
        if mode == FireMode.PROJECTILE:
            proj = spawn_projectile(
                scene, origin, base, self, source=source, ignore=ignore,
            )
            result.projectile = proj
            return result

        n_pellets = max(1, int(self.pellets))
        for _ in range(n_pellets):
            hit = hitscan(
                origin, base, scene,
                max_distance=float(self.range),
                ignore=ignore,
                spread=spread,
                rng=self.rng,
            )
            if hit is None:
                continue
            result.hits.append(hit)
            shot_dir = _norm(_as3(hit.point) - origin)
            result.damage += apply_hit(
                hit, float(self.damage),
                impulse=float(self.impulse),
                direction=shot_dir,
                source=source,
            )
            if float(self.explosion_radius) > 0.0:
                result.damage += apply_explosion(
                    hit.point, float(self.explosion_radius), float(self.damage),
                    scene, impulse=float(self.impulse), source=source, ignore=ignore,
                )
        return result

    # -- presets ------------------------------------------------------------

    @classmethod
    def rifle(cls, **kwargs) -> "Weapon":
        w = cls("Rifle")
        w.fire_mode = FireMode.HITSCAN
        w.automatic = True
        w.damage = 18.0
        w.fire_rate = 9.0
        w.magazine_size = 30
        w.ammo = 30
        w.reserve = 90
        w.reload_time = 1.55
        w.spread = 0.55
        w.impulse = 7.0
        w.recoil_pitch = 0.65
        w.recoil_yaw = 0.16
        w.pellets = 1
        w.crosshair_settings = crosshair_preset("rifle")
        _apply_kwargs(w, kwargs)
        return w

    @classmethod
    def shotgun(cls, **kwargs) -> "Weapon":
        w = cls("Shotgun")
        w.fire_mode = FireMode.HITSCAN
        w.automatic = False
        w.damage = 12.0
        w.fire_rate = 1.15
        w.magazine_size = 6
        w.ammo = 6
        w.reserve = 24
        w.reload_time = 2.1
        w.spread = 4.5
        w.range = 28.0
        w.impulse = 10.0
        w.recoil_pitch = 2.4
        w.recoil_yaw = 0.45
        w.pellets = 8
        w.crosshair_settings = crosshair_preset("shotgun")
        _apply_kwargs(w, kwargs)
        return w

    @classmethod
    def pistol(cls, **kwargs) -> "Weapon":
        w = cls.rifle(
            display_name="Pistol", automatic=False, fire_rate=4.5,
            damage=22.0, magazine_size=12, ammo=12, reserve=48,
            spread=0.9, recoil_pitch=0.9,
        )
        w.crosshair_settings = crosshair_preset("pistol")
        _apply_kwargs(w, kwargs)
        return w

    @classmethod
    def sniper(cls, **kwargs) -> "Weapon":
        w = cls("Sniper")
        w.fire_mode = FireMode.HITSCAN
        w.automatic = False
        w.damage = 95.0
        w.fire_rate = 1.0
        w.magazine_size = 5
        w.ammo = 5
        w.reserve = 15
        w.spread = 0.0
        w.range = 160.0
        w.impulse = 9.0
        w.recoil_pitch = 2.2
        w.recoil_yaw = 0.2
        w.pellets = 1
        w.crosshair_settings = crosshair_preset("sniper")
        _apply_kwargs(w, kwargs)
        return w

    @classmethod
    def rocket(cls, **kwargs) -> "Weapon":
        w = cls("Rocket")
        w.fire_mode = FireMode.PROJECTILE
        w.automatic = False
        w.damage = 90.0
        w.fire_rate = 0.85
        w.magazine_size = 4
        w.ammo = 4
        w.reserve = 8
        w.reload_time = 2.4
        w.spread = 0.15
        w.impulse = 22.0
        w.recoil_pitch = 2.8
        w.recoil_yaw = 0.35
        w.projectile_speed = 22.0
        w.projectile_life = 4.0
        w.projectile_radius = 0.14
        w.projectile_gravity = False
        w.explosion_radius = 3.2
        w.crosshair_settings = crosshair_preset("rocket")
        _apply_kwargs(w, kwargs)
        return w


def _apply_kwargs(obj, kwargs) -> None:
    for key, value in kwargs.items():
        if not hasattr(obj, key):
            fields = [n for n, _ in obj.get_inspector_fields()] + ["ammo"]
            _err.warn(_err.unknown("weapon option", key, fields) + " It was stored but has no effect.", "weapon")
        if key == "fire_mode" and value not in (FireMode.HITSCAN, FireMode.PROJECTILE):
            _err.warn(_err.unknown("fire_mode", value, [FireMode.HITSCAN, FireMode.PROJECTILE]), "weapon")
        setattr(obj, key, value)


@register_component
class Projectile(Script):
    """Swept-sphere shot. Hits are resolved by a ray along the step."""

    def __init__(
        self,
        velocity=None,
        damage: float = 20.0,
        life: float = 3.0,
        impulse: float = 4.0,
        explosion_radius: float = 0.0,
        source: Any = None,
        ignore=None,
    ):
        super().__init__()
        self.velocity = _as3(velocity if velocity is not None else (0.0, 0.0, -20.0))
        self.damage = float(damage)
        self.life = float(life)
        self.impulse = float(impulse)
        self.explosion_radius = float(explosion_radius)
        self.source = source
        self.ignore = list(ignore or ())
        self.gravity = 0.0
        self._alive = True

    def update(self) -> None:
        if not self._alive or self.game_object is None:
            return
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
        if dt <= 0.0:
            dt = 1.0 / 60.0
        self.life -= dt
        if self.life <= 0.0:
            self._kill()
            return
        if self.gravity:
            self.velocity = self.velocity + np.array([0.0, -float(self.gravity) * dt, 0.0])
        pos = _as3(self.game_object.transform.position)
        move = self.velocity * dt
        dist = float(np.linalg.norm(move))
        scene = self.scene
        hit = None
        if dist > 1e-8 and scene is not None:
            hit = hitscan(
                pos, move, scene,
                max_distance=dist + 0.02,
                ignore=self.ignore,
            )
        if hit is not None:
            from engine.d3 import health as _health_mod
            _health_mod._active_projectile = self
            apply_hit(
                hit, self.damage,
                impulse=self.impulse,
                direction=_norm(self.velocity),
                source=self.source,
            )
            if self.explosion_radius > 0.0:
                apply_explosion(
                    hit.point, self.explosion_radius, self.damage, scene,
                    impulse=self.impulse, source=self.source, ignore=self.ignore,
                )
            _health_mod._active_projectile = None
            self.game_object.transform.position = (
                float(hit.point[0]), float(hit.point[1]), float(hit.point[2]),
            )
            self._kill()
            return
        nxt = pos + move
        self.game_object.transform.position = (float(nxt[0]), float(nxt[1]), float(nxt[2]))

    def _kill(self) -> None:
        if not self._alive:
            return
        self._alive = False
        go = self.game_object
        scene = self.scene
        if go is not None and scene is not None and hasattr(scene, "destroy"):
            scene.destroy(go)


def spawn_projectile(
    scene,
    origin,
    direction,
    weapon: Weapon,
    *,
    source: Any = None,
    ignore=None,
):
    """Create a visible projectile and add it to *scene*."""
    if scene is None:
        return None
    from engine.d3.object3d import create_sphere
    from engine.types import Color

    origin = _as3(origin)
    _shot_spread = getattr(weapon, "_shot_spread", None)
    direction = apply_spread(
        direction,
        float(weapon.spread if _shot_spread is None else _shot_spread),
        rng=getattr(weapon, "rng", None),
    )
    speed = float(weapon.projectile_speed)
    radius = float(weapon.projectile_radius)
    go = create_sphere(radius=radius, position=(float(origin[0]), float(origin[1]), float(origin[2])),
                       color=Color.ORANGE)
    go.name = "Projectile"
    proj = Projectile(
        velocity=direction * speed,
        damage=float(weapon.damage),
        life=float(weapon.projectile_life),
        impulse=float(weapon.impulse),
        explosion_radius=float(weapon.explosion_radius),
        source=source,
        ignore=ignore,
    )
    proj.gravity = 9.81 if bool(weapon.projectile_gravity) else 0.0
    go.add_component(proj)
    inst = getattr(scene, "instantiate", None)
    if inst is not None:
        inst(go)
    else:
        scene.add_object(go)
    return proj


@register_component
class Shooter(Script):
    """Fire / reload / switch the ``Weapon`` components on this object.

    Uses :class:`CharacterController3D` for the eye ray and recoil when present.
    """

    recover = InspectorField(float, default=10.0, min_value=0.0, max_value=40.0)
    use_actions = InspectorField(
        bool, default=False,
        tooltip="Fire, reload and switch weapons from input actions automatically",
    )

    def __init__(self):
        super().__init__()
        self._index = 0
        self._kick_p = 0.0
        self._kick_y = 0.0
        self._hit_flash = 0.0
        self._last_result: Optional[FireResult] = None
        self._crosshair = None

    def _after_deserialize(self) -> None:
        ch = getattr(self, "_crosshair", None)
        if isinstance(ch, Crosshair):
            ch.attach(self)
        else:
            self._crosshair = None
        self._last_result = None

    @property
    def crosshair(self) -> Crosshair:
        """The reusable crosshair for this shooter. Created on first use."""
        ch = self._crosshair
        if ch is None:
            ch = Crosshair(shooter=self)
        return ch

    @crosshair.setter
    def crosshair(self, value: Crosshair) -> None:
        if value is None:
            old = self._crosshair
            if old is not None:
                old.detach()
            self._crosshair = None
            return
        value.attach(self)

    def start(self) -> None:
        weapons = self.weapons
        if weapons:
            self._index = min(self._index, len(weapons) - 1)
        # Create the crosshair up front so the first shot blooms it.
        _ = self.crosshair

    @property
    def weapons(self) -> List[Weapon]:
        if self.game_object is None:
            return []
        return list(self.game_object.get_components(Weapon))

    @property
    def current(self) -> Optional[Weapon]:
        guns = self.weapons
        if not guns:
            return None
        if self._index < 0 or self._index >= len(guns):
            self._index = 0
        return guns[self._index]

    @property
    def health(self) -> Optional[Health]:
        return self.get_component(Health) if self.game_object else None

    def select(self, index: int) -> Optional[Weapon]:
        guns = self.weapons
        if not guns:
            return None
        new = int(index) % len(guns)
        if _listening and new != self._index:
            old = guns[self._index] if 0 <= self._index < len(guns) else None
            if _listening and ("before_weapon_switch" in _listening or "*" in _listening):
                e = _emit(self, "before_weapon_switch", target=self.game_object, shooter=self,
                          weapon=guns[new], previous=old, index=new)
                if e.cancelled:
                    return old
                new = int(e.index) % len(guns)
            self._index = new
            guns[new].release_trigger()
            if _listening and ("weapon_switch" in _listening or "*" in _listening):
                _emit(self, "weapon_switch", target=self.game_object, shooter=self,
                      weapon=guns[new], previous=old, index=new)
            return guns[new]
        self._index = new
        gun = guns[self._index]
        gun.release_trigger()
        return gun

    def cycle(self, step: int = 1) -> Optional[Weapon]:
        return self.select(self._index + int(step))

    def reload(self) -> bool:
        gun = self.current
        return bool(gun.reload()) if gun is not None else False

    def muzzle(self) -> Tuple[np.ndarray, np.ndarray]:
        """World origin + forward for the current shot."""
        ctrl = self.get_component(CharacterController3D)
        if ctrl is not None:
            origin = ctrl.eye_position()
            fwd = _norm(ctrl.look_forward)
        elif self.game_object is not None:
            origin = _as3(self.game_object.transform.position)
            fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            origin = np.zeros(3, dtype=np.float64)
            fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        gun = self.current
        offset = float(gun.muzzle) if gun is not None else 0.2
        return origin + fwd * offset, fwd

    def fire(self, held: bool = False) -> FireResult:
        gun = self.current
        if gun is None:
            return FireResult()
        origin, fwd = self.muzzle()
        ignore = [self.game_object]
        result = gun.fire(
            origin, fwd, self.scene,
            source=self, ignore=ignore, held=held,
        )
        self._last_result = result
        if result.fired:
            self._kick_p += result.recoil_pitch
            self._kick_y += result.recoil_yaw
            ctrl = self.get_component(CharacterController3D)
            if ctrl is not None:
                ctrl.add_look(result.recoil_yaw, result.recoil_pitch)
            if result.damage > 0.0:
                self._hit_flash = 0.14
        return result

    def release(self) -> None:
        gun = self.current
        if gun is not None:
            gun.release_trigger()

    def enable_actions(self, actions=None, mapping=None):
        """Drive this shooter from input actions. Returns the input map used.

        *mapping* renames actions, e.g. {"fire": "primary"}.
        """
        import importlib
        _actions = importlib.import_module("engine.input.actions")
        return _actions.attach(self, actions, mapping)

    def disable_actions(self) -> None:
        import importlib
        _actions = importlib.import_module("engine.input.actions")
        self.use_actions = False
        _actions.detach(self)
        self.release()

    def apply_actions(self, actions) -> Optional[FireResult]:
        """Apply one frame of input actions. Override to change the controls."""
        from engine.input.actions import mapping_for
        names = mapping_for(self)

        def act(name):
            return actions.find(names.get(name, name)) if names else actions.find(name)

        hp = self.health
        if hp is not None and not hp.is_alive:
            self.release()
            return None
        count = len(self.weapons)
        for i in range(min(count, 9)):
            a = act(f"weapon_{i + 1}")
            if a is not None and a.just_pressed:
                self.select(i)
        a = act("next_weapon")
        if a is not None and a.just_pressed:
            self.cycle(1)
        a = act("prev_weapon")
        if a is not None and a.just_pressed:
            self.cycle(-1)
        a = act("reload")
        if a is not None and a.just_pressed:
            self.reload()
        a = act("fire") or act("primary")
        if a is not None and (a.pressed or a.just_pressed):
            if a.just_pressed:
                self.release()
            return self.fire(held=True)
        self.release()
        return None

    def update(self) -> None:
        if self.use_actions:
            from engine.input.actions import ensure_attached
            ensure_attached(self)
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
        if dt <= 0.0:
            dt = 1.0 / 60.0
        for gun in self.weapons:
            gun.tick(dt)
        ch = self._crosshair
        if ch is not None:
            ch.update(dt)
        hp = self.health
        if hp is not None:
            hp.tick(dt)
        if self._hit_flash > 0.0:
            self._hit_flash = max(0.0, self._hit_flash - dt)
        rec = float(self.recover) * dt
        ctrl = self.get_component(CharacterController3D)
        if rec > 0.0 and ctrl is not None:
            if self._kick_p > 0.0:
                dp = min(self._kick_p, rec)
                ctrl.add_look(0.0, -dp)
                self._kick_p -= dp
            if abs(self._kick_y) > 1e-6:
                dy = math.copysign(min(abs(self._kick_y), rec * 0.6), self._kick_y)
                ctrl.add_look(-dy, 0.0)
                self._kick_y -= dy

    def aim_health(self) -> Optional[Health]:
        """Health under the crosshair, if any."""
        origin, fwd = self.muzzle()
        gun = self.current
        dist = float(gun.range) if gun is not None else 80.0
        hit = hitscan(origin, fwd, self.scene, max_distance=dist, ignore=(self.game_object,))
        if hit is None:
            return None
        go = getattr(hit.collider, "game_object", None)
        if go is None:
            return None
        return go.get_component(Health)

    def draw_hud(self, window) -> None:
        """Ammo, health, hitmarker. Call from ``scene.on_draw`` after the 3D pass."""
        if window is None:
            return
        w = int(getattr(window, "width", 800))
        h = int(getattr(window, "height", 600))
        cx, cy = w // 2, h // 2
        hostile = self.aim_health()
        color = (1.0, 0.28, 0.22) if (hostile is not None and hostile.is_alive) else (1.0, 1.0, 1.0)
        ch = self.crosshair
        if ch.enabled:
            ch.set_hostile(hostile is not None and hostile.is_alive)
            ch.draw(window)
        else:
            # Small center dot (legacy HUD crosshair)
            window.draw_rectangle(cx - 1, cy - 1, 3, 3, color)
        if self._hit_flash > 0.0:
            t = self._hit_flash / 0.14
            mk = (1.0, 1.0, 1.0)
            s = int(10 + 6 * (1.0 - t))
            window.draw_rectangle(cx - s, cy - s, 5, 2, mk)
            window.draw_rectangle(cx + s - 5, cy - s, 5, 2, mk)
            window.draw_rectangle(cx - s, cy + s - 2, 5, 2, mk)
            window.draw_rectangle(cx + s - 5, cy + s - 2, 5, 2, mk)

        gun = self.current
        if gun is not None:
            rel = "  REL" if gun.is_reloading else ""
            window.draw_text(
                f"{gun.display_name}   {int(gun.ammo)} / {int(gun.reserve)}{rel}",
                w - 24, h - 28,
                color=(1.0, 0.92, 0.55) if int(gun.ammo) == 0 else (1.0, 1.0, 1.0),
                font_size=20, anchor_x="right", anchor_y="bottom",
            )
        hp = self.health
        if hp is not None:
            bar_w, bar_h = 180, 12
            x, y = 20, h - 36
            window.draw_rectangle(x - 2, y - 2, bar_w + 4, bar_h + 4, (0.08, 0.08, 0.08))
            fill = max(0, int(bar_w * hp.normalized))
            hc = (0.25, 0.82, 0.32) if hp.normalized > 0.35 else (0.9, 0.25, 0.18)
            if fill > 0:
                window.draw_rectangle(x, y, fill, bar_h, hc)
            window.draw_text(
                f"{int(hp.current)}",
                x, y - 4, color=(1.0, 1.0, 1.0), font_size=16,
                anchor_x="left", anchor_y="bottom",
            )


def create_shooter(
    position: Tuple[float, float, float] = (0.0, 1.2, 0.0),
    *,
    health: float = 100.0,
    team: int = 1,
    weapons: Sequence[str] = ("rifle", "shotgun", "rocket"),
    color=None,
    use_actions: bool = False,
    **character_kwargs,
):
    """First-person body with health, a shooter, and the named weapon presets."""
    if isinstance(weapons, str):
        raise ValueError(f"weapons must be a list of names, got the string '{weapons}'. Use weapons=['{weapons}'].")
    allowed = ("walk_speed", "height", "radius", "visible")
    for k in character_kwargs:
        if k not in allowed:
            raise TypeError(_err.unknown("create_shooter option", k,
                                         ("health", "team", "weapons", "color", "use_actions") + allowed)
                            + " Set other CharacterController3D fields on the component afterwards.")
    go = create_character(position=position, color=color, **character_kwargs)
    go.name = "Shooter"
    go.tag = "Player"
    go.add_component(Health(max_health=health, team=team, destroy_on_death=False))
    factories = {
        "rifle": Weapon.rifle,
        "shotgun": Weapon.shotgun,
        "rocket": Weapon.rocket,
        "pistol": Weapon.pistol,
        "sniper": Weapon.sniper,
    }
    for name in weapons:
        factory = factories.get(str(name).lower())
        if factory is None:
            raise ValueError(f"Unknown weapon '{name}'.{_err.did_you_mean(name, factories)} Use: {sorted(factories)}")
        go.add_component(factory())
    shooter = Shooter()
    go.add_component(shooter)
    if use_actions:
        go.get_component(CharacterController3D).enable_actions()
        shooter.enable_actions()
    return go


def create_target(
    position: Tuple[float, float, float] = (0.0, 1.0, -6.0),
    *,
    health: float = 40.0,
    size: float = 0.7,
    color=None,
    name: str = "Target",
    dynamic: bool = False,
    team: int = 2,
):
    """Shootable dummy. Static range target, or a dynamic crate-like dummy."""
    from engine.d3.object3d import create_cube
    from engine.d3.physics.collider import BoxCollider3D
    from engine.types import Color

    go = create_cube(size=1.0, position=position, color=color or Color.RED)
    go.name = name
    go.tag = "Enemy"
    go.transform.scale = size
    rb = Rigidbody3D(use_gravity=dynamic, is_static=not dynamic)
    if dynamic:
        rb.mass = 12.0
        rb.drag = 0.8
        rb.angular_drag = 1.5
    col = BoxCollider3D()
    col.bounciness = 0.05
    go.add_component(rb)
    go.add_component(col)
    hp = Health(max_health=health, team=team, destroy_on_death=True)
    go.add_component(hp)
    col.update_bounds()

    def _flash(health_comp, _amount, _src):
        from engine.d3.object3d import Object3D
        mesh = go.get_component(Object3D)
        if mesh is not None and health_comp.is_alive:
            t = health_comp.normalized
            mesh.color = (0.25 + 0.75 * t, 0.08, 0.08)

    hp.on_damaged = _flash
    return go
