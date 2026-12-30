"""Rigidbody first-person character controller.

A dynamic ``Rigidbody3D`` with frozen rotation, plus locomotion on top:
ground probe, slope limit, ground snap, step-up, coyote jump, air control.

This is not a tumbling crate. The solver still handles gravity, walls, and
floors; the controller owns horizontal velocity and jump.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from engine.component import InspectorField, Script, Time
from engine.component_registry import register_component
from engine.events import listening as _listening, emit_from as _emit
from engine.d3.physics.collider import CapsuleCollider3D, Collider3D
from engine.d3.physics.raycast import Ray, RaycastHit, raycast
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.physics.types import CollisionMode, PhysicsMaterialCombine
from engine.types import Vector3


_DOWN = np.array([0.0, -1.0, 0.0], dtype=np.float64)
_UP = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_ZERO3 = np.zeros(3, dtype=np.float64)
_GROUND_PROBE_OFF = np.array([0.0, 0.05, 0.0], dtype=np.float64)
for _c in (_DOWN, _UP, _ZERO3, _GROUND_PROBE_OFF):
    _c.flags.writeable = False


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


def _flat(v: np.ndarray) -> np.ndarray:
    out = np.array([float(v[0]), 0.0, float(v[2])], dtype=np.float64)
    return out


def _norm(v: np.ndarray) -> np.ndarray:
    mag = float(np.linalg.norm(v))
    if mag < 1e-8:
        return _ZERO3
    return v / mag


def collect_scene_colliders(scene, ignore=None) -> List[Collider3D]:
    """All solid colliders in *scene*, skipping *ignore* GameObjects."""
    ignore_set = set(ignore) if ignore else None
    found: List[Collider3D] = []
    getter = getattr(scene, "get_colliders_3d", None)
    if getter is not None:
        for col in getter():
            if ignore_set is not None:
                go = getattr(col, "game_object", None)
                if go is not None and go in ignore_set:
                    continue
            mode = getattr(col, "collision_mode", CollisionMode.NORMAL)
            if int(mode) == int(CollisionMode.IGNORE):
                continue
            found.append(col)
        return found
    objects = getattr(scene, "objects", None) or []
    for obj in objects:
        if ignore_set is not None and obj in ignore_set:
            continue
        for col in obj.get_components(Collider3D):
            mode = getattr(col, "collision_mode", CollisionMode.NORMAL)
            if int(mode) == int(CollisionMode.IGNORE):
                continue
            found.append(col)
    return found


def raycast_closest_colliders(
    origin,
    direction,
    colliders: Sequence[Collider3D],
    max_distance: float = 2.0,
    ignore=None,
) -> Optional[RaycastHit]:
    """Closest hit among *colliders* (uses ``get_component``, not ``.collider``)."""
    ignore = set(ignore or ())
    ray = Ray(
        np.asarray(origin, dtype=np.float64).reshape(3),
        np.asarray(direction, dtype=np.float64).reshape(3),
    )
    best: Optional[RaycastHit] = None
    for col in colliders:
        go = getattr(col, "game_object", None)
        if go is not None and go in ignore:
            continue
        hit = raycast(ray, col)
        if hit is None or hit.distance < 0.0 or hit.distance > max_distance:
            continue
        if best is None or hit.distance < best.distance:
            best = hit
    return best


@register_component
class CharacterController3D(Script):
    """Dynamic rigidbody character (FPS / adventure).

    Call :meth:`set_move_input` and :meth:`set_look` from the scene (or input
    script), and :meth:`jump` on press. Movement is applied in ``fixed_update``.
    """

    walk_speed = InspectorField(float, default=10.0, min_value=0.1, max_value=40.0)
    sprint_speed = InspectorField(float, default=16.0, min_value=0.1, max_value=50.0)
    ground_accel = InspectorField(float, default=90.0, min_value=1.0, max_value=300.0)
    ground_decel = InspectorField(float, default=70.0, min_value=1.0, max_value=300.0)
    air_accel = InspectorField(float, default=14.0, min_value=0.0, max_value=80.0)
    air_control = InspectorField(float, default=0.5, min_value=0.0, max_value=1.0)
    jump_speed = InspectorField(float, default=7.5, min_value=0.0, max_value=30.0)
    coyote_time = InspectorField(float, default=0.12, min_value=0.0, max_value=0.5)
    jump_buffer = InspectorField(float, default=0.12, min_value=0.0, max_value=0.5)
    slope_limit = InspectorField(float, default=50.0, min_value=10.0, max_value=85.0)
    step_height = InspectorField(float, default=0.35, min_value=0.0, max_value=1.0)
    ground_snap = InspectorField(float, default=0.28, min_value=0.0, max_value=1.0)
    skin_width = InspectorField(float, default=0.06, min_value=0.0, max_value=0.3)
    eye_height = InspectorField(float, default=0.65, min_value=0.0, max_value=2.0)
    crouch_eye_height = InspectorField(float, default=0.2, min_value=0.0, max_value=2.0)
    radius = InspectorField(float, default=0.35, min_value=0.1, max_value=1.5)
    height = InspectorField(float, default=1.8, min_value=0.5, max_value=4.0)
    crouch_height = InspectorField(float, default=1.0, min_value=0.4, max_value=2.0)
    crouch_speed = InspectorField(float, default=5.0, min_value=0.1, max_value=20.0)
    crouch_rate = InspectorField(float, default=8.0, min_value=1.0, max_value=30.0)
    mass = InspectorField(float, default=80.0, min_value=1.0, max_value=500.0)
    push_accel = InspectorField(float, default=28.0, min_value=0.0, max_value=80.0)
    interact_distance = InspectorField(float, default=2.6, min_value=0.5, max_value=10.0)
    hold_distance = InspectorField(float, default=1.35, min_value=0.4, max_value=4.0)
    throw_speed = InspectorField(float, default=6.0, min_value=0.0, max_value=30.0)
    sticky_friction = InspectorField(
        float, default=0.85, min_value=0.0, max_value=2.0,
        tooltip="Touching a collider at or above this friction slows the character",
    )
    sticky_speed_scale = InspectorField(
        float, default=0.18, min_value=0.02, max_value=1.0,
        tooltip="Walk-speed multiplier while touching a high-friction / contact_slow surface",
    )

    use_actions = InspectorField(
        bool, default=False,
        tooltip="Move, look, jump and interact from input actions automatically",
    )
    look_sensitivity = InspectorField(
        float, default=1.0, min_value=0.05, max_value=10.0,
        tooltip="Multiplier for the 'look' input action",
    )
    _air_time = 0.0
    _fall_speed = 0.0

    def __init__(
        self,
        walk_speed: float = 10.0,
        jump_speed: float = 7.5,
        radius: float = 0.35,
        height: float = 1.8,
    ):
        super().__init__()
        self.walk_speed = walk_speed
        self.jump_speed = jump_speed
        self.radius = radius
        self.height = height
        self._move_x = 0.0
        self._move_z = 0.0
        self._sprint = False
        self._yaw = 0.0
        self._pitch = 0.0
        self._grounded = False
        self._ground_normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._ground_point: Optional[np.ndarray] = None
        self._coyote = 0.0
        self._jump_buf = 0.0
        self._air_lock = 0.0
        self._was_grounded = False
        self._camera = None
        self._want_crouch = False
        self._current_height = float(height)
        self._focus = None
        self._held = None
        self._held_was_kinematic = False
        self._speed_scale = 1.0

    # -- input --------------------------------------------------------------

    def enable_actions(self, actions=None, mapping=None):
        """Drive this controller from input actions. Returns the input map used.

        *mapping* renames actions, e.g. {"interact": "use"}.
        """
        import importlib
        _actions = importlib.import_module("engine.input.actions")
        return _actions.attach(self, actions, mapping)

    def disable_actions(self) -> None:
        import importlib
        _actions = importlib.import_module("engine.input.actions")
        self.use_actions = False
        _actions.detach(self)
        self.set_move_input(0.0, 0.0)

    def apply_actions(self, actions) -> None:
        """Apply one frame of input actions. Override to change the controls."""
        from engine.input.actions import mapping_for
        names = mapping_for(self)

        def act(name):
            return actions.find(names.get(name, name)) if names else actions.find(name)

        move, sprint = act("move"), act("sprint")
        x, y = move.vector if move is not None else (0.0, 0.0)
        self.set_move_input(x, y, sprint=bool(sprint is not None and sprint.pressed))
        look = act("look")
        if look is not None:
            lx, ly = look.vector
            if lx or ly:
                k = float(self.look_sensitivity)
                self.add_look(-lx * k, ly * k)
        a = act("crouch")
        if a is not None:
            self.set_crouch(a.pressed)
        a = act("jump")
        if a is not None and a.just_pressed:
            self.jump()
        a = act("interact")
        if a is not None and a.just_pressed:
            self.use()

    def set_move_input(self, x: float, z: float, sprint: bool = False) -> None:
        """Strafe *x* (right +) and planar forward *z*. Values typically -1..1."""
        self._move_x = float(x)
        self._move_z = float(z)
        self._sprint = bool(sprint)

    def set_look(self, yaw: float, pitch: float) -> None:
        """Yaw / pitch in radians. Pitch is clamped."""
        self._yaw = float(yaw)
        limit = math.radians(89.0)
        self._pitch = max(-limit, min(limit, float(pitch)))

    def add_look(self, dyaw: float, dpitch: float) -> None:
        self.set_look(self._yaw + float(dyaw), self._pitch + float(dpitch))

    def jump(self) -> None:
        self._jump_buf = float(self.jump_buffer)

    def set_crouch(self, crouched: bool) -> None:
        self._want_crouch = bool(crouched)

    def attach_camera(self, camera, hide_body: bool = True) -> None:
        """Drive *camera* from the eyes. Hide the body mesh so it does not fill the view."""
        self._camera = camera
        if hide_body and self.game_object is not None:
            from engine.d3.object3d import Object3D
            mesh = self.game_object.get_component(Object3D)
            if mesh is not None:
                mesh.visible = False
        if camera is not None and getattr(camera, "fov", 90) < 75.0:
            camera.fov = 80.0
        self.late_update()

    def use(self) -> bool:
        """Use the focused target, or drop whatever is held."""
        if self._held is not None:
            self.drop()
            return True
        target = self._focus
        if target is None or not target.can_use(self):
            return False
        if target.holdable:
            self.pickup(target)
            return True
        target.use(self)
        return True

    def pickup(self, target) -> bool:
        go = getattr(target, "game_object", None)
        if go is None or self._held is not None:
            return False
        if _listening and ("before_pickup" in _listening or "*" in _listening):
            if _emit(go, "before_pickup", target=go, interactable=target, user=self).cancelled:
                return False
        from engine.d3.physics.rigidbody import Rigidbody3D
        rb = go.get_component(Rigidbody3D)
        self._held_was_kinematic = bool(rb.is_kinematic) if rb is not None else False
        if rb is not None:
            rb.is_kinematic = True
            rb.never_sleep = True
            rb.velocity = Vector3.zero()
            rb.angular_velocity = Vector3.zero()
            rb.wake()
        self._held = go
        if _listening and ("pickup" in _listening or "*" in _listening):
            _emit(go, "pickup", target=go, interactable=target, user=self)
        return True

    def drop(self, throw: bool = True) -> None:
        go = self._held
        self._held = None
        if go is None:
            return
        if _listening and ("drop" in _listening or "*" in _listening):
            _emit(go, "drop", target=go, user=self, thrown=bool(throw))
        from engine.d3.physics.rigidbody import Rigidbody3D
        rb = go.get_component(Rigidbody3D)
        if rb is None:
            return
        rb.is_kinematic = self._held_was_kinematic
        rb.never_sleep = False
        if throw and not rb.is_kinematic and not rb.is_static:
            fwd = self.look_forward
            rb.velocity = Vector3(
                float(fwd[0]) * float(self.throw_speed),
                float(fwd[1]) * float(self.throw_speed) + 1.2,
                float(fwd[2]) * float(self.throw_speed),
            )
        rb.wake()

    @property
    def is_grounded(self) -> bool:
        return self._grounded

    @property
    def is_crouching(self) -> bool:
        return self._current_height < float(self.height) * 0.92

    @property
    def focused(self):
        return self._focus

    @property
    def held(self):
        return self._held

    @property
    def speed_scale(self) -> float:
        return self._speed_scale

    @property
    def prompt_text(self) -> str:
        if self._held is None and self._focus is None:
            return ""
        key = "E"
        if self.use_actions:
            from engine.input.actions import map_for, mapping_for
            m = map_for(self)
            if m is not None:
                key = m.display(mapping_for(self).get("interact", "interact"))
        if self._held is not None:
            return f"[{key}]  Drop"
        if self._focus is not None:
            label = getattr(self._focus, "prompt", None) or "Use"
            return f"[{key}]  {label}"
        return ""

    def eye_position(self) -> np.ndarray:
        if self.game_object is None:
            return np.zeros(3, dtype=np.float64)
        pos = _as3(self.game_object.transform.position)
        t = 0.0
        stand = float(self.height)
        crouch = float(self.crouch_height)
        if stand > crouch + 1e-6:
            t = (stand - self._current_height) / (stand - crouch)
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        eye_y = float(self.eye_height) * (1.0 - t) + float(self.crouch_eye_height) * t
        out = pos.copy()
        out[1] += eye_y
        return out

    @property
    def yaw(self) -> float:
        return self._yaw

    @property
    def pitch(self) -> float:
        return self._pitch

    @property
    def look_forward(self) -> np.ndarray:
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        return np.array([-sy * cp, sp, -cy * cp], dtype=np.float64)

    @property
    def planar_forward(self) -> np.ndarray:
        return np.array([-math.sin(self._yaw), 0.0, -math.cos(self._yaw)], dtype=np.float64)

    @property
    def planar_right(self) -> np.ndarray:
        return np.array([math.cos(self._yaw), 0.0, -math.sin(self._yaw)], dtype=np.float64)

    # -- lifecycle ----------------------------------------------------------

    def on_attach(self) -> None:
        self._ensure_body()

    def start(self) -> None:
        self._ensure_body()

    def _ensure_body(self) -> None:
        go = self.game_object
        if go is None:
            return
        rb = go.get_component(Rigidbody3D)
        if rb is None:
            rb = Rigidbody3D(use_gravity=True)
            go.add_component(rb)
        rb.mass = float(self.mass)
        rb.freeze_rotation = True
        rb.never_sleep = True
        rb.drag = 0.0
        rb.angular_drag = 0.0
        rb.restitution = 0.0
        rb.wake()
        self._current_height = float(self.height)

        col = go.get_component(CapsuleCollider3D)
        if col is None:
            col = go.get_component(Collider3D)
        if col is None:
            col = CapsuleCollider3D(radius=1.0, height=1.0)
            go.add_component(col)
        col.bounciness = 0.0
        col.static_friction = 0.0
        col.dynamic_friction = 0.0
        # The default AVERAGE combine would keep half of the wall's friction, which
        # brakes the character while it jumps or falls against a wall. MINIMUM keeps
        # contacts frictionless; sticky surfaces still slow walking via sticky_friction.
        col.friction_combine = PhysicsMaterialCombine.MINIMUM
        col.collision_mode = CollisionMode.CONTINUOUS

    def _half_height(self) -> float:
        col = self.game_object.get_component(CapsuleCollider3D) if self.game_object else None
        if col is not None:
            cyl = getattr(col, "cylinder", None)
            if cyl is not None:
                return max(float(cyl[2]), 0.1)
        return max(float(self.height) * 0.5, 0.1)

    def _radius(self) -> float:
        col = self.game_object.get_component(CapsuleCollider3D) if self.game_object else None
        if col is not None:
            cyl = getattr(col, "cylinder", None)
            if cyl is not None:
                return max(float(cyl[1]), 0.05)
        return max(float(self.radius), 0.05)

    def _colliders(self) -> List[Collider3D]:
        cached = getattr(self, "_col_cache", None)
        if cached is not None:
            return cached
        scene = self.scene
        if scene is None:
            return []
        ignore = [self.game_object]
        if self._held is not None:
            ignore.append(self._held)
        found = collect_scene_colliders(scene, ignore=ignore)
        self._col_cache = found
        return found

    def _interactable_colliders(self) -> List[Collider3D]:
        scene = self.scene
        if scene is None:
            return []
        ignore = {self.game_object, self._held}
        getter = getattr(scene, "get_interactable_colliders_3d", None)
        if getter is not None:
            cols = getter()
            if not cols:
                return []
            return [c for c in cols if getattr(c, "game_object", None) not in ignore]
        from engine.d3.interactable import Interactable
        found: List[Collider3D] = []
        for obj in scene.objects:
            if obj in ignore:
                continue
            if obj.get_component(Interactable) is None:
                continue
            found.extend(obj.get_components(Collider3D))
        return found

    def _raycast_world(
        self,
        origin,
        direction,
        colliders: Optional[Sequence[Collider3D]],
        max_distance: float,
        ignore=None,
    ) -> Optional[RaycastHit]:
        if colliders is None:
            scene = self.scene
            if scene is None:
                return None
            get_bvh = getattr(scene, "get_collider_bvh", None)
            if get_bvh is not None:
                ign = [self.game_object]
                if self._held is not None:
                    ign.append(self._held)
                if ignore:
                    ign.extend(ignore)
                return get_bvh().raycast_closest(
                    origin, direction, max_distance=max_distance,
                    ignore=ign, include_ignore_mode=False,
                )
            colliders = self._colliders()
        return raycast_closest_colliders(
            origin, direction, colliders, max_distance=max_distance, ignore=ignore,
        )

    # -- ground -------------------------------------------------------------

    def _probe_ground(self, colliders: Sequence[Collider3D]) -> Optional[RaycastHit]:
        go = self.game_object
        if go is None:
            return None
        pos = _as3(go.transform.position)
        hh = self._half_height()
        rad = self._radius()
        extra = float(self.ground_snap) if (
            self._was_grounded
            and self._jump_buf <= 0.0
            and self._air_lock <= 0.0
        ) else self.skin_width
        origin = pos + _GROUND_PROBE_OFF
        max_dist = hh + extra + 0.05
        hit = self._raycast_world(
            origin, _DOWN, colliders, max_distance=max_dist,
            ignore=(go,),
        )
        if hit is None:
            hit = self._probe_ground_from_contacts(pos)
        if hit is None:
            return None
        n = _as3(hit.normal)
        n = _norm(n)
        if n[1] < 0.0:
            n = -n
        limit = math.cos(math.radians(float(self.slope_limit)))
        if n[1] < limit:
            return None
        # Must actually be near the feet, not a ceiling
        if hit.point[1] > pos[1] + 0.05:
            return None
        hit.normal = n
        return hit

    def _probe_ground_from_contacts(self, pos) -> Optional[RaycastHit]:
        """Fallback when a downward ray misses a paper-thin floor."""
        go = self.game_object
        if go is None:
            return None
        col = go.get_component(Collider3D)
        if col is None:
            return None
        from engine.d3.physics.collision_manifold import get_collision_manifold
        limit = math.cos(math.radians(float(self.slope_limit)))
        best = None
        best_y = -1e9
        for other in getattr(col, "_current_collisions", ()) or ():
            if getattr(other, "game_object", None) is go:
                continue
            man = get_collision_manifold(col, other)
            if man is None:
                continue
            n = _norm(_as3(man.normal))
            if n[1] < 0.0:
                n = -n
            if n[1] < limit:
                continue
            pt = getattr(man, "contact_point", None)
            if pt is None:
                continue
            py = float(pt[1])
            if py > pos[1] + 0.05:
                continue
            if py > best_y:
                best_y = py
                best = RaycastHit(other, np.asarray(pt, dtype=np.float64).reshape(3), n, max(0.0, pos[1] - py))
        return best

    def _apply_ground_snap(self, hit: RaycastHit) -> None:
        go = self.game_object
        if go is None:
            return
        hh = self._half_height()
        pos = _as3(go.transform.position)
        target_y = float(hit.point[1]) + hh
        if target_y < pos[1] - 1e-4:
            go.transform.position = (pos[0], target_y, pos[2])

    def _try_step_up(self, wish_dir: np.ndarray, colliders: Sequence[Collider3D]) -> None:
        if float(self.step_height) <= 1e-4:
            return
        go = self.game_object
        if go is None or float(np.linalg.norm(wish_dir)) < 1e-6:
            return
        pos = _as3(go.transform.position)
        rad = self._radius()
        hh = self._half_height()
        step = float(self.step_height)
        wish_n = _norm(wish_dir)
        low_origin = pos.copy()
        low_origin[1] += -hh + 0.08
        high_origin = pos.copy()
        high_origin[1] += -hh + step + 0.02
        low = self._raycast_world(
            low_origin, wish_n, colliders, max_distance=rad + 0.25, ignore=(go,),
        )
        high = self._raycast_world(
            high_origin, wish_n, colliders, max_distance=rad + 0.25, ignore=(go,),
        )
        if low is None or high is not None:
            return
        probe = pos + wish_n * (rad + 0.12)
        probe[1] += step
        down = self._raycast_world(
            probe, _DOWN, colliders,
            max_distance=step + 0.15, ignore=(go,),
        )
        if down is None:
            return
        n = _norm(_as3(down.normal))
        if n[1] < math.cos(math.radians(float(self.slope_limit))):
            return
        lift = float(down.point[1]) + hh - pos[1]
        if 0.01 < lift <= step + 0.05:
            go.transform.position = (pos[0], pos[1] + lift, pos[2])

    # -- locomotion ---------------------------------------------------------

    def _desired_planar(self) -> np.ndarray:
        ix, iz = self._move_x, self._move_z
        mag = math.hypot(ix, iz)
        if mag > 1.0:
            ix /= mag
            iz /= mag
        if self.is_crouching:
            speed = float(self.crouch_speed)
        elif self._sprint:
            speed = float(self.sprint_speed)
        else:
            speed = float(self.walk_speed)
        speed *= float(self._speed_scale)
        return (self.planar_right * ix + self.planar_forward * iz) * speed

    def _accelerate(self, current: np.ndarray, desired: np.ndarray, accel: float, dt: float) -> np.ndarray:
        if dt <= 0.0:
            return current
        delta = desired - current
        max_delta = float(accel) * dt
        dist = float(np.linalg.norm(delta))
        if dist <= max_delta or dist < 1e-8:
            return desired
        return current + delta * (max_delta / dist)

    def _update_contact_slow(self) -> None:
        """Drop speed while touching high-friction or contact_slow colliders."""
        scale = 1.0
        go = self.game_object
        if go is None:
            self._speed_scale = 1.0
            return
        sticky_at = float(self.sticky_friction)
        min_scale = float(self.sticky_speed_scale)
        for col in go.get_components(Collider3D):
            for other in getattr(col, "_current_collisions", ()) or ():
                explicit = float(getattr(other, "contact_slow", 1.0))
                if explicit < scale:
                    scale = explicit
                fric = max(
                    float(getattr(other, "static_friction", 0.0)),
                    float(getattr(other, "dynamic_friction", 0.0)),
                )
                if fric >= sticky_at:
                    t = min(1.0, (fric - sticky_at) / max(1e-6, 1.0 - sticky_at))
                    scale = min(scale, 1.0 - t * (1.0 - min_scale))
        self._speed_scale = max(min_scale * 0.5, scale)

    def _apply_yaw(self) -> None:
        go = self.game_object
        if go is None:
            return
        # Yaw only; pitch lives on the camera so the capsule stays upright.
        go.transform.rotation = (0.0, math.degrees(self._yaw), 0.0)

    def _can_stand(self, colliders: Sequence[Collider3D]) -> bool:
        go = self.game_object
        if go is None:
            return True
        stand_hh = max(float(self.height) * 0.5, 0.1)
        cur_hh = self._half_height()
        if stand_hh <= cur_hh + 0.02:
            return True
        origin = _as3(go.transform.position) + np.array([0.0, cur_hh - 0.04, 0.0])
        hit = self._raycast_world(
            origin, np.array([0.0, 1.0, 0.0]), colliders,
            max_distance=stand_hh - cur_hh + 0.08, ignore=(go, self._held),
        )
        return hit is None

    def _apply_crouch(self, dt: float, colliders: Sequence[Collider3D]) -> None:
        go = self.game_object
        if go is None:
            return
        stand = float(self.height)
        crouch = min(float(self.crouch_height), stand)
        want = crouch if self._want_crouch else stand
        if want > self._current_height + 1e-4 and not self._can_stand(colliders):
            want = crouch
        rate = float(self.crouch_rate) * dt * (stand - crouch if stand > crouch else 1.0)
        cur = self._current_height
        if abs(want - cur) <= rate or rate <= 0.0:
            new_h = want
        else:
            new_h = cur + math.copysign(rate, want - cur)
        if abs(new_h - cur) < 1e-4:
            return
        old_hh = self._half_height()
        scale = go.transform.scale_xyz
        sx = float(scale.x if hasattr(scale, "x") else scale[0])
        sz = float(scale.z if hasattr(scale, "z") else scale[2])
        go.transform.scale_xyz = (sx, new_h, sz)
        self._current_height = new_h
        col = go.get_component(CapsuleCollider3D)
        if col is not None:
            col._transform_dirty = True
            col.update_bounds()
        new_hh = self._half_height()
        pos = _as3(go.transform.position)
        go.transform.position = (float(pos[0]), float(pos[1] + (new_hh - old_hh)), float(pos[2]))

    def _try_push(self, wish_dir: np.ndarray, colliders: Sequence[Collider3D], dt: float) -> None:
        if float(self.push_accel) <= 1e-6 or dt <= 0.0:
            return
        if float(np.linalg.norm(wish_dir)) < 1e-4:
            return
        go = self.game_object
        if go is None:
            return
        direction = _norm(wish_dir)
        origin = _as3(go.transform.position)
        hit = self._raycast_world(
            origin, direction, colliders,
            max_distance=self._radius() + 0.4, ignore=(go, self._held),
        )
        if hit is None:
            return
        n = _norm(_as3(hit.normal))
        if abs(float(n[1])) > 0.7:
            return
        other = getattr(hit.collider, "game_object", None)
        if other is None:
            return
        rb = getattr(other, "_rigidbody", None) or other.get_component(Rigidbody3D)
        if rb is None or rb.is_static or rb.is_kinematic:
            return
        share = float(self.mass) / (float(self.mass) + max(float(rb.mass), 0.1))
        accel = float(self.push_accel) * share
        rb.add_force(
            Vector3(float(direction[0]) * accel * rb.mass,
                    0.0,
                    float(direction[2]) * accel * rb.mass),
            as_impulse=False,
        )

    def _update_focus(self, colliders: Sequence[Collider3D]) -> None:
        from engine.d3.interactable import Interactable

        prev = self._focus
        found = None
        if self._held is None:
            eye = self.eye_position()
            hit = raycast_closest_colliders(
                eye, self.look_forward, self._interactable_colliders(),
                max_distance=float(self.interact_distance),
                ignore=(self.game_object,),
            )
            if hit is not None:
                other = getattr(hit.collider, "game_object", None)
                if other is not None:
                    target = other.get_component(Interactable)
                    if target is not None and target.can_use(self):
                        max_d = float(getattr(target, "max_distance", self.interact_distance))
                        if hit.distance <= max_d:
                            found = target
        if found is prev:
            return
        if prev is not None:
            prev.on_blur(self)
        self._focus = found
        if found is not None:
            found.on_focus(self)
        if _listening and ("focus" in _listening or "*" in _listening):
            _emit(self, "focus", target=getattr(found, "game_object", None), interactable=found,
                  previous=prev, user=self)

    def _update_held(self) -> None:
        go = self._held
        if go is None:
            return
        eye = self.eye_position()
        dest = eye + self.look_forward * float(self.hold_distance)
        go.transform.position = (float(dest[0]), float(dest[1]), float(dest[2]))
        go.transform.rotation = (0.0, math.degrees(self._yaw), 0.0)
        rb = getattr(go, "_rigidbody", None) or go.get_component(Rigidbody3D)
        if rb is not None:
            rb.velocity = Vector3.zero()
            rb.angular_velocity = Vector3.zero()

    def fixed_update(self) -> None:
        go = self.game_object
        if go is None:
            return
        rb = go.get_component(Rigidbody3D)
        if rb is None:
            return
        rb.freeze_rotation = True
        rb.never_sleep = True
        rb.wake()
        av = getattr(rb, '_angular_velocity', None)
        if isinstance(av, Vector3):
            av.x = 0.0
            av.y = 0.0
            av.z = 0.0
        else:
            rb._angular_velocity = Vector3.zero()

        dt = float(Time.delta_time)
        if dt <= 0.0:
            dt = float(Time.fixed_delta_time) or (1.0 / 60.0)

        self._col_cache = None
        col = go.get_component(Collider3D)
        if col is not None:
            col.update_bounds()
        scene = self.scene
        colliders = None if (scene is not None and hasattr(scene, "get_collider_bvh")) else self._colliders()
        self._update_contact_slow()
        self._apply_crouch(dt, colliders)

        vel = _as3(rb.velocity)
        if self._air_lock > 0.0:
            self._air_lock = max(0.0, self._air_lock - dt)

        # Still rising from a jump: do not glue back to the floor.
        rising = float(vel[1]) > 0.35 or self._air_lock > 0.0
        hit = None if rising else self._probe_ground(colliders)
        self._grounded = hit is not None
        if _listening:
            if hit is None:
                self._air_time += dt
                self._fall_speed = max(self._fall_speed, -float(vel[1]))
            else:
                if self._air_time > 0.1 and _listening and ("land" in _listening or "*" in _listening):
                    _emit(self, "land", target=go, controller=self, speed=self._fall_speed,
                          air_time=self._air_time, point=hit.point)
                self._air_time = self._fall_speed = 0.0
        if hit is not None:
            self._ground_normal = _as3(hit.normal)
            self._ground_point = _as3(hit.point)
            self._coyote = float(self.coyote_time)
            if self._was_grounded and float(vel[1]) <= 0.2:
                self._apply_ground_snap(hit)
        else:
            self._coyote = max(0.0, self._coyote - dt)
            self._ground_normal = _UP

        horiz = _flat(vel)
        desired = _flat(self._desired_planar())
        if self._grounded:
            accel = float(self.ground_accel if np.linalg.norm(desired) > 0.05 else self.ground_decel)
            horiz = self._accelerate(horiz, desired, accel, dt)
            n = self._ground_normal
            # Keep motion in the ground plane so slopes don't launch the body.
            if n[1] > 1e-4:
                horiz = horiz - n * float(np.dot(horiz, n))
                horiz[1] = 0.0
            vel[0], vel[2] = horiz[0], horiz[2]
            if vel[1] < 0.0:
                vel[1] = 0.0
            wish = _norm(desired) if np.linalg.norm(desired) > 1e-6 else _flat(horiz)
            self._try_step_up(wish, colliders)
            self._try_push(wish, colliders, dt)
        else:
            horiz = self._accelerate(
                horiz, desired, float(self.air_accel) * float(self.air_control), dt,
            )
            vel[0], vel[2] = horiz[0], horiz[2]

        can_jump = (self._grounded or self._coyote > 0.0) and self._air_lock <= 0.0
        jump_override = None
        if self._jump_buf > 0.0 and can_jump and _listening and ("before_jump" in _listening or "*" in _listening):
            e = _emit(self, "before_jump", target=go, controller=self, speed=float(self.jump_speed))
            if e.cancelled:
                self._jump_buf = 0.0
            else:
                jump_override = float(e.speed)
        if self._jump_buf > 0.0 and can_jump:
            if self.is_crouching and self._can_stand(colliders):
                self._want_crouch = False
                self._apply_crouch(1.0, colliders)
            jump = float(self.jump_speed) if jump_override is None else jump_override
            if self.is_crouching:
                jump *= 0.55
            vel[1] = jump
            self._jump_buf = 0.0
            self._coyote = 0.0
            self._grounded = False
            self._was_grounded = False
            self._air_lock = 0.14
            if _listening and ("jump" in _listening or "*" in _listening):
                _emit(self, "jump", target=go, controller=self, speed=jump)

        # Expire the press buffer after the jump attempt so a large dt cannot
        # wipe the press before it is applied.
        self._jump_buf = max(0.0, self._jump_buf - dt)

        cur_v = getattr(rb, '_velocity', None)
        if isinstance(cur_v, Vector3):
            cur_v.x = float(vel[0])
            cur_v.y = float(vel[1])
            cur_v.z = float(vel[2])
            rb.wake()
        else:
            rb.velocity = Vector3(float(vel[0]), float(vel[1]), float(vel[2]))
        self._apply_yaw()
        self._was_grounded = self._grounded

    def late_update(self) -> None:
        if self.game_object is None:
            return
        if self.use_actions:
            from engine.input.actions import ensure_attached
            ensure_attached(self)
        self._update_focus(())
        self._update_held()
        cam = self._camera
        if cam is None:
            return
        eye = self.eye_position()
        fwd = self.look_forward
        cam.position = (float(eye[0]), float(eye[1]), float(eye[2]))
        cam.target = (
            float(eye[0] + fwd[0]),
            float(eye[1] + fwd[1]),
            float(eye[2] + fwd[2]),
        )

    def _has_active_crosshair(self) -> bool:
        go = self.game_object
        if go is None:
            return False
        for comp in getattr(go, "components", ()) or ():
            ch = getattr(comp, "_crosshair", None)
            if ch is not None and getattr(ch, "enabled", False):
                return True
        return False

    def draw_prompt(self, window) -> None:
        """Crosshair + use/pickup prompt on the HUD overlay."""
        if window is None:
            return
        w = int(getattr(window, "width", 800))
        h = int(getattr(window, "height", 600))
        cx, cy = w // 2, h // 2
        active = self._focus is not None or self._held is not None
        color = (1.0, 0.92, 0.25) if active else (1.0, 1.0, 1.0)
        gap, arm, thick = (8, 14, 3) if active else (5, 8, 2)
        if not self._has_active_crosshair():
            window.draw_rectangle(cx - arm, cy - thick // 2, arm - gap, thick, color)
            window.draw_rectangle(cx + gap, cy - thick // 2, arm - gap, thick, color)
            window.draw_rectangle(cx - thick // 2, cy - arm, thick, arm - gap, color)
            window.draw_rectangle(cx - thick // 2, cy + gap, thick, arm - gap, color)
        if active:
            bracket = 10
            window.draw_rectangle(cx - 18, cy - 18, bracket, 2, color)
            window.draw_rectangle(cx - 18, cy - 18, 2, bracket, color)
            window.draw_rectangle(cx + 18 - bracket, cy - 18, bracket, 2, color)
            window.draw_rectangle(cx + 16, cy - 18, 2, bracket, color)
            window.draw_rectangle(cx - 18, cy + 16, bracket, 2, color)
            window.draw_rectangle(cx - 18, cy + 18 - bracket, 2, bracket, color)
            window.draw_rectangle(cx + 18 - bracket, cy + 16, bracket, 2, color)
            window.draw_rectangle(cx + 16, cy + 18 - bracket, 2, bracket, color)
        text = self.prompt_text
        if text:
            window.draw_text(
                text, cx, cy + 36, color=color, font_size=22,
                anchor_x="center", anchor_y="top",
            )
        if self._speed_scale < 0.85:
            window.draw_text(
                "SLOW", cx, h - 36, color=(0.85, 0.55, 0.2), font_size=18,
                anchor_x="center", anchor_y="bottom",
            )


def create_character(
    position: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    color=None,
    walk_speed: float = 10.0,
    height: float = 1.8,
    radius: float = 0.35,
    visible: bool = False,
):
    """GameObject with mesh, capsule, rigidbody, and :class:`CharacterController3D`.

    The mesh is hidden by default so a first-person camera is not inside a cube.
    """
    from engine.d3.object3d import create_cube
    from engine.types import Color

    go = create_cube(size=1.0, position=position, color=color or Color.ORANGE)
    go.name = "Character"
    go.transform.scale_xyz = (radius * 2.0, height, radius * 2.0)
    from engine.d3.object3d import Object3D
    mesh = go.get_component(Object3D)
    if mesh is not None:
        mesh.visible = bool(visible)
    ctrl = CharacterController3D(
        walk_speed=walk_speed, radius=radius, height=height,
    )
    go.add_component(CapsuleCollider3D(radius=1.0, height=1.0))
    go.add_component(ctrl)
    ctrl._ensure_body()
    return go


def create_crate(
    position: Tuple[float, float, float] = (0.0, 0.5, 0.0),
    mass: float = 20.0,
    size: float = 0.7,
    color=None,
    holdable: bool = True,
    name: str = "Crate",
    friction: Optional[float] = None,
    contact_slow: float = 1.0,
):
    """Dynamic box the player can push (and optionally pick up)."""
    from engine.d3.interactable import Interactable
    from engine.d3.object3d import create_cube
    from engine.d3.physics.collider import BoxCollider3D
    from engine.types import Color

    go = create_cube(size=1.0, position=position, color=color or Color.GOLD)
    go.name = name
    go.transform.scale = size
    rb = Rigidbody3D(use_gravity=True)
    rb.mass = float(mass)
    rb.drag = 1.2
    rb.angular_drag = 2.5
    rb.restitution = 0.05
    col = BoxCollider3D()
    col.bounciness = 0.05
    if friction is None:
        col.static_friction = 0.55
        col.dynamic_friction = 0.4
    else:
        col.static_friction = float(friction)
        col.dynamic_friction = float(friction)
    col.contact_slow = float(contact_slow)
    go.add_component(rb)
    go.add_component(col)
    go.add_component(Interactable(prompt="Pick up" if holdable else "Use", holdable=holdable))
    return go
