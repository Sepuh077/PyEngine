"""Rigidbody character controller — freeze rotation, ground, jump, move."""
import math

from engine.component import Time
from engine.d3.object3d import create_cube, create_plane
from engine.d3.physics.character import CharacterController3D, create_character
from engine.d3.physics.collider import BoxCollider3D, CapsuleCollider3D
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.scene import Scene3D
from engine.types import Vector3


def test_freeze_rotation_kills_spin():
    go = create_cube(1.0, position=(0, 2, 0))
    rb = Rigidbody3D(use_gravity=False)
    rb.freeze_rotation = True
    rb.angular_velocity = Vector3(4, 2, 1)
    go.add_component(rb)
    Time.delta_time = 1.0 / 60.0
    rb.update()
    w = rb.angular_velocity
    assert abs(float(w.x)) < 1e-6
    assert abs(float(w.y)) < 1e-6
    assert abs(float(w.z)) < 1e-6


def test_never_sleep_refuses_sleep():
    rb = Rigidbody3D(use_gravity=False)
    rb.never_sleep = True
    rb.sleep()
    assert rb.is_sleeping is False


def test_create_character_wires_body():
    from engine.d3.object3d import Object3D

    go = create_character(position=(0, 2, 0))
    rb = go.get_component(Rigidbody3D)
    col = go.get_component(CapsuleCollider3D)
    ctrl = go.get_component(CharacterController3D)
    mesh = go.get_component(Object3D)
    assert rb is not None
    assert col is not None
    assert ctrl is not None
    assert rb.freeze_rotation is True
    assert rb.never_sleep is True
    assert col.bounciness == 0.0
    assert mesh is not None
    assert mesh.visible is False


def test_move_input_builds_horizontal_velocity():
    scene = Scene3D()
    floor = create_plane(20, 20)
    floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
    floor.add_component(BoxCollider3D())
    scene.add_object(floor)

    player = create_character(position=(0, 1.0, 0))
    scene.add_object(player)
    ctrl = player.get_component(CharacterController3D)
    rb = player.get_component(Rigidbody3D)
    rb.use_gravity = False
    rb.velocity = Vector3.zero()

    # Fake a ground hit so locomotion uses ground accel
    class _Hit:
        point = __import__("numpy").array([0.0, 0.0, 0.0], dtype=float)
        normal = __import__("numpy").array([0.0, 1.0, 0.0], dtype=float)

    ctrl._probe_ground = lambda cols: _Hit()
    ctrl._was_grounded = True
    ctrl.set_look(0.0, 0.0)
    ctrl.set_move_input(0.0, 1.0)

    Time.delta_time = 1.0 / 60.0
    for _ in range(20):
        ctrl.fixed_update()

    vel = rb.velocity
    # Looking yaw=0 → planar forward is -Z
    assert float(vel.z) < -1.0
    assert abs(float(vel.x)) < 0.5


def test_jump_requires_ground_or_coyote():
    go = create_character(position=(0, 5, 0))
    ctrl = go.get_component(CharacterController3D)
    rb = go.get_component(Rigidbody3D)
    rb.use_gravity = False
    rb.velocity = Vector3.zero()
    ctrl._grounded = False
    ctrl._coyote = 0.0
    ctrl.jump()
    Time.delta_time = 1.0 / 60.0
    ctrl.fixed_update()
    assert float(rb.velocity.y) < 0.5

    ctrl._coyote = 0.2
    ctrl.jump()
    ctrl.fixed_update()
    assert float(rb.velocity.y) > 5.0


def test_jump_is_not_snapped_back_to_floor():
    """Ground snap used to recapture the body one frame after jump."""
    import numpy as np

    go = create_character(position=(0, 1.0, 0))
    ctrl = go.get_component(CharacterController3D)
    rb = go.get_component(Rigidbody3D)
    rb.use_gravity = False
    rb.velocity = Vector3.zero()

    class _Hit:
        point = np.array([0.0, 0.1, 0.0], dtype=float)
        normal = np.array([0.0, 1.0, 0.0], dtype=float)

    ctrl._probe_ground = lambda cols: _Hit()
    ctrl._was_grounded = True
    Time.delta_time = 1.0 / 60.0
    ctrl.fixed_update()
    y0 = float(go.transform.position.y)
    ctrl.jump()
    peak = y0
    for _ in range(15):
        ctrl.fixed_update()
        go.transform.move(0.0, float(rb.velocity.y) * Time.delta_time, 0.0)
        peak = max(peak, float(go.transform.position.y))
    assert float(rb.velocity.y) > 5.0
    assert not ctrl.is_grounded
    assert peak > y0 + 0.45


def test_ground_probe_hits_zero_thickness_plane():
    """create_plane + BoxCollider is a flat slab; the ray must still see it."""
    from engine.d3.physics.character import collect_scene_colliders

    scene = Scene3D()
    floor = create_plane(20, 20)
    floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
    floor.add_component(BoxCollider3D())
    scene.add_object(floor)
    floor.get_component(BoxCollider3D).update_bounds()

    player = create_character(position=(0, 0.9, 0))
    scene.add_object(player)
    ctrl = player.get_component(CharacterController3D)
    player.get_component(CapsuleCollider3D).update_bounds()
    hit = ctrl._probe_ground(collect_scene_colliders(scene, ignore=(player,)))
    assert hit is not None
    assert float(hit.normal[1]) > 0.7


def test_jump_from_plane_floor_lifts():
    from engine.d3.window import Window3D

    class _Headless(Window3D):
        def __init__(self):
            self.objects = []
            self._current_scene = None

        def _active_objects(self):
            return self.objects

    scene = Scene3D()
    floor = create_plane(20, 20)
    floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
    floor.add_component(BoxCollider3D())
    scene.add_object(floor)
    player = create_character(position=(0, 1.2, 0))
    scene.add_object(player)
    ctrl = player.get_component(CharacterController3D)
    rb = player.get_component(Rigidbody3D)
    win = _Headless()
    win.objects = scene.objects
    win._current_scene = scene
    Time.delta_time = 1.0 / 60.0
    for _ in range(60):
        ctrl.fixed_update()
        rb.update()
        win._process_collisions()
    assert ctrl.is_grounded
    y0 = float(player.transform.position.y)
    ctrl.jump()
    peak = y0
    for _ in range(25):
        ctrl.fixed_update()
        rb.update()
        win._process_collisions()
        peak = max(peak, float(player.transform.position.y))
    assert peak > y0 + 0.4, f"expected a jump, y0={y0:.3f} peak={peak:.3f}"


def test_crouch_shortens_capsule_and_keeps_feet():
    go = create_character(position=(0, 1.0, 0))
    ctrl = go.get_component(CharacterController3D)
    y0 = float(go.transform.position.y)
    h0 = float(go.transform.scale_xyz.y)
    Time.delta_time = 1.0 / 60.0
    ctrl.set_crouch(True)
    for _ in range(30):
        ctrl.fixed_update()
    assert ctrl.is_crouching
    assert float(go.transform.scale_xyz.y) < h0 - 0.3
    # Feet stay near the same height (center drops with half-height)
    y1 = float(go.transform.position.y)
    assert y1 < y0
    assert (y0 - ctrl.height * 0.5) - (y1 - ctrl._current_height * 0.5) < 0.15


def test_ceiling_blocks_stand():
    scene = Scene3D()
    player = create_character(position=(0, 0.6, 0))
    scene.add_object(player)
    ctrl = player.get_component(CharacterController3D)
    ctrl.set_crouch(True)
    Time.delta_time = 1.0 / 60.0
    for _ in range(30):
        ctrl.fixed_update()

    roof = create_cube(1.0, position=(0, 1.15, 0))
    roof.transform.scale_xyz = (2.0, 0.2, 2.0)
    roof.add_component(BoxCollider3D())
    scene.add_object(roof)
    roof.get_component(BoxCollider3D).update_bounds()

    ctrl.set_crouch(False)
    for _ in range(20):
        ctrl.fixed_update()
    assert ctrl.is_crouching


def test_create_crate_has_mass_and_interactable():
    from engine.d3.interactable import Interactable
    from engine.d3.physics.character import create_crate

    crate = create_crate(position=(0, 1, 0), mass=42)
    rb = crate.get_component(Rigidbody3D)
    inter = crate.get_component(Interactable)
    assert rb is not None
    assert abs(float(rb.mass) - 42.0) < 1e-6
    assert rb.is_static is False
    assert inter is not None
    assert inter.holdable is True


def test_interactable_use_callback():
    from engine.d3.interactable import Interactable

    hits = []
    inter = Interactable(prompt="Press", on_use=lambda i, u: hits.append(u))
    inter.use("player")
    assert hits == ["player"]


def test_pickup_and_drop():
    from engine.d3.interactable import Interactable
    from engine.d3.physics.character import create_crate

    player = create_character(position=(0, 1, 0))
    ctrl = player.get_component(CharacterController3D)
    crate = create_crate(position=(0, 1, -2), mass=10)
    inter = crate.get_component(Interactable)
    assert ctrl.pickup(inter) is True
    assert ctrl.held is crate
    assert crate.get_component(Rigidbody3D).is_kinematic is True
    ctrl.drop(throw=False)
    assert ctrl.held is None
    assert crate.get_component(Rigidbody3D).is_kinematic is False


def test_high_friction_contact_slows_character():
    player = create_character(position=(0, 1, 0))
    ctrl = player.get_component(CharacterController3D)
    col = player.get_component(CapsuleCollider3D)
    other = BoxCollider3D()
    other.static_friction = 1.0
    other.dynamic_friction = 1.0
    other.contact_slow = 0.15
    col._current_collisions = {other}
    ctrl._update_contact_slow()
    assert ctrl.speed_scale < 0.25

    other.static_friction = 0.4
    other.dynamic_friction = 0.4
    other.contact_slow = 1.0
    ctrl._update_contact_slow()
    assert ctrl.speed_scale > 0.99


def test_prompt_text_for_use_and_hold():
    from engine.d3.interactable import Interactable
    from engine.d3.physics.character import create_crate

    player = create_character(position=(0, 1, 0))
    ctrl = player.get_component(CharacterController3D)
    assert ctrl.prompt_text == ""
    crate = create_crate(position=(0, 1, -1), mass=5)
    inter = crate.get_component(Interactable)
    ctrl._focus = inter
    assert "Pick up" in ctrl.prompt_text
    ctrl.pickup(inter)
    assert "Drop" in ctrl.prompt_text


def test_look_vectors_are_orthonormal():
    ctrl = CharacterController3D()
    ctrl.set_look(math.radians(45), math.radians(10))
    f = ctrl.look_forward
    r = ctrl.planar_right
    pf = ctrl.planar_forward
    import numpy as np
    assert abs(float(np.linalg.norm(f)) - 1.0) < 1e-5
    assert abs(float(np.dot(r, pf))) < 1e-5
    assert abs(float(r[1])) < 1e-8


def _fall_speed(wall, speed_into_wall=0.0, push=True):
    """Vertical speed of a character after falling 0.5 s, optionally against a wall."""
    from engine.d3.window import Window3D

    class _Headless(Window3D):
        def __init__(self):
            self.objects = []
            self._current_scene = None

        def _active_objects(self):
            return self.objects

    scene = Scene3D()
    if wall:
        block = create_cube(1.0, position=(0, 5, -1.0))
        block.transform.scale_xyz = (10, 20, 1)
        block.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        block.add_component(BoxCollider3D())
        scene.add_object(block)
    player = create_character(position=(0, 10, 0.0 if speed_into_wall == 0 else 0.6))
    scene.add_object(player)
    ctrl = player.get_component(CharacterController3D)
    rb = player.get_component(Rigidbody3D)
    win = _Headless()
    win.objects = scene.objects
    win._current_scene = scene
    ctrl.set_look(0.0, 0.0)
    ctrl.set_move_input(0.0, 1.0 if push else 0.0)
    rb.velocity = Vector3(0, 0, -speed_into_wall)
    Time.delta_time = 1.0 / 60.0
    for _ in range(30):
        ctrl.fixed_update()
        rb.update()
        win._process_collisions()
    if wall:
        assert float(player.transform.position.z) < 0.0, "character never reached the wall"
    return -float(rb.velocity.y)


def test_wall_contact_does_not_slow_falling():
    free = _fall_speed(False)
    assert free > 4.0
    assert abs(_fall_speed(True) - free) < 0.05
    assert abs(_fall_speed(True, speed_into_wall=8.0) - free) < 0.05


def test_character_contacts_are_frictionless():
    from engine.d3.physics.types import PhysicsMaterialCombine

    col = create_character(position=(0, 1, 0)).get_component(CapsuleCollider3D)
    wall = BoxCollider3D()
    for attr in ("static_friction", "dynamic_friction"):
        assert PhysicsMaterialCombine.combine(
            getattr(col, attr), getattr(wall, attr), col.friction_combine, wall.friction_combine) == 0.0
