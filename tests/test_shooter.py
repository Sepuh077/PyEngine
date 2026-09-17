"""Hitscan / projectile / health — 3D shooter building blocks."""
import math

import numpy as np

from engine.component import Time
from engine.d3.health import Health
from engine.d3.object3d import create_cube
from engine.d3.physics.character import CharacterController3D
from engine.d3.physics.collider import BoxCollider3D
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.scene import Scene3D
from engine.d3.weapon import (
    FireMode,
    Projectile,
    Shooter,
    Weapon,
    apply_explosion,
    apply_spread,
    create_shooter,
    create_target,
    hitscan,
)
from engine.types import Vector3


def _refresh(obj):
    obj.transform._compute_world_transform()
    for col in obj.get_components(BoxCollider3D):
        col._transform_dirty = True
        col.update_bounds()


def test_health_damage_and_death():
    hp = Health(max_health=50)
    assert hp.is_alive
    applied = hp.apply_damage(20)
    assert applied == 20
    assert hp.current == 30
    died = []
    hp.on_died = lambda h, src: died.append(src)
    hp.apply_damage(100)
    assert not hp.is_alive
    assert died == [None]
    assert hp.apply_damage(10) == 0.0


def test_health_friendly_fire_blocked():
    a = create_cube(1.0)
    b = create_cube(1.0)
    ha = Health(max_health=40, team=3)
    hb = Health(max_health=40, team=3)
    a.add_component(ha)
    b.add_component(hb)
    assert hb.apply_damage(15, source=ha) == 0.0
    assert hb.current == 40
    hb.friendly_fire = True
    assert hb.apply_damage(15, source=ha) == 15.0


def test_health_heal_clamps():
    hp = Health(max_health=10)
    hp.apply_damage(4)
    assert hp.heal(100) == 4
    assert hp.current == 10


def test_apply_spread_zero_is_identity():
    d = np.array([0.0, 0.0, -1.0])
    out = apply_spread(d, 0.0)
    np.testing.assert_allclose(out, d, atol=1e-8)


def test_apply_spread_stays_in_cone():
    rng = __import__("random").Random(0)
    d = np.array([0.0, 0.0, -1.0])
    for _ in range(20):
        out = apply_spread(d, 8.0, rng=rng)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(out, d))))))
        assert angle <= 8.0 + 1e-4


def test_hitscan_hits_box_and_ignores_shooter():
    scene = Scene3D()
    shooter = create_cube(1.0, position=(0, 1, 0))
    shooter.add_component(BoxCollider3D())
    scene.add_object(shooter)
    _refresh(shooter)
    target = create_target(position=(0, 1, -6), health=40, size=1.0)
    scene.add_object(target)
    _refresh(target)

    miss_self = hitscan((0, 1, 0), (0, 0, -1), scene, max_distance=1.2, ignore=(shooter,))
    assert miss_self is None

    hit = hitscan((0, 1, 0), (0, 0, -1), scene, max_distance=20, ignore=(shooter,))
    assert hit is not None
    assert hit.collider.game_object is target
    assert hit.distance < 7.0


def test_weapon_consumes_ammo_and_respects_fire_rate():
    scene = Scene3D()
    dummy = create_target(position=(0, 1, -4), size=1.2)
    scene.add_object(dummy)
    _refresh(dummy)

    gun = Weapon.rifle()
    gun.spread = 0.0
    gun.rng.seed(1)
    r1 = gun.fire((0, 1, 0), (0, 0, -1), scene)
    assert r1.fired
    assert gun.ammo == 29
    r2 = gun.fire((0, 1, 0), (0, 0, -1), scene)
    assert not r2.fired
    gun.tick(1.0)
    r3 = gun.fire((0, 1, 0), (0, 0, -1), scene)
    assert r3.fired
    assert gun.ammo == 28
    assert dummy.get_component(Health).current < 40


def test_semi_auto_needs_release():
    gun = Weapon.shotgun()
    gun.spread = 0.0
    r1 = gun.fire((0, 1, 0), (0, 0, -1), None, held=False)
    assert r1.fired
    gun.tick(2.0)
    r2 = gun.fire((0, 1, 0), (0, 0, -1), None, held=True)
    assert not r2.fired
    gun.release_trigger()
    r3 = gun.fire((0, 1, 0), (0, 0, -1), None, held=False)
    assert r3.fired


def test_reload_moves_reserve_into_mag():
    gun = Weapon.rifle()
    gun.ammo = 5
    gun.reserve = 40
    assert gun.reload()
    assert gun.is_reloading
    gun.tick(0.1)
    assert gun.ammo == 5
    gun.tick(2.0)
    assert gun.ammo == 30
    assert gun.reserve == 15


def test_empty_mag_auto_reloads():
    gun = Weapon.rifle()
    gun.ammo = 0
    gun.reserve = 30
    r = gun.fire((0, 0, 0), (0, 0, -1), None)
    assert not r.fired
    assert gun.is_reloading


def test_shotgun_fires_multiple_pellets():
    scene = Scene3D()
    wall = create_cube(1.0, position=(0, 1, -8))
    wall.transform.scale_xyz = (8, 4, 0.4)
    wall.add_component(Rigidbody3D(is_static=True, use_gravity=False))
    wall.add_component(BoxCollider3D())
    scene.add_object(wall)
    _refresh(wall)

    gun = Weapon.shotgun()
    gun.spread = 0.0
    gun.rng.seed(2)
    result = gun.fire((0, 1, 0), (0, 0, -1), scene)
    assert result.fired
    assert len(result.hits) == 8


def test_create_shooter_wires_weapons_and_health():
    go = create_shooter(position=(0, 1, 0), health=80, weapons=("rifle", "shotgun"))
    hp = go.get_component(Health)
    shooter = go.get_component(Shooter)
    guns = go.get_components(Weapon)
    assert hp is not None
    assert hp.current == 80
    assert hp.team == 1
    assert shooter is not None
    assert len(guns) == 2
    assert shooter.current.display_name == "Rifle"
    shooter.cycle(1)
    assert shooter.current.display_name == "Shotgun"


def test_shooter_hitscan_damages_target():
    scene = Scene3D()
    player = create_shooter(position=(0, 1.2, 0), weapons=("rifle",))
    scene.add_object(player)
    ctrl = player.get_component(CharacterController3D)
    ctrl.set_look(0.0, 0.0)
    # Eye is ~0.65 above the body center — make the dummy tall enough to hit.
    target = create_target(position=(0, 1.85, -6), health=40, size=1.6)
    scene.add_object(target)
    _refresh(target)

    shooter = player.get_component(Shooter)
    gun = shooter.current
    gun.spread = 0.0
    gun.rng.seed(0)
    result = shooter.fire(held=False)
    assert result.fired
    assert target.get_component(Health).current < 40
    assert result.recoil_pitch > 0.0


def test_projectile_impacts_and_damages():
    scene = Scene3D()
    target = create_target(position=(0, 1, -3), health=80, size=1.4)
    scene.add_object(target)
    _refresh(target)

    go = create_cube(0.1, position=(0, 1, 0))
    proj = Projectile(
        velocity=(0.0, 0.0, -40.0),
        damage=25.0,
        life=1.0,
        impulse=0.0,
    )
    go.add_component(proj)
    scene.add_object(go)
    Time.delta_time = 1.0 / 60.0
    for _ in range(20):
        if not proj._alive:
            break
        proj.update()
    assert not proj._alive
    assert target.get_component(Health).current == 55


def test_explosion_falloff_and_ignore():
    scene = Scene3D()
    near = create_target(position=(0, 1, 0), health=100, size=0.4, name="near")
    far = create_target(position=(4, 1, 0), health=100, size=0.4, name="far")
    scene.add_object(near)
    scene.add_object(far)
    apply_explosion((0, 1, 0), 2.0, 50.0, scene)
    assert near.get_component(Health).current < 100
    assert far.get_component(Health).current == 100


def test_rocket_preset_is_projectile():
    w = Weapon.rocket()
    assert w.fire_mode == FireMode.PROJECTILE
    assert w.explosion_radius > 1.0


def test_create_target_destroy_on_death():
    scene = Scene3D()
    t = create_target(position=(0, 1, 0), health=10)
    scene.add_object(t)
    t.get_component(Health).apply_damage(20)
    assert t in scene._deferred_destroy
