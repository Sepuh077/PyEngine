"""Weapon crosshair: per-weapon base angle, bloom, styles and customization."""
import os

import pygame
import pytest

from engine.d3.crosshair import (
    CROSSHAIR_ASSET_DIR,
    Crosshair,
    CrosshairStyle,
    angle_to_pixels,
    get_crosshair_style,
    list_crosshair_styles,
    register_crosshair_style,
)
from engine.d3.scene import Scene3D
from engine.d3.weapon import Shooter, Weapon, create_shooter, create_target


class FakeWindow:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.calls = []
        self._current_scene = None

    def _mark_2d(self):
        self.calls.append(("mark",))

    def draw_rectangle(self, x, y, w, h, color, border_width=0):
        self.calls.append(("rect", x, y, w, h, tuple(color)))

    def draw_line(self, start, end, color, width=2, aa=True):
        self.calls.append(("line", start, end, tuple(color)))

    def draw_circle(self, x, y, radius, color, border_width=2, aa=True):
        self.calls.append(("circle", x, y, radius, tuple(color)))

    def draw_image(self, image, x, y, scale=1.0, alpha=1.0):
        self.calls.append(("image", image, x, y))

    def draw_text(self, *args, **kwargs):
        self.calls.append(("text",))


@pytest.fixture(autouse=True)
def _pygame():
    if not pygame.get_init():
        pygame.init()
    yield


def _shooter(weapons=("sniper", "pistol", "rifle", "shotgun", "rocket")):
    scene = Scene3D()
    player = scene.add_object(create_shooter(position=(0, 1.2, 0), weapons=weapons))
    shooter = player.get_component(Shooter)
    shooter.start()
    return scene, shooter


def _fire(shooter):
    gun = shooter.current
    gun._cooldown = 0.0
    gun.release_trigger()
    return shooter.fire()


def test_per_weapon_default_base_angles_and_styles():
    expected = {
        "sniper": (0.0, "sniper"),
        "pistol": (0.45, "plus"),
        "rifle": (1.15, "cross"),
        "shotgun": (4.0, "brackets"),
        "rocket": (1.7, "target"),
    }
    scene, shooter = _shooter(tuple(expected))
    ch = shooter.crosshair
    for i, (name, (base, style)) in enumerate(expected.items()):
        shooter.select(i)
        ch.update(0.0)
        assert ch.base_angle == pytest.approx(base)
        assert ch.angle == pytest.approx(base)
        assert ch.style.name == style
    assert Weapon.sniper().crosshair_settings.base_angle == 0.0
    assert Weapon.shotgun().crosshair_settings.base_angle > Weapon.rifle().crosshair_settings.base_angle


def test_set_crosshair_on_weapon():
    scene, shooter = _shooter(("rifle",))
    gun = shooter.current
    assert gun.set_crosshair(base_angle=2.5, style="dot", bloom_per_shot=1.0) is gun
    ch = shooter.crosshair
    assert ch.base_angle == pytest.approx(2.5)
    assert ch.style.name == "dot"
    assert ch.bloom_per_shot == pytest.approx(1.0)
    gun.set_crosshair(base_max_angle=0.8)
    assert ch.base_angle == pytest.approx(0.8)
    gun.set_crosshair(color=(0.2, 1.0, 0.2), arm_style="x")
    assert ch.color[:3] == pytest.approx((0.2, 1.0, 0.2))
    assert ch.arm_style == "x"
    with pytest.raises(TypeError):
        gun.set_crosshair(not_an_option=1)


def test_bloom_after_shot_and_decay_to_base():
    scene, shooter = _shooter(("rifle",))
    ch = shooter.crosshair
    ch.movement_enabled = False
    ch.jump_enabled = False
    base = ch.base_angle
    result = _fire(shooter)
    assert result.fired
    assert ch.bloom > 0.0
    assert ch.angle == pytest.approx(base + ch.bloom_per_shot)
    bloomed = ch.angle
    ch.update(ch.recovery_delay + 0.04)
    assert base < ch.angle < bloomed
    for _ in range(120):
        shooter.update()
    assert ch.bloom == pytest.approx(0.0)
    assert ch.angle == pytest.approx(base)


def test_bloom_is_capped_and_first_shot_blooms():
    scene = Scene3D()
    player = scene.add_object(create_shooter(position=(0, 1.2, 0), weapons=("rifle",)))
    shooter = player.get_component(Shooter)
    # No HUD draw before the first shot.
    _fire(shooter)
    ch = shooter.crosshair
    ch.movement_enabled = False
    ch.jump_enabled = False
    assert ch.bloom > 0.0
    for _ in range(20):
        _fire(shooter)
    assert ch.bloom == pytest.approx(ch.max_bloom)


def test_failed_shot_does_not_bloom():
    scene, shooter = _shooter(("rifle",))
    ch = shooter.crosshair
    gun = shooter.current
    gun.ammo = 0
    gun.reserve = 0
    result = shooter.fire()
    assert not result.fired
    assert ch.bloom == 0.0


def test_standalone_crosshair_bloom_and_recovery():
    ch = Crosshair(base_angle=1.0, style="cross", bloom_per_shot=0.5, recovery_speed=2.0, recovery_delay=0.0)
    assert ch.angle == pytest.approx(1.0)
    ch.on_fire()
    assert ch.angle == pytest.approx(1.5)
    ch.update(0.1)
    assert ch.angle == pytest.approx(1.3)
    ch.update(1.0)
    assert ch.angle == pytest.approx(1.0)


def test_weapon_attached_crosshair_recovers():
    scene = Scene3D()
    gun = Weapon.shotgun()
    ch = Crosshair(weapon=gun)
    assert ch.base_angle == pytest.approx(4.0)
    gun.fire((0, 1, 0), (0, 0, -1), scene)
    assert ch.bloom > 0.0
    for _ in range(200):
        gun.tick(1.0 / 60.0)
    assert ch.bloom == pytest.approx(0.0)


def test_switching_weapon_uses_that_weapons_settings():
    scene, shooter = _shooter(("sniper", "shotgun"))
    ch = shooter.crosshair
    _fire(shooter)
    assert ch.bloom > 0.0
    shooter.select(1)
    ch.update(0.0)
    assert ch.base_angle == pytest.approx(4.0)
    assert ch.bloom == 0.0
    assert ch.style.name == "brackets"


def test_style_selection():
    ch = Crosshair(base_angle=1.0, style="cross")
    names = list_crosshair_styles()
    for name in ("dot", "plus", "cross", "sniper", "brackets", "target", "reactor_star"):
        assert name in names
        ch.style = name
        assert ch.style.name == name
    for name in names:
        style = get_crosshair_style(name)
        if style.sprite is not None:
            assert os.path.isfile(style.sprite)
    ch.style = CrosshairStyle("mine", sprite=os.path.join(CROSSHAIR_ASSET_DIR, "kenney_dot.png"))
    assert ch.style.name == "mine"
    with pytest.raises(KeyError):
        ch.style = "does-not-exist"


def test_style_change_keeps_look_overrides():
    scene, shooter = _shooter(("rifle", "shotgun"))
    ch = shooter.crosshair
    ch.color = (1.0, 0.0, 0.0)
    ch.thickness = 4
    ch.style = "dot"
    assert ch.style.name == "dot"
    assert ch.color[:3] == pytest.approx((1.0, 0.0, 0.0))
    assert ch.thickness == pytest.approx(4)
    shooter.current.set_crosshair(style="ring")
    assert ch.color[:3] == pytest.approx((1.0, 0.0, 0.0))
    ch.reset_look()
    assert ch.color[:3] == pytest.approx((1.0, 1.0, 1.0))

    gun = shooter.current
    gun.set_crosshair(color=(0.0, 0.5, 1.0))
    gun.set_crosshair(style="hex")
    assert ch.style.name == "hex"
    assert ch.color[:3] == pytest.approx((0.0, 0.5, 1.0))


def test_custom_draw_callback_and_custom_style():
    seen = []
    ch = Crosshair(base_angle=1.0, style="cross")
    win = FakeWindow()
    ch.draw_callback = lambda crosshair, window: seen.append((crosshair, window))
    ch.draw(win)
    assert seen == [(ch, win)]
    assert win.calls == []

    drawn = []
    custom = CrosshairStyle("laser_test", sprite=None, arm_style="x",
                            custom_draw=lambda crosshair, window: drawn.append(crosshair.style.name))
    register_crosshair_style(custom)
    ch2 = Crosshair(base_angle=1.0, style="laser_test")
    ch2.draw(win)
    assert drawn == ["laser_test"]

    ch3 = Crosshair(base_angle=1.0, style="cross")
    win3 = FakeWindow()
    ch3.draw(win3)
    kinds = [c[0] for c in win3.calls]
    assert "rect" in kinds
    assert "image" in kinds


def test_every_bundled_style_draws():
    win = FakeWindow()
    for name in list_crosshair_styles():
        ch = Crosshair(base_angle=1.5, style=name)
        win.calls.clear()
        ch.draw(win)
        if ch.center_sprite is not None:
            assert any(c[0] == "image" for c in win.calls), name


def test_sniper_closed_at_rest_opens_after_shot():
    scene, shooter = _shooter(("sniper",))
    ch = shooter.crosshair
    win = FakeWindow()
    ch.draw(win)
    assert not any(c[0] == "rect" for c in win.calls)
    _fire(shooter)
    win.calls.clear()
    ch.draw(win)
    assert any(c[0] == "rect" for c in win.calls)


def test_firing_spread_unchanged_by_default():
    scene, shooter = _shooter(("rifle",))
    gun = shooter.current
    spread = gun.spread
    assert gun._crosshair_spread() == pytest.approx(spread)
    _fire(shooter)
    assert gun._crosshair_spread() == pytest.approx(spread)
    shooter.crosshair.drive_spread = True
    assert gun._crosshair_spread() == pytest.approx(shooter.crosshair.angle)


def test_angle_to_pixels_grows_with_angle():
    assert angle_to_pixels(0.0, 720, 60) == pytest.approx(0.0)
    assert angle_to_pixels(4.0, 720, 60) > angle_to_pixels(1.0, 720, 60) > 0.0


def test_hide_and_show():
    ch = Crosshair()
    win = FakeWindow()
    ch.hide()
    ch.draw(win)
    assert win.calls == []
    ch.show()
    ch.draw(win)
    assert win.calls


def _fire_sequence(enabled):
    scene = Scene3D()
    player = scene.add_object(create_shooter(position=(0, 1.2, 0), weapons=("rifle", "shotgun", "rocket", "sniper")))
    target = scene.add_object(create_target(position=(0, 1.2, -6), health=500, size=1.5))
    for obj in (player, target):
        obj.transform._compute_world_transform()
    shooter = player.get_component(Shooter)
    shooter.start()
    shooter.crosshair.enabled = enabled
    out = []
    for i in range(4):
        shooter.select(i)
        gun = shooter.current
        gun.rng.seed(7)
        for _ in range(3):
            gun._cooldown = 0
            gun.release_trigger()
            res = shooter.fire()
            out.append((res.fired, round(res.damage, 6), len(res.hits), gun.ammo, round(res.recoil_pitch, 6)))
            shooter.update()
    return out


def test_default_firing_unchanged_by_crosshair():
    assert _fire_sequence(True) == _fire_sequence(False)


def test_pistol_bloom_moves_arms_outside_center_sprite():
    class _Win:
        height = 720
        _current_scene = None

    scene, shooter = _shooter(("pistol", "rifle", "sniper", "shotgun"))
    ch = shooter.crosshair
    ch.movement_enabled = False
    ch.jump_enabled = False
    ch.fov = 82.0
    win = _Win()
    for i in range(4):
        shooter.select(i)
        ch.reset()
        ch.update(0.0)
        rest = ch.gap_pixels(win)
        gun = shooter.current
        gun._cooldown = 0.0
        gun.release_trigger()
        assert shooter.fire().fired
        fired = ch.gap_pixels(win)
        if i == 0:
            assert fired - rest >= 8.0, (gun.display_name, rest, fired)
        else:
            assert fired > rest, (gun.display_name, rest, fired)
    a = Weapon.pistol().crosshair_settings
    b = Weapon.pistol().crosshair_settings
    assert a.look is not b.look
