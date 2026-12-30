"""Named input actions, contexts, rebinding and component integration."""
import json
import math

import pygame
import pytest

from engine import events as ev
from engine.component import Script, Time
from engine.gameobject import GameObject
from engine.input import Input, InputMap, Keys, MouseButtons, actions
from engine.input import gamepad as gp
from engine.input.actions import control, frame, label, reset


def clear_input():
    Input._keys_pressed.clear()
    Input._mouse_buttons.clear()
    Input._update_frame_start()


@pytest.fixture(autouse=True)
def clean():
    saved = {k: v for k, v in vars(Time).items() if isinstance(v, (int, float))}
    reset()
    ev.reset()
    clear_input()
    gp.gamepads.reset()
    gp.gamepads.auto_detect = False
    yield
    reset()
    ev.reset()
    clear_input()
    gp.gamepads.reset()
    gp.gamepads.auto_detect = True
    for k, v in saved.items():
        setattr(Time, k, v)


def down(key):
    Input._keys_pressed.add(key)
    Input._keys_down_this_frame.add(key)


def up(key):
    Input._keys_pressed.discard(key)
    Input._keys_up_this_frame.add(key)


def step(m=actions, dt=1 / 60, scene=None):
    m.update(dt, scene)
    Input._update_frame_start()


def test_button_edges_live():
    actions.use_preset("fps")
    down(Keys.SPACE)
    assert actions.pressed("jump") and actions.just_pressed("jump")
    Input._update_frame_start()
    assert actions.pressed("jump") and not actions.just_pressed("jump")
    up(Keys.SPACE)
    assert actions.just_released("jump") and not actions.pressed("jump")


def test_tap_within_one_frame():
    actions.use_preset("fps")
    down(Keys.E)
    up(Keys.E)
    assert actions.just_pressed("interact") and actions.just_released("interact")


def test_multiple_bindings_and_mouse():
    m = InputMap()
    m.add("use", ["e", "f", "mouse:right"])
    down(Keys.E)
    Input._update_frame_start()
    down(Keys.F)
    assert not m.just_pressed("use")
    up(Keys.E)
    assert m.pressed("use") and not m.just_released("use")
    clear_input()
    Input._mouse_buttons.add(MouseButtons.RIGHT)
    assert m.value("use") == 1.0


def test_vector_composite_and_axis():
    m = InputMap()
    m.add("move", "wasd")
    m.add("turn", {"negative": "q", "positive": "e"})
    assert m["move"].type == "vector" and m["turn"].type == "axis"
    down(Keys.W)
    assert m.vector("move") == (0.0, 1.0)
    down(Keys.D)
    x, y = m.vector("move")
    assert math.hypot(x, y) == pytest.approx(1.0) and x > 0
    down(Keys.Q)
    assert m.value("turn") == -1.0


def test_mouse_look_and_wheel():
    actions.use_preset("fps")
    Input._mouse_delta = (10, 20)
    x, y = actions.vector("look")
    assert x == pytest.approx(0.03) and y == pytest.approx(-0.06)
    actions["look"].invert_y = True
    actions["look"].sensitivity = 2.0
    assert actions.vector("look") == pytest.approx((0.06, 0.12))
    Input._mouse_scroll = (0, -1)
    assert actions.just_pressed("next_weapon") and not actions.just_pressed("prev_weapon")


def test_gamepad_buttons_axes_deadzone():
    actions.use_preset("fps")
    pad = gp.gamepads.add()
    pad.set_axis("left_x", 0.1)
    assert actions.vector("move") == (0.0, 0.0)
    pad.set_axis("left_x", 1.0)
    assert actions.vector("move")[0] == pytest.approx(1.0)
    pad.buttons.add("a")
    pad.down.add("a")
    assert actions.just_pressed("jump")
    pad.begin_frame()
    pad.set_axis("rt", 0.9)
    actions.update(0.5, poll=False)
    assert actions["fire"]._prev and actions.last_device == "gamepad"
    assert actions.display("jump") == "Pad A"
    pad.set_axis("right_x", 1.0)
    actions.update(0.5, poll=False)
    assert actions.vector("look")[0] == pytest.approx(1.6)


def test_analog_edges_and_callbacks():
    m = InputMap()
    m.add("fire", "pad:rt")
    log = []
    m.on("fire", lambda a: log.append("down"))
    m.on("fire", lambda: log.append("up"), "released")
    m.on("fire", "held", lambda: log.append("held"))
    pad = gp.gamepads.add()
    pad.set_axis("rt", 1.0)
    m.update()
    m.update()
    pad.set_axis("rt", 0.0)
    m.update()
    assert log == ["down", "held", "held", "up"]


def test_second_gamepad_map():
    p1, p2 = gp.gamepads.add(), gp.gamepads.add()
    m = InputMap("fps", gamepad=1, keyboard_mouse=False)
    p1.buttons.add("a")
    down(Keys.SPACE)
    assert not m.pressed("jump")
    p2.buttons.add("a")
    assert m.pressed("jump")


def test_contexts_block_lower():
    actions.use_preset("fps")
    down(Keys.SPACE)
    assert actions.pressed("jump") and not actions.pressed("confirm")
    actions.enable("menu")
    assert not actions.pressed("jump")
    assert not actions.pressed("confirm")  # held from before the menu opened
    up(Keys.SPACE)
    step()
    down(Keys.SPACE)
    assert actions.just_pressed("confirm")
    actions.disable("menu")
    assert not actions.pressed("jump")


def test_shared_blocking_and_stack():
    m = InputMap()
    m.add("use", "e")
    m.add("jump", "space")
    m.context("vehicle", priority=5, enabled=False, block="shared").add("exit", "e")
    down(Keys.E)
    down(Keys.SPACE)
    m.push("vehicle")
    assert not m.pressed("use") and m.pressed("jump")
    m.pop()
    assert m.pressed("use")
    m.switch("vehicle")
    assert not m.is_active("gameplay")


def test_presets_have_no_conflicts():
    for name in ("fps", "generic", "topdown"):
        m = InputMap(name)
        assert "move" in m and "menu/back" in m
        assert m.all_conflicts() == []
    with pytest.raises(ValueError):
        InputMap("nope")
    with pytest.raises(KeyError):
        actions.pressed("missing")


def test_control_names():
    assert control("ESC").name == "escape" and control("lmb").name == "mouse:left"
    assert control("gamepad:cross").name == "pad:a" and control(Keys.W).name == "w"
    assert label("space") == "Space" and label("mouse:left") == "LMB"
    with pytest.raises(ValueError):
        control("notakey")


def test_json_roundtrip(tmp_path):
    actions.use_preset("fps")
    actions.rebind("jump", "j")
    actions["look"].sensitivity = 1.5
    path = actions.save(tmp_path / "input.json")
    other = InputMap.from_file(path)
    assert other["jump"].bindings[0].control.name == "j"
    assert other["look"].sensitivity == 1.5
    assert other.to_dict() == actions.to_dict()
    other.reset_bindings("jump")
    assert other.display("jump") == "Space"


def test_partial_file_and_overrides(tmp_path):
    p = tmp_path / "custom.json"
    p.write_text(json.dumps({"preset": "fps", "actions": {"jump": ["j"], "dash": "q", "aim": None}}))
    actions.load(p)
    assert "dash" in actions and "aim" not in actions and "fire" in actions
    actions.rebind("dash", "x")
    saved = actions.save(tmp_path / "user.json", overrides_only=True)
    assert list(json.loads(open(saved).read())["overrides"]) == ["gameplay/dash"]
    fresh = InputMap.from_file(p).load(saved)
    assert fresh.display("dash") == "X"


def test_conflicts_and_policies():
    actions.use_preset("fps")
    assert [c.action for c in actions.conflicts("r", "jump")] == ["reload"]
    res = actions.rebind("jump", "r", on_conflict="reject")
    assert not res and res.conflicts and actions.display("jump") == "Space"
    actions.rebind("jump", "r", on_conflict="swap")
    assert actions.display("jump") == "R" and actions.display("reload") == "Space"
    actions.rebind("move", "i", part="up")
    assert actions["move"].bindings[0].parts["up"].name == "i"
    actions.rebind("jump", "e", on_conflict="unbind")
    assert actions.display("interact", "kbm") == "Pad X"
    actions.rebind("jump", "pad:lb")
    assert actions.display("jump", "gamepad") == "Pad LB"


def test_listen_rebind():
    actions.use_preset("fps")
    results, fired = [], []
    actions.on("jump", fired.append)
    actions.listen_rebind("jump", results.append)
    down(Keys.K)
    actions.update()
    assert results[0].applied and results[0].control == "k"
    assert not fired and not actions.pressed("jump")
    Input._update_frame_start()
    up(Keys.K)
    step()
    down(Keys.K)
    step()
    assert len(fired) == 1


def test_listen_cancel_timeout_and_pad():
    actions.use_preset("fps")
    got = []
    actions.listen(got.append)
    down(Keys.ESCAPE)
    step()
    actions.listen(got.append, timeout=0.05)
    step(dt=0.1)
    actions.listen(got.append, devices=["gamepad"])
    down(Keys.A)
    step()
    gp.gamepads.add().set_axis("rt", 1.0)
    step()
    assert got == [None, None, "pad:rt"]


def test_simulate_override_processor():
    actions.use_preset("fps")
    log = []
    actions.on("jump", lambda: log.append(1))
    actions.tap("space")
    step()
    step()
    assert log == [1] and not actions.pressed("jump")
    actions.override("move", (0.5, 0))
    assert actions.vector("move") == (0.5, 0.0)
    actions.override("move", None)
    actions["move"].processor = lambda v, a: (v[0] * 0.5, v[1] * 0.5)
    actions.simulate("w")
    step()
    assert actions.vector("move") == (0.0, 0.5)


def test_callbacks_die_with_owner():
    from engine.scene import Scene

    class S(Script):
        def go(self):
            pass

    actions.use_preset("fps")
    scene = Scene()
    obj = scene.add_object(GameObject())
    cb = actions.on("jump", obj.add_component(S()).go)
    scene.remove_object(obj)
    assert not cb.active


def _modal_scene():
    from engine.scene import Scene
    scene = Scene()
    menu = scene.canvas.add_html("<button id=b>OK</button>", modal=True, visible=False)
    return scene, menu


def test_modal_html_blocks_gameplay_but_not_menu():
    scene, menu = _modal_scene()
    actions.use_preset("fps")
    down(Keys.W)
    frame(0.016, scene)
    assert actions.vector("move") == (0.0, 1.0)
    menu.show()
    frame(0.016, scene)
    assert actions.vector("move") == (0.0, 0.0)
    actions.enable("menu")
    frame(0.016, scene)
    assert actions.vector("navigate") == (0.0, 1.0)


def test_rebind_captures_click_over_modal_menu():
    scene, menu = _modal_scene()
    menu.show()
    actions.use_preset("fps")
    got = []
    actions.listen(got.append)
    assert scene.canvas.html_event("down", 5, 5, 3)
    assert scene.canvas.html_event("up", 5, 5, 3)
    frame(0.016, scene)
    assert got == ["mouse:right"]


def _player(**kw):
    from engine.d3.physics.character import CharacterController3D
    from engine.d3.scene import Scene3D
    from engine.d3.weapon import Shooter, create_shooter
    scene = Scene3D()
    go = scene.add_object(create_shooter(position=(0, 1.2, 0), **kw))
    return scene, go.get_component(CharacterController3D), go.get_component(Shooter)


def test_components_ignore_actions_by_default():
    scene, ctrl, sh = _player()
    actions.use_preset("fps")
    down(Keys.W)
    Input._mouse_buttons.add(1)
    frame(0.016, scene)
    assert ctrl._move_z == 0 and sh.current.ammo == 30


def test_components_read_actions():
    scene, ctrl, sh = _player(use_actions=True)
    assert actions.preset == "fps"
    down(Keys.W)
    down(Keys.LSHIFT)
    down(Keys.SPACE)
    Input._mouse_delta = (100, 0)
    Input._mouse_buttons.add(1)
    Input._mouse_down_this_frame.add(1)
    frame(0.016, scene)
    assert ctrl._move_z == 1.0 and ctrl._sprint and ctrl._jump_buf > 0
    assert ctrl.yaw == pytest.approx(-0.3, abs=0.02)
    assert sh.current.ammo == 29
    clear_input()
    down(Keys.KEY_2)
    frame(0.016, scene)
    assert sh.current.display_name == "Shotgun" and ctrl._move_z == 0
    clear_input()
    Input._mouse_scroll = (0, 1)
    frame(0.016, scene)
    assert sh.current.display_name == "Rifle"
    Input._update_frame_start()
    down(Keys.R)
    frame(0.016, scene)
    assert sh.current.is_reloading


def test_inspector_flag_and_custom_mapping():
    scene, ctrl, sh = _player()
    ctrl.use_actions = True
    ctrl.late_update()
    actions.add("thrust", "t")
    sh.enable_actions(mapping={"fire": "thrust"})
    down(Keys.T)
    frame(0.016, scene)
    assert sh.current.ammo == 29
    scene.remove_object(ctrl.game_object)
    assert not actions._drivers


def test_build_includes_binding_files(tmp_path):
    from engine.build import BuildSystem
    for rel, body in (("input.json", "{}"), ("cfg/player.input.json", "{}"),
                      ("cfg/custom.json", '{"pyengine_input": 1}'), ("other.json", "{}"),
                      (".venv/input.json", "{}")):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    assert sorted(BuildSystem(tmp_path).input_assets()) == [
        "cfg/custom.json", "cfg/player.input.json", "input.json"]


def test_input_file_found_in_project_root(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from engine import drawing
    from engine.input.actions import find_file
    (tmp_path / "project_only.input.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(drawing, "_current_window", SimpleNamespace(project_root=tmp_path))
    assert find_file("project_only.input.json") is not None


@pytest.mark.window
def test_window_drives_actions(window3d):
    scene, ctrl, sh = _player(use_actions=True)
    window3d.show_scene(scene)
    window3d.tick(60)
    clear_input()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=Keys.W, mod=0, unicode="w"))
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(5, 5), rel=(10, 0), buttons=(0, 0, 0)))
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(6, 5), rel=(10, 0), buttons=(0, 0, 0)))
    yaw = ctrl.yaw
    window3d.tick(60)
    assert ctrl._move_z == 1.0
    assert ctrl.yaw < yaw - 0.05
    window3d._current_scene = None  # later particle tests look up the last window's scene
