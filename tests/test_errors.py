"""Error messages name valid options and close matches, keeping their types."""
import json
import logging
import pickle
import sys
from pathlib import Path

import pytest

from engine import errors
from engine import events as ev
from engine.component import Script
from engine.component_registry import resolve_component_class
from engine.gameobject import GameObject
from engine.input.actions import Binding, InputMap, control
from engine.scene import Scene, SceneManager

CHARS = Path(__file__).resolve().parents[1] / "engine" / "d3" / "assets" / "characters"


@pytest.fixture(autouse=True)
def fresh_warnings(caplog):
    errors._warned.clear()
    caplog.set_level(logging.WARNING, logger="pyengine")


def msg(exc_type, fn, *a, **kw):
    with pytest.raises(exc_type) as info:
        fn(*a, **kw)
    return str(info.value)


def test_helpers():
    assert errors.unknown("weapon", "riffle", ["rifle", "rocket"]) == \
        "Unknown weapon 'riffle'. Did you mean 'rifle'? Valid options: rifle, rocket."
    assert errors.did_you_mean("zzzzzz", ["rifle"]) == ""
    assert "2 more" in errors.listing(range(5), limit=3)
    e = pickle.loads(pickle.dumps(errors.LookupMessage("plain")))
    assert isinstance(e, KeyError) and str(e) == "plain"


# -- input -------------------------------------------------------------------

def test_input_errors(tmp_path, caplog):
    m = InputMap("fps")
    assert "Did you mean 'jump'" in msg(KeyError, m.get, "jmup")
    assert "Did you mean 'fps'" in msg(ValueError, m.use_preset, "fsp")
    assert "space" in msg(ValueError, control, "spcae")
    assert "mouse:left" in msg(ValueError, control, "mouse_left")
    assert "combinations" in msg(ValueError, control, "ctrl+s")
    assert "left" in msg(ValueError, control, "mouse:lefft")
    assert "down" in msg(ValueError, control, "wheel:sideways")
    assert "left_stick" in msg(ValueError, control, "pad:left_stik")
    assert "Valid prefixes" in msg(ValueError, control, "muose:left")
    assert "deadzone" in msg(ValueError, Binding, {"input": "a", "deadzon": 0.1})
    assert "negative" in msg(ValueError, Binding, {"foo": "a"})
    assert "vector" in msg(ValueError, m.add, "x", "a", type="vectr")
    assert "Did you mean 'sensitivity'" in msg(TypeError, m.add, "x", "a", sensitivty=2)
    assert "released" in msg(ValueError, m["jump"].on, print, "relased")
    assert "shared" in msg(ValueError, m.context, "c", block="sharde")
    assert "swap" in msg(ValueError, m.rebind, "jump", "j", on_conflict="swpa")
    assert "Valid parts" in msg(ValueError, m.rebind, "move", "j", part="upp")
    assert "Known actions" in msg(KeyError, m.context("gameplay").__getitem__, "jmup")
    (tmp_path / "bindings.json").write_text("{bad")
    assert "bindings.json" in msg(FileNotFoundError, m.load, str(tmp_path / "bindngs.json"))
    assert "bindings.json" in msg(json.JSONDecodeError, m.load, str(tmp_path / "bindings.json"))
    m.disable("jump")
    assert "is an action" in caplog.text
    m.load_dict({"actons": {}})
    assert "'actions'" in caplog.text


# -- events ------------------------------------------------------------------

def test_event_errors(caplog):
    e = ev.Event("damage", amount=3)
    assert "Did you mean 'amount'" in msg(AttributeError, getattr, e, "amout")
    assert "Fields: amount" in msg(KeyError, e.__getitem__, "amout")
    bus = ev.EventBus()
    assert "callable" in msg(TypeError, bus.on, "x", "nope")
    assert "must be a string" in msg(TypeError, bus.on, 5, print)
    subs = [ev.events.on("damge", print), ev.events.intercept("death", print)]
    try:
        assert "'damage'" in caplog.text
        assert "cannot be intercepted" in caplog.text
    finally:
        for s in subs:
            s.unsubscribe()
    caplog.clear()
    ev.events.on("wave_started", print).unsubscribe()
    assert not caplog.text


# -- components --------------------------------------------------------------

def test_component_errors():
    go = GameObject("Hero")
    go.add_component(Script())
    assert "Script()" in msg(AttributeError, go.add_component, Script)
    assert "got str" in msg(AttributeError, go.add_component, "Script")
    assert "'Script'" in msg(TypeError, go.get_component, "Scrpt")
    assert "get_component(Script)" in msg(TypeError, go.get_component, Script())
    assert isinstance(go.require_component(Script), Script)
    assert "Attached: Transform, Script" in msg(LookupError, go.require_component, ev.EventBus)
    assert "Health" in msg(ValueError, resolve_component_class, "engine.d3.health", "Helth")
    assert "health" in msg(ModuleNotFoundError, resolve_component_class, "engine.d3.helth", "Health")


def test_import_errors():
    import engine.d3 as d3
    assert "from engine.d3.physics import BoxCollider3D" in msg(AttributeError, getattr, d3, "BoxCollider3D")
    assert not hasattr(d3, "Helth")
    with pytest.raises(ImportError, match="Helth") as info:
        from engine.d3 import Helth  # noqa: F401
    if sys.implementation.name == "cpython" and sys.version_info < (3, 15):
        assert "Health" in str(info.value)


# -- scenes and assets -------------------------------------------------------

def test_scene_errors(tmp_path):
    from engine.d3 import Scene3D
    (tmp_path / "level1.scene").write_text("nope")
    for load in (SceneManager.load_scene, Scene3D.load):
        with pytest.raises(FileNotFoundError) as info:
            load(str(tmp_path / "levl1.scene"))
        assert "level1.scene" in str(info.value) and info.value.errno == 2
        assert "not valid JSON" in msg(json.JSONDecodeError, load, str(tmp_path / "level1.scene"))
    s = Scene()
    s.add_object(GameObject("Player"))
    assert s.require_object("Player").name == "Player"
    assert "'Player'" in msg(LookupError, s.require_object, "Plyer")
    assert "self.game_object" in msg(TypeError, s.destroy, Script())
    assert "GameObject" in msg(TypeError, s.instantiate, Script())
    assert "GameObject" in msg(TypeError, Scene3D().add_object, Script())
    from engine.d3.window import Window3D
    assert "Scene3D()" in msg(AttributeError, Window3D.show_scene, object(), Scene3D)


def test_asset_errors(tmp_path, caplog):
    from engine.animation.gltf_skinned import load_skinned_model
    from engine.d3.object3d import Object3D
    from engine.d3.skinned import character_asset
    from engine.resources import Resources
    (tmp_path / "crate.obj").write_text("")
    (tmp_path / "hero.glb").write_text("")
    assert "crate.obj" in msg((ValueError, FileNotFoundError), Object3D, str(tmp_path / "crat.obj"))
    assert "hero.glb" in msg(FileNotFoundError, load_skinned_model, str(tmp_path / "hro.glb"))
    character_asset("Foxx.glb")
    assert "'Fox.glb'" in caplog.text
    old = Resources.get_assets_path()
    try:
        Resources.set_assets_path(tmp_path)
        (tmp_path / "enemy.prefab").write_text("{}")
        assert Resources.load(GameObject, "enmy") is None
        assert "enemy.prefab" in caplog.text
    finally:
        Resources.set_assets_path(old)


# -- animation ---------------------------------------------------------------

def test_animation_errors():
    from engine.animation.animator import AnimatorState, SkeletalAnimator
    a = SkeletalAnimator()
    a.register_parameter("speed", False, 0.0)
    a.register_state(AnimatorState("idle", None))
    assert "'speed'" in msg(KeyError, a.get_parameter_value, "sped")
    assert "'idle'" in msg(KeyError, a.play_state, "idel")


def test_clip_and_bone_errors():
    from engine.animation.gltf_skinned import load_skinned_model
    from engine.animation.skeleton import SkeletalPlayer
    path = CHARS / "Fox.glb"
    if path.read_bytes()[:4] != b"glTF":
        pytest.skip("model not available (Git LFS pointer)")
    model = load_skinned_model(str(path))
    clip = next(iter(model.clips))
    assert f"'{clip}'" in msg(KeyError, model.clip, clip + "x")
    bone = model.skeleton.names[-1]
    assert "Bones:" in msg(KeyError, SkeletalPlayer(model).mask_from_bones, [bone + "zz"])


# -- weapons -----------------------------------------------------------------

def test_weapon_errors(caplog):
    from engine.d3.crosshair import Crosshair, get_crosshair_style
    from engine.d3.weapon import Weapon, create_shooter
    assert "Did you mean 'rifle'" in msg(ValueError, create_shooter, weapons=["riffle"])
    assert "['rifle']" in msg(ValueError, create_shooter, weapons="rifle")
    assert "'walk_speed'" in msg(TypeError, create_shooter, walk_sped=3)
    assert "'base_angle'" in msg(TypeError, Weapon.rifle().set_crosshair, base_angl=1)
    assert "Did you mean" in msg(KeyError, get_crosshair_style, "cros")
    assert "'visible'" in msg(TypeError, Crosshair().configure, visibel=True)
    Weapon.rifle(damge=5, fire_mode="hitscn")
    assert "'damage'" in caplog.text and "'hitscan'" in caplog.text


# -- UI ----------------------------------------------------------------------

def test_ui_errors(tmp_path, caplog):
    from engine.ui.html import HtmlDocument, Stats, css
    from engine.ui.html.binding import format_value
    css._warned.clear()
    ui = HtmlDocument('<div id="score" class="panel">1</div>')
    assert "'#score'" in msg(KeyError, ui.__getitem__, "#scroe")
    assert "'#score'" in msg(KeyError, ui.__getitem__, "score")
    assert "'.panel'" in msg(KeyError, ui.__getitem__, "panel")
    (tmp_path / "hud.html").write_text("<p>x</p>")
    assert "hud.html" in msg(FileNotFoundError, HtmlDocument.load, str(tmp_path / "hudd.html"))
    assert "hud.html" in msg(FileNotFoundError, HtmlDocument.load, str(tmp_path / "hud.html"), css="hudd.html")
    s = Stats(health=10)
    assert "'health'" in msg(AttributeError, getattr, s, "helth")
    assert "'health'" in msg(KeyError, s.__getitem__, "helth")
    ui.on("#scor", "click", print)
    ui["#score"].on("clik", print)
    format_value(3, "percnt")
    css.parse_declarations("opacty: 0.5")
    for word in ("'#score'", "'click'", "'percent'", "'opacity'"):
        assert word in caplog.text


# -- CLI ---------------------------------------------------------------------

def test_cli_errors(monkeypatch, capsys, tmp_path):
    from engine import cli
    monkeypatch.setattr(sys, "argv", ["pyengine", "startprojct"])
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == 2
    assert "Did you mean 'startproject'" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["pyengine", "test-run", "x", "--framez", "3"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "'--frames'" in capsys.readouterr().err
    (tmp_path / "game").mkdir()
    (tmp_path / "game" / "main.py").write_text("")
    monkeypatch.setattr(sys, "argv", ["pyengine", "run", "--project-path", str(tmp_path)])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--project-path game" in capsys.readouterr().out
