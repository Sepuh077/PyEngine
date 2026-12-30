"""Gameplay event bus and the standard engine events."""
import numpy as np
import pytest

from engine import events as ev
from engine.component import Script, Time
from engine.events import Event, EventBus, GameEvent, events
from engine.gameobject import GameObject
from engine.scene import Scene


@pytest.fixture(autouse=True)
def clean():
    saved = {k: v for k, v in vars(Time).items() if isinstance(v, (int, float))}
    ev.reset()
    yield
    ev.reset()
    for k, v in saved.items():
        setattr(Time, k, v)


def recorder(name="*", bus=events):
    seen = []
    bus.on(name, seen.append)
    return seen


def names(seen):
    return [e.name for e in seen]


def test_subscribe_emit_unsubscribe():
    bus = EventBus()
    seen = []
    sub = bus.subscribe("ping", lambda e: seen.append(e.value))
    bus.emit("ping", value=3)
    assert sub.unsubscribe() and not sub.unsubscribe()
    bus.emit("ping", value=4)
    assert seen == [3]
    fn = seen.append
    bus.on("x", fn)
    assert bus.off("x", fn) and bus.count() == 0


def test_decorator_zero_arg_and_multiple_names():
    bus = EventBus()
    hits = []

    @bus.on("a")
    def handler():
        hits.append(1)

    bus.on(["a", "b"], lambda e: hits.append(e.name))
    bus.emit("a")
    bus.emit("b")
    assert hits == [1, "a", "b"]


def test_once_and_filter():
    bus = EventBus()
    seen = []
    bus.once("hit", lambda e: seen.append(e.n), where=lambda e: e.n > 1)
    for n in (1, 2, 3):
        bus.emit("hit", n=n)
    assert seen == [2]


def test_priority_order():
    bus = EventBus()
    order = []
    bus.on("e", lambda: order.append("low"), priority=-5)
    bus.on("e", lambda: order.append("mid1"))
    bus.on("*", lambda: order.append("high"), priority=10)
    bus.on("e", lambda: order.append("mid2"))
    bus.emit("e")
    assert order == ["high", "mid1", "mid2", "low"]


def test_modify_cancel_stop():
    bus = EventBus()
    later = []
    bus.on("dmg", lambda e: setattr(e, "amount", e.amount * 2), priority=5)
    assert bus.emit("dmg", amount=5).amount == 10
    bus.on("dmg", lambda e: e.cancel())
    bus.on("dmg", later.append, priority=-1)
    assert bus.emit("dmg", amount=5).cancelled and not later
    bus.on("s", lambda e: e.stop())
    bus.on("s", later.append)
    assert not bus.emit("s").cancelled and not later


def test_queue_is_deferred():
    seen = recorder("q")
    events.queue("q", n=1)
    events.on("q", lambda e: events.queue("q", n=2) if e.n == 1 else None)
    assert not seen and ev.pending() == 1
    assert events.flush() == 1 and len(seen) == 1
    events.flush()
    assert [e.n for e in seen] == [1, 2]


def test_unsubscribe_during_emit():
    bus = EventBus()
    seen = []
    holder = {}
    bus.on("e", lambda: holder["s"].unsubscribe(), priority=1)
    holder["s"] = bus.on("e", seen.append)
    bus.emit("e")
    assert not seen


def test_errors_can_be_contained():
    bus = EventBus()
    bus.raise_errors = False
    seen = []
    bus.on("e", lambda e: 1 / 0)
    bus.on("e", seen.append)
    bus.emit("e")
    assert len(seen) == 1


def test_event_payload_access():
    e = Event("x", a=1)
    assert e.a == e["a"] == 1 and "a" in e and e.get("b", 7) == 7
    with pytest.raises(AttributeError):
        e.missing


def test_scopes_bubble_up():
    scene, other = Scene(), Scene()
    go = scene.add_object(GameObject("a"))
    order = []
    events.on("e", lambda: order.append("global"))
    scene.events.on("e", lambda: order.append("scene"))
    other.events.on("e", lambda: order.append("other"))
    go.events.on("e", lambda: order.append("object"))
    ev.emit_from(go, "e")
    assert order == ["object", "scene", "global"]
    order.clear()
    events.on("e", lambda: order.append("first"), priority=1)
    go.events.emit("e")
    assert order[0] == "first"


class Listener(Script):
    def __init__(self):
        super().__init__()
        self.heard = []

    def hear(self, e):
        self.heard.append(e.name)


def test_cleanup_when_object_destroyed():
    from engine.d3.scene import Scene3D
    for scene in (Scene(), Scene3D()):
        go = scene.add_object(GameObject("l"))
        comp = go.add_component(Listener())
        events.on("e", comp.hear)
        comp.listen("f", lambda e: None)
        go.events.on("g", lambda e: None)
        events.emit("e")
        assert comp.heard == ["e"]
        scene.destroy(go)
        scene._flush_deferred()
        assert events.count() == 0 and not ev.listening


def test_cleanup_when_component_removed_or_scene_cleared():
    scene = Scene()
    go = scene.add_object(GameObject())
    a, b = go.add_component(Listener()), go.add_component(Listener())
    a.listen("e", a.hear)
    b.listen("e", b.hear)
    go.remove_component(a)
    assert events.count() == 1
    scene.clear_objects()
    assert events.count() == 0


def test_scene_hide_and_unload():
    class S(Scene):
        def hear(self, e):
            self.n = getattr(self, "n", 0) + 1

    s = S()
    events.on("e", s.hear)
    s.events.on("z", lambda e: None)
    s._detach_window()
    events.emit("e")
    assert getattr(s, "n", 0) == 0
    s._attach_window(None)
    events.emit("e")
    assert s.n == 1
    s.unload()
    assert not ev.listening


def test_component_emit_event():
    scene = Scene()
    go = scene.add_object(GameObject())
    comp = go.add_component(Listener())
    comp.listen("custom", comp.hear, local=True)
    seen = recorder("custom", scene.events)
    comp.emit_event("custom", power=2)
    assert comp.heard == ["custom"] and seen[0].target is go and seen[0].power == 2


def test_no_cost_path_builds_no_events(monkeypatch):
    from engine.d3.health import Health
    import engine.d3.health as hm
    monkeypatch.setattr(hm, "_emit", lambda *a, **k: pytest.fail("event built"))
    hp = Health(10)
    hp.apply_damage(5)
    hp.heal(1)
    hp.kill()


# -- standard events ---------------------------------------------------------
def test_damage_death_heal():
    from engine.d3.health import Health
    go = GameObject("victim")
    calls = []
    hp = go.add_component(Health(50, on_damaged=lambda h, a, s: calls.append(a)))
    seen = recorder()
    hp.apply_damage(20)
    hp.heal(5)
    hp.apply_damage(100)
    assert names(seen) == ["before_damage", "damage", "heal", "before_damage", "damage", "death"]
    assert seen[1].amount == 20 and not seen[1].killed and seen[1].target is go
    assert seen[4].amount == 35 and seen[4].killed
    assert calls == [20, 35]
    hp.revive()
    assert hp.is_alive and seen[-1].name == "revive"


def test_intercept_damage():
    from engine.d3.health import Health
    go = GameObject()
    hp = go.add_component(Health(100))
    sub = go.events.intercept("damage", lambda e: setattr(e, "amount", e.amount * 0.5))
    assert hp.apply_damage(40) == 20
    sub()
    events.intercept(GameEvent.DAMAGE, lambda e: e.cancel())
    assert hp.apply_damage(40) == 0 and hp.current == 80


def _arena():
    from engine.d3.physics.character import CharacterController3D
    from engine.d3.physics.collider import BoxCollider3D
    from engine.d3.scene import Scene3D
    from engine.d3.weapon import Shooter, create_shooter, create_target
    scene = Scene3D()
    player = scene.add_object(create_shooter(position=(0, 1.2, 0), weapons=("rifle", "pistol")))
    player.get_component(CharacterController3D).set_look(0.0, 0.0)
    target = scene.add_object(create_target(position=(0, 1.85, -6), health=100, size=1.6))
    target.transform._compute_world_transform()
    for col in target.get_components(BoxCollider3D):
        col._transform_dirty = True
        col.update_bounds()
    sh = player.get_component(Shooter)
    sh.current.spread = 0.0
    return scene, player, sh, target


def test_weapon_events():
    scene, player, sh, target = _arena()
    seen = recorder(bus=scene.events)
    assert sh.fire().fired
    assert {"before_fire", "damage", "hit", "fire"} <= set(names(seen))
    hit = next(e for e in seen if e.name == "hit")
    assert hit.target is target and hit.damage > 0
    seen.clear()
    assert sh.reload()
    sh.current.tick(10)
    sh.select(1)
    sh.select(1)
    assert names(seen) == ["before_reload", "reload", "reload_complete",
                           "before_weapon_switch", "weapon_switch"]
    assert seen[-1].index == 1 and seen[-1].previous.display_name == "Rifle"


def test_weapon_interception():
    scene, player, sh, target = _arena()
    ammo = sh.current.ammo
    sub = events.intercept("fire", lambda e: e.cancel())
    assert not sh.fire().fired and sh.current.ammo == ammo
    sub()
    events.intercept("weapon_switch", lambda e: e.cancel())
    sh.select(1)
    assert sh.current.display_name == "Rifle"
    sh.current.ammo = 1
    events.intercept("reload", lambda e: setattr(e, "duration", 0.1))
    sh.reload()
    sh.current.tick(0.2)
    assert not sh.current.is_reloading


def test_explosion_event():
    from engine.d3.weapon import apply_explosion
    scene, *_ = _arena()
    seen = recorder("explosion", scene.events)
    apply_explosion((0, 1.85, -6), 3, 10, scene)
    assert seen and seen[0].damage > 0


def test_interaction_and_pickup():
    from engine.d3.interactable import Interactable
    from engine.d3.physics.character import CharacterController3D, create_character, create_crate
    ctrl = create_character().get_component(CharacterController3D)
    seen = recorder()
    door = GameObject("door").add_component(Interactable())
    door.use(ctrl)
    crate = create_crate().get_component(Interactable)
    sub = events.intercept("pickup", lambda e: e.cancel())
    assert not ctrl.pickup(crate)
    sub()
    assert ctrl.pickup(crate)
    ctrl.drop()
    assert [n for n in names(seen) if not n.startswith("before")] == ["interact", "pickup", "drop"]


def test_jump_and_land():
    from engine.d3.physics.character import CharacterController3D, create_character
    from engine.d3.physics.rigidbody import Rigidbody3D
    from engine.types import Vector3

    class Hit:
        point = np.zeros(3)
        normal = np.array([0.0, 1.0, 0.0])

    go = create_character()
    ctrl, rb = go.get_component(CharacterController3D), go.get_component(Rigidbody3D)
    rb.use_gravity = False
    rb.velocity = Vector3.zero()
    ctrl._probe_ground = lambda cols: Hit()
    Time.delta_time = 1 / 60
    seen = recorder(["jump", "land"])
    events.intercept("jump", lambda e: setattr(e, "speed", 10.0))
    ctrl.fixed_update()
    ctrl.jump()
    ctrl.fixed_update()
    assert names(seen) == ["jump"] and float(rb.velocity.y) == pytest.approx(10.0)
    ctrl._probe_ground = lambda cols: None
    for _ in range(20):
        rb.velocity = Vector3(0, -4, 0)
        ctrl.fixed_update()
    ctrl._probe_ground = lambda cols: Hit()
    ctrl.fixed_update()
    assert names(seen) == ["jump", "land"] and seen[1].speed == pytest.approx(4.0)


def test_track_shooter_uses_events():
    from engine.d3.health import Health
    from engine.ui.html import track_shooter
    scene, player, sh, target = _arena()
    t = track_shooter(player)
    assert events.count("fire") == 1
    sh.fire()
    assert t.shots == 1 and t.hits == 1 and t.damage > 0
    target.get_component(Health).apply_damage(500, source=sh)
    Health(10, team=2).kill(source=sh)
    assert t.kills == 2
    player.get_component(Health).kill()
    assert t.deaths == 1
    t.detach()
    assert not ev.listening


@pytest.mark.window
def test_window_flushes_queue(window3d):
    from engine.d3 import Scene3D
    window3d.show_scene(Scene3D())
    seen = recorder("later")
    events.queue("later")
    window3d.tick(60)
    assert len(seen) == 1
    window3d._current_scene = None
