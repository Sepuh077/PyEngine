"""Input actions, live rebinding and gameplay events in a small shooting range.

    python examples/example_input_events.py

Bindings extend the built-in FPS preset in examples/input_events/input.json.
The player is driven entirely by actions (create_shooter(use_actions=True)),
and scoring, armor, the boost and the event log only talk through events.

Controls (defaults, all rebindable):
    WASD / Shift / C   Move / sprint / crouch
    Space              Jump
    Mouse / LMB        Look / fire
    R                  Reload
    1 2 3 or wheel     Switch weapon
    E                  Use the med station or pick up the crate
    F                  Double damage boost
    H                  Take 20 damage (to try armor and god mode)
    Esc or P           Controls menu with live rebinding
    A gamepad works too.

Screenshot mode:
    python examples/example_input_events.py --screenshot out.png --view hud
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.component import Time
from engine.d3 import Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.interactable import Interactable
from engine.d3.object3d import create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.physics.character import create_crate
from engine.d3.weapon import Shooter, create_shooter, create_target
from engine.events import GameEvent
from engine.input import Input, actions
from engine.input.actions import label
from engine.ui.html import Stats, track_shooter

HERE = Path(__file__).resolve().parent / "input_events"
USER_BINDINGS = Path(tempfile.gettempdir()) / "pyengine_input_events_bindings.json"
WEAPON_MODEL = ROOT / "example" / "weapons" / "blaster-d.glb"
WATCHED = ("move", "jump", "sprint", "crouch", "fire", "reload", "interact", "boost", "hurt")
REBINDABLE = [("move", p) for p in ("up", "down", "left", "right")] + [
    (n, None) for n in ("jump", "sprint", "crouch", "fire", "reload", "interact",
                        "next_weapon", "prev_weapon", "boost", "hurt")]
PART_LABELS = {"up": "Forward", "down": "Back", "left": "Left", "right": "Right"}
SPOTS = ((-4, 1.2, -7), (0, 1.6, -9), (4, 1.2, -7), (-1.8, 2.6, -12), (2.2, 2.4, -11))


def describe(e):
    """(kind, text) for the event log, or None to skip an event."""
    who = getattr(e.get("target"), "name", "")
    n = e.name
    if n == "fire":
        return "weapon", f"{e.weapon.display_name}, {e.weapon.ammo} left"
    if n == "damage":
        return "combat", f"{who} -{e.amount:.0f}" + (" HEAD" if e.headshot else "")
    if n == "death":
        return "combat", f"{who} destroyed"
    if n == "heal":
        return "world", f"{who} +{e.amount:.0f}"
    if n in ("reload", "reload_complete", "weapon_switch"):
        return "weapon", e.weapon.display_name
    if n in ("interact", "pickup", "drop"):
        return "world", who
    if n == "jump":
        return "world", f"speed {e.speed:.1f}"
    if n == "land":
        return "world", f"{e.air_time:.1f}s in the air"
    if n in ("boost", "streak", "blocked"):
        return "custom", e.text
    return None


class RangeScene(Scene3D):
    def __init__(self, grab_mouse=True):
        self._grab = grab_mouse
        super().__init__()

    def _block(self, pos, size, color):
        go = self.add_object(create_cube(1.0, color=color))
        go.transform.position = pos
        go.transform.scale_xyz = size
        go.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        go.add_component(BoxCollider3D())
        return go

    def setup(self):
        super().setup()
        floor = self.add_object(create_plane(60, 60, color=(0.30, 0.32, 0.35)))
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D())
        for pos, size in (((0, 2.5, -16), (32, 5, 0.5)), ((0, 2.5, 10), (32, 5, 0.5)),
                          ((-16, 2.5, -3), (0.5, 5, 26)), ((16, 2.5, -3), (0.5, 5, 26))):
            self._block(pos, size, (0.42, 0.46, 0.53))
        if self.light is not None:
            self.light.cast_shadows = False
            self.light.direction = (0.35, -1.0, -0.45)
            self.light.ambient = 0.5

        # Input: preset + custom actions from JSON, then the player's own changes.
        actions.load(HERE / "input.json")
        if self._grab and USER_BINDINGS.exists():
            try:
                actions.load(USER_BINDINGS)
            except (OSError, ValueError):
                pass

        self.player = self.add_object(create_shooter(
            position=(0, 1.0, 3.0), weapons=("rifle", "pistol", "shotgun"), use_actions=True))
        self.player.name = "You"
        self.ctrl = self.player.get_component(CharacterController3D)
        self.shooter = self.player.get_component(Shooter)
        self.health = self.player.get_component(Health)
        self.ctrl.attach_camera(self.camera)
        self.camera.near = 0.05
        self.camera.skybox = None
        self.viewmodel = None
        if WEAPON_MODEL.exists():
            self.viewmodel = self.load_object(str(WEAPON_MODEL))
            self.viewmodel.transform.scale = 0.32

        self.med = self._block((-3.0, 0.6, -1.5), (0.8, 1.2, 0.8), (0.2, 0.7, 0.4))
        self.med.name = "Med station"
        self.med.add_component(Interactable(prompt="Heal", max_distance=3.5))
        self.add_object(create_crate(position=(3.0, 0.4, -1.5), size=0.7))
        self.targets, self.respawns = {}, []
        for i in range(len(SPOTS)):
            self._spawn(i)

        self.stats = Stats(streak=0, boost=0, device="Keyboard", actions=[], log=[], hit=False,
                           prompt="", hint="", left=[], right=[], status="", sensitivity=1.0,
                           invert_y=False, armor=True, god=False)
        self.tracker = track_shooter(self.player, self.stats)
        self.hud = self.canvas.load_html(HERE / "hud.html", stats=self.stats)
        self.menu = self.canvas.load_html(HERE / "menu.html", stats=self.stats, layer=1,
                                          visible=False, modal=True)
        self.menu.bind_handlers({"rebind": self.rebind, "resume": self.resume,
                                 "reset_bindings": self.reset_bindings, "quit": self.quit})
        self.boost_t = self.hit_t = self.streak_t = 0.0
        self.log_id, self.waiting, self.shown = 0, None, None

        # Callbacks bound to this scene are dropped by self.unload().
        actions.on("pause", self.pause)
        actions.on("back", self.resume)
        actions.on("boost", self.start_boost)
        actions.on("hurt", self.take_hit)

        bus = self.events
        bus.on("*", self.log_event)
        bus.on(GameEvent.DEATH, self.on_death)
        bus.on(GameEvent.HIT, self.on_hit)
        bus.intercept(GameEvent.DAMAGE, self.boost_damage, priority=10)
        self.player.events.intercept(GameEvent.DAMAGE, self.armor)
        self.med.events.on(GameEvent.INTERACT, self.use_med_station)
        self._capture(True)

    def _capture(self, on):
        if self._grab:
            Input.set_cursor(visible=not on, locked=on)

    def _spawn(self, i):
        t = self.add_object(create_target(position=SPOTS[i], health=60, size=1.0, name=f"Target {i + 1}"))
        self.targets[t] = i

    # -- events --------------------------------------------------------------
    def log_event(self, e):
        d = describe(e)
        if d and e.name == "fire" and self.stats["log"] and self.stats["log"][0]["name"] == "fire":
            self.stats["log"] = self.stats["log"][1:]
        if d:
            self.log_id += 1
            self.stats.push("log", {"id": self.log_id, "name": e.name, "kind": d[0], "text": d[1]},
                            limit=10, front=True)

    def boost_damage(self, e):
        if self.boost_t > 0 and e.target is not self.player:
            e.amount *= 2

    def armor(self, e):
        if self.stats["god"]:
            e.cancel()
            self.events.queue("blocked", text="god mode cancelled it")
        elif self.stats["armor"]:
            e.amount *= 0.5

    def on_hit(self, e):
        if e.damage > 0:
            self.hit_t = 0.15

    def on_death(self, e):
        if e.target is self.player:
            self.health.revive()
            self.stats["streak"] = 0
            return
        self.respawns.append([2.5, self.targets.pop(e.target)])
        streak = self.stats.add("streak")
        self.streak_t = 6.0
        if streak >= 2:
            self.tracker.add_score(50 * streak)
            self.events.queue("streak", text=f"x{streak}  +{50 * streak} bonus")

    def use_med_station(self, e):
        self.health.heal(40)

    def start_boost(self):
        self.boost_t = 8.0
        self.events.emit("boost", text="double damage for 8s")

    def take_hit(self):
        self.health.apply_damage(20)

    # -- menu ----------------------------------------------------------------
    def pause(self):
        Time.scale = 0.0
        actions.enable("menu")
        self.stats["status"] = ""
        self._fill_menu()
        self.menu.show()
        self._capture(False)

    def resume(self):
        if actions.listening:
            return
        Time.scale = 1.0
        actions.disable("menu")
        self.menu.hide()
        self._capture(True)

    def _fill_menu(self):
        rows = []
        for i, (name, part) in enumerate(REBINDABLE):
            a = actions[name]
            wait = self.waiting == i
            key = label(a.bindings[0].parts[part]) if part else a.display("kbm")
            rows.append({"i": i, "label": PART_LABELS.get(part, a.label), "wait": wait,
                         "key": "Press a key..." if wait else key})
        self.stats["left"], self.stats["right"] = rows[:7], rows[7:]

    def rebind(self, e):
        self.waiting = e.data["i"]
        name, part = REBINDABLE[self.waiting]
        self.stats["status"] = f"Waiting for input for {e.data['label']}..."
        self._fill_menu()
        actions.listen_rebind(name, self._rebound, part=part, on_conflict="swap", timeout=6,
                              devices=["kbm"] if part else None)

    def _rebound(self, res):
        self.waiting = None
        if res.cancelled:
            self.stats["status"] = "Cancelled"
        else:
            msg = f"{actions[res.action].label} is now {label(res.control)}"
            if res.conflicts:
                msg += f" (swapped with {actions[res.conflicts[0].action].label})"
            self.stats["status"] = msg
            actions.save(USER_BINDINGS, overrides_only=True)
        self._fill_menu()

    def reset_bindings(self):
        actions.reset_bindings()
        actions.save(USER_BINDINGS, overrides_only=True)
        self.stats["status"] = "Defaults restored"
        self._fill_menu()

    def quit(self):
        Time.scale = 1.0
        self.tracker.detach()
        self.unload()
        self._capture(False)
        self.window.close()

    # -- frame ---------------------------------------------------------------
    def on_update(self):
        dt = float(Time.delta_time)
        look = actions["look"]
        look.sensitivity, look.invert_y = float(self.stats["sensitivity"]), bool(self.stats["invert_y"])
        self.boost_t -= dt
        self.hit_t -= dt
        if self.streak_t > 0:
            self.streak_t -= dt
            if self.streak_t <= 0:
                self.stats["streak"] = 0
        for r in self.respawns[:]:
            r[0] -= dt
            if r[0] <= 0:
                self.respawns.remove(r)
                self._spawn(r[1])
        self.stats["boost"] = max(0, math.ceil(self.boost_t))
        self.stats["hit"] = self.hit_t > 0
        self.stats["prompt"] = self.ctrl.prompt_text or ("RELOADING" if self.shooter.current.is_reloading else "")
        state = (actions.revision, actions.last_device, tuple(actions.pressed(n) for n in WATCHED))
        if state != self.shown:
            self.shown = state
            self.stats["device"] = "Gamepad" if actions.last_device == "gamepad" else "Keyboard"
            self.stats["actions"] = [{"label": actions[n].label, "key": actions.display(n), "on": on}
                                     for n, on in zip(WATCHED, state[2])]
            self.stats["hint"] = f"{actions.display('pause')}  open controls and rebind keys"

    def on_late_update(self):
        if self.viewmodel is None:
            return
        cam = self.camera.game_object.transform
        p = np.array([0.24, -0.22, -0.48, 1.0]) @ np.asarray(cam.get_model_matrix(), dtype=np.float64)
        self.viewmodel.transform.position = (float(p[0]), float(p[1]), float(p[2]))
        self.viewmodel.transform.rotation = cam.world_rotation

    def demo_state(self):
        """Play a few moments through simulated input for screenshots."""
        tick = self.window.tick
        self.ctrl.set_look(0.0, 0.0)
        self.take_hit()
        actions.tap("f")
        tick(60)
        actions.tap("space")
        tick(60)
        for _ in range(240):
            tick(60)
            if self.ctrl.is_grounded:
                break
        for _ in range(8):
            if self.tracker.kills:
                break
            self.ctrl.set_look(0.0, 0.0)
            self.shooter.current.tick(0.2)
            self.shooter.fire()
        self.ctrl.set_look(0.0, 0.0)
        actions.tap("r")
        actions.simulate("a")
        tick(60)


def main(argv=None):
    ap = argparse.ArgumentParser(description="PyEngine input actions and events example")
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--view", default="hud", choices=("hud", "menu"))
    args = ap.parse_args(argv)
    window = Window3D(1280, 720, "PyEngine - Input actions & events", background_color=(0.45, 0.58, 0.72))
    window.shadows_enabled = False
    scene = RangeScene(grab_mouse=args.screenshot is None)
    window.show_scene(scene)
    if not args.screenshot:
        try:
            window.run(0)
        finally:
            Time.scale = 1.0
        return
    from PIL import Image
    for _ in range(20):
        window.tick(60)
    scene.demo_state()
    if args.view == "menu":
        actions.tap("escape")
        window.tick(60)
        actions.listen_rebind("jump", scene._rebound)
        scene.waiting = 4
        scene.stats["status"] = "Waiting for input for Jump..."
        scene._fill_menu()
    for doc in scene.canvas.html_documents:
        doc.update(0.0, 0.0)
        doc.render()
        doc.advance(1.0)
    original = window._render_2d_overlay

    def grab():
        original()
        fbo = window._ctx.screen
        Image.frombytes("RGB", fbo.size, fbo.read(components=3, alignment=1)).transpose(
            Image.FLIP_TOP_BOTTOM).save(args.screenshot)

    window._render_2d_overlay = grab
    window.tick(60)
    Time.scale = 1.0
    window.close()
    print(f"Saved {args.screenshot}")


if __name__ == "__main__":
    main()
