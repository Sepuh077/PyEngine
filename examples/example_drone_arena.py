"""Drone Arena: a small complete first-person game.

    python examples/example_drone_arena.py

Survive three waves of drones. It shows input actions, weapons, gameplay
events, an HTML HUD and menus, and hooks for the test runner.

Controls: WASD move, mouse look and fire, Space jump, R reload, 1/2 switch
weapon, F overcharge (double damage), E use the med station, Esc pause.

Run its scripted test without playing:
    pyengine test-run examples/example_drone_arena.py --input examples/drone_arena/smoke.json
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.d3 import (CharacterController3D, Health, Interactable, Scene3D, Script, Shooter,
                       Time, Weapon, Window3D, create_cube, create_shooter, create_target)
from engine.d3.physics import BoxCollider3D, Rigidbody3D
from engine.input import Input, actions
from engine.ui.html import Stats, track_shooter

HERE = Path(__file__).resolve().parent / "drone_arena"
SPAWN = (0.0, 1.0, 8.0)
WAVES = (3, 5, 7)
OVERCHARGE_TIME, OVERCHARGE_COOLDOWN = 5.0, 12.0


class Drone(Script):
    """Flies at the player and zaps them up close."""

    def __init__(self, player, speed=2.5, damage=8.0):
        super().__init__()
        self.player, self.speed, self.damage = player, speed, damage
        self.cooldown = 0.5

    def update(self):
        dt = Time.delta_time
        if dt <= 0:
            return
        me, goal = self.transform, self.player.transform
        dx, dy, dz = goal.x - me.x, goal.y + 0.6 - me.y, goal.z - me.z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        self.cooldown -= dt
        if dist > 1.6:
            k = self.speed * dt / dist
            me.move(dx * k, dy * k, dz * k)
            self.get_component(BoxCollider3D).update_bounds()
        elif self.cooldown <= 0:
            self.cooldown = 1.0
            self.player.get_component(Health).apply_damage(self.damage, source=self.game_object)
        me.rotation_y += 90 * dt


class Arena(Scene3D):
    def setup(self):
        super().setup()
        self.light.direction = (0.4, -1.0, -0.3)
        self.light.ambient = 0.5
        self.camera.skybox = None
        self.camera.background_color = (0.36, 0.45, 0.58)
        self.build_level()

        actions.use_preset("fps")
        actions.add("overcharge", ["f", "pad:lb"], label="Overcharge")
        actions.on("overcharge", self.overcharge)
        actions.on("pause", self.pause)
        actions.on("back", self.resume)

        self.player = self.add_object(create_shooter(SPAWN, weapons=(), use_actions=True, walk_speed=7))
        self.player.name = "Player"
        self.player.add_component(Weapon.rifle(display_name="Carbine", damage=20, spread=0.4))
        self.player.add_component(Weapon.shotgun())
        self.ctrl = self.player.require_component(CharacterController3D)
        self.shooter = self.player.require_component(Shooter)
        self.health = self.player.require_component(Health)
        self.ctrl.attach_camera(self.camera)

        self.stats = Stats(wave=0, waves=len(WAVES), left=0, charge="Ready", charged=False,
                           hurt=False, prompt="", feed=[], title="", mode="play")
        self.tracker = track_shooter(self.player, self.stats)
        self.hud = self.canvas.load_html(HERE / "hud.html", stats=self.stats)
        self.menu = self.canvas.load_html(HERE / "menu.html", stats=self.stats, layer=1,
                                          visible=False, modal=True)
        self.menu.bind_handlers({"resume": self.resume, "restart": self.restart, "quit": self.quit})

        self.events.on("death", self.on_death)
        self.events.on("wave_cleared", self.on_wave_cleared)
        self.events.intercept("damage", self.modify_damage)
        self.player.events.on("damage", self.on_hurt)
        self.station.events.on("interact", self.use_station)

        self.drones, self.feed_id = [], 0
        self.restart()

    # -- level -------------------------------------------------------------
    def block(self, pos, size, color=(0.42, 0.45, 0.52)):
        go = self.add_object(create_cube(1.0, color=color))
        go.transform.position = pos
        go.transform.scale_xyz = size
        go.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        go.add_component(BoxCollider3D())
        return go

    def build_level(self):
        self.block((0, -0.5, 0), (40, 1, 40), (0.26, 0.28, 0.32))
        for x, z, w, d in ((0, -20, 40, 1), (0, 20, 40, 1), (-20, 0, 1, 40), (20, 0, 1, 40)):
            self.block((x, 2.5, z), (w, 5, d))
        for x, z in ((-8, -4), (8, -4), (-9, 9), (9, 9)):
            self.block((x, 1.5, z), (2, 3, 2), (0.55, 0.5, 0.45))
        self.station = self.block((-4, 0.7, 4), (0.8, 1.4, 0.8), (0.2, 0.75, 0.4))
        self.station.name = "Med station"
        self.station.add_component(Interactable(prompt="Heal", max_distance=3.0))

    # -- flow --------------------------------------------------------------
    def restart(self):
        for d in self.drones:
            self.remove_object(d)  # right away, so it can't attack after the reset
        self.drones = []
        self.rng = random.Random(7)
        self.mode, self.wave, self.delay = "play", 0, 1.0  # delay: seconds to the next wave
        self.charge, self.charge_cd, self.hurt, self.heals = 0.0, 0.0, 0.0, 2
        self.health.revive()
        self.player.transform.position = SPAWN
        self.player.get_component(Rigidbody3D).velocity = (0, 0, 0)
        self.ctrl.set_look(0.0, 0.0)
        for gun in self.shooter.weapons:
            gun.ammo, gun.reserve = gun.magazine_size, gun.magazine_size * 4
        self.shooter.select(0)
        self.tracker.reset()
        self.stats.update(wave=0, left=0, feed=[])
        self.set_mode("play")

    def spawn_wave(self):
        self.wave += 1
        self.delay = None
        count = WAVES[self.wave - 1]
        for i in range(count):
            # The first drone of each wave comes straight down the middle.
            side = 1 if i % 2 else -1
            x = 0.0 if i == 0 else side * (1.5 + i + self.rng.uniform(0, 0.8))
            z = -10.0 - 2.0 * i
            d = create_target((x, 1.5 if i == 0 else self.rng.uniform(1.5, 3.5), z),
                              health=40 + 10 * self.wave, size=1.0, name=f"Drone {self.wave}-{i + 1}")
            d.add_component(Drone(self.player, speed=2.0 + 0.5 * self.wave))
            self.drones.append(self.instantiate(d))
        self.stats.update(wave=self.wave, left=count)
        self.say(f"Wave {self.wave}: {count} drones")
        self.events.emit("wave_started", wave=self.wave)

    def set_mode(self, mode, title=""):
        self.mode = mode
        self.stats.update(mode=mode, title=title)
        playing = mode == "play"
        Time.scale = 1.0 if playing else 0.0
        Input.set_cursor(visible=not playing, locked=playing)
        if playing:
            actions.disable("menu")
            self.menu.hide()
        else:
            actions.enable("menu")
            self.menu.show()

    def pause(self):
        if self.mode == "play":
            self.set_mode("paused", "Paused")

    def resume(self):
        if self.mode == "paused":
            self.set_mode("play")

    def quit(self):
        Time.scale = 1.0
        self.tracker.detach()
        self.unload()
        self.window.close()

    # -- gameplay ----------------------------------------------------------
    def say(self, text):
        self.feed_id += 1
        self.stats.push("feed", {"id": self.feed_id, "text": text}, limit=4, front=True)

    def overcharge(self):
        if self.charge_cd <= 0:
            self.charge, self.charge_cd = OVERCHARGE_TIME, OVERCHARGE_COOLDOWN
            self.say("Overcharged: double damage")
            self.events.emit("overcharge")

    def modify_damage(self, e):
        if self.charge > 0 and e.target is not self.player:
            e.amount *= 2

    def on_hurt(self, e):
        self.hurt = 0.3

    def on_death(self, e):
        if e.target is self.player:
            self.set_mode("lost", "You were overrun")
        elif e.target in self.drones:
            self.drones.remove(e.target)
            self.stats["left"] = len(self.drones)
            if not self.drones:
                self.events.queue("wave_cleared", wave=self.wave)

    def on_wave_cleared(self, e):
        if e.wave >= len(WAVES):
            self.set_mode("won", "Arena cleared")
        else:
            self.delay = 2.0
            self.health.heal(20)
            self.say(f"Wave {e.wave} cleared, +20 health")

    def use_station(self, e):
        if self.heals and self.health.heal(50):
            self.heals -= 1
            self.say(f"Healed, {self.heals} charges left")

    def on_update(self):
        dt = Time.delta_time
        if self.mode != "play" or dt <= 0:
            return
        self.charge = max(0.0, self.charge - dt)
        self.charge_cd = max(0.0, self.charge_cd - dt)
        self.hurt = max(0.0, self.hurt - dt)
        if self.delay is not None:
            self.delay -= dt
            if self.delay <= 0:
                self.spawn_wave()
        self.stats.update(
            charged=self.charge > 0, hurt=self.hurt > 0,
            charge=f"{actions.display('overcharge')} ready" if self.charge_cd <= 0 else f"{math.ceil(self.charge_cd)}s",
            prompt=self.ctrl.prompt_text or ("Reloading..." if self.shooter.current.is_reloading else ""))

    def on_draw(self):
        if self.mode == "play":
            self.shooter.crosshair.draw(self.window)

    # -- test hooks --------------------------------------------------------
    def test_state(self):
        return {"mode": self.mode, "wave": self.wave, "drones": len(self.drones),
                "score": self.stats["score"], "overcharged": self.charge > 0}

    def clear_wave(self):
        """Destroy every drone. Used by tests to reach later waves quickly."""
        for d in list(self.drones):
            d.get_component(Health).kill(source=self.player)


if __name__ == "__main__":
    window = Window3D(1280, 720, "Drone Arena", background_color=(0.36, 0.45, 0.58))
    window.show_scene(Arena())
    window.run(fps=60)
