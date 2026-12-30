"""First-person arena with an HUD, stats screen and pause menu written in HTML and CSS.

    python examples/example_html_ui.py

The markup and styles live in examples/html_ui/. Game stats reach the HUD
through bindings such as {{health}} and <progress data-bind="health">.

Controls:
    WASD / Shift  Move / sprint
    Space         Jump
    Mouse         Look
    LMB           Fire
    R             Reload
    1 2 3         Rifle, pistol, shotgun
    Tab (hold)    Match stats and scoreboard
    Esc or P      Pause menu

Screenshot mode:
    python examples/example_html_ui.py --screenshot hud.png --view hud
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.component import Time
from engine.d3 import GameObject, Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.object3d import create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.physics.collider import CapsuleCollider3D
from engine.d3.skinned import SkinnedMesh3D, character_asset
from engine.d3.weapon import Shooter, create_shooter
from engine.input import Input, Keys, MouseButtons
from engine.ui.html import Stats, track_shooter

UI_DIR = Path(__file__).resolve().parent / "html_ui"
WEAPON_MODEL = ROOT / "example" / "weapons" / "blaster-d.glb"

BOTS = (
    ("Rook", "kenney_medium.glb", {"walk": "Walk", "idle": "Idle", "hit": "Attack", "shoot": "Shoot", "death": "Death"}, (-4.0, -6.0)),
    ("Lancelot", "kaykit_knight.glb", {"walk": "Walking_A", "idle": "Idle", "hit": "Hit_A", "shoot": "2H_Ranged_Shoot", "death": "Death_A"}, (0.5, -8.0)),
    ("Vex", "kenney_medium.glb", {"walk": "Run", "idle": "Idle", "hit": "Attack", "shoot": "Shoot", "death": "Death"}, (4.5, -5.5)),
    ("Galahad", "kaykit_knight.glb", {"walk": "Running_A", "idle": "Idle", "hit": "Hit_A", "shoot": "2H_Ranged_Shoot", "death": "Death_A"}, (-1.5, -11.0)),
)


class Bot:
    def __init__(self, scene, name, model, clips, home, phase):
        self.scene, self.name, self.clips = scene, name, clips
        self.home = home
        self.phase = phase
        self.kills = self.deaths = 0
        self.busy = 0.0
        self.respawn = 0.0
        self.cooldown = 3.0 + phase * 2.0
        self.go = GameObject(name)
        self.go.tag = "Enemy"
        self.mesh = SkinnedMesh3D(character_asset(model), height=1.8, autoplay=clips["walk"], fade=0.15)
        self.go.add_component(self.mesh)
        self.col = CapsuleCollider3D(center=(0.0, 0.9, 0.0), radius=0.4, height=1.8)
        self.go.add_component(self.col)
        self.go.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        self.hp = Health(max_health=60.0, team=2, on_damaged=self._damaged, on_died=self._died)
        self.go.add_component(self.hp)
        self.go.transform.position = (home[0], 0.0, home[1])
        scene.add_object(self.go)
        self.col.update_bounds()

    def _damaged(self, hp, amount, source):
        if hp.is_alive:
            self.mesh.play(self.clips["hit"], fade=0.05, loop=False, restart=True)
            self.busy = 0.45

    def _died(self, hp, source):
        self.deaths += 1
        self.respawn = 3.0
        self.mesh.play(self.clips["death"], fade=0.1, loop=False, restart=True)

    def revive(self):
        self.hp._alive = True
        self.hp.current = self.hp.max_health
        self.busy = 0.0
        self.cooldown = 3.0
        self.mesh.play(self.clips["walk"], fade=0.1, loop=True, restart=True)

    def update(self, dt, player):
        if not self.hp.is_alive:
            self.respawn -= dt
            if self.respawn <= 0:
                self.revive()
                self.scene.refresh_board()
            return
        self.cooldown -= dt
        if self.busy > 0:
            self.busy -= dt
            if self.busy <= 0:
                self.mesh.play(self.clips["walk"], fade=0.2, loop=True)
            return
        speed = 1.0 if "un" in self.clips["walk"] else 0.6
        self.phase += dt * speed
        x = self.home[0] + math.sin(self.phase) * 2.2
        z = self.home[1]
        self.go.transform.position = (x, 0.0, z)
        yaw = 90.0 if math.cos(self.phase) >= 0 else -90.0
        if self.cooldown <= 0 and self.scene.stats.get("hostile"):
            self.cooldown = random.uniform(3.0, 6.0)
            yaw = math.degrees(math.atan2(player[0] - x, player[2] - z))
            self.mesh.play(self.clips["shoot"], fade=0.1, loop=False, restart=True)
            self.busy = 0.8
            if random.random() < 0.6:
                self.scene.damage_player(self, 8.0)
        self.go.transform.rotation = (0.0, yaw, 0.0)


class HtmlUiScene(Scene3D):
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
        wall = (0.42, 0.46, 0.53)
        for pos, size in (((0, 2.5, -16), (32, 5, 0.5)), ((0, 2.5, 10), (32, 5, 0.5)),
                          ((-16, 2.5, -3), (0.5, 5, 26)), ((16, 2.5, -3), (0.5, 5, 26))):
            self._block(pos, size, wall)
        for x, z in ((-9, -3), (9, -8), (-7, -12), (8, 0)):
            self._block((x, 0.6, z), (1.6, 1.2, 1.2), (0.55, 0.42, 0.28))
        for x in (-12, 12):
            self._block((x, 2.5, -14), (1.2, 5, 1.2), (0.30, 0.45, 0.60))
        if self.light is not None:
            self.light.cast_shadows = False
            self.light.direction = (0.35, -1.0, -0.45)
            self.light.ambient = 0.5

        self.player = self.add_object(create_shooter(position=(0, 1.0, 3.0), weapons=("rifle", "pistol", "shotgun")))
        self.controller = self.player.get_component(CharacterController3D)
        self.shooter = self.player.get_component(Shooter)
        self.health = self.player.get_component(Health)
        self.controller.attach_camera(self.camera)
        self.controller.set_look(0.0, -0.05)
        self.camera.near = 0.05
        self.camera.skybox = None

        self._viewmodel = None
        if WEAPON_MODEL.exists():
            self._viewmodel = self.load_object(str(WEAPON_MODEL))
            self._viewmodel.transform.scale = 0.32

        self.stats = Stats(feed=[], board=[], hit=False, hurt=False, show_fps=True,
                           hostile=True, sensitivity=1.0)
        self.tracker = track_shooter(self.player, self.stats, on_kill=self._on_kill)
        self.hud = self.canvas.load_html(UI_DIR / "hud.html", stats=self.stats)
        self.board = self.canvas.load_html(UI_DIR / "scoreboard.html", stats=self.stats, layer=1, visible=False)
        self.menu = self.canvas.load_html(UI_DIR / "menu.html", stats=self.stats, layer=2,
                                          visible=False, modal=True)
        self.menu.bind_handlers({"resume": self.resume, "restart": self.restart,
                                 "open_stats": self.open_stats, "quit": self.quit})

        self.bots = [Bot(self, n, m, c, h, i * 1.3) for i, (n, m, c, h) in enumerate(BOTS)]
        self.paused = False
        self._feed_age = []
        self._feed_id = 0
        self._hit_t = self._hurt_t = 0.0
        self.refresh_board()
        self._capture(True)
        self._place_viewmodel()

    # -- game state -------------------------------------------------------
    def _capture(self, on):
        if self._grab:
            Input.set_cursor(visible=not on, locked=on)

    def feed(self, text, points="", bad=False):
        self._feed_id += 1
        self.stats.push("feed", {"id": self._feed_id, "text": text, "points": points, "bad": bad}, limit=5, front=True)
        self._feed_age = ([5.0] + self._feed_age)[:5]

    def refresh_board(self):
        rows = [{"name": "You", "kills": self.tracker.kills, "deaths": self.tracker.deaths,
                 "score": self.stats["score"], "me": True, "alive": True}]
        for b in self.bots:
            rows.append({"name": b.name, "kills": b.kills, "deaths": b.deaths,
                         "score": b.kills * 100, "me": False, "alive": b.hp.is_alive})
        rows.sort(key=lambda r: (-r["score"], not r["me"]))
        self.stats["board"] = rows

    def _on_kill(self, health):
        self.feed(f"You eliminated {health.game_object.name}", f"+{self.tracker.points_per_kill}")
        self.refresh_board()

    def damage_player(self, bot, amount):
        self.health.apply_damage(amount, source=bot.hp)
        self._hurt_t = 0.25
        if not self.health.is_alive:
            bot.kills += 1
            self.feed(f"{bot.name} eliminated you", bad=True)
            self._revive_player()
            self.refresh_board()

    def _revive_player(self):
        self.health._alive = True
        self.health.current = self.health.max_health

    # -- menu actions -----------------------------------------------------
    def pause(self):
        self.paused = True
        Time.scale = 0.0
        self.controller.set_move_input(0.0, 0.0)
        self.shooter.release()
        self.board.hide()
        self.menu.show()
        self._capture(False)

    def resume(self):
        self.paused = False
        Time.scale = 1.0
        self.menu.hide()
        self.board.hide()
        self._capture(True)

    def open_stats(self):
        self.refresh_board()
        self.menu.hide()
        self.board.show()

    def restart(self):
        self.tracker.reset()
        self._revive_player()
        for gun in self.shooter.weapons:
            gun.ammo = int(gun.magazine_size)
            gun.reserve = int(gun.magazine_size) * 3
            gun._reload = 0.0
        for b in self.bots:
            b.kills = b.deaths = 0
            b.revive()
        self.stats["feed"] = []
        self._feed_age = []
        self.player.transform.position = (0, 1.0, 3.0)
        self.controller.set_look(0.0, -0.05)
        self.refresh_board()
        self.resume()

    def quit(self):
        Time.scale = 1.0
        self.tracker.detach()
        self._capture(False)
        self.window.close()

    # -- frame ------------------------------------------------------------
    def on_update(self):
        if self.paused:
            return
        dt = float(Time.delta_time)
        k = Input.get_key
        self.controller.set_move_input(float(k(Keys.D)) - float(k(Keys.A)),
                                       float(k(Keys.W)) - float(k(Keys.S)), sprint=k(Keys.LSHIFT))
        if Input.get_mouse_button(MouseButtons.LEFT):
            res = self.shooter.fire(held=True)
            if res.fired and res.damage > 0:
                if self._hit_t > 0:  # replay the hit marker on consecutive hits
                    self.stats["hit"] = False
                    self.hud.flush()
                self._hit_t = 0.18
        else:
            self.shooter.release()
        pos = self.player.transform.position
        p = (float(pos[0]), float(pos[1]), float(pos[2]))
        for b in self.bots:
            b.update(dt, p)
        if self.health.current < self.health.max_health and self._hurt_t < -4.0:
            self.health.heal(4.0 * dt)
        self._hit_t -= dt
        self._hurt_t -= dt
        self.stats["hit"] = self._hit_t > 0
        self.stats["hurt"] = self._hurt_t > 0
        if self._feed_age:
            self._feed_age = [a - dt for a in self._feed_age]
            alive = [a for a in self._feed_age if a > 0]
            if len(alive) != len(self._feed_age):
                self._feed_age = alive
                self.stats["feed"] = self.stats["feed"][:len(alive)]

    def _place_viewmodel(self):
        if self._viewmodel is None:
            return
        cam_t = self.camera.game_object.transform
        p = np.array([0.24, -0.22, -0.48, 1.0]) @ np.asarray(cam_t.get_model_matrix(), dtype=np.float64)
        self._viewmodel.transform.position = (float(p[0]), float(p[1]), float(p[2]))
        self._viewmodel.transform.rotation = cam_t.world_rotation

    def on_late_update(self):
        self._place_viewmodel()

    # -- input ------------------------------------------------------------
    def on_mouse_motion(self, x, y, dx, dy):
        if not self.paused and self._grab:
            s = 0.003 * float(self.stats["sensitivity"])
            self.controller.add_look(-dx * s, -dy * s)

    def on_key_press(self, key, modifiers):
        if key in (Keys.ESCAPE, Keys.P):
            if not self.paused:
                self.pause()
            elif self.board.visible:
                self.board.hide()
                self.menu.show()
            else:
                self.resume()
            return
        if self.paused:
            return
        if key == Keys.TAB:
            self.refresh_board()
            self.board.show()
        elif key == Keys.SPACE:
            self.controller.jump()
        elif key == Keys.R:
            self.shooter.reload()
        elif key in (Keys.KEY_1, Keys.KEY_2, Keys.KEY_3):
            self.shooter.select((Keys.KEY_1, Keys.KEY_2, Keys.KEY_3).index(key))

    def on_key_release(self, key, modifiers):
        if key == Keys.TAB and not self.paused:
            self.board.hide()

    def demo_state(self):
        """Fill in some stats for screenshots."""
        t = self.tracker
        t.shots, t.hits, t.damage, t.deaths = 64, 41, 738.0, 1
        for _ in range(12):
            t.add_kill()
        t.elapsed = 154.0
        self.bots[0].kills, self.bots[0].deaths = 1, 4
        self.bots[1].deaths, self.bots[2].deaths, self.bots[3].deaths = 3, 3, 2
        self.shooter.current.ammo = 17
        self.health.current = 28.0
        self.feed("Rook eliminated you", bad=True)
        self.feed("You eliminated Vex", "+100")
        self.feed("You eliminated Lancelot", "+100")
        self.refresh_board()


def main(argv=None):
    ap = argparse.ArgumentParser(description="PyEngine HTML UI example")
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--view", default="hud", choices=("hud", "stats", "menu"))
    args = ap.parse_args(argv)

    window = Window3D(1280, 720, "PyEngine - HTML UI", background_color=(0.45, 0.58, 0.72))
    window.shadows_enabled = False
    scene = HtmlUiScene(grab_mouse=args.screenshot is None)
    window.show_scene(scene)
    if not args.screenshot:
        try:
            window.run(0)
        finally:
            Time.scale = 1.0
        return

    from PIL import Image
    scene.demo_state()
    if args.view == "stats":
        scene.board.show()
    elif args.view == "menu":
        scene.pause()
        scene.menu.render()
        x, y, w, h = scene.menu["#stats"].rect
        scene.menu.mouse_move(x + w / 2, y + h / 2)
    for _ in range(20):
        window.tick(60)
    for doc in scene.canvas.html_documents:
        doc.advance(1.8)  # let entrance animations settle
    scene.tracker.fps_interval = 1e9
    scene.stats["fps"] = 144
    original = window._render_2d_overlay

    def grab():
        original()
        fbo = window._ctx.screen
        raw = fbo.read(components=3, alignment=1)
        Image.frombytes("RGB", fbo.size, raw).transpose(Image.FLIP_TOP_BOTTOM).save(args.screenshot)

    window._render_2d_overlay = grab
    window.tick(60)
    Time.scale = 1.0
    window.close()
    print(f"Saved {args.screenshot}")


if __name__ == "__main__":
    main()
