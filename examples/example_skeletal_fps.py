"""First-person range that shows skeletal animation.

    python examples/example_skeletal_fps.py

Four skinned characters stand in a small arena. They idle, walk, run, jump,
shoot, react when hit and die. Locomotion blends between walk and run, and
shooting is layered on the upper body while the legs keep moving.

Controls:
    WASD          Move
    Shift         Sprint
    C             Crouch
    Space         Jump
    Mouse         Look around
    LMB           Fire
    R             Reload
    Tab           Select the next character
    1             Idle
    2             Walk
    3             Run
    4             Jump
    5             Shoot
    6             Hit reaction
    7             Death
    8             Walk / run blend
    9             Auto demo (cycles every behaviour)
    T             Respawn all characters
    Esc           Quit

Screenshot mode:
    python examples/example_skeletal_fps.py --screenshot /tmp/skeletal.png --pose walk

Models and licenses: engine/d3/assets/characters/CREDITS.md
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.animation import SkeletalAnimator
from engine.component import Script, Time
from engine.d3 import GameObject, Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.object3d import Object3D, create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.physics.collider import CapsuleCollider3D
from engine.d3.skinned import SkinnedMesh3D, character_asset
from engine.d3.weapon import Shooter, create_shooter, hitscan
from engine.graphics.material import UnlitMaterial
from engine.input import Keys, MouseButtons
from engine.types import Color

WEAPONS_DIR = ROOT / "example" / "weapons"

# Clip names per character. Missing roles fall back to a related clip.
CHARACTERS = {
    "kenney": {
        "file": "kenney_medium.glb",
        "label": "Kenney",
        "height": 1.8,
        "facing": 180.0,
        "clips": {
            "idle": "Idle",
            "walk": "Walk",
            "run": "Run",
            "jump": "Jump",
            "shoot": "Shoot",
            "hit": "Attack",
            "death": "Death",
            "crouch": "Crouch",
        },
        "upper": ("Chest",),
    },
    "knight": {
        "file": "kaykit_knight.glb",
        "label": "KayKit Knight",
        "height": 1.9,
        "facing": 180.0,
        "clips": {
            "idle": "Idle",
            "walk": "Walking_A",
            "run": "Running_A",
            "jump": "Jump_Full_Short",
            "shoot": "2H_Ranged_Shoot",
            "hit": "Hit_A",
            "death": "Death_A",
            "crouch": "Unarmed_Idle",
        },
        "upper": ("chest",),
    },
    "fox": {
        "file": "Fox.glb",
        "label": "Fox",
        "height": 0.8,
        "facing": 180.0,
        "clips": {
            "idle": "Survey",
            "walk": "Walk",
            "run": "Run",
            "jump": "Run",
            "shoot": "Survey",
            "hit": "Survey",
            "death": "Survey",
            "crouch": "Survey",
        },
        "upper": ("b_Spine01_02",),
    },
    "cesium": {
        "file": "CesiumMan.glb",
        "label": "CesiumMan",
        "height": 1.8,
        "facing": 180.0,
        "clips": {
            "idle": "clip_0",
            "walk": "clip_0",
            "run": "clip_0",
            "jump": "clip_0",
            "shoot": "clip_0",
            "hit": "clip_0",
            "death": "clip_0",
            "crouch": "clip_0",
        },
        "upper": ("torso_joint_3",),
    },
}

MODES = ("idle", "walk", "run", "jump", "shoot", "hit", "death", "blend")
AUTO_CYCLE = ("idle", "walk", "blend", "run", "jump", "shoot", "hit", "death")


def _xyz(v):
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)


class AnimatedBot(Script):
    """Drives one skinned character through idle, locomotion and combat clips."""

    def __init__(self, scene, kind: str, home, use_animator: bool = False):
        super().__init__()
        self.scene_ref = scene
        self.kind = kind
        self.spec = CHARACTERS[kind]
        self.home = np.asarray(home, dtype=np.float64)
        self.use_animator = use_animator
        self.mode = "idle"
        self.mode_time = 0.0
        self.auto = True
        self.mesh = None
        self.health = None
        self.animator = None
        self.patrol = 0.0
        self.air_y = 0.0
        self.air_v = 0.0
        self.shoot_cooldown = 0.0
        self.blend_phase = 0.0
        self.respawn_in = 0.0
        self.facing_offset = float(self.spec["facing"])

    def bind(self, mesh: SkinnedMesh3D, health: Health):
        self.mesh = mesh
        self.health = health
        health.on_damaged = self._on_damaged
        health.on_died = self._on_died
        if self.use_animator:
            anim = SkeletalAnimator(mesh)
            for name in ("idle", "walk", "run", "jump", "shoot", "hit", "death"):
                anim.add_clip_state(name, self.clip(name), is_initial=(name == "idle"),
                                    fade=0.18, loop=name in ("idle", "walk", "run"))
            self.game_object.add_component(anim)
            self.animator = anim
            anim.start()
        self.set_mode("idle", force=True)

    def clip(self, role: str) -> str:
        name = self.spec["clips"][role]
        if self.mesh is not None and self.mesh.model_asset.has_clip(name):
            return self.mesh.model_asset.clip(name).name
        return self.mesh.clip_names[0]

    def set_mode(self, mode: str, force: bool = False):
        if self.mesh is None:
            return
        if mode == self.mode and not force:
            return
        if self.mode == "death" and not force and self.health is not None and not self.health.is_alive:
            return
        self.mode = mode
        self.mode_time = 0.0
        mesh = self.mesh
        if self.animator is not None and mode != "blend":
            target = mode if mode in ("idle", "walk", "run", "jump", "shoot", "hit", "death") else "idle"
            if force:
                mesh.player.stop_overlay(0.0)
                self.animator.play_state(target)
                if self.animator._current_state is not None and self.animator._current_state.name == target:
                    self.animator._set_state(self.animator._current_state)
            else:
                self.animator.play_state(target)
            return
        if self.animator is not None and mode == "blend":
            # Leave the animator path for a direct blend on this mesh.
            mesh._animator_driver = None
        if mode == "idle":
            mesh.play(self.clip("idle"), fade=0.2, loop=True, restart=force)
        elif mode == "walk":
            mesh.play(self.clip("walk"), fade=0.2, loop=True, restart=force)
        elif mode == "run":
            mesh.play(self.clip("run"), fade=0.2, loop=True, restart=force)
        elif mode == "jump":
            mesh.play(self.clip("jump"), fade=0.12, loop=False, restart=True)
            self.air_v = 4.2
            self.air_y = 0.0
        elif mode == "shoot":
            mesh.play(self.clip("walk") if self.kind != "cesium" else self.clip("idle"), fade=0.15, loop=True)
            bones = [b for b in self.spec["upper"] if mesh.skeleton.index_of(b) is not None]
            mesh.play_overlay(self.clip("shoot"), bones=bones or None, loop=False, fade=0.1)
            self.shoot_cooldown = 0.15
        elif mode == "hit":
            mesh.play(self.clip("hit"), fade=0.08, loop=False, restart=True)
        elif mode == "death":
            mesh.stop_overlay(0.05)
            mesh.play(self.clip("death"), fade=0.12, loop=False, restart=True)
        elif mode == "blend":
            mesh.blend(self.clip("walk"), self.clip("run"), 0.0, fade=0.15)
        elif mode == "crouch":
            mesh.play(self.clip("crouch"), fade=0.15, loop=True, restart=force)

    def _on_damaged(self, health, amount, source):
        if health.is_alive and self.mode != "death":
            self.set_mode("hit", force=True)
            self.mode_time = 0.0

    def _on_died(self, health, source):
        self.set_mode("death", force=True)
        self.respawn_in = 3.0

    def revive(self):
        hp = self.health
        hp._alive = True
        hp.current = hp.max_health
        self.air_y = 0.0
        self.air_v = 0.0
        self.mesh.stop_overlay(0.0)
        self.set_mode("idle", force=True)

    def tick(self, dt: float, player_pos: np.ndarray):
        go = self.game_object
        mesh = self.mesh
        if go is None or mesh is None:
            return
        self.mode_time += dt
        self.shoot_cooldown -= dt

        if self.mode == "death":
            self.respawn_in -= dt
            if self.respawn_in <= 0.0 and self.auto:
                self.revive()
            return

        if self.auto and self.mode_time > self._mode_length():
            idx = AUTO_CYCLE.index(self.mode) if self.mode in AUTO_CYCLE else 0
            nxt = AUTO_CYCLE[(idx + 1) % len(AUTO_CYCLE)]
            if nxt == "hit":
                self.health.apply_damage(8.0, source=None)
                if self.mode != "hit":
                    self.set_mode("hit", force=True)
            elif nxt == "death":
                self.health.kill(source=None)
            else:
                self.set_mode(nxt, force=True)

        pos = _xyz(go.transform.position)
        speed = 0.0
        if self.mode == "walk":
            speed = 1.3
        elif self.mode == "run":
            speed = 3.2
        elif self.mode == "blend":
            self.blend_phase += dt
            weight = 0.5 + 0.5 * math.sin(self.blend_phase * 1.4)
            mesh.set_blend_weight(weight)
            speed = 1.3 + 1.9 * weight
        elif self.mode == "shoot":
            speed = 1.0

        if speed > 0.0:
            self.patrol += dt * speed / 2.2
            offset = math.sin(self.patrol) * 0.7
            pos[0] = self.home[0] + offset
            # Face along the patrol direction.
            direction = math.cos(self.patrol)
            yaw = 90.0 if direction >= 0.0 else -90.0
            go.transform.rotation = (0.0, yaw + self.facing_offset - 180.0, 0.0)
        elif self.mode in ("idle", "shoot", "hit", "jump", "crouch"):
            to_player = player_pos - pos
            yaw = math.degrees(math.atan2(to_player[0], to_player[2]))
            go.transform.rotation = (0.0, yaw + self.facing_offset - 180.0, 0.0)

        if self.mode == "jump" or self.air_y > 0.0:
            self.air_v -= 12.0 * dt
            self.air_y = max(0.0, self.air_y + self.air_v * dt)
            if self.air_y <= 0.0 and self.air_v < 0.0:
                self.air_v = 0.0
                if self.mode == "jump" and self.mode_time > 0.4:
                    self.set_mode("idle", force=True)
        pos[1] = self.home[1] + self.air_y
        go.transform.position = (float(pos[0]), float(pos[1]), float(pos[2]))

        if self.mode == "shoot" and self.shoot_cooldown <= 0.0:
            self.shoot_cooldown = 0.9
            bones = [b for b in self.spec["upper"] if mesh.skeleton.index_of(b) is not None]
            mesh.play_overlay(self.clip("shoot"), bones=bones or None, loop=False, fade=0.08)
            self.scene_ref.bot_fire(self)
        if self.mode == "hit" and self.mode_time > 0.7 and not self.auto:
            self.set_mode("idle", force=True)
        if self.mode == "shoot" and mesh.player.overlay_name is None and self.shoot_cooldown < 0.2:
            pass

    def _mode_length(self) -> float:
        return {
            "idle": 1.6,
            "walk": 2.2,
            "run": 1.8,
            "jump": 1.1,
            "shoot": 2.0,
            "hit": 0.9,
            "death": 2.4,
            "blend": 2.4,
            "crouch": 1.4,
        }.get(self.mode, 1.5)

    def label(self) -> str:
        mesh = self.mesh
        name = mesh.current_clip_name if mesh is not None else "-"
        overlay = mesh.player.overlay_name if mesh is not None else None
        extra = f" + {overlay}" if overlay else ""
        if mesh is not None and mesh.player._blend is not None:
            extra += f" blend {mesh.player._blend_weight:.2f}"
        hp = int(self.health.current) if self.health is not None else 0
        return f"{self.spec['label']}: {self.mode} [{name}{extra}]  HP {hp}"


class SkeletalFpsScene(Scene3D):
    """First-person range populated by skinned characters."""

    def __init__(self, demo_pose=None, grab_mouse=True):
        self._demo_pose = demo_pose
        self._grab_mouse = grab_mouse
        super().__init__()

    def setup(self):
        super().setup()

        floor = self.add_object(create_plane(40, 40, color=(0.28, 0.30, 0.32)))
        floor.transform.position = (0, 0, 0)
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D())

        wall = self.add_object(create_cube(1.0, color=(0.36, 0.40, 0.46)))
        wall.transform.position = (0, 2.0, -9)
        wall.transform.scale_xyz = (18, 4.0, 0.4)
        wall.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        wall.add_component(BoxCollider3D())

        for x, z in ((-6.5, -6.0), (6.5, -6.5)):
            block = self.add_object(create_cube(1.0, color=(0.45, 0.38, 0.28)))
            block.transform.position = (x, 0.5, z)
            block.transform.scale_xyz = (1.6, 1.0, 1.0)
            block.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            block.add_component(BoxCollider3D())

        if self.light is not None:
            self.light.cast_shadows = False
            self.light.direction = (0.35, -1.0, -0.45)
            self.light.ambient = 0.45

        self.player = self.add_object(create_shooter(position=(0, 1.0, 2.2), weapons=("rifle", "pistol")))
        self.controller = self.player.get_component(CharacterController3D)
        self.shooter = self.player.get_component(Shooter)
        self.shooter.crosshair.enabled = True
        self.controller.attach_camera(self.camera)
        self.controller.set_look(0.0, -0.08)
        if self.camera is not None:
            self.camera.near = 0.05
            self.camera.skybox = None

        self._viewmodel = None
        pistol = WEAPONS_DIR / "blaster-d.glb"
        if pistol.exists():
            vm = self.load_object(str(pistol))
            vm.name = "Viewmodel"
            vm.transform.scale = 0.32
            self._viewmodel = vm

        self.bots = []
        layout = (
            ("kenney", (-2.4, 0.0, -3.6), False),
            ("knight", (-0.8, 0.0, -4.0), True),
            ("fox", (0.9, 0.0, -3.4), False),
            ("cesium", (2.5, 0.0, -3.8), False),
        )
        for kind, home, use_animator in layout:
            self.bots.append(self._spawn_bot(kind, home, use_animator))
        self.selected = 0
        self._tracers = []
        self._clock = 0.0

        if self._demo_pose:
            for bot in self.bots:
                bot.auto = False
                bot.set_mode(self._demo_pose, force=True)

        import pygame
        if self._grab_mouse:
            pygame.mouse.set_visible(False)
            pygame.event.set_grab(True)
        self._look_sens = 0.0035
        self._place_viewmodel()

    def _spawn_bot(self, kind, home, use_animator):
        spec = CHARACTERS[kind]
        go = GameObject(spec["label"])
        go.tag = "Enemy"
        mesh = SkinnedMesh3D(character_asset(spec["file"]), height=spec["height"], autoplay="auto", fade=0.2)
        go.add_component(mesh)
        col = CapsuleCollider3D(center=(0.0, spec["height"] * 0.5, 0.0), radius=0.38, height=spec["height"])
        go.add_component(col)
        go.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        hp = Health(max_health=60.0, team=2, destroy_on_death=False)
        go.add_component(hp)
        bot = AnimatedBot(self, kind, home, use_animator=use_animator)
        go.add_component(bot)
        go.transform.position = tuple(home)
        self.add_object(go)
        bot.bind(mesh, hp)
        try:
            col.update_bounds()
        except Exception:
            pass
        return bot

    def bot_fire(self, bot: AnimatedBot):
        """A bot shot: a short tracer toward the player and a little damage."""
        origin = _xyz(bot.game_object.transform.position)
        origin[1] += bot.spec["height"] * 0.72
        target = _xyz(self.player.transform.position)
        target[1] += 0.6
        direction = target - origin
        dist = float(np.linalg.norm(direction))
        if dist < 1e-3:
            return
        direction /= dist
        hit = hitscan(origin + direction * 0.6, direction, self, max_distance=30.0, ignore=(bot.game_object,))
        end = target
        if hit is not None:
            end = np.asarray(hit.point, dtype=np.float64)
            go = getattr(hit.collider, "game_object", None)
            if go is self.player:
                hp = self.player.get_component(Health)
                if hp is not None and hp.is_alive:
                    hp.apply_damage(4.0, source=bot.health)
        self._tracer(origin + direction * 0.5, end)

    def _tracer(self, start, end):
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        delta = end - start
        dist = float(np.linalg.norm(delta))
        if dist < 0.05:
            return
        go = create_cube(1.0, color=(1.0, 0.75, 0.25))
        go.name = "Tracer"
        go.transform.scale_xyz = (0.04, 0.04, dist)
        mid = (start + end) * 0.5
        go.transform.position = (float(mid[0]), float(mid[1]), float(mid[2]))
        go.transform.look_at(tuple(float(v) for v in end))
        obj = go.get_component(Object3D)
        if obj is not None:
            obj.material = UnlitMaterial(color=(1.0, 0.75, 0.25))
            obj.cast_shadows = False
        self.add_object(go)
        self._tracers.append([go, 0.08])

    def _place_viewmodel(self):
        """Lock the viewmodel to the camera of the current frame."""
        if self._viewmodel is None or self.camera is None:
            return
        cam_t = self.camera.game_object.transform
        cam_m = np.asarray(cam_t.get_model_matrix(), dtype=np.float64)
        local = np.array([0.24, -0.22, -0.48, 1.0])
        p = local @ cam_m
        self._viewmodel.transform.position = (float(p[0]), float(p[1]), float(p[2]))
        self._viewmodel.transform.rotation = cam_t.world_rotation

    def on_update(self):
        dt = float(getattr(Time, "delta_time", 0.0) or 1.0 / 60.0)
        self._clock += dt
        c = self.controller
        if self._demo_pose is None:
            mx = (1.0 if self.window.is_key_pressed(Keys.D) else 0.0) - (1.0 if self.window.is_key_pressed(Keys.A) else 0.0)
            mz = (1.0 if self.window.is_key_pressed(Keys.W) else 0.0) - (1.0 if self.window.is_key_pressed(Keys.S) else 0.0)
            c.set_move_input(mx, mz, sprint=self.window.is_key_pressed(Keys.LSHIFT))
            c.set_crouch(self.window.is_key_pressed(Keys.C))
            if self.window.is_mouse_button_pressed(MouseButtons.LEFT):
                res = self.shooter.fire(held=True)
                if res.fired:
                    self._player_shot(res)
            else:
                self.shooter.release()
        player_pos = _xyz(self.player.transform.position)
        for bot in self.bots:
            bot.tick(dt, player_pos)
        keep = []
        for item in self._tracers:
            item[1] -= dt
            if item[1] <= 0.0:
                self.destroy(item[0])
            else:
                keep.append(item)
        self._tracers = keep
        bot = self.bots[self.selected]
        self.window.set_caption(f"Skeletal FPS  {bot.label()}  {self.window.fps:.0f} FPS")

    def on_late_update(self):
        # CharacterController3D.late_update has already moved the camera for
        # this frame, so the weapon is placed against the pose that is drawn.
        self._place_viewmodel()

    def _player_shot(self, res):
        eye, aim = self.shooter.muzzle()
        eye = np.asarray(eye, dtype=np.float64)
        aim = np.asarray(aim, dtype=np.float64)
        end = eye + aim * 30.0
        if res.hits:
            end = np.asarray(res.hits[0].point, dtype=np.float64)
        self._tracer(eye + aim * 0.4 + np.array([0.12, -0.12, 0.0]), end)

    def on_draw(self):
        super().on_draw()
        self.shooter.draw_hud(self.window)
        self.window.draw_rectangle(8, 8, 430, 128, (0.05, 0.06, 0.08, 0.72))
        lines = ["Skeletal animation range   Tab select   1-9 set behaviour   T respawn"]
        for i, bot in enumerate(self.bots):
            mark = ">" if i == self.selected else " "
            lines.append(f"{mark} {bot.label()}")
        y = 18
        for line in lines:
            self.window.draw_text(line, 16, y, color=(1.0, 1.0, 1.0), font_size=16, anchor_x="left", anchor_y="top")
            y += 22

    def on_mouse_motion(self, x, y, dx, dy):
        if self._demo_pose is None:
            self.controller.add_look(-dx * self._look_sens, -dy * self._look_sens)

    def on_key_press(self, key, modifiers):
        bot = self.bots[self.selected]
        keys = {
            Keys.KEY_1: "idle",
            Keys.KEY_2: "walk",
            Keys.KEY_3: "run",
            Keys.KEY_4: "jump",
            Keys.KEY_5: "shoot",
            Keys.KEY_6: "hit",
            Keys.KEY_7: "death",
            Keys.KEY_8: "blend",
        }
        if key in keys:
            mode = keys[key]
            bot.auto = False
            if mode == "death":
                bot.health.kill(source=None)
            elif mode == "hit":
                if not bot.health.is_alive:
                    bot.revive()
                bot.health.apply_damage(8.0, source=None)
                if bot.mode != "hit":
                    bot.set_mode("hit", force=True)
            else:
                if not bot.health.is_alive:
                    bot.revive()
                bot.set_mode(mode, force=True)
        elif key == Keys.KEY_9:
            bot.auto = True
            if not bot.health.is_alive:
                bot.revive()
            bot.set_mode("idle", force=True)
        elif key == Keys.TAB:
            self.selected = (self.selected + 1) % len(self.bots)
        elif key == Keys.SPACE:
            self.controller.jump()
        elif key == Keys.R:
            self.shooter.reload()
        elif key == Keys.T:
            for b in self.bots:
                b.revive()
                b.auto = True
            hp = self.player.get_component(Health)
            if hp is not None:
                hp._alive = True
                hp.current = hp.max_health
        elif key == Keys.ESCAPE:
            import pygame
            pygame.mouse.set_visible(True)
            pygame.event.set_grab(False)
            self.window.close()

    def on_key_release(self, key, modifiers):
        pass


def capture_frame(window, path):
    """Save the current framebuffer to a PNG."""
    from PIL import Image
    ctx = window._ctx
    fbo = getattr(window, "_screen_fbo", None) or ctx.screen
    w, h = fbo.size
    raw = fbo.read(components=3, alignment=1)
    img = Image.frombytes("RGB", (w, h), raw).transpose(Image.FLIP_TOP_BOTTOM)
    img.save(path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="PyEngine skeletal animation FPS example")
    parser.add_argument("--screenshot", default=None, help="Write a PNG of the running example and exit")
    parser.add_argument("--pose", default=None, choices=MODES, help="Hold every character in this behaviour")
    parser.add_argument("--frames", type=int, default=40, help="Frames to simulate before --screenshot")
    args = parser.parse_args(argv)

    print("WASD move | Mouse look | LMB fire | Tab select character | 1-8 behaviour | 9 auto | T respawn | Esc quit")
    window = Window3D(1100, 680, "PyEngine - Skeletal Animation FPS", vsync=False, background_color=(0.16, 0.18, 0.22))
    window.shadows_enabled = False
    scene = SkeletalFpsScene(demo_pose=args.pose, grab_mouse=args.screenshot is None)
    window.show_scene(scene)
    if args.screenshot:
        captured = {"done": False}
        original = window.on_draw

        def _hook():
            original()
            if captured.get("armed"):
                import pygame
                window._render_2d_overlay()
                capture_frame(window, args.screenshot)
                captured["done"] = True

        window.on_draw = _hook
        for i in range(max(1, args.frames)):
            if i == max(1, args.frames) - 1:
                captured["armed"] = True
            window.tick(60)
            if captured["done"]:
                break
        window.close()
        print(f"Saved {args.screenshot}")
        return
    window.run(0)


if __name__ == "__main__":
    main()
