"""First-person shooter with 3D weapon viewmodels.

    python examples/example_weapon_shooter.py

Controls:
    WASD          Move
    Shift         Sprint
    C             Crouch
    Space         Jump
    Mouse         Look around
    LMB           Fire
    R             Reload
    1 - 5         Switch weapon (Pistol / Rifle / Shotgun / Rocket / Sniper)
    Mouse Wheel   Cycle weapons
    E             Use / pick up nearby object
    T             Respawn all range targets
    Esc           Quit

3D Weapon Assets:
    Kenney — Blaster Kit (v2.1), CC0 1.0 Universal (Public Domain)
    https://kenney.nl/assets/blaster-kit
    Files in example/weapons/:
        blaster-b.glb  (Pistol)
        blaster-d.glb  (Rifle)
        blaster-g.glb  (Shotgun)
        blaster-h.glb  (Rocket Launcher)
    See example/weapons/CREDITS.md for full details.
"""
import math

import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.component import Script, Time
from engine.d3 import GameObject, Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.object3d import Object3D, create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.physics.character import create_crate
from engine.d3.weapon import Shooter, apply_spread, create_shooter, create_target, hitscan
from engine.graphics.material import UnlitMaterial
from engine.input import Keys, MouseButtons
from engine.types import Color

WEAPONS_DIR = ROOT / "example" / "weapons"

# (preset_name, model_filename, local_pos, scale)
# Kenney Blaster Kit models are +Y up with barrels pointing along -Z
# (matching PyEngine's camera forward axis).
WEAPON_LOADOUT = [
    ("pistol",  "blaster-b.glb", (0.24, -0.20, -0.46), 0.58),
    ("rifle",   "blaster-d.glb", (0.26, -0.21, -0.54), 0.48),
    ("shotgun", "blaster-g.glb", (0.26, -0.22, -0.52), 0.52),
    ("rocket",  "blaster-h.glb", (0.26, -0.24, -0.50), 0.80),
    ("sniper",  "blaster-f.glb", (0.26, -0.21, -0.56), 0.50),
]


class ViewmodelFollow(Script):
    """Keeps the weapon viewmodels fixed relative to the camera.

    Runs in late_update, after CharacterController3D has moved the camera,
    so the weapon is placed with this frame's camera transform.
    """

    def __init__(self, scene):
        super().__init__()
        self._scene = scene

    def late_update(self) -> None:
        self._scene._place_viewmodels()


class PatrolTarget(Script):
    """Simple side-to-side strafing motion for moving range targets."""

    def __init__(self, center_x: float, amplitude: float = 2.5, speed: float = 1.6, phase: float = 0.0):
        super().__init__()
        self.center_x = float(center_x)
        self.amplitude = float(amplitude)
        self.speed = float(speed)
        self._t = float(phase)

    def update(self) -> None:
        if self.game_object is None:
            return
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
        self._t += dt * self.speed
        pos = self.game_object.transform.position
        self.game_object.transform.position = (
            self.center_x + math.sin(self._t) * self.amplitude,
            pos[1],
            pos[2],
        )


class BulletVisual(Script):
    """A short, bright streak that flies from the barrel to where the shot landed.

    Hitscan shots are resolved instantly, so this is only a visual: it does no
    damage and disappears when it reaches its end point.
    """

    def __init__(self, velocity, distance: float, length: float):
        super().__init__()
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.remaining = float(distance)
        self.length = float(length)
        self._prev = None

    def update(self) -> None:
        go = self.game_object
        if go is None:
            return
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
        if dt <= 0.0:
            dt = 1.0 / 60.0
        step = self.velocity * dt
        step_len = float(np.linalg.norm(step))
        speed = float(np.linalg.norm(self.velocity))
        if speed > 0.0:
            # Stretch the streak by how far it travels in one frame so fast
            # shots don't look like a dotted line.
            go.transform.scale_xyz = (go.transform.scale_xyz[0], go.transform.scale_xyz[1],
                                      max(self.length, step_len * 1.2))
        if step_len >= self.remaining:
            self._destroy()
            return
        pos = np.asarray(go.transform.position, dtype=np.float64) + step
        go.transform.position = (float(pos[0]), float(pos[1]), float(pos[2]))
        self.remaining -= step_len

    def _destroy(self) -> None:
        go = self.game_object
        if go is not None and self.scene is not None:
            self.scene.destroy(go)


class WeaponShooterScene(Scene3D):
    """First-person shooter showcasing 3D weapon viewmodels."""

    def setup(self):
        super().setup()

        # Arena floor
        floor = self.add_object(create_plane(60, 60, color=Color.DARK_GRAY))
        floor.transform.position = (0, 0, 0)
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D())

        # Backstop wall and side walls
        wall = self.add_object(create_cube(1.0, color=(0.22, 0.23, 0.26)))
        wall.transform.position = (0, 2.5, -20)
        wall.transform.scale_xyz = (26, 5.0, 0.5)
        wall.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        wall.add_component(BoxCollider3D())

        for sx in (-13.0, 13.0):
            side = self.add_object(create_cube(1.0, color=(0.20, 0.21, 0.24)))
            side.transform.position = (sx, 2.0, -7.0)
            side.transform.scale_xyz = (0.5, 4.0, 26.0)
            side.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            side.add_component(BoxCollider3D())

        # Cover blocks
        for x, z in ((-5.5, -3.5), (5.5, -4.0), (0.0, -1.5)):
            block = self.add_object(create_cube(1.0, color=Color.GRAY))
            block.transform.position = (x, 0.65, z)
            block.transform.scale_xyz = (1.8, 1.3, 0.7)
            block.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            block.add_component(BoxCollider3D())

        # Pickable crate (press E to pick up / drop)
        self.add_object(create_crate(position=(-7.0, 0.4, 0.5), mass=16, size=0.6))

        if self.light is not None:
            self.light.cast_shadows = False
            self.light.direction = (0.4, -1.0, -0.5)
            self.light.ambient = 0.35

        # Player with all 4 weapon presets
        preset_names = [entry[0] for entry in WEAPON_LOADOUT]
        self.player = self.add_object(
            create_shooter(position=(0, 1.2, 5.0), weapons=preset_names)
        )
        self.controller = self.player.get_component(CharacterController3D)
        self.shooter = self.player.get_component(Shooter)
        self.shooter.crosshair.enabled = True
        self.controller.attach_camera(self.camera)
        self.controller.set_look(0.0, -0.05)

        if self.camera is not None:
            if getattr(self.camera, "fov", 90) < 82.0:
                self.camera.fov = 82.0
            # Pull near clip in slightly so close weapon viewmodels never clip
            self.camera.near = 0.05

        # Attach 3D weapon viewmodels to the camera transform
        # The viewmodels are placed in camera space every frame after the
        # camera has moved (see ViewmodelFollow.late_update). They are not
        # parented to the camera because this engine version rotates a
        # child's local offset with the opposite rotation from the one used
        # to render it, which makes parented objects orbit when the parent
        # turns.
        self._viewmodel_follow = None

        self._weapon_models = []
        self._weapon_base_pos = []
        for preset, filename, local_pos, scale in WEAPON_LOADOUT:
            model_path = WEAPONS_DIR / filename
            go = self.load_object(str(model_path))
            go.name = f"Viewmodel_{preset}"
            go.transform.position = local_pos
            go.transform.rotation = (0.0, 0.0, 0.0)
            go.transform.scale = scale
            # These GLBs leave alphaMode unset, so the engine turns on texture
            # sampling for them. Their vertex colours already hold the sampled
            # Kenney colormap, and the texture lookup renders them black.
            obj3d = go.get_component(Object3D)
            if obj3d is not None:
                obj3d._uses_texture = False
            self._weapon_models.append(go)
            self._weapon_base_pos.append(local_pos)

        follow = GameObject("ViewmodelFollow")
        self._viewmodel_follow = follow.add_component(ViewmodelFollow(self))
        self.add_object(follow)

        self._active_weapon_idx = -1
        self._targets = []
        self._spawn_targets()
        self._sync_weapon_model(0)

        import pygame
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        self._look_sens = 0.0035

    def _spawn_targets(self) -> None:
        """Spawn static dummies, moving targets, and explosive/dynamic barrels."""
        for t in list(self._targets):
            if t in self.objects:
                self.destroy(t)
        self._targets.clear()

        # Static range dummies
        for i, x in enumerate((-5.0, -1.7, 1.7, 5.0)):
            dummy = self.add_object(create_target(
                position=(x, 0.9, -10.5), health=50, size=0.75,
                name=f"Dummy {i + 1}",
            ))
            self._targets.append(dummy)

        # Two patrolling targets in the back lane
        for i, (cx, z, phase) in enumerate(((-3.5, -15.0, 0.0), (3.5, -16.5, math.pi))):
            mover = create_target(
                position=(cx, 1.1, z), health=75, size=0.9,
                color=(0.78, 0.16, 0.16), name=f"Patrol {i + 1}",
            )
            mover.add_component(PatrolTarget(center_x=cx, amplitude=2.6, speed=1.5, phase=phase))
            self.add_object(mover)
            self._targets.append(mover)

        # Dynamic barrels (react to hitscan impulses and rocket explosions)
        for x in (-2.6, 0.0, 2.6):
            barrel = create_target(
                position=(x, 0.55, -6.5), health=35, size=0.55,
                color=Color.ORANGE, name="Barrel", dynamic=True,
            )
            self.add_object(barrel)
            self._targets.append(barrel)

    def _sync_weapon_model(self, index: int) -> None:
        """Show only the currently selected weapon viewmodel."""
        if not self._weapon_models:
            return
        idx = int(index) % len(self._weapon_models)
        if idx == self._active_weapon_idx:
            return
        self._active_weapon_idx = idx
        for i, go in enumerate(self._weapon_models):
            obj3d = go.get_component(Object3D)
            if obj3d is not None:
                obj3d.visible = (i == idx)

    def _place_viewmodels(self) -> None:
        """Put every viewmodel at its camera-space offset for the current camera."""
        cam_t = self.camera.game_object.transform
        cam_m = np.asarray(cam_t.get_model_matrix(), dtype=np.float64)
        cam_rot = cam_t.world_rotation
        for go, local in zip(self._weapon_models, self._weapon_base_pos):
            p = np.array([local[0], local[1], local[2], 1.0], dtype=np.float64) @ cam_m
            go.transform.position = (float(p[0]), float(p[1]), float(p[2]))
            go.transform.rotation = cam_rot

    # Approximate barrel tip of each viewmodel, in camera space.
    BARREL_TIPS = {
        "pistol": (0.24, -0.17, -0.66),
        "rifle": (0.26, -0.18, -0.80),
        "shotgun": (0.26, -0.19, -0.76),
        "rocket": (0.26, -0.22, -0.78),
        "sniper": (0.26, -0.18, -0.86),
    }
    BULLET_SPEED = 70.0
    BULLET_LENGTH = 0.45
    BULLET_COLOR = (1.0, 0.82, 0.35)

    def _camera_basis(self):
        m = np.asarray(self.camera.game_object.transform.rotation_matrix, dtype=np.float64)
        right, up, forward = m[:, 0], m[:, 1], -m[:, 2]
        pos = np.asarray(self.camera.game_object.transform.world_position, dtype=np.float64)
        return pos, right, up, forward

    def _barrel_world(self) -> np.ndarray:
        pos, right, up, forward = self._camera_basis()
        preset = WEAPON_LOADOUT[max(self._active_weapon_idx, 0)][0]
        x, y, z = self.BARREL_TIPS[preset]
        return pos + right * x + up * y + forward * (-z)

    def _spawn_bullet_visuals(self, res) -> None:
        """Spawn flying streaks for hitscan shots. Rockets are real projectiles."""
        gun = self.shooter.current
        if gun is None or res.projectile is not None:
            return
        eye = np.asarray(self.shooter.muzzle()[0], dtype=np.float64)
        aim = np.asarray(self.controller.look_forward, dtype=np.float64)
        start = self._barrel_world()

        ends = []
        for hit in res.hits:
            ends.append(np.asarray(hit.point, dtype=np.float64))
        pellets = max(1, int(gun.pellets))
        ignore = (self.player,)
        while len(ends) < pellets:
            d = apply_spread(aim, float(gun.spread), rng=gun.rng)
            hit = hitscan(eye, d, self, max_distance=float(gun.range), ignore=ignore)
            if hit is not None:
                ends.append(np.asarray(hit.point, dtype=np.float64))
            else:
                ends.append(eye + d * float(gun.range))

        thickness = 0.035 if pellets == 1 else 0.025
        for end in ends:
            delta = end - start
            dist = float(np.linalg.norm(delta))
            if dist < 0.05:
                continue
            direction = delta / dist
            go = create_cube(1.0, color=self.BULLET_COLOR)
            go.name = "BulletVisual"
            go.transform.scale_xyz = (thickness, thickness, self.BULLET_LENGTH)
            go.transform.position = (float(start[0]), float(start[1]), float(start[2]))
            go.transform.look_at(tuple(float(v) for v in end))
            obj = go.get_component(Object3D)
            if obj is not None:
                obj.material = UnlitMaterial(color=self.BULLET_COLOR)
                obj.cast_shadows = False
                obj.receive_shadows = False
            go.add_component(BulletVisual(direction * self.BULLET_SPEED, dist, self.BULLET_LENGTH))
            self.add_object(go)

    def _launch_rocket_from_barrel(self, res) -> None:
        """Start the rocket at the launcher's barrel tip instead of the eye.

        The rocket flies from the barrel toward the point under the crosshair,
        so it still lands where the player is aiming.
        """
        proj = res.projectile
        go = getattr(proj, "game_object", None)
        if go is None:
            return
        eye = np.asarray(self.shooter.muzzle()[0], dtype=np.float64)
        aim = np.asarray(self.controller.look_forward, dtype=np.float64)
        gun = self.shooter.current
        reach = float(getattr(gun, "range", 200.0) or 200.0)
        hit = hitscan(eye, aim, self, max_distance=reach, ignore=(self.player,))
        target = np.asarray(hit.point, dtype=np.float64) if hit is not None else eye + aim * reach
        start = self._barrel_world()
        delta = target - start
        dist = float(np.linalg.norm(delta))
        if dist < 1e-4:
            return
        speed = float(np.linalg.norm(proj.velocity))
        proj.velocity = delta / dist * speed
        go.transform.position = (float(start[0]), float(start[1]), float(start[2]))

    def _alive_targets(self) -> int:
        count = 0
        for t in self._targets:
            if t not in self.objects:
                continue
            hp = t.get_component(Health)
            if hp is not None and hp.is_alive:
                count += 1
        return count

    def on_update(self):
        dt = float(getattr(Time, "delta_time", 0.0) or 1.0 / 60.0)
        c = self.controller
        mx = (1.0 if self.window.is_key_pressed(Keys.D) else 0.0) - (
            1.0 if self.window.is_key_pressed(Keys.A) else 0.0
        )
        mz = (1.0 if self.window.is_key_pressed(Keys.W) else 0.0) - (
            1.0 if self.window.is_key_pressed(Keys.S) else 0.0
        )
        sprinting = self.window.is_key_pressed(Keys.LSHIFT)
        c.set_move_input(mx, mz, sprint=sprinting)
        c.set_crouch(self.window.is_key_pressed(Keys.C))

        if self.window.is_mouse_button_pressed(MouseButtons.LEFT):
            res = self.shooter.fire(held=True)
            if res.fired:
                self._spawn_bullet_visuals(res)
                self._launch_rocket_from_barrel(res)
        else:
            self.shooter.release()

        # Sync viewmodel visibility with Shooter._index
        self._sync_weapon_model(self.shooter._index)


        gun = self.shooter.current
        ammo = f"{gun.ammo}/{gun.reserve}" if gun else "-"
        hp = self.player.get_component(Health)
        hp_txt = f"{int(hp.current)}" if hp else "-"
        alive = self._alive_targets()
        self.window.set_caption(
            f"Weapon Shooter  HP {hp_txt}  {gun.display_name if gun else ''} {ammo}  "
            f"Targets {alive}/{len(self._targets)}  {self.window.fps:.0f} FPS"
        )

    def on_draw(self):
        super().on_draw()
        self.controller.draw_prompt(self.window)
        self.shooter.draw_hud(self.window)
        alive = self._alive_targets()
        total = len(self._targets)
        status = f"Targets: {alive}/{total}" if alive > 0 else "Range cleared! Press T to respawn"
        self.window.draw_text(
            status, 20, 24,
            color=(0.55, 1.0, 0.65) if alive == 0 else (1.0, 1.0, 1.0),
            font_size=18, anchor_x="left", anchor_y="top",
        )
        self.window.draw_text(
            "1:Pistol  2:Rifle  3:Shotgun  4:Rocket  5:Sniper  |  R:Reload  T:Respawn  Esc:Quit",
            20, 50,
            color=(0.82, 0.85, 0.90),
            font_size=14, anchor_x="left", anchor_y="top",
        )

    def on_mouse_motion(self, x, y, dx, dy):
        self.controller.add_look(-dx * self._look_sens, -dy * self._look_sens)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if scroll_y > 0:
            self.shooter.cycle(-1)
        elif scroll_y < 0:
            self.shooter.cycle(1)

    def on_key_press(self, key, modifiers):
        if key == Keys.SPACE:
            self.controller.jump()
        elif key == Keys.E:
            self.controller.use()
        elif key == Keys.R:
            self.shooter.reload()
        elif key == Keys.T:
            self._spawn_targets()
        elif key == Keys.KEY_1:
            self.shooter.select(0)
        elif key == Keys.KEY_2:
            self.shooter.select(1)
        elif key == Keys.KEY_3:
            self.shooter.select(2)
        elif key == Keys.KEY_4:
            self.shooter.select(3)
        elif key == Keys.KEY_5:
            self.shooter.select(4)
        elif key == Keys.ESCAPE:
            import pygame
            pygame.mouse.set_visible(True)
            pygame.event.set_grab(False)
            self.window.close()


if __name__ == "__main__":
    print("WASD move | Mouse look | LMB fire | R reload | 1-5/Scroll switch | T respawn | Esc quit")
    window = Window3D(1024, 640, "PyEngine - Weapon Shooter", vsync=False)
    window.shadows_enabled = False
    window.show_scene(WeaponShooterScene())
    window.run(0)
