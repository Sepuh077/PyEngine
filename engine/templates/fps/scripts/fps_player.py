"""First-person player controls for the FPS starter.

Attach this script to the Player object in scenes/main.scene. The Player
object already carries CharacterController3D, Shooter, Weapon and Health
components in the scene file.
"""
import math

import numpy as np

from engine.component import Script, Time, InspectorField
from engine.d3.health import Health
from engine.d3.object3d import Object3D, create_cube
from engine.d3.physics.character import CharacterController3D
from engine.d3.weapon import Shooter, apply_spread, hitscan
from engine.graphics.material import UnlitMaterial
from engine.input import Input, Keys, MouseButtons
from engine.log import log_ignored


def _script_named(obj, name):
    """Find a script by class name, even if its module was reloaded."""
    for comp in obj.components:
        if type(comp).__name__ == name:
            return comp
    return None


def _dt() -> float:
    dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
    return dt if dt > 0.0 else 1.0 / 60.0


def camera_basis(camera):
    """Return (position, right, up, forward) of a camera in world space."""
    t = camera.game_object.transform
    m = np.asarray(t.rotation_matrix, dtype=np.float64)
    right, up, forward = m[:, 0], m[:, 1], -m[:, 2]
    pos = np.asarray(t.world_position, dtype=np.float64)
    return pos, right, up, forward


class FpsPlayer(Script):
    """WASD movement, captured mouse look, shooting and the combat HUD."""

    look_sensitivity = InspectorField(float, default=0.0028, min_value=0.0002, max_value=0.02,
                                      tooltip="Radians of look per mouse pixel")
    capture_mouse = InspectorField(bool, default=True, tooltip="Hide and grab the mouse while playing")
    respawn_delay = InspectorField(float, default=2.0, min_value=0.0, max_value=10.0)
    bullet_speed = InspectorField(float, default=70.0, min_value=5.0, max_value=300.0)

    def __init__(self):
        super().__init__()
        self._controller = None
        self._shooter = None
        self._health = None
        self._captured = False
        self._resume_capture = False
        self._spawn = (0.0, 1.0, 0.0)
        self._dead_timer = 0.0
        self._look_dx = 0.0
        self._look_dy = 0.0
        self._viewmodels = []
        self._active_index = -1
        self._kills = 0
        self._shots = 0

    # -- helpers ------------------------------------------------------------

    def _in_editor(self) -> bool:
        window = getattr(self.scene, "window", None)
        return window is not None and not getattr(window, "_use_pygame_events", True)

    def set_mouse_captured(self, captured: bool) -> None:
        self._captured = bool(captured)
        if self._captured:
            self._resume_capture = False
        # Record the request on the engine so the editor can mirror it even
        # when there is no pygame display. A standalone game also applies it.
        set_cursor = getattr(Input, "set_cursor", None)
        if set_cursor is not None:
            set_cursor(visible=not self._captured, locked=self._captured)
        try:
            import pygame
            if set_cursor is None:
                pygame.mouse.set_visible(not self._captured)
                pygame.event.set_grab(self._captured)
            if pygame.display.get_init() and pygame.display.get_surface() is not None:
                pygame.mouse.get_rel()
        except Exception:
            log_ignored("fps_player: capture mouse")
        self._look_dx = 0.0
        self._look_dy = 0.0

    def on_cursor_recapture(self) -> None:
        # The editor recaptured the play cursor after Esc released it.
        if self.capture_mouse:
            self.set_mouse_captured(True)

    def _find_viewmodels(self):
        found = []
        scene = self.scene
        if scene is None:
            return found
        for obj in scene.objects:
            vm = _script_named(obj, "FpsViewmodel")
            if vm is not None:
                found.append(vm)
        found.sort(key=lambda vm: int(vm.weapon_index))
        return found

    def _sync_viewmodels(self) -> None:
        if self._shooter is None:
            return
        idx = int(self._shooter._index)
        if idx == self._active_index:
            return
        self._active_index = idx
        for vm in self._viewmodels:
            vm.set_active_viewmodel(int(vm.weapon_index) == idx)

    def _active_viewmodel(self):
        idx = int(self._shooter._index) if self._shooter is not None else 0
        for vm in self._viewmodels:
            if int(vm.weapon_index) == idx:
                return vm
        return self._viewmodels[0] if self._viewmodels else None

    def _targets(self):
        out = []
        for obj in self.scene.objects:
            t = _script_named(obj, "FpsTarget")
            if t is not None:
                out.append(t)
        return out

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        go = self.game_object
        self._controller = go.get_component(CharacterController3D)
        self._shooter = go.get_component(Shooter)
        self._health = go.get_component(Health)
        pos = go.transform.position
        self._spawn = (float(pos[0]), float(pos[1]), float(pos[2]))
        scene = self.scene
        if self._controller is not None and scene is not None and scene.camera is not None:
            self._controller.attach_camera(scene.camera, hide_body=True)
            self._controller.set_look(self._controller.yaw, self._controller.pitch)
            self._controller.late_update()
        if self._shooter is not None:
            self._shooter.crosshair.enabled = True
        if self._health is not None:
            self._health.on_died = self._on_died
        self._viewmodels = self._find_viewmodels()
        self._active_index = -1
        self._sync_viewmodels()
        if self.capture_mouse:
            self.set_mouse_captured(True)
        self._place_viewmodels()

    def on_detach(self) -> None:
        if self._captured:
            self.set_mouse_captured(False)

    def _on_died(self, health, source) -> None:
        self._dead_timer = float(self.respawn_delay)

    def respawn(self) -> None:
        go = self.game_object
        go.transform.position = self._spawn
        if self._health is not None:
            self._health.current = float(self._health.max_health)
            self._health._alive = True
        if self._controller is not None:
            self._controller.set_look(0.0, 0.0)
            rb = go.get_component(type(go.get_component(CharacterController3D)).__mro__[0])
            from engine.d3.physics import Rigidbody3D
            body = go.get_component(Rigidbody3D)
            if body is not None:
                try:
                    body.velocity = (0.0, 0.0, 0.0)
                except (AttributeError, TypeError, ValueError):
                    pass
            self._controller.late_update()
        self._dead_timer = 0.0

    # -- input --------------------------------------------------------------

    def _mouse_look_active(self) -> bool:
        if not self._captured:
            return False
        return not bool(getattr(Input, "cursor_host_released", False))

    def on_mouse_motion(self, x, y, dx, dy) -> None:
        if not self._mouse_look_active() or self._controller is None:
            return
        if self._health is not None and not self._health.is_alive:
            return
        sens = float(self.look_sensitivity)
        self._controller.add_look(-float(dx) * sens, -float(dy) * sens)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y) -> None:
        if self._shooter is None:
            return
        if scroll_y > 0:
            self._shooter.cycle(-1)
        elif scroll_y < 0:
            self._shooter.cycle(1)
        self._sync_viewmodels()

    def on_mouse_press(self, x, y, button, modifiers) -> None:
        if not self._captured and self.capture_mouse and int(button) == int(MouseButtons.LEFT):
            self.set_mouse_captured(True)

    def on_key_press(self, key, modifiers) -> None:
        c = self._controller
        s = self._shooter
        if key == Keys.ESCAPE:
            if self._captured:
                self._resume_capture = True
                self.set_mouse_captured(False)
            elif not self._in_editor() and self.scene is not None and self.scene.window is not None:
                self.scene.window.close()
            return
        if self._health is not None and not self._health.is_alive:
            return
        if key == Keys.SPACE and c is not None:
            c.jump()
        elif key == Keys.E and c is not None:
            c.use()
        elif key == Keys.R and s is not None:
            s.reload()
        elif key == Keys.T:
            self.respawn_targets()
        elif s is not None:
            slots = (Keys.KEY_1, Keys.KEY_2, Keys.KEY_3, Keys.KEY_4, Keys.KEY_5)
            if key in slots:
                s.select(slots.index(key))
                self._sync_viewmodels()

    def respawn_targets(self) -> None:
        for t in self._targets():
            t.respawn()

    # -- frame --------------------------------------------------------------

    def update(self) -> None:
        c = self._controller
        s = self._shooter
        if c is None or s is None:
            return
        # If the host restored the captured cursor, resume mouse look.
        if (self.capture_mouse and not self._captured
                and bool(getattr(Input, "cursor_locked", False))
                and not bool(getattr(Input, "cursor_host_released", False))
                and getattr(self, "_resume_capture", False)):
            self._resume_capture = False
            self.set_mouse_captured(True)
        dt = _dt()
        if self._health is not None and not self._health.is_alive:
            c.set_move_input(0.0, 0.0)
            self._dead_timer -= dt
            if self._dead_timer <= 0.0:
                self.respawn()
            return

        mx = (1.0 if Input.get_key(Keys.D) else 0.0) - (1.0 if Input.get_key(Keys.A) else 0.0)
        mz = (1.0 if Input.get_key(Keys.W) else 0.0) - (1.0 if Input.get_key(Keys.S) else 0.0)
        c.set_move_input(mx, mz, sprint=Input.get_key(Keys.LSHIFT))
        c.set_crouch(Input.get_key(Keys.C))

        if Input.get_mouse_button(MouseButtons.LEFT) and (self._captured or not self.capture_mouse):
            result = s.fire(held=True)
            if result.fired:
                self._shots += 1
                self._after_shot(result)
        else:
            s.release()

        self._sync_viewmodels()

    def late_update(self) -> None:
        if self._controller is not None:
            self._controller.late_update()
        self._place_viewmodels()

    def _place_viewmodels(self) -> None:
        scene = self.scene
        if scene is None or scene.camera is None:
            return
        cam = scene.camera
        pos, right, up, forward = camera_basis(cam)
        cam_rot = cam.game_object.transform.world_rotation
        for vm in self._viewmodels:
            vm.place(pos, right, up, forward, cam_rot)

    def _barrel_world(self) -> np.ndarray:
        cam = self.scene.camera
        pos, right, up, forward = camera_basis(cam)
        vm = self._active_viewmodel()
        if vm is None:
            return np.asarray(self._shooter.muzzle()[0], dtype=np.float64)
        x, y, z = float(vm.barrel_x), float(vm.barrel_y), float(vm.barrel_z)
        return pos + right * x + up * y + forward * (-z)

    def _after_shot(self, result) -> None:
        from scripts.fps_bullet import FpsBullet
        s = self._shooter
        gun = s.current
        if gun is None:
            return
        eye = np.asarray(s.muzzle()[0], dtype=np.float64)
        aim = np.asarray(self._controller.look_forward, dtype=np.float64)
        start = self._barrel_world()
        ignore = (self.game_object,)

        if result.projectile is not None:
            proj = result.projectile
            go = getattr(proj, "game_object", None)
            if go is None:
                return
            reach = float(getattr(gun, "range", 200.0) or 200.0)
            hit = hitscan(eye, aim, self.scene, max_distance=reach, ignore=ignore)
            target = np.asarray(hit.point, dtype=np.float64) if hit is not None else eye + aim * reach
            delta = target - start
            dist = float(np.linalg.norm(delta))
            if dist < 1e-4:
                return
            speed = float(np.linalg.norm(proj.velocity))
            proj.velocity = delta / dist * speed
            go.transform.position = (float(start[0]), float(start[1]), float(start[2]))
            return

        ends = [np.asarray(hit.point, dtype=np.float64) for hit in result.hits]
        pellets = max(1, int(gun.pellets))
        while len(ends) < pellets:
            d = apply_spread(aim, float(gun.spread), rng=gun.rng)
            hit = hitscan(eye, d, self.scene, max_distance=float(gun.range), ignore=ignore)
            ends.append(np.asarray(hit.point, dtype=np.float64) if hit is not None else eye + d * float(gun.range))

        thickness = 0.035 if pellets == 1 else 0.025
        color = (1.0, 0.82, 0.35)
        for end in ends:
            delta = end - start
            dist = float(np.linalg.norm(delta))
            if dist < 0.05:
                continue
            direction = delta / dist
            go = create_cube(1.0, color=color)
            go.name = "BulletVisual"
            go.transform.scale_xyz = (thickness, thickness, 0.45)
            go.transform.position = (float(start[0]), float(start[1]), float(start[2]))
            go.transform.look_at(tuple(float(v) for v in end))
            obj = go.get_component(Object3D)
            if obj is not None:
                obj.material = UnlitMaterial(color=color)
                obj.cast_shadows = False
                obj.receive_shadows = False
            bullet = FpsBullet()
            bullet.velocity = direction * float(self.bullet_speed)
            bullet.remaining = dist
            go.add_component(bullet)
            self.scene.add_object(go)

    def on_draw(self, window) -> None:
        if window is None or self._shooter is None:
            return
        if self._controller is not None:
            self._controller.draw_prompt(window)
        self._shooter.draw_hud(window)
        targets = self._targets()
        alive = 0
        for t in targets:
            hp = t.game_object.get_component(Health) if t.game_object is not None else None
            if hp is not None and hp.is_alive:
                alive += 1
        total = len(targets)
        dead = self._health is not None and not self._health.is_alive
        if dead:
            status = "You died. Respawning..."
            color = (1.0, 0.35, 0.3)
        elif alive == 0 and total > 0:
            status = "Range cleared! Press T to respawn targets"
            color = (0.55, 1.0, 0.65)
        else:
            status = f"Targets: {alive}/{total}"
            color = (1.0, 1.0, 1.0)
        window.draw_text(status, 20, 24, color=color, font_size=18, anchor_x="left", anchor_y="top")
        window.draw_text(
            "WASD move  Mouse look  LMB fire  R reload  1-5 weapons  Shift sprint  Space jump  Esc release mouse",
            20, 50, color=(0.82, 0.85, 0.90), font_size=14, anchor_x="left", anchor_y="top",
        )
        if not self._captured and self.capture_mouse:
            w = int(getattr(window, "width", 800))
            window.draw_text("Click to capture the mouse", w // 2, 90, color=(1.0, 0.9, 0.4),
                             font_size=16, anchor_x="center", anchor_y="top")
