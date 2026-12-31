"""Shootable range target. Optional side-to-side patrol and automatic respawn."""
import math

import numpy as np

from engine.component import Script, Time, InspectorField
from engine.d3.health import Health
from engine.d3.object3d import Object3D
from engine.d3.physics import BoxCollider3D, Rigidbody3D


def _script_named(obj, name):
    """Find a script by class name, even if its module was reloaded."""
    for comp in obj.components:
        if type(comp).__name__ == name:
            return comp
    return None


class FpsTarget(Script):
    """A target that flashes when hit, hides when destroyed, and respawns."""

    patrol_amplitude = InspectorField(float, default=0.0, min_value=0.0, max_value=20.0,
                                      tooltip="Side-to-side travel in metres. 0 keeps the target still.")
    patrol_speed = InspectorField(float, default=1.5, min_value=0.0, max_value=10.0)
    patrol_phase = InspectorField(float, default=0.0)
    respawn_delay = InspectorField(float, default=3.0, min_value=0.0, max_value=30.0,
                                   tooltip="Seconds before a destroyed target comes back. 0 disables respawn.")
    hostile = InspectorField(bool, default=False, tooltip="Chase the player and shoot back")
    attack_range = InspectorField(float, default=18.0, min_value=1.0, max_value=80.0)
    attack_damage = InspectorField(float, default=6.0, min_value=0.0, max_value=100.0)
    attack_interval = InspectorField(float, default=1.4, min_value=0.1, max_value=10.0)
    chase_speed = InspectorField(float, default=2.2, min_value=0.0, max_value=12.0)

    def __init__(self):
        super().__init__()
        self._home = (0.0, 0.0, 0.0)
        self._t = 0.0
        self._down_timer = 0.0
        self._attack_cd = 1.0
        self._base_color = (1.0, 0.2, 0.2)
        self._health = None
        self._mesh = None
        self._collider = None
        self._down = False

    def start(self) -> None:
        go = self.game_object
        pos = go.transform.position
        self._home = (float(pos[0]), float(pos[1]), float(pos[2]))
        self._t = float(self.patrol_phase)
        self._health = go.get_component(Health)
        self._mesh = go.get_component(Object3D)
        self._collider = go.get_component(BoxCollider3D)
        if self._mesh is not None:
            c = self._mesh.color
            self._base_color = (float(c[0]), float(c[1]), float(c[2]))
        if self._health is not None:
            self._health.on_damaged = self._on_damaged
            self._health.on_died = self._on_died
        self._attack_cd = float(self.attack_interval)

    def _on_damaged(self, health, amount, source) -> None:
        if self._mesh is not None and health.is_alive:
            t = float(health.normalized)
            self._mesh.color = (0.25 + 0.75 * t, 0.08, 0.08)

    def _on_died(self, health, source) -> None:
        self._down = True
        self._down_timer = float(self.respawn_delay)
        self._set_present(False)
        if self.scene is not None:
            for obj in self.scene.objects:
                player = _script_named(obj, "FpsPlayer")
                if player is not None:
                    player._kills += 1

    def _set_present(self, present: bool) -> None:
        if self._mesh is not None:
            self._mesh.visible = bool(present)
        if self._collider is not None:
            self._collider.enabled = bool(present)

    def respawn(self) -> None:
        go = self.game_object
        if go is None:
            return
        go.transform.position = self._home
        go.transform.rotation = (0.0, 0.0, 0.0)
        rb = go.get_component(Rigidbody3D)
        if rb is not None:
            try:
                rb.velocity = (0.0, 0.0, 0.0)
                rb.angular_velocity = (0.0, 0.0, 0.0)
            except (AttributeError, TypeError, ValueError):
                pass
        if self._health is not None:
            self._health.current = float(self._health.max_health)
            self._health._alive = True
        if self._mesh is not None:
            self._mesh.color = self._base_color
        self._down = False
        self._t = float(self.patrol_phase)
        self._set_present(True)

    def update(self) -> None:
        go = self.game_object
        if go is None:
            return
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0) or 1.0 / 60.0
        if self._down:
            if float(self.respawn_delay) > 0.0:
                self._down_timer -= dt
                if self._down_timer <= 0.0:
                    self.respawn()
            return

        if self.hostile:
            self._update_hostile(dt)
            return

        amp = float(self.patrol_amplitude)
        if amp > 0.0:
            self._t += dt * float(self.patrol_speed)
            pos = go.transform.position
            go.transform.position = (
                self._home[0] + math.sin(self._t) * amp,
                pos[1],
                pos[2],
            )

    def _player(self):
        for obj in self.scene.objects:
            p = _script_named(obj, "FpsPlayer")
            if p is not None:
                return obj
        return None

    def _update_hostile(self, dt: float) -> None:
        from engine.d3.weapon import hitscan, apply_hit
        go = self.game_object
        player = self._player()
        if player is None:
            return
        php = player.get_component(Health)
        if php is None or not php.is_alive:
            return
        me = np.asarray(go.transform.position, dtype=np.float64)
        them = np.asarray(player.transform.position, dtype=np.float64)
        delta = them - me
        flat = np.array([delta[0], 0.0, delta[2]])
        dist = float(np.linalg.norm(flat))
        if dist > 3.5 and float(self.chase_speed) > 0.0:
            step = flat / dist * min(float(self.chase_speed) * dt, dist - 3.5)
            # Stop at walls: only step if the next spot is clear.
            ahead = me + step / max(float(np.linalg.norm(step)), 1e-6) * 0.8
            blocked = hitscan(me, ahead - me, self.scene, max_distance=0.8, ignore=(go,))
            if blocked is None or getattr(blocked.collider, "game_object", None) is player:
                go.transform.position = (float(me[0] + step[0]), float(me[1]), float(me[2] + step[2]))
            go.transform.rotation = (0.0, math.degrees(math.atan2(-delta[0], -delta[2])), 0.0)

        self._attack_cd -= dt
        if self._attack_cd > 0.0 or dist > float(self.attack_range):
            return
        eye = me + np.array([0.0, 0.4, 0.0])
        aim = them + np.array([0.0, 0.5, 0.0]) - eye
        n = float(np.linalg.norm(aim))
        if n < 1e-4:
            return
        hit = hitscan(eye, aim / n, self.scene, max_distance=float(self.attack_range), ignore=(go,))
        if hit is not None and getattr(hit.collider, "game_object", None) is player:
            apply_hit(hit, float(self.attack_damage), source=self)
            self._attack_cd = float(self.attack_interval)
        else:
            self._attack_cd = 0.25
