"""Local (LAN) multiplayer first-person shooter example for PyEngine.

Host a LAN match (listen server + local player)::

    python examples/example_lan_shooter.py --host --name Host

Join a match by IP::

    python examples/example_lan_shooter.py --join 127.0.0.1 --name Alice

Or auto-discover a host on the local network::

    python examples/example_lan_shooter.py --discover --name Bob

Controls:
    W A S D         Move              Mouse         Look
    Shift           Sprint            Space         Jump
    C               Crouch            LMB           Fire
    1 - 5 / Scroll  Switch weapon     R             Reload
    Esc             Quit
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from engine.component import Script, Time
from engine.d3 import GameObject, Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.object3d import Object3D, create_cube, create_plane, create_sphere
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.weapon import Shooter, apply_spread, create_shooter, hitscan
from engine.graphics.material import UnlitMaterial
from engine.input import Keys, MouseButtons
from engine.network import (
    DEFAULT_DISCOVERY_PORT,
    DEFAULT_PORT,
    InputButtons,
    InputCommand,
    LanDiscoveryClient,
    NetworkEvent,
    NetworkIdentity,
    NetworkManager,
    NetworkTransform,
    PeerInfo,
    SpawnMessage,
)
from engine.types import Color

WEAPONS_DIR = Path(__file__).resolve().parent.parent / "example" / "weapons"

# (preset_name, model_filename, local_pos, scale)
# Matches examples/example_weapon_shooter.py (Kenney Blaster Kit, +Y up, -Z forward).
WEAPON_LOADOUT = [
    ("pistol",  "blaster-b.glb", (0.24, -0.20, -0.46), 0.58),
    ("rifle",   "blaster-d.glb", (0.26, -0.21, -0.54), 0.48),
    ("shotgun", "blaster-g.glb", (0.26, -0.22, -0.52), 0.52),
    ("rocket",  "blaster-h.glb", (0.26, -0.24, -0.50), 0.80),
    ("sniper",  "blaster-f.glb", (0.26, -0.21, -0.56), 0.50),
]

# Approximate barrel tip of each viewmodel, in camera space.
BARREL_TIPS = {
    "pistol": (0.24, -0.17, -0.66),
    "rifle": (0.26, -0.18, -0.80),
    "shotgun": (0.26, -0.19, -0.76),
    "rocket": (0.26, -0.22, -0.78),
    "sniper": (0.26, -0.18, -0.86),
}

PLAYER_COLORS = [
    (0.22, 0.58, 0.92),  # Host (blue)
    (0.92, 0.34, 0.28),  # Client 1 (red)
    (0.26, 0.82, 0.44),  # Client 2 (green)
    (0.95, 0.76, 0.20),  # Client 3 (yellow)
    (0.74, 0.36, 0.90),  # Client 4 (purple)
    (0.20, 0.82, 0.84),  # Client 5 (cyan)
]

SPAWN_POINTS = [
    (0.0, 1.2, 7.0),
    (0.0, 1.2, -7.0),
    (-7.0, 1.2, 0.0),
    (7.0, 1.2, 0.0),
    (-6.0, 1.2, 6.0),
    (6.0, 1.2, -6.0),
]


def _set_mouse_captured(captured: bool) -> None:
    """Hide/capture or show/release the OS mouse cursor via pygame."""
    try:
        from engine.input import Input
        Input.set_cursor(visible=not captured, locked=bool(captured))
    except Exception:
        try:
            import pygame
            pygame.mouse.set_visible(not captured)
            pygame.event.set_grab(bool(captured))
        except Exception:
            pass


class BulletVisual(Script):
    """A short, bright streak that flies from the barrel to where the shot landed.

    Hitscan shots are resolved authoritatively on the host, so this is purely
    visual: it does no damage and disappears when it reaches its end point.
    """

    def __init__(self, velocity, distance: float, length: float) -> None:
        super().__init__()
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.remaining = float(distance)
        self.length = float(length)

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
            go.transform.scale_xyz = (
                go.transform.scale_xyz[0],
                go.transform.scale_xyz[1],
                max(self.length, step_len * 1.2),
            )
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


class RocketVisual(Script):
    """Client-side visual rocket projectile (damage is authoritative on host)."""

    def __init__(self, velocity, distance: float, life: float = 4.0, gravity: float = 0.0) -> None:
        super().__init__()
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.remaining = float(distance)
        self.life = float(life)
        self.gravity = float(gravity)

    def update(self) -> None:
        go = self.game_object
        if go is None:
            return
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0)
        if dt <= 0.0:
            dt = 1.0 / 60.0
        self.life -= dt
        if self.life <= 0.0:
            self._destroy()
            return
        if self.gravity != 0.0:
            self.velocity[1] -= self.gravity * dt
        step = self.velocity * dt
        step_len = float(np.linalg.norm(step))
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


class ViewmodelFollow(Script):
    """Keep first-person weapon viewmodels locked in camera space.

    Runs in late_update, after CharacterController3D has moved the camera,
    so the weapon is placed with this frame's camera transform.
    """

    def __init__(self, scene: "LanShooterScene") -> None:
        super().__init__()
        self._scene = scene

    def late_update(self) -> None:
        self._scene._place_viewmodels()


class LanShooterScene(Scene3D):
    """First-person LAN arena supporting both host (listen server) and client modes."""

    BULLET_SPEED = 70.0
    BULLET_LENGTH = 0.45
    BULLET_COLOR = (1.0, 0.82, 0.35)

    def __init__(
        self,
        *,
        mode: str,
        host_ip: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        discovery_port: int = DEFAULT_DISCOVERY_PORT,
        player_name: str = "Player",
        max_clients: int = 7,
        enable_discovery: bool = True,
        bind_host: str = "0.0.0.0",
    ) -> None:
        super().__init__()
        self.bind_host = bind_host
        self.mode = mode  # "host" or "client"
        self.host_ip = host_ip
        self.port = port
        self.discovery_port = discovery_port
        self.player_name = player_name
        self.max_clients = max_clients
        self.enable_discovery = enable_discovery

        self.net: Optional[NetworkManager] = None
        self.local_player = None
        self.controller: Optional[CharacterController3D] = None
        self.shooter: Optional[Shooter] = None
        self._client_players: Dict[int, object] = {}  # client_id -> GameObject (host only)
        self._client_net_ids: Dict[int, int] = {}  # client_id -> net_id (host only)
        self._client_fire_held: Dict[int, bool] = {}
        self._weapon_models: List = []
        self._weapon_base_pos: List[Tuple[float, float, float]] = []
        self._active_weapon_idx: int = -1
        self._viewmodel_follow = None
        self._jump_queued: bool = False
        self._reload_queued: bool = False
        self._weapon_slot: int = 0
        self._tick_counter: int = 0
        self._look_sens: float = 0.0035

    def _build_arena(self) -> None:
        floor = self.add_object(create_plane(32.0, 32.0, color=(0.24, 0.27, 0.30)))
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D(size=(32.0, 0.4, 32.0)))

        # Perimeter walls
        wall_specs = [
            ((0.0, 2.0, -14.0), (28.5, 4.0, 0.5)),
            ((0.0, 2.0, 14.0), (28.5, 4.0, 0.5)),
            ((-14.0, 2.0, 0.0), (0.5, 4.0, 28.5)),
            ((14.0, 2.0, 0.0), (0.5, 4.0, 28.5)),
        ]
        for pos, scale in wall_specs:
            w = self.add_object(create_cube(1.0, color=(0.20, 0.22, 0.26)))
            w.transform.position = pos
            w.transform.scale_xyz = scale
            w.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            w.add_component(BoxCollider3D())

        # Symmetrical cover blocks
        for x, z in ((-5.0, -4.0), (5.0, -4.0), (-5.0, 4.0), (5.0, 4.0), (0.0, 0.0)):
            block = self.add_object(create_cube(1.0, color=Color.GRAY))
            block.transform.position = (x, 0.75, z)
            block.transform.scale_xyz = (2.0, 1.5, 1.0)
            block.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            block.add_component(BoxCollider3D())

        if self.light is not None:
            self.light.cast_shadows = False
            self.light.direction = (0.4, -1.0, -0.5)
            self.light.ambient = 0.40

    def _spawn_point_for(self, owner_id: int) -> Tuple[float, float, float]:
        return SPAWN_POINTS[owner_id % len(SPAWN_POINTS)]

    def _color_for(self, owner_id: int) -> Tuple[float, float, float]:
        return PLAYER_COLORS[owner_id % len(PLAYER_COLORS)]

    def _create_player_avatar(
        self,
        *,
        owner_id: int,
        position: Tuple[float, float, float],
        is_local: bool,
        with_physics: bool,
    ):
        presets = [entry[0] for entry in WEAPON_LOADOUT]
        if with_physics:
            go = self.add_object(create_shooter(position=position, weapons=presets, team=0))
            # Give remote-visible body mesh a team color
            mesh = go.get_component(Object3D)
            if mesh is not None:
                mesh.color = self._color_for(owner_id)
                mesh.visible = not is_local
            return go

        # Lightweight interpolated visual avatar for remote players on clients
        go = self.add_object(create_cube(1.0, color=self._color_for(owner_id)))
        go.name = f"RemotePlayer_{owner_id}"
        go.transform.position = position
        go.transform.scale_xyz = (0.7, 1.7, 0.7)
        go.add_component(Health(max_health=100.0))
        return go

    def _setup_local_viewmodels(self) -> None:
        if self.camera is None:
            return
        if getattr(self.camera, "fov", 90) < 82.0:
            self.camera.fov = 82.0
        self.camera.near = 0.05

        self._weapon_models = []
        self._weapon_base_pos = []
        self._active_weapon_idx = -1
        for preset, filename, local_pos, scale in WEAPON_LOADOUT:
            model_path = WEAPONS_DIR / filename
            if model_path.exists():
                go = self.load_object(str(model_path))
            else:
                go = self.add_object(create_cube(0.25, color=(0.3, 0.3, 0.35)))
            go.name = f"Viewmodel_{preset}"
            go.transform.position = local_pos
            go.transform.rotation = (0.0, 0.0, 0.0)
            go.transform.scale = scale
            self._weapon_models.append(go)
            self._weapon_base_pos.append(local_pos)

        follow = GameObject("ViewmodelFollow")
        self._viewmodel_follow = follow.add_component(ViewmodelFollow(self))
        self.add_object(follow)

        self._sync_weapon_model(self._weapon_slot)
        self._place_viewmodels()

    def _sync_weapon_model(self, index: int) -> None:
        """Show only the currently selected weapon viewmodel."""
        if not self._weapon_models:
            return
        idx = int(index) % len(self._weapon_models)
        if idx == self._active_weapon_idx:
            return
        self._active_weapon_idx = idx
        for i, model in enumerate(self._weapon_models):
            vis = i == idx
            for obj in [model] + list(getattr(model, "children", [])):
                mesh = obj.get_component(Object3D) if hasattr(obj, "get_component") else None
                if mesh is not None:
                    mesh.visible = vis

    def _place_viewmodels(self) -> None:
        """Put every viewmodel at its camera-space offset for the current camera."""
        if self.camera is None or getattr(self.camera, "game_object", None) is None:
            return
        cam_t = self.camera.game_object.transform
        cam_m = np.asarray(cam_t.get_model_matrix(), dtype=np.float64)
        cam_rot = cam_t.world_rotation
        for go, local in zip(self._weapon_models, self._weapon_base_pos):
            p = np.array([local[0], local[1], local[2], 1.0], dtype=np.float64) @ cam_m
            go.transform.position = (float(p[0]), float(p[1]), float(p[2]))
            go.transform.rotation = cam_rot

    def _camera_basis(self):
        m = np.asarray(self.camera.game_object.transform.rotation_matrix, dtype=np.float64)
        right, up, forward = m[:, 0], m[:, 1], -m[:, 2]
        pos = np.asarray(self.camera.game_object.transform.world_position, dtype=np.float64)
        return pos, right, up, forward

    def _barrel_world(self, slot: Optional[int] = None) -> np.ndarray:
        pos, right, up, forward = self._camera_basis()
        idx = self._weapon_slot if slot is None else int(slot)
        preset = WEAPON_LOADOUT[idx % len(WEAPON_LOADOUT)][0]
        x, y, z = BARREL_TIPS[preset]
        return pos + right * x + up * y + forward * (-z)

    def _remote_muzzle_world(self, ctrl: CharacterController3D, shooter: Shooter) -> np.ndarray:
        """Approximate world-space barrel tip for a remote avatar without a camera."""
        eye = np.asarray(ctrl.eye_position(), dtype=np.float64)
        fwd = np.asarray(ctrl.look_forward, dtype=np.float64)
        norm = float(np.linalg.norm(fwd))
        if norm > 1e-6:
            fwd = fwd / norm
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up)
        rn = float(np.linalg.norm(right))
        if rn > 1e-6:
            right = right / rn
        else:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return eye + right * 0.24 - up * 0.18 + fwd * 0.65

    def _spawn_bullet_streaks(
        self,
        start: np.ndarray,
        ends: List[np.ndarray],
        *,
        pellets: int = 1,
    ) -> None:
        """Spawn flying BulletVisual streaks from *start* to each point in *ends*."""
        start_v = np.asarray(start, dtype=np.float64)
        thickness = 0.035 if pellets <= 1 else 0.025
        for end in ends:
            end_v = np.asarray(end, dtype=np.float64)
            delta = end_v - start_v
            dist = float(np.linalg.norm(delta))
            if dist < 0.05:
                continue
            direction = delta / dist
            go = create_cube(1.0, color=self.BULLET_COLOR)
            go.name = "BulletVisual"
            go.transform.scale_xyz = (thickness, thickness, self.BULLET_LENGTH)
            go.transform.position = (float(start_v[0]), float(start_v[1]), float(start_v[2]))
            go.transform.look_at((float(end_v[0]), float(end_v[1]), float(end_v[2])))
            obj = go.get_component(Object3D)
            if obj is not None:
                obj.material = UnlitMaterial(color=self.BULLET_COLOR)
                obj.cast_shadows = False
                obj.receive_shadows = False
            go.add_component(BulletVisual(direction * self.BULLET_SPEED, dist, self.BULLET_LENGTH))
            self.add_object(go)

    def _spawn_rocket_visual(
        self,
        start: np.ndarray,
        target: np.ndarray,
        *,
        speed: float = 28.0,
        life: float = 4.0,
        radius: float = 0.14,
        gravity: float = 0.0,
    ) -> None:
        """Spawn a client-side visual rocket flying from *start* toward *target*."""
        start_v = np.asarray(start, dtype=np.float64)
        target_v = np.asarray(target, dtype=np.float64)
        delta = target_v - start_v
        dist = float(np.linalg.norm(delta))
        if dist < 1e-4:
            return
        vel = (delta / dist) * float(speed)
        go = create_sphere(
            radius=float(radius),
            position=(float(start_v[0]), float(start_v[1]), float(start_v[2])),
            color=Color.ORANGE,
        )
        go.name = "RocketVisual"
        go.add_component(RocketVisual(vel, dist, life=life, gravity=gravity))
        self.add_object(go)

    def _compute_hitscan_ends(self, shooter_go, ctrl: CharacterController3D, shooter: Shooter, res) -> Tuple[List[np.ndarray], int]:
        """Collect all pellet end points for a hitscan shot, matching example_weapon_shooter."""
        gun = shooter.current
        if gun is None:
            return [], 1
        eye = np.asarray(shooter.muzzle()[0], dtype=np.float64)
        aim = np.asarray(ctrl.look_forward, dtype=np.float64)
        ends: List[np.ndarray] = [np.asarray(hit.point, dtype=np.float64) for hit in getattr(res, "hits", ())]
        pellets = max(1, int(gun.pellets))
        ignore = (shooter_go,)
        while len(ends) < pellets:
            d = apply_spread(aim, float(gun.spread), rng=gun.rng)
            hit = hitscan(eye, d, self, max_distance=float(gun.range), ignore=ignore)
            if hit is not None:
                ends.append(np.asarray(hit.point, dtype=np.float64))
            else:
                ends.append(eye + d * float(gun.range))
        return ends, pellets

    def _launch_rocket_from_barrel(
        self,
        res,
        *,
        shooter_go,
        ctrl: CharacterController3D,
        shooter: Shooter,
        start: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, float, float, float, float]]:
        """Start the rocket at the launcher's barrel tip aimed at the crosshair point."""
        proj = getattr(res, "projectile", None)
        go = getattr(proj, "game_object", None)
        if proj is None or go is None:
            return None
        eye = np.asarray(shooter.muzzle()[0], dtype=np.float64)
        aim = np.asarray(ctrl.look_forward, dtype=np.float64)
        gun = shooter.current
        reach = float(getattr(gun, "range", 200.0) or 200.0)
        hit = hitscan(eye, aim, self, max_distance=reach, ignore=(shooter_go,))
        target = np.asarray(hit.point, dtype=np.float64) if hit is not None else eye + aim * reach
        delta = target - start
        dist = float(np.linalg.norm(delta))
        if dist < 1e-4:
            return None
        speed = float(np.linalg.norm(proj.velocity))
        proj.velocity = delta / dist * speed
        go.transform.position = (float(start[0]), float(start[1]), float(start[2]))
        life = float(getattr(proj, "life", 4.0))
        radius = float(getattr(gun, "projectile_radius", 0.14) if gun is not None else 0.14)
        gravity = float(getattr(proj, "gravity", 0.0))
        return target, speed, life, radius, gravity

    def setup(self) -> None:
        super().setup()
        self._build_arena()

        net_holder = self.add_object(create_cube(0.01))
        net_mesh = net_holder.get_component(Object3D)
        if net_mesh is not None:
            net_mesh.visible = False
        self.net = NetworkManager()
        net_holder.add_component(self.net)

        if self.mode == "host":
            addr = self.net.start_host(
                host=self.bind_host,
                port=self.port,
                max_clients=self.max_clients,
                snapshot_rate=20,
                enable_discovery=self.enable_discovery,
                discovery_port=self.discovery_port,
                game_name=f"{self.player_name}'s Arena",
            )
            assert self.net.host is not None
            self.net.host.on_client_connected = self._on_host_client_connected
            self.net.host.on_client_disconnected = self._on_host_client_disconnected

            # Spawn local host player (owner_id = 0)
            spawn_pos = self._spawn_point_for(0)
            self.local_player = self._create_player_avatar(
                owner_id=0, position=spawn_pos, is_local=True, with_physics=True
            )
            self.controller = self.local_player.get_component(CharacterController3D)
            self.shooter = self.local_player.get_component(Shooter)
            if self.controller is not None and self.camera is not None:
                self.controller.attach_camera(self.camera)
                self.controller.set_look(0.0, 0.0)
            self.net.register_object(
                self.local_player,
                owner_id=0,
                is_local_player=True,
                prefab="player",
                metadata={"name": self.player_name},
            )
            self._setup_local_viewmodels()
            print(f"[HOST] Listening on {addr[0]}:{addr[1]} (discovery={self.enable_discovery})")
        else:
            self.net.on_remote_spawn = self._on_client_remote_spawn
            self.net.on_remote_despawn = self._on_client_remote_despawn
            self.net.start_client(self.host_ip, self.port, player_name=self.player_name)
            assert self.net.client is not None
            self.net.client.on_event = self._on_client_event
            print(f"[CLIENT] Connecting to {self.host_ip}:{self.port} as {self.player_name}...")

        if self.window is not None:
            _set_mouse_captured(True)

    # -- Host callbacks ------------------------------------------------------

    def _on_host_client_connected(self, peer: PeerInfo) -> None:
        assert self.net is not None
        spawn_pos = self._spawn_point_for(peer.client_id)
        avatar = self._create_player_avatar(
            owner_id=peer.client_id,
            position=spawn_pos,
            is_local=False,
            with_physics=True,
        )
        nid = self.net.register_object(
            avatar,
            owner_id=peer.client_id,
            is_local_player=False,
            prefab="player",
            metadata={"name": peer.name},
        )
        self._client_players[peer.client_id] = avatar
        self._client_net_ids[peer.client_id] = nid
        self._client_fire_held[peer.client_id] = False
        print(f"[HOST] Client {peer.client_id} ({peer.name}) connected from {peer.address}")

    def _on_host_client_disconnected(self, peer: PeerInfo, reason: str) -> None:
        assert self.net is not None
        nid = self._client_net_ids.pop(peer.client_id, None)
        avatar = self._client_players.pop(peer.client_id, None)
        self._client_fire_held.pop(peer.client_id, None)
        if nid is not None:
            self.net.unregister_object(nid, reason=reason)
        if avatar is not None:
            self.destroy(avatar)
        print(f"[HOST] Client {peer.client_id} ({peer.name}) disconnected ({reason})")

    def _apply_host_client_input(self, client_id: int, cmd: InputCommand) -> None:
        avatar = self._client_players.get(client_id)
        if avatar is None:
            return
        ctrl = avatar.get_component(CharacterController3D)
        shooter = avatar.get_component(Shooter)
        if ctrl is not None:
            ctrl.set_look(cmd.yaw, cmd.pitch)
            ctrl.set_move_input(
                cmd.move_x,
                cmd.move_z,
                sprint=bool(cmd.buttons & InputButtons.SPRINT),
            )
            ctrl.set_crouch(bool(cmd.buttons & InputButtons.CROUCH))
            if cmd.buttons & InputButtons.JUMP:
                ctrl.jump()
        if shooter is not None:
            if 0 <= cmd.weapon_slot < len(WEAPON_LOADOUT) and shooter._index != cmd.weapon_slot:
                shooter.select(cmd.weapon_slot)
            if cmd.buttons & InputButtons.RELOAD:
                shooter.reload()
            if cmd.buttons & InputButtons.FIRE:
                res = shooter.fire(held=self._client_fire_held.get(client_id, False))
                self._client_fire_held[client_id] = True
                if res.fired:
                    self._handle_host_shot(
                        shooter_id=client_id,
                        shooter_go=avatar,
                        ctrl=ctrl,
                        shooter=shooter,
                        res=res,
                        is_local=False,
                    )
            else:
                self._client_fire_held[client_id] = False
                shooter.release()

    def _handle_host_shot(
        self,
        *,
        shooter_id: int,
        shooter_go,
        ctrl: Optional[CharacterController3D],
        shooter: Optional[Shooter],
        res,
        is_local: bool,
    ) -> None:
        if self.net is None or self.net.host is None or ctrl is None or shooter is None:
            return
        if is_local and self.camera is not None:
            start = self._barrel_world(shooter._index)
        else:
            start = self._remote_muzzle_world(ctrl, shooter)

        if getattr(res, "projectile", None) is not None:
            info = self._launch_rocket_from_barrel(
                res,
                shooter_go=shooter_go,
                ctrl=ctrl,
                shooter=shooter,
                start=start,
            )
            if info is None:
                return
            target, speed, life, radius, gravity = info
            self.net.send_event(
                "shot",
                {
                    "kind": "rocket",
                    "shooter_id": int(shooter_id),
                    "start": [float(start[0]), float(start[1]), float(start[2])],
                    "target": [float(target[0]), float(target[1]), float(target[2])],
                    "speed": float(speed),
                    "life": float(life),
                    "radius": float(radius),
                    "gravity": float(gravity),
                },
                reliable=True,
            )
            return

        ends, pellets = self._compute_hitscan_ends(shooter_go, ctrl, shooter, res)
        self._spawn_bullet_streaks(start, ends, pellets=pellets)
        self.net.send_event(
            "shot",
            {
                "kind": "hitscan",
                "shooter_id": int(shooter_id),
                "start": [float(start[0]), float(start[1]), float(start[2])],
                "ends": [[float(e[0]), float(e[1]), float(e[2])] for e in ends],
                "pellets": int(pellets),
            },
            reliable=True,
        )

    # -- Client callbacks ----------------------------------------------------

    def _on_client_remote_spawn(self, msg: SpawnMessage):
        assert self.net is not None and self.net.client is not None
        is_local = msg.owner_id == self.net.client.client_id
        avatar = self._create_player_avatar(
            owner_id=msg.owner_id,
            position=msg.position,
            is_local=is_local,
            with_physics=is_local,
        )
        if is_local:
            self.local_player = avatar
            self.controller = avatar.get_component(CharacterController3D)
            self.shooter = avatar.get_component(Shooter)
            if self.controller is not None and self.camera is not None:
                self.controller.attach_camera(self.camera)
                self.controller.set_look(0.0, 0.0)
            self._setup_local_viewmodels()
        return avatar

    def _on_client_remote_despawn(self, msg) -> None:
        for obj in list(self.objects):
            ident = obj.get_component(NetworkIdentity)
            if ident is not None and ident.net_id == msg.net_id:
                self.destroy(obj)
                break

    def _on_client_event(self, evt: NetworkEvent) -> None:
        if evt.name != "shot":
            return
        payload = evt.payload or {}
        shooter_id = payload.get("shooter_id")
        is_own = (
            self.net is not None
            and self.net.client is not None
            and shooter_id == self.net.client.client_id
            and self.camera is not None
        )
        if is_own:
            start = self._barrel_world(self._weapon_slot)
            if self.shooter is not None:
                # The host resolves client shots, so bloom the local crosshair here.
                self.shooter.crosshair.on_fire()
        else:
            raw_start = payload.get("start")
            if not raw_start:
                return
            start = np.asarray(raw_start, dtype=np.float64)

        kind = payload.get("kind", "hitscan")
        if kind == "rocket":
            target = payload.get("target")
            if target:
                self._spawn_rocket_visual(
                    start,
                    np.asarray(target, dtype=np.float64),
                    speed=float(payload.get("speed", 28.0)),
                    life=float(payload.get("life", 4.0)),
                    radius=float(payload.get("radius", 0.14)),
                    gravity=float(payload.get("gravity", 0.0)),
                )
            return

        raw_ends = payload.get("ends")
        if raw_ends:
            ends = [np.asarray(e, dtype=np.float64) for e in raw_ends]
        else:
            single_end = payload.get("end")
            if not single_end:
                return
            ends = [np.asarray(single_end, dtype=np.float64)]
        pellets = int(payload.get("pellets", len(ends)) or 1)
        self._spawn_bullet_streaks(start, ends, pellets=pellets)

    # -- Input & frame loop --------------------------------------------------

    def _select_weapon(self, slot: int) -> None:
        self._weapon_slot = int(slot) % len(WEAPON_LOADOUT)
        if self.shooter is not None and self.shooter._index != self._weapon_slot:
            self.shooter.select(self._weapon_slot)
        self._sync_weapon_model(self._weapon_slot)

    def on_key_press(self, key, modifiers=0) -> None:
        if key == Keys.ESCAPE:
            _set_mouse_captured(False)
            if self.window is not None:
                self.window.close()
        elif key == Keys.SPACE:
            self._jump_queued = True
            if self.controller is not None:
                self.controller.jump()
        elif key == Keys.R:
            self._reload_queued = True
            if self.shooter is not None:
                self.shooter.reload()
        elif key == Keys.KEY_1:
            self._select_weapon(0)
        elif key == Keys.KEY_2:
            self._select_weapon(1)
        elif key == Keys.KEY_3:
            self._select_weapon(2)
        elif key == Keys.KEY_4:
            self._select_weapon(3)
        elif key == Keys.KEY_5:
            self._select_weapon(4)

    def on_mouse_scroll(self, x: float, y: float, scroll_x: float, scroll_y: float) -> None:
        if scroll_y > 0:
            self._select_weapon(self._weapon_slot - 1)
        elif scroll_y < 0:
            self._select_weapon(self._weapon_slot + 1)

    def on_mouse_motion(self, x: float, y: float, dx: float, dy: float) -> None:
        if self.controller is not None:
            self.controller.add_look(-dx * self._look_sens, -dy * self._look_sens)

    def on_update(self) -> None:
        self._tick_counter += 1
        dt = float(getattr(Time, "delta_time", 0.0) or 1.0 / 60.0)

        # Read local input
        mx = 0.0
        mz = 0.0
        sprinting = False
        crouching = False
        firing = False
        if self.window is not None:
            mx = (1.0 if self.window.is_key_pressed(Keys.D) else 0.0) - (
                1.0 if self.window.is_key_pressed(Keys.A) else 0.0
            )
            mz = (1.0 if self.window.is_key_pressed(Keys.W) else 0.0) - (
                1.0 if self.window.is_key_pressed(Keys.S) else 0.0
            )
            sprinting = bool(self.window.is_key_pressed(Keys.LSHIFT))
            crouching = bool(self.window.is_key_pressed(Keys.C))
            firing = bool(self.window.is_mouse_button_pressed(MouseButtons.LEFT))

        if self.controller is not None:
            self.controller.set_move_input(mx, mz, sprint=sprinting)
            self.controller.set_crouch(crouching)
        if self.shooter is not None:
            if self.shooter._index != self._weapon_slot:
                self.shooter.select(self._weapon_slot)
            self._sync_weapon_model(self._weapon_slot)

        if self.mode == "host" and self.net is not None and self.net.host is not None:
            # Host local firing
            if self.shooter is not None:
                if firing:
                    res = self.shooter.fire(held=True)
                    if res.fired:
                        self._handle_host_shot(
                            shooter_id=0,
                            shooter_go=self.local_player,
                            ctrl=self.controller,
                            shooter=self.shooter,
                            res=res,
                            is_local=True,
                        )
                else:
                    self.shooter.release()

            # Apply remote client inputs authoritatively
            for cid, cmds in self.net.host.pop_all_client_inputs().items():
                for cmd in cmds:
                    self._apply_host_client_input(cid, cmd)

            # Auto-respawn any dead players on host
            for owner_id, go in [(0, self.local_player)] + list(self._client_players.items()):
                if go is None:
                    continue
                hp = go.get_component(Health)
                if hp is not None and not hp.is_alive:
                    hp.current = hp.max_health
                    hp._alive = True
                    go.transform.position = self._spawn_point_for(owner_id)

        elif self.mode == "client" and self.net is not None and self.net.client is not None:
            if self.net.client.is_connected and self.controller is not None:
                buttons = 0
                if self._jump_queued:
                    buttons |= InputButtons.JUMP
                if sprinting:
                    buttons |= InputButtons.SPRINT
                if crouching:
                    buttons |= InputButtons.CROUCH
                if firing:
                    buttons |= InputButtons.FIRE
                if self._reload_queued:
                    buttons |= InputButtons.RELOAD

                cmd = InputCommand(
                    tick=self._tick_counter,
                    move_x=mx,
                    move_z=mz,
                    yaw=float(self.controller.yaw),
                    pitch=float(self.controller.pitch),
                    buttons=int(buttons),
                    weapon_slot=self._weapon_slot,
                    dt=dt,
                )
                self.net.send_input(cmd)
                if self.local_player is not None:
                    nt = self.local_player.get_component(NetworkTransform)
                    if nt is not None:
                        nt.queue_local_input(cmd)

        self._jump_queued = False
        self._reload_queued = False

    def on_draw(self) -> None:
        super().on_draw()
        if self.window is None or self.net is None:
            return
        if self.shooter is not None:
            self.shooter.draw_hud(self.window)
        if self.mode == "host" and self.net.host is not None:
            status = f"HOST :{self.net.host.port}  |  Players: {self.net.host.player_count}"
        elif self.net.client is not None:
            rtt_ms = int(round(self.net.client.rtt * 1000.0))
            status = (
                f"CLIENT ({self.net.client.state.value})  |  ID: {self.net.client.client_id}  "
                f"|  RTT: {rtt_ms} ms"
            )
        else:
            status = "OFFLINE"
        self.window.draw_text(
            status,
            20, 20, color=(0.72, 0.88, 1.0), font_size=18, anchor_x="left", anchor_y="top",
        )
        self.window.draw_text(
            "1:Pistol  2:Rifle  3:Shotgun  4:Rocket  5:Sniper  |  R:Reload  Esc:Quit",
            20, 46, color=(0.82, 0.85, 0.90), font_size=14, anchor_x="left", anchor_y="top",
        )


def _find_host(discovery_port: int, timeout: float = 1.5) -> Optional[Tuple[str, int]]:
    """Scan the LAN for a PyEngine host and return its (ip, port), or None."""
    print(f"Searching for LAN hosts on UDP {discovery_port}...")
    with LanDiscoveryClient(discovery_port=discovery_port) as scanner:
        hosts = scanner.discover(timeout=timeout)
    if not hosts:
        return None
    for i, h in enumerate(hosts):
        print(f"  [{i}] {h.name}  {h.host}:{h.port}  players {h.players}/{h.max_players}  map {h.map_name}")
    chosen = hosts[0]
    return chosen.host, chosen.port


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="PyEngine local (LAN) multiplayer shooter")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--host", action="store_true", help="Host a LAN match (default)")
    group.add_argument("--join", metavar="IP", help="Join the host at this IP address")
    group.add_argument("--discover", action="store_true", help="Find a LAN host and join it")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Game UDP port")
    parser.add_argument("--bind", default="0.0.0.0", metavar="IP",
                        help="Host: address to listen on (127.0.0.1 for this computer only)")
    parser.add_argument("--discovery-port", type=int, default=DEFAULT_DISCOVERY_PORT)
    parser.add_argument("--name", default="Player", help="Your player name")
    parser.add_argument("--max-clients", type=int, default=7, help="Host: max remote players")
    parser.add_argument("--no-discovery", action="store_true", help="Host: don't answer LAN discovery")
    args = parser.parse_args(argv)

    mode = "host"
    host_ip = "127.0.0.1"
    port = args.port
    if args.join:
        mode, host_ip = "client", args.join
    elif args.discover:
        found = _find_host(args.discovery_port)
        if found is None:
            print("No LAN host found. Start one with --host, or join by IP with --join <ip>.")
            return
        mode = "client"
        host_ip, port = found
        print(f"Joining {host_ip}:{port}")

    print("WASD move | Mouse look | LMB fire | R reload | 1-4/Scroll switch | Space jump | C crouch | Esc quit")
    window = Window3D(1024, 640, "PyEngine - LAN Shooter", vsync=False)
    window.shadows_enabled = False
    scene = LanShooterScene(
        mode=mode,
        host_ip=host_ip,
        port=port,
        discovery_port=args.discovery_port,
        player_name=args.name,
        max_clients=args.max_clients,
        enable_discovery=not args.no_discovery,
        bind_host=args.bind,
    )
    try:
        window.show_scene(scene)
        window.run(0)
    finally:
        net = getattr(scene, "net", None)
        if net is not None:
            net.stop()
        _set_mouse_captured(False)


if __name__ == "__main__":
    main()
