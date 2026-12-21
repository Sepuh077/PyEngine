"""Local (LAN) multiplayer first-person shooter example for PyEngine.

Host a LAN match (listen server + local player)::

    python examples/example_lan_shooter.py --host --name Host

Join a match by IP::

    python examples/example_lan_shooter.py --join 127.0.0.1 --name Alice

Or auto-discover a host on the local network::

    python examples/example_lan_shooter.py --discover --name Bob

Controls:
    W A S D   Move              Mouse    Look (ESC releases cursor)
    Shift     Sprint            Space    Jump
    C         Crouch            LMB      Fire
    1 - 3     Switch weapon     R        Reload
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from engine.component import Script, Time
from engine.d3 import Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.object3d import Object3D, create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.weapon import Shooter, create_shooter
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
from engine.ui import Label, Panel

WEAPONS_DIR = Path(__file__).resolve().parent.parent / "example" / "weapons"

WEAPON_LOADOUT = [
    ("rifle", "blaster-d.glb", (0.26, -0.21, -0.54), 0.48),
    ("shotgun", "blaster-g.glb", (0.26, -0.22, -0.52), 0.52),
    ("pistol", "blaster-b.glb", (0.24, -0.20, -0.46), 0.58),
]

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


def _fix_unlit_gltf_materials(go) -> None:
    """Work around glTF textures with missing alphaMode rendering black."""
    for child in [go] + list(getattr(go, "children", [])):
        mesh = child.get_component(Object3D) if hasattr(child, "get_component") else None
        if mesh is not None:
            mesh._uses_texture = False


class BulletTracer(Script):
    """Short-lived glowing yellow tracer streak."""

    def __init__(self, lifetime: float = 0.14) -> None:
        super().__init__()
        self._life = float(lifetime)

    def update(self) -> None:
        dt = float(getattr(Time, "delta_time", 0.0) or 1.0 / 60.0)
        self._life -= dt
        if self._life <= 0.0 and self.scene is not None and self.game_object is not None:
            self.scene.remove_object(self.game_object)


class ViewmodelFollow(Script):
    """Keep first-person weapon viewmodels locked in camera space."""

    def __init__(self, camera, models: List, base_positions: List[Tuple[float, float, float]]):
        super().__init__()
        self._camera = camera
        self._models = models
        self._base_positions = base_positions

    def late_update(self) -> None:
        cam = self._camera
        if cam is None or getattr(cam, "game_object", None) is None:
            return
        cam_t = cam.game_object.transform
        cam_m = np.asarray(cam_t.get_model_matrix(), dtype=np.float64)
        cam_rot = cam_t.world_rotation
        for model, base in zip(self._models, self._base_positions):
            p = np.array([base[0], base[1], base[2], 1.0], dtype=np.float64) @ cam_m
            model.transform.position = (float(p[0]), float(p[1]), float(p[2]))
            model.transform.rotation = cam_rot


class LanShooterScene(Scene3D):
    """First-person LAN arena supporting both host (listen server) and client modes."""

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
    ) -> None:
        super().__init__()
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
        self._hud_label: Optional[Label] = None
        self._status_label: Optional[Label] = None
        self._jump_queued: bool = False
        self._reload_queued: bool = False
        self._weapon_slot: int = 0
        self._tick_counter: int = 0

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
        for preset, filename, local_pos, scale in WEAPON_LOADOUT:
            model_path = WEAPONS_DIR / filename
            if model_path.exists():
                go = self.load_object(str(model_path))
                _fix_unlit_gltf_materials(go)
            else:
                go = self.add_object(create_cube(0.25, color=(0.3, 0.3, 0.35)))
            go.name = f"Viewmodel_{preset}"
            go.transform.position = local_pos
            go.transform.scale_xyz = (scale, scale, scale)
            self._weapon_models.append(go)
            self._weapon_base_pos.append(local_pos)

        holder = self.add_object(create_cube(0.01))
        mesh = holder.get_component(Object3D)
        if mesh is not None:
            mesh.visible = False
        holder.add_component(
            ViewmodelFollow(self.camera, self._weapon_models, self._weapon_base_pos)
        )
        self._sync_weapon_model(0)

    def _sync_weapon_model(self, active_idx: int) -> None:
        for i, model in enumerate(self._weapon_models):
            vis = i == active_idx
            for obj in [model] + list(getattr(model, "children", [])):
                mesh = obj.get_component(Object3D) if hasattr(obj, "get_component") else None
                if mesh is not None:
                    mesh.visible = vis

    def _spawn_tracer(
        self, start: Tuple[float, float, float], end: Tuple[float, float, float]
    ) -> None:
        p0 = np.asarray(start, dtype=np.float64)
        p1 = np.asarray(end, dtype=np.float64)
        delta = p1 - p0
        dist = float(np.linalg.norm(delta))
        if dist < 1e-3:
            return
        mid = (p0 + p1) * 0.5
        tracer = self.add_object(create_cube(1.0, color=(1.0, 0.92, 0.25)))
        tracer.transform.position = (float(mid[0]), float(mid[1]), float(mid[2]))
        tracer.transform.scale_xyz = (0.04, 0.04, min(dist, 30.0))
        yaw = math.degrees(math.atan2(-delta[0], -delta[2]))
        horiz = math.hypot(delta[0], delta[2])
        pitch = math.degrees(math.atan2(delta[1], max(horiz, 1e-6)))
        tracer.transform.rotation = (pitch, yaw, 0.0)
        tracer.add_component(BulletTracer(0.12))

    def _build_hud(self) -> None:
        if getattr(self, "ui", None) is None:
            return
        panel = Panel(x=12, y=12, width=380, height=78, background_color=(0, 0, 0, 140))
        self.ui.add(panel)
        self._hud_label = Label(x=24, y=20, text="LAN Shooter", color=(255, 255, 255, 255))
        self._status_label = Label(x=24, y=48, text="Starting...", color=(180, 220, 255, 255))
        self.ui.add(self._hud_label)
        self.ui.add(self._status_label)

    def setup(self) -> None:
        super().setup()
        self._build_arena()
        self._build_hud()

        net_holder = self.add_object(create_cube(0.01))
        net_mesh = net_holder.get_component(Object3D)
        if net_mesh is not None:
            net_mesh.visible = False
        self.net = NetworkManager()
        net_holder.add_component(self.net)

        if self.mode == "host":
            addr = self.net.start_host(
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

        if self.window is not None and hasattr(self.window, "set_mouse_locked"):
            self.window.set_mouse_locked(True)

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
            self.remove_object(avatar)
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
            if 0 <= cmd.weapon_slot < len(WEAPON_LOADOUT):
                shooter.select(cmd.weapon_slot)
            if cmd.buttons & InputButtons.RELOAD:
                shooter.reload()
            if cmd.buttons & InputButtons.FIRE:
                res = shooter.fire(held=self._client_fire_held.get(client_id, False))
                self._client_fire_held[client_id] = True
                if res.fired:
                    self._broadcast_shot(avatar, ctrl, res)
            else:
                self._client_fire_held[client_id] = False
                shooter.release()

    def _broadcast_shot(self, shooter_go, ctrl: Optional[CharacterController3D], res) -> None:
        if self.net is None or self.net.host is None or ctrl is None:
            return
        eye = ctrl.eye_position()
        aim = ctrl.look_forward
        end = eye + aim * 35.0
        if getattr(res, "hits", None):
            end = np.asarray(res.hits[0].point, dtype=np.float64)
        start_t = (float(eye[0]), float(eye[1] - 0.1), float(eye[2]))
        end_t = (float(end[0]), float(end[1]), float(end[2]))
        self._spawn_tracer(start_t, end_t)
        self.net.send_event("shot", {"start": list(start_t), "end": list(end_t)}, reliable=True)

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
                self.remove_object(obj)
                break

    def _on_client_event(self, evt: NetworkEvent) -> None:
        if evt.name == "shot":
            start = evt.payload.get("start")
            end = evt.payload.get("end")
            if start and end:
                self._spawn_tracer(tuple(start), tuple(end))

    # -- Input & frame loop --------------------------------------------------

    def on_key_press(self, key, modifiers=0) -> None:
        if key == Keys.ESCAPE and self.window is not None:
            if hasattr(self.window, "set_mouse_locked"):
                self.window.set_mouse_locked(False)
        elif key == Keys.SPACE:
            self._jump_queued = True
            if self.controller is not None:
                self.controller.jump()
        elif key == Keys.R:
            self._reload_queued = True
            if self.shooter is not None:
                self.shooter.reload()
        elif key == Keys.NUM_1:
            self._weapon_slot = 0
        elif key == Keys.NUM_2:
            self._weapon_slot = 1
        elif key == Keys.NUM_3:
            self._weapon_slot = 2

    def on_mouse_motion(self, x: float, y: float, dx: float, dy: float) -> None:
        if self.controller is not None:
            sens = 0.0022
            self.controller.add_look(-dx * sens, -dy * sens)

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
            self.shooter.select(self._weapon_slot)
            self._sync_weapon_model(self._weapon_slot)

        if self.mode == "host" and self.net is not None and self.net.host is not None:
            # Host local firing
            if self.shooter is not None:
                if firing:
                    res = self.shooter.fire(held=True)
                    if res.fired:
                        self._broadcast_shot(self.local_player, self.controller, res)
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
        self._update_hud()

    def on_draw(self) -> None:
        if self.window is None or self.net is None:
            return
        hp_val = 100
        if self.local_player is not None:
            hp = self.local_player.get_component(Health)
            if hp is not None:
                hp_val = int(round(hp.current))
        weapon_name = WEAPON_LOADOUT[self._weapon_slot][0]
        if self.mode == "host" and self.net.host is not None:
            status = f"HOST :{self.net.host.port} | Players: {self.net.host.player_count}"
        elif self.net.client is not None:
            rtt_ms = int(round(self.net.client.rtt * 1000.0))
            status = (
                f"CLIENT ({self.net.client.state.value}) | ID: {self.net.client.client_id} "
                f"| RTT: {rtt_ms} ms"
            )
        else:
            status = "OFFLINE"
        self.window.draw_text(
            f"HP: {hp_val}  |  Weapon: {weapon_name}",
            20, 20, color=(1.0, 1.0, 1.0), font_size=18,
        )
        self.window.draw_text(
            status,
            20, 44, color=(0.72, 0.88, 1.0), font_size=16,
        )

    def _update_hud(self) -> None:
        if self._hud_label is None or self._status_label is None or self.net is None:
            return
        hp_val = 100
        if self.local_player is not None:
            hp = self.local_player.get_component(Health)
            if hp is not None:
                hp_val = int(round(hp.current))
        weapon_name = WEAPON_LOADOUT[self._weapon_slot][0]
        if self.mode == "host" and self.net.host is not None:
            status = f"HOST :{self.net.host.port} | Players: {self.net.host.player_count}"
        elif self.net.client is not None:
            rtt_ms = int(round(self.net.client.rtt * 1000.0))
            status = (
                f"CLIENT ({self.net.client.state.value}) | ID: {self.net.client.client_id} "
                f"| RTT: {rtt_ms} ms"
            )
        else:
            status = "OFFLINE"
        self._hud_label.text = f"HP: {hp_val}  |  Weapon: {weapon_name}"
        self._status_label.text = status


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

    print("WASD move | Mouse look | LMB fire | R reload | 1-3 switch | Space jump | C crouch | Esc release cursor")
    window = Window3D(1024, 640, "PyEngine - LAN Shooter", vsync=False)
    window.shadows_enabled = False
    window.show_scene(
        LanShooterScene(
            mode=mode,
            host_ip=host_ip,
            port=port,
            discovery_port=args.discovery_port,
            player_name=args.name,
            max_clients=args.max_clients,
            enable_discovery=not args.no_discovery,
        )
    )
    window.run(0)


if __name__ == "__main__":
    main()
