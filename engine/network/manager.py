"""Scene-level NetworkManager component for hosting or joining a LAN game."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from engine.component import Script, Time
from engine.component_registry import register_component

from .components import NetworkIdentity, NetworkTransform
from .messages import (
    DespawnMessage,
    EntityState,
    InputCommand,
    NetworkEvent,
    Snapshot,
    SpawnMessage,
)
from .protocol import DEFAULT_DISCOVERY_PORT, DEFAULT_PORT
from .session import NetworkClient, NetworkHost, PeerInfo


@register_component
class NetworkManager(Script):
    """High-level scene component wrapping NetworkHost or NetworkClient.

    Attach to a GameObject in a Scene3D (or drive directly via step(dt)) so
    network polling and state replication happen automatically every frame
    without blocking rendering.
    """

    def __init__(self) -> None:
        super().__init__()
        self.mode: str = "offline"  # "offline" | "host" | "client"
        self.host: Optional[NetworkHost] = None
        self.client: Optional[NetworkClient] = None
        self.entities: Dict[int, object] = {}

        # Optional spawn/despawn factory hooks for client scenes
        self.on_remote_spawn: Optional[Callable[[SpawnMessage], Optional[object]]] = None
        self.on_remote_despawn: Optional[Callable[[DespawnMessage], None]] = None

    @property
    def is_host(self) -> bool:
        return self.mode == "host" and self.host is not None

    @property
    def is_client(self) -> bool:
        return self.mode == "client" and self.client is not None

    @property
    def local_client_id(self) -> int:
        if self.is_host:
            return 0
        if self.client is not None:
            return self.client.client_id
        return -1

    def start_host(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        *,
        max_clients: int = 8,
        snapshot_rate: int = 20,
        enable_discovery: bool = True,
        discovery_port: int = DEFAULT_DISCOVERY_PORT,
        game_name: str = "PyEngine LAN",
        map_name: str = "Arena",
    ) -> Tuple[str, int]:
        self.stop()
        self.host = NetworkHost()
        addr = self.host.start(
            host=host,
            port=port,
            max_clients=max_clients,
            snapshot_rate=snapshot_rate,
            enable_discovery=enable_discovery,
            discovery_port=discovery_port,
            game_name=game_name,
            map_name=map_name,
        )
        self.mode = "host"
        return addr

    def start_client(
        self,
        host: str,
        port: int = DEFAULT_PORT,
        *,
        player_name: str = "Player",
        timeout: float = 5.0,
    ) -> None:
        self.stop()
        self.client = NetworkClient()
        self.client.connect(host, port, player_name=player_name, timeout=timeout)
        self.mode = "client"

    def stop(self) -> None:
        if self.host is not None:
            self.host.stop()
            self.host = None
        if self.client is not None:
            self.client.disconnect()
            self.client = None
        self.entities.clear()
        self.mode = "offline"

    def register_object(
        self,
        game_object,
        *,
        net_id: Optional[int] = None,
        owner_id: int = 0,
        is_local_player: bool = False,
        prefab: str = "player",
        broadcast_spawn: bool = True,
        metadata: Optional[Dict] = None,
    ) -> int:
        """Attach NetworkIdentity and NetworkTransform to *game_object* and track it."""
        if net_id is None:
            if self.host is not None:
                net_id = self.host.alloc_net_id()
            else:
                raise ValueError("net_id is required when registering on a client")

        ident = game_object.get_component(NetworkIdentity)
        if ident is None:
            ident = NetworkIdentity(
                net_id=net_id,
                owner_id=owner_id,
                is_local_player=is_local_player,
                prefab=prefab,
            )
            game_object.add_component(ident)
        else:
            ident.net_id = net_id
            ident.owner_id = owner_id
            ident.is_local_player = is_local_player
            ident.prefab = prefab

        nt = game_object.get_component(NetworkTransform)
        if nt is None:
            nt = NetworkTransform(
                is_authoritative=self.is_host,
                is_local_player=is_local_player,
            )
            game_object.add_component(nt)
        else:
            nt.is_authoritative = self.is_host
            nt.is_local_player = is_local_player

        self.entities[net_id] = game_object

        if self.is_host and self.host is not None and broadcast_spawn:
            pos = game_object.transform.position
            rot = game_object.transform.rotation
            self.host.spawn(
                prefab=prefab,
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                rotation=(float(rot[0]), float(rot[1]), float(rot[2])),
                owner_id=owner_id,
                metadata=metadata,
                net_id=net_id,
            )
        return net_id

    def unregister_object(
        self, net_id: int, *, broadcast_despawn: bool = True, reason: str = ""
    ) -> None:
        self.entities.pop(int(net_id), None)
        if self.is_host and self.host is not None and broadcast_despawn:
            self.host.despawn(int(net_id), reason=reason)

    def collect_entity_states(self) -> List[EntityState]:
        states: List[EntityState] = []
        for go in self.entities.values():
            nt = go.get_component(NetworkTransform)
            if nt is not None:
                states.append(nt.capture_state())
        return states

    def send_input(self, cmd: InputCommand) -> InputCommand:
        if self.client is not None:
            return self.client.send_input(cmd)
        return cmd

    def send_event(
        self,
        name: str,
        payload: Optional[Dict] = None,
        *,
        target_id: int = 0,
        reliable: bool = True,
    ) -> None:
        if self.host is not None:
            self.host.send_event(name, payload, target_id=target_id, reliable=reliable)
        elif self.client is not None:
            self.client.send_event(name, payload, target_id=target_id, reliable=reliable)

    def update(self) -> None:
        dt = float(getattr(Time, "delta_time", 0.0) or 1.0 / 60.0)
        self.step(dt)

    def step(self, dt: float) -> None:
        """Advance network polling and replication by *dt* seconds."""
        if self.is_host and self.host is not None:
            self.host.poll(dt)
            if self.entities:
                self.host.maybe_send_snapshot(dt, self.collect_entity_states())
        elif self.is_client and self.client is not None:
            self.client.poll(dt)
            for spawn_msg in self.client.pop_spawns():
                if self.on_remote_spawn is not None:
                    go = self.on_remote_spawn(spawn_msg)
                    if go is not None and spawn_msg.net_id not in self.entities:
                        is_local = spawn_msg.owner_id == self.client.client_id
                        self.register_object(
                            go,
                            net_id=spawn_msg.net_id,
                            owner_id=spawn_msg.owner_id,
                            is_local_player=is_local,
                            prefab=spawn_msg.prefab,
                            broadcast_spawn=False,
                        )
            for despawn_msg in self.client.pop_despawns():
                self.entities.pop(despawn_msg.net_id, None)
                if self.on_remote_despawn is not None:
                    self.on_remote_despawn(despawn_msg)
            for snap in self.client.pop_snapshots():
                self._apply_snapshot(snap)

    def _apply_snapshot(self, snap: Snapshot) -> None:
        for ent in snap.entities:
            go = self.entities.get(ent.net_id)
            if go is None:
                continue
            nt = go.get_component(NetworkTransform)
            if nt is not None:
                nt.apply_snapshot(
                    snap.server_time,
                    ent,
                    acked_input_seq=snap.last_acked_input_seq,
                )

    def on_destroy(self) -> None:
        self.stop()


__all__ = ["NetworkManager", "PeerInfo", "NetworkEvent"]
