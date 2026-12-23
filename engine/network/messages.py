"""Serializable network messages for PyEngine LAN multiplayer.

Inputs and snapshots use compact binary struct layouts for low bandwidth
and low per-frame allocation overhead. Infrequent reliable messages (spawn,
despawn, custom events) use UTF-8 JSON for flexibility.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from enum import IntFlag
from typing import Any, Dict, List, Sequence, Tuple

_INPUT_STRUCT = struct.Struct("!IIffffHbf")  # 31 bytes
_ENTITY_STRUCT = struct.Struct("!I9ffH")  # 46 bytes
_SNAPSHOT_HDR_STRUCT = struct.Struct("!IIdH")  # 18 bytes


class InputButtons(IntFlag):
    NONE = 0
    JUMP = 1 << 0
    SPRINT = 1 << 1
    CROUCH = 1 << 2
    FIRE = 1 << 3
    RELOAD = 1 << 4
    USE = 1 << 5


@dataclass
class InputCommand:
    """Single client input frame sent to the authoritative host."""

    seq: int = 0
    tick: int = 0
    move_x: float = 0.0
    move_z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    buttons: int = 0
    weapon_slot: int = 0
    dt: float = 1.0 / 60.0

    def encode(self) -> bytes:
        return _INPUT_STRUCT.pack(
            int(self.seq) & 0xFFFFFFFF,
            int(self.tick) & 0xFFFFFFFF,
            float(self.move_x),
            float(self.move_z),
            float(self.yaw),
            float(self.pitch),
            int(self.buttons) & 0xFFFF,
            max(-128, min(127, int(self.weapon_slot))),
            float(self.dt),
        )

    @classmethod
    def decode(cls, data: bytes) -> InputCommand:
        if len(data) < _INPUT_STRUCT.size:
            raise ValueError(f"InputCommand payload too short: {len(data)} bytes")
        seq, tick, mx, mz, yaw, pitch, buttons, slot, dt = _INPUT_STRUCT.unpack_from(data, 0)
        return cls(
            seq=seq,
            tick=tick,
            move_x=mx,
            move_z=mz,
            yaw=yaw,
            pitch=pitch,
            buttons=buttons,
            weapon_slot=slot,
            dt=dt,
        )


def encode_input_batch(commands: Sequence[InputCommand]) -> bytes:
    """Encode 1..255 InputCommands into a compact redundant UDP payload."""
    if not commands:
        return b"\x00"
    capped = commands[-255:]
    parts = [bytes([len(capped)])]
    for cmd in capped:
        parts.append(cmd.encode())
    return b"".join(parts)


def decode_input_batch(data: bytes) -> List[InputCommand]:
    """Decode either a batched input payload or a legacy single InputCommand."""
    if not data:
        raise ValueError("Empty input payload")
    if len(data) == _INPUT_STRUCT.size:
        return [InputCommand.decode(data)]
    count = data[0]
    expected = 1 + count * _INPUT_STRUCT.size
    if len(data) < expected:
        raise ValueError(f"Input batch truncated: got {len(data)} bytes, expected {expected}")
    out: List[InputCommand] = []
    offset = 1
    for _ in range(count):
        seq, tick, mx, mz, yaw, pitch, buttons, slot, dt = _INPUT_STRUCT.unpack_from(data, offset)
        out.append(
            InputCommand(
                seq=seq,
                tick=tick,
                move_x=mx,
                move_z=mz,
                yaw=yaw,
                pitch=pitch,
                buttons=buttons,
                weapon_slot=slot,
                dt=dt,
            )
        )
        offset += _INPUT_STRUCT.size
    return out


@dataclass
class EntityState:
    """Authoritative transform and gameplay state of one networked object."""

    net_id: int
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    health: float = 100.0
    flags: int = 0

    def encode(self) -> bytes:
        px, py, pz = self.position
        rx, ry, rz = self.rotation
        vx, vy, vz = self.velocity
        return _ENTITY_STRUCT.pack(
            int(self.net_id) & 0xFFFFFFFF,
            float(px),
            float(py),
            float(pz),
            float(rx),
            float(ry),
            float(rz),
            float(vx),
            float(vy),
            float(vz),
            float(self.health),
            int(self.flags) & 0xFFFF,
        )

    @classmethod
    def decode_from(cls, data: bytes, offset: int = 0) -> Tuple[EntityState, int]:
        if len(data) - offset < _ENTITY_STRUCT.size:
            raise ValueError("EntityState payload truncated")
        vals = _ENTITY_STRUCT.unpack_from(data, offset)
        state = cls(
            net_id=vals[0],
            position=(vals[1], vals[2], vals[3]),
            rotation=(vals[4], vals[5], vals[6]),
            velocity=(vals[7], vals[8], vals[9]),
            health=vals[10],
            flags=vals[11],
        )
        return state, offset + _ENTITY_STRUCT.size

    @classmethod
    def decode(cls, data: bytes) -> EntityState:
        state, _ = cls.decode_from(data, 0)
        return state


@dataclass
class Snapshot:
    """Authoritative world state broadcast from host to clients."""

    tick: int
    last_acked_input_seq: int = 0
    server_time: float = 0.0
    entities: List[EntityState] = field(default_factory=list)

    def encode(self) -> bytes:
        parts = [
            _SNAPSHOT_HDR_STRUCT.pack(
                int(self.tick) & 0xFFFFFFFF,
                int(self.last_acked_input_seq) & 0xFFFFFFFF,
                float(self.server_time),
                len(self.entities) & 0xFFFF,
            )
        ]
        for ent in self.entities:
            parts.append(ent.encode())
        return b"".join(parts)

    @classmethod
    def decode(cls, data: bytes) -> Snapshot:
        if len(data) < _SNAPSHOT_HDR_STRUCT.size:
            raise ValueError(f"Snapshot payload too short: {len(data)} bytes")
        tick, last_acked, server_time, count = _SNAPSHOT_HDR_STRUCT.unpack_from(data, 0)
        offset = _SNAPSHOT_HDR_STRUCT.size
        entities: List[EntityState] = []
        for _ in range(count):
            ent, offset = EntityState.decode_from(data, offset)
            entities.append(ent)
        return cls(
            tick=tick,
            last_acked_input_seq=last_acked,
            server_time=server_time,
            entities=entities,
        )


@dataclass
class SpawnMessage:
    """Reliable message instructing clients to spawn a networked object."""

    net_id: int
    owner_id: int = 0
    prefab: str = "player"
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def encode(self) -> bytes:
        obj = {
            "id": int(self.net_id),
            "owner": int(self.owner_id),
            "prefab": str(self.prefab),
            "pos": [float(self.position[0]), float(self.position[1]), float(self.position[2])],
            "rot": [float(self.rotation[0]), float(self.rotation[1]), float(self.rotation[2])],
            "meta": self.metadata,
        }
        return json.dumps(obj, separators=(",", ":")).encode("utf-8")

    @classmethod
    def decode(cls, data: bytes) -> SpawnMessage:
        obj = json.loads(data.decode("utf-8"))
        pos = obj.get("pos", [0.0, 0.0, 0.0])
        rot = obj.get("rot", [0.0, 0.0, 0.0])
        return cls(
            net_id=int(obj["id"]),
            owner_id=int(obj.get("owner", 0)),
            prefab=str(obj.get("prefab", "player")),
            position=(float(pos[0]), float(pos[1]), float(pos[2])),
            rotation=(float(rot[0]), float(rot[1]), float(rot[2])),
            metadata=dict(obj.get("meta") or {}),
        )


@dataclass
class DespawnMessage:
    """Reliable message instructing clients to remove a networked object."""

    net_id: int
    reason: str = ""

    def encode(self) -> bytes:
        obj = {"id": int(self.net_id), "reason": str(self.reason)}
        return json.dumps(obj, separators=(",", ":")).encode("utf-8")

    @classmethod
    def decode(cls, data: bytes) -> DespawnMessage:
        obj = json.loads(data.decode("utf-8"))
        return cls(net_id=int(obj["id"]), reason=str(obj.get("reason", "")))


@dataclass
class NetworkEvent:
    """Custom gameplay event / lightweight RPC."""

    name: str
    sender_id: int = 0
    target_id: int = 0  # 0 = broadcast, >0 = specific client_id
    payload: Dict[str, Any] = field(default_factory=dict)
    reliable: bool = True

    def encode(self) -> bytes:
        obj = {
            "name": str(self.name),
            "sender": int(self.sender_id),
            "target": int(self.target_id),
            "payload": self.payload,
        }
        return json.dumps(obj, separators=(",", ":")).encode("utf-8")

    @classmethod
    def decode(cls, data: bytes, reliable: bool = True) -> NetworkEvent:
        obj = json.loads(data.decode("utf-8"))
        return cls(
            name=str(obj["name"]),
            sender_id=int(obj.get("sender", 0)),
            target_id=int(obj.get("target", 0)),
            payload=dict(obj.get("payload") or {}),
            reliable=reliable,
        )
