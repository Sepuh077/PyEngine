"""Host and client session APIs for PyEngine LAN multiplayer.

Both NetworkHost and NetworkClient use non-blocking UDP sockets and are driven
by calling poll(dt) once per frame from the game loop.
"""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from .discovery import LanDiscoveryBroadcaster
from .messages import (
    DespawnMessage,
    EntityState,
    InputCommand,
    NetworkEvent,
    Snapshot,
    SpawnMessage,
    decode_input_batch,
    encode_input_batch,
)
from .protocol import (
    DEFAULT_DISCOVERY_PORT,
    DEFAULT_PORT,
    PacketFlags,
    PacketHeader,
    PacketType,
)
from .transport import Address, ReliabilityChannel, UdpTransport

_PING_STRUCT = struct.Struct("!d")


class ConnectionState(Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"


@dataclass
class PeerInfo:
    client_id: int
    address: Address
    name: str
    connected_at: float
    last_heard: float
    rtt: float = 0.0
    last_input_seq: int = 0
    last_input: Optional[InputCommand] = None
    channel: ReliabilityChannel = field(default_factory=ReliabilityChannel)
    _last_ping_sent: float = 0.0


class NetworkHost:
    """Authoritative LAN listen-server host.

    Typical usage::

        host = NetworkHost()
        host.start(port=7777, max_clients=8, enable_discovery=True)
        # each frame:
        host.poll(dt)
        for cid, inputs in host.pop_all_client_inputs().items():
            ...
        host.maybe_send_snapshot(dt, entities)
    """

    def __init__(
        self,
        *,
        transport: Optional[UdpTransport] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.transport: UdpTransport = transport or UdpTransport()
        self._clock = clock

        self.is_running: bool = False
        self.max_clients: int = 8
        self.tick_rate: int = 60
        self.snapshot_rate: int = 20
        self.timeout: float = 5.0
        self.heartbeat_interval: float = 1.0
        self.resend_interval: float = 0.1
        self.game_name: str = "PyEngine LAN"

        self.tick: int = 0
        self._started_at: float = 0.0
        self._snapshot_accum: float = 0.0
        self._next_client_id: int = 1
        self._next_net_id: int = 1

        self.peers: Dict[int, PeerInfo] = {}
        self._addr_to_id: Dict[Address, int] = {}
        self.spawned_objects: Dict[int, SpawnMessage] = {}

        self._input_queues: Dict[int, List[InputCommand]] = {}
        self._events: List[NetworkEvent] = []
        self._discovery: Optional[LanDiscoveryBroadcaster] = None

        # Optional user callbacks
        self.on_client_connected: Optional[Callable[[PeerInfo], None]] = None
        self.on_client_disconnected: Optional[Callable[[PeerInfo, str], None]] = None
        self.on_input: Optional[Callable[[int, InputCommand], None]] = None
        self.on_event: Optional[Callable[[NetworkEvent], None]] = None

    @property
    def port(self) -> int:
        return self.transport.local_port

    @property
    def local_address(self) -> Address:
        return self.transport.local_address

    @property
    def player_count(self) -> int:
        """Connected remote clients plus the local host player."""
        return len(self.peers) + (1 if self.is_running else 0)

    def start(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        *,
        max_clients: int = 8,
        tick_rate: int = 60,
        snapshot_rate: int = 20,
        timeout: float = 5.0,
        heartbeat_interval: float = 1.0,
        resend_interval: float = 0.1,
        enable_discovery: bool = False,
        discovery_port: int = DEFAULT_DISCOVERY_PORT,
        game_name: str = "PyEngine LAN",
        map_name: str = "Arena",
    ) -> Address:
        self.stop()
        addr = self.transport.bind(host, port)
        self.max_clients = max(1, int(max_clients))
        self.tick_rate = max(1, int(tick_rate))
        self.snapshot_rate = max(1, int(snapshot_rate))
        self.timeout = max(0.2, float(timeout))
        self.heartbeat_interval = max(0.1, float(heartbeat_interval))
        self.resend_interval = max(0.02, float(resend_interval))
        self.game_name = str(game_name)
        self.tick = 0
        self._started_at = self._clock()
        self._snapshot_accum = 0.0
        self.is_running = True

        if enable_discovery:
            self._discovery = LanDiscoveryBroadcaster(
                game_port=addr[1],
                name=self.game_name,
                players=1,
                max_players=self.max_clients + 1,
                map_name=map_name,
                discovery_port=discovery_port,
            )
            try:
                self._discovery.start()
            except OSError:
                self._discovery = None
        return addr

    def stop(self) -> None:
        if self.is_running:
            payload = json.dumps({"reason": "host closed"}).encode("utf-8")
            for peer in list(self.peers.values()):
                self._send_reliable(peer, PacketType.DISCONNECT, payload)
        self.is_running = False
        self.peers.clear()
        self._addr_to_id.clear()
        self._input_queues.clear()
        self._events.clear()
        self.spawned_objects.clear()
        if self._discovery is not None:
            self._discovery.stop()
            self._discovery = None
        self.transport.close()

    def alloc_net_id(self) -> int:
        nid = self._next_net_id
        self._next_net_id += 1
        return nid

    def spawn(
        self,
        prefab: str,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        owner_id: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
        net_id: Optional[int] = None,
    ) -> SpawnMessage:
        """Register a networked object on the host and reliably notify all clients."""
        nid = self.alloc_net_id() if net_id is None else int(net_id)
        if nid >= self._next_net_id:
            self._next_net_id = nid + 1
        msg = SpawnMessage(
            net_id=nid,
            owner_id=owner_id,
            prefab=prefab,
            position=position,
            rotation=rotation,
            metadata=dict(metadata or {}),
        )
        self.spawned_objects[nid] = msg
        payload = msg.encode()
        for peer in self.peers.values():
            self._send_reliable(peer, PacketType.SPAWN, payload)
        return msg

    def despawn(self, net_id: int, reason: str = "") -> None:
        """Remove a networked object and reliably notify all clients."""
        self.spawned_objects.pop(int(net_id), None)
        payload = DespawnMessage(net_id=int(net_id), reason=reason).encode()
        for peer in self.peers.values():
            self._send_reliable(peer, PacketType.DESPAWN, payload)

    def send_event(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        target_id: int = 0,
        sender_id: int = 0,
        reliable: bool = True,
    ) -> None:
        """Send a custom NetworkEvent to one client (target_id > 0) or all clients (0)."""
        evt = NetworkEvent(
            name=name,
            sender_id=sender_id,
            target_id=target_id,
            payload=dict(payload or {}),
            reliable=reliable,
        )
        raw = evt.encode()
        targets = (
            [self.peers[target_id]]
            if target_id > 0 and target_id in self.peers
            else ([] if target_id > 0 else list(self.peers.values()))
        )
        for peer in targets:
            if reliable:
                self._send_reliable(peer, PacketType.EVENT, raw)
            else:
                self._send_unreliable(peer, PacketType.EVENT, raw, sequenced=False)

    def send_snapshot(
        self,
        entities: List[EntityState],
        *,
        tick: Optional[int] = None,
        now: Optional[float] = None,
    ) -> None:
        """Send a personalized state snapshot to every connected client."""
        if not self.is_running:
            return
        t = self._clock() if now is None else now
        snap_tick = self.tick if tick is None else int(tick)
        server_time = max(0.0, t - self._started_at)
        for peer in self.peers.values():
            snap = Snapshot(
                tick=snap_tick,
                last_acked_input_seq=peer.last_input_seq,
                server_time=server_time,
                entities=entities,
            )
            self._send_unreliable(peer, PacketType.SNAPSHOT, snap.encode(), sequenced=True, now=t)

    def maybe_send_snapshot(
        self,
        dt: float,
        entities: List[EntityState],
        *,
        tick: Optional[int] = None,
    ) -> bool:
        """Broadcast snapshots at self.snapshot_rate Hz. Returns True when sent."""
        self._snapshot_accum += max(0.0, float(dt))
        interval = 1.0 / float(self.snapshot_rate)
        if self._snapshot_accum >= interval:
            self._snapshot_accum %= interval
            self.send_snapshot(entities, tick=tick)
            return True
        return False

    def pop_client_inputs(self, client_id: int) -> List[InputCommand]:
        items = self._input_queues.get(client_id)
        if not items:
            return []
        self._input_queues[client_id] = []
        return items

    def pop_all_client_inputs(self) -> Dict[int, List[InputCommand]]:
        out: Dict[int, List[InputCommand]] = {}
        for cid, items in list(self._input_queues.items()):
            if items:
                out[cid] = items
                self._input_queues[cid] = []
        return out

    def pop_events(self) -> List[NetworkEvent]:
        if not self._events:
            return []
        out = self._events
        self._events = []
        return out

    def poll(self, dt: Optional[float] = None, *, now: Optional[float] = None) -> None:
        """Process incoming packets, resends, heartbeats, timeouts, and LAN discovery."""
        if not self.is_running:
            return
        t = self._clock() if now is None else now
        self.tick += 1
        self.transport.flush_delayed(now=t)

        for addr, header, payload in self.transport.recv_all():
            self._handle_packet(addr, header, payload, t)

        # Maintenance per peer: resends, ACKs, heartbeats, timeouts
        timed_out: List[Tuple[PeerInfo, str]] = []
        for peer in list(self.peers.values()):
            if t - peer.last_heard >= self.timeout:
                timed_out.append((peer, "timeout"))
                continue

            # Resend overdue reliable packets
            ack, ack_bits = peer.channel.current_ack_fields()
            for entry in peer.channel.due_resends(t, self.resend_interval):
                entry.last_sent = t
                entry.retries += 1
                self.transport.reliable_resends += 1
                self.transport.send_packet(
                    peer.address,
                    entry.ptype,
                    entry.payload,
                    flags=PacketFlags.RELIABLE,
                    client_id=0,
                    seq=entry.seq,
                    ack=ack,
                    ack_bits=ack_bits,
                    now=t,
                )
                peer.channel.needs_ack = False

            # Periodic keep-alive ping
            if t - peer._last_ping_sent >= self.heartbeat_interval:
                peer._last_ping_sent = t
                self._send_unreliable(
                    peer, PacketType.PING, _PING_STRUCT.pack(t), sequenced=False, now=t
                )

            # Standalone ACK if we received reliable data and didn't piggyback one
            if peer.channel.needs_ack:
                ack, ack_bits = peer.channel.current_ack_fields()
                self.transport.send_packet(
                    peer.address,
                    PacketType.ACK,
                    b"",
                    flags=PacketFlags.NONE,
                    client_id=0,
                    seq=0,
                    ack=ack,
                    ack_bits=ack_bits,
                    now=t,
                )
                peer.channel.needs_ack = False

        for peer, reason in timed_out:
            self._remove_peer(peer, reason)

        if self._discovery is not None:
            self._discovery.update_info(players=self.player_count)
            self._discovery.poll()

    def _send_reliable(
        self, peer: PeerInfo, ptype: PacketType, payload: bytes, now: Optional[float] = None
    ) -> int:
        t = self._clock() if now is None else now
        seq = peer.channel.alloc_reliable_seq()
        peer.channel.track_outgoing_reliable(seq, ptype, payload, t)
        ack, ack_bits = peer.channel.current_ack_fields()
        self.transport.send_packet(
            peer.address,
            ptype,
            payload,
            flags=PacketFlags.RELIABLE,
            client_id=0,
            seq=seq,
            ack=ack,
            ack_bits=ack_bits,
            now=t,
        )
        peer.channel.needs_ack = False
        return seq

    def _send_unreliable(
        self,
        peer: PeerInfo,
        ptype: PacketType,
        payload: bytes,
        *,
        sequenced: bool,
        now: Optional[float] = None,
    ) -> None:
        t = self._clock() if now is None else now
        seq = peer.channel.alloc_unreliable_seq(ptype) if sequenced else 0
        flags = PacketFlags.SEQUENCED if sequenced else PacketFlags.NONE
        ack, ack_bits = peer.channel.current_ack_fields()
        self.transport.send_packet(
            peer.address,
            ptype,
            payload,
            flags=flags,
            client_id=0,
            seq=seq,
            ack=ack,
            ack_bits=ack_bits,
            now=t,
        )
        peer.channel.needs_ack = False

    def _handle_packet(
        self, addr: Address, header: PacketHeader, payload: bytes, now: float
    ) -> None:
        if header.ptype == PacketType.CONNECT_REQ:
            self._handle_connect_req(addr, header, payload, now)
            return

        cid = self._addr_to_id.get(addr)
        if cid is None:
            return
        peer = self.peers.get(cid)
        if peer is None:
            return

        peer.last_heard = now
        rtt_sample = peer.channel.process_ack(header.ack, header.ack_bits, now)
        if rtt_sample is not None:
            peer.rtt = rtt_sample if peer.rtt == 0.0 else (peer.rtt * 0.8 + rtt_sample * 0.2)

        if header.flags & PacketFlags.RELIABLE:
            if not peer.channel.record_received_reliable(header.seq):
                return
        elif header.flags & PacketFlags.SEQUENCED:
            if not peer.channel.accept_sequenced(header.ptype, header.seq):
                return

        if header.ptype == PacketType.ACK:
            return
        if header.ptype == PacketType.PING:
            self._send_unreliable(peer, PacketType.PONG, payload, sequenced=False, now=now)
            return
        if header.ptype == PacketType.PONG:
            if len(payload) >= _PING_STRUCT.size:
                (sent_at,) = _PING_STRUCT.unpack_from(payload, 0)
                sample = max(0.0, now - sent_at)
                peer.rtt = sample if peer.rtt == 0.0 else (peer.rtt * 0.8 + sample * 0.2)
            return
        if header.ptype == PacketType.DISCONNECT:
            reason = "disconnected"
            try:
                reason = str(json.loads(payload.decode("utf-8")).get("reason", reason))
            except (ValueError, UnicodeDecodeError):
                pass
            self._remove_peer(peer, reason)
            return
        if header.ptype == PacketType.INPUT:
            try:
                cmds = decode_input_batch(payload)
            except ValueError:
                return
            cmds.sort(key=lambda c: c.seq)
            for cmd in cmds:
                if cmd.seq <= peer.last_input_seq:
                    continue
                peer.last_input_seq = cmd.seq
                peer.last_input = cmd
                self._input_queues.setdefault(cid, []).append(cmd)
                if self.on_input is not None:
                    self.on_input(cid, cmd)
            return
        if header.ptype == PacketType.EVENT:
            try:
                evt = NetworkEvent.decode(
                    payload, reliable=bool(header.flags & PacketFlags.RELIABLE)
                )
            except (ValueError, KeyError, UnicodeDecodeError):
                return
            evt.sender_id = cid
            self._events.append(evt)
            if self.on_event is not None:
                self.on_event(evt)

    def _handle_connect_req(
        self, addr: Address, header: PacketHeader, payload: bytes, now: float
    ) -> None:
        # Duplicate CONNECT_REQ from an already-connected peer: re-ACK cleanly.
        existing_id = self._addr_to_id.get(addr)
        if existing_id is not None and existing_id in self.peers:
            peer = self.peers[existing_id]
            peer.last_heard = now
            if header.flags & PacketFlags.RELIABLE:
                peer.channel.record_received_reliable(header.seq)
            acc = json.dumps(
                {"client_id": peer.client_id, "tick": self.tick}, separators=(",", ":")
            ).encode("utf-8")
            ack, ack_bits = peer.channel.current_ack_fields()
            self.transport.send_packet(
                peer.address,
                PacketType.CONNECT_ACC,
                acc,
                flags=PacketFlags.NONE,
                client_id=0,
                seq=0,
                ack=ack,
                ack_bits=ack_bits,
                now=now,
            )
            return

        if len(self.peers) >= self.max_clients:
            deny = json.dumps({"reason": "server full"}, separators=(",", ":")).encode("utf-8")
            self.transport.send_packet(
                addr, PacketType.CONNECT_DENY, deny, flags=PacketFlags.NONE, client_id=0, now=now
            )
            return

        name = "Player"
        try:
            obj = json.loads(payload.decode("utf-8"))
            name = str(obj.get("name", name))[:32]
        except (ValueError, UnicodeDecodeError):
            pass

        cid = self._next_client_id
        self._next_client_id += 1
        peer = PeerInfo(
            client_id=cid,
            address=addr,
            name=name,
            connected_at=now,
            last_heard=now,
            _last_ping_sent=now,
        )
        if header.flags & PacketFlags.RELIABLE:
            peer.channel.record_received_reliable(header.seq)
        self.peers[cid] = peer
        self._addr_to_id[addr] = cid
        self._input_queues[cid] = []

        acc = json.dumps(
            {"client_id": cid, "tick": self.tick}, separators=(",", ":")
        ).encode("utf-8")
        self._send_reliable(peer, PacketType.CONNECT_ACC, acc, now=now)

        # Sync all existing spawned objects to the newly connected client
        for spawn_msg in self.spawned_objects.values():
            self._send_reliable(peer, PacketType.SPAWN, spawn_msg.encode(), now=now)

        if self.on_client_connected is not None:
            self.on_client_connected(peer)

    def _remove_peer(self, peer: PeerInfo, reason: str) -> None:
        self.peers.pop(peer.client_id, None)
        self._addr_to_id.pop(peer.address, None)
        self._input_queues.pop(peer.client_id, None)
        if self.on_client_disconnected is not None:
            self.on_client_disconnected(peer, reason)


class NetworkClient:
    """Non-blocking LAN client that connects to a NetworkHost."""

    def __init__(
        self,
        *,
        transport: Optional[UdpTransport] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.transport: UdpTransport = transport or UdpTransport()
        self._clock = clock

        self.state: ConnectionState = ConnectionState.DISCONNECTED
        self.client_id: int = 0
        self.server_address: Optional[Address] = None
        self.player_name: str = "Player"
        self.disconnect_reason: str = ""

        self.timeout: float = 5.0
        self.heartbeat_interval: float = 1.0
        self.resend_interval: float = 0.1
        self.rtt: float = 0.0
        self.server_tick: int = 0
        self.latest_snapshot: Optional[Snapshot] = None

        self._channel: ReliabilityChannel = ReliabilityChannel()
        self._next_input_seq: int = 1
        self.input_redundancy: int = 4
        self._unacked_inputs: List[InputCommand] = []
        self._connect_started: float = 0.0
        self._last_heard: float = 0.0
        self._last_ping_sent: float = 0.0

        self._snapshots: List[Snapshot] = []
        self._spawns: List[SpawnMessage] = []
        self._despawns: List[DespawnMessage] = []
        self._events: List[NetworkEvent] = []

        # Optional user callbacks
        self.on_connected: Optional[Callable[[int], None]] = None
        self.on_disconnected: Optional[Callable[[str], None]] = None
        self.on_snapshot: Optional[Callable[[Snapshot], None]] = None
        self.on_spawn: Optional[Callable[[SpawnMessage], None]] = None
        self.on_despawn: Optional[Callable[[DespawnMessage], None]] = None
        self.on_event: Optional[Callable[[NetworkEvent], None]] = None

    @property
    def is_connected(self) -> bool:
        return self.state == ConnectionState.CONNECTED

    def connect(
        self,
        host: str,
        port: int = DEFAULT_PORT,
        *,
        player_name: str = "Player",
        timeout: float = 5.0,
        heartbeat_interval: float = 1.0,
        resend_interval: float = 0.1,
    ) -> None:
        self.disconnect()
        self.transport.bind("0.0.0.0", 0)
        self.server_address = (str(host), int(port))
        self.player_name = str(player_name)
        self.timeout = max(0.2, float(timeout))
        self.heartbeat_interval = max(0.1, float(heartbeat_interval))
        self.resend_interval = max(0.02, float(resend_interval))
        self.disconnect_reason = ""
        self.client_id = 0
        self.rtt = 0.0
        self.server_tick = 0
        self.latest_snapshot = None
        self._channel = ReliabilityChannel()
        self._next_input_seq = 1
        self._unacked_inputs.clear()
        self._snapshots.clear()
        self._spawns.clear()
        self._despawns.clear()
        self._events.clear()

        now = self._clock()
        self._connect_started = now
        self._last_heard = now
        self._last_ping_sent = now
        self.state = ConnectionState.CONNECTING

        req = json.dumps({"name": self.player_name}, separators=(",", ":")).encode("utf-8")
        self._send_reliable(PacketType.CONNECT_REQ, req, now=now)

    def disconnect(self, reason: str = "client disconnect") -> None:
        was_active = self.state != ConnectionState.DISCONNECTED
        if self.state == ConnectionState.CONNECTED and self.server_address is not None:
            payload = json.dumps({"reason": reason}, separators=(",", ":")).encode("utf-8")
            self.transport.send_packet(
                self.server_address,
                PacketType.DISCONNECT,
                payload,
                flags=PacketFlags.RELIABLE,
                client_id=self.client_id,
                seq=self._channel.alloc_reliable_seq(),
            )
        self.state = ConnectionState.DISCONNECTED
        self.disconnect_reason = reason if was_active else self.disconnect_reason
        self.transport.close()
        if was_active and self.on_disconnected is not None:
            self.on_disconnected(reason)

    def send_input(self, cmd: InputCommand) -> InputCommand:
        """Send an InputCommand bundled with recent unacked inputs for loss resilience."""
        if self.state != ConnectionState.CONNECTED or self.server_address is None:
            return cmd
        if cmd.seq <= 0:
            cmd.seq = self._next_input_seq
            self._next_input_seq += 1
        else:
            self._next_input_seq = max(self._next_input_seq, cmd.seq + 1)
        self._unacked_inputs.append(cmd)
        redundancy = max(1, int(self.input_redundancy))
        if len(self._unacked_inputs) > redundancy:
            self._unacked_inputs = self._unacked_inputs[-redundancy:]
        self._send_unreliable(
            PacketType.INPUT, encode_input_batch(self._unacked_inputs), sequenced=True
        )
        return cmd

    def send_event(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        target_id: int = 0,
        reliable: bool = True,
    ) -> None:
        if self.state != ConnectionState.CONNECTED or self.server_address is None:
            return
        evt = NetworkEvent(
            name=name,
            sender_id=self.client_id,
            target_id=target_id,
            payload=dict(payload or {}),
            reliable=reliable,
        )
        raw = evt.encode()
        if reliable:
            self._send_reliable(PacketType.EVENT, raw)
        else:
            self._send_unreliable(PacketType.EVENT, raw, sequenced=False)

    def pop_snapshots(self) -> List[Snapshot]:
        if not self._snapshots:
            return []
        out = self._snapshots
        self._snapshots = []
        return out

    def pop_spawns(self) -> List[SpawnMessage]:
        if not self._spawns:
            return []
        out = self._spawns
        self._spawns = []
        return out

    def pop_despawns(self) -> List[DespawnMessage]:
        if not self._despawns:
            return []
        out = self._despawns
        self._despawns = []
        return out

    def pop_events(self) -> List[NetworkEvent]:
        if not self._events:
            return []
        out = self._events
        self._events = []
        return out

    def poll(self, dt: Optional[float] = None, *, now: Optional[float] = None) -> None:
        """Process incoming packets, resends, heartbeats, and timeouts without blocking."""
        if self.state == ConnectionState.DISCONNECTED or self.server_address is None:
            return
        t = self._clock() if now is None else now
        self.transport.flush_delayed(now=t)

        for addr, header, payload in self.transport.recv_all():
            if addr != self.server_address:
                continue
            self._handle_packet(header, payload, t)
            if self.state == ConnectionState.DISCONNECTED:
                return

        # Timeout check
        if t - self._last_heard >= self.timeout:
            self._enter_disconnected("timeout")
            return

        # Resend overdue reliable packets (including CONNECT_REQ during handshake)
        ack, ack_bits = self._channel.current_ack_fields()
        for entry in self._channel.due_resends(t, self.resend_interval):
            entry.last_sent = t
            entry.retries += 1
            self.transport.reliable_resends += 1
            self.transport.send_packet(
                self.server_address,
                entry.ptype,
                entry.payload,
                flags=PacketFlags.RELIABLE,
                client_id=self.client_id,
                seq=entry.seq,
                ack=ack,
                ack_bits=ack_bits,
                now=t,
            )
            self._channel.needs_ack = False

        # Heartbeat ping when connected
        if self.state == ConnectionState.CONNECTED and t - self._last_ping_sent >= self.heartbeat_interval:
            self._last_ping_sent = t
            self._send_unreliable(
                PacketType.PING, _PING_STRUCT.pack(t), sequenced=False, now=t
            )

        if self._channel.needs_ack:
            ack, ack_bits = self._channel.current_ack_fields()
            self.transport.send_packet(
                self.server_address,
                PacketType.ACK,
                b"",
                flags=PacketFlags.NONE,
                client_id=self.client_id,
                seq=0,
                ack=ack,
                ack_bits=ack_bits,
                now=t,
            )
            self._channel.needs_ack = False

    def _send_reliable(
        self, ptype: PacketType, payload: bytes, now: Optional[float] = None
    ) -> int:
        assert self.server_address is not None
        t = self._clock() if now is None else now
        seq = self._channel.alloc_reliable_seq()
        self._channel.track_outgoing_reliable(seq, ptype, payload, t)
        ack, ack_bits = self._channel.current_ack_fields()
        self.transport.send_packet(
            self.server_address,
            ptype,
            payload,
            flags=PacketFlags.RELIABLE,
            client_id=self.client_id,
            seq=seq,
            ack=ack,
            ack_bits=ack_bits,
            now=t,
        )
        self._channel.needs_ack = False
        return seq

    def _send_unreliable(
        self,
        ptype: PacketType,
        payload: bytes,
        *,
        sequenced: bool,
        now: Optional[float] = None,
    ) -> None:
        assert self.server_address is not None
        t = self._clock() if now is None else now
        seq = self._channel.alloc_unreliable_seq(ptype) if sequenced else 0
        flags = PacketFlags.SEQUENCED if sequenced else PacketFlags.NONE
        ack, ack_bits = self._channel.current_ack_fields()
        self.transport.send_packet(
            self.server_address,
            ptype,
            payload,
            flags=flags,
            client_id=self.client_id,
            seq=seq,
            ack=ack,
            ack_bits=ack_bits,
            now=t,
        )
        self._channel.needs_ack = False

    def _handle_packet(self, header: PacketHeader, payload: bytes, now: float) -> None:
        self._last_heard = now
        rtt_sample = self._channel.process_ack(header.ack, header.ack_bits, now)
        if rtt_sample is not None:
            self.rtt = rtt_sample if self.rtt == 0.0 else (self.rtt * 0.8 + rtt_sample * 0.2)

        if header.flags & PacketFlags.RELIABLE:
            if not self._channel.record_received_reliable(header.seq):
                return
        elif header.flags & PacketFlags.SEQUENCED:
            if not self._channel.accept_sequenced(header.ptype, header.seq):
                return

        if header.ptype == PacketType.ACK:
            return
        if header.ptype == PacketType.CONNECT_DENY:
            reason = "connection denied"
            try:
                reason = str(json.loads(payload.decode("utf-8")).get("reason", reason))
            except (ValueError, UnicodeDecodeError):
                pass
            self._enter_disconnected(reason)
            return
        if header.ptype == PacketType.CONNECT_ACC:
            if self.state == ConnectionState.CONNECTING:
                try:
                    obj = json.loads(payload.decode("utf-8"))
                    self.client_id = int(obj["client_id"])
                    self.server_tick = int(obj.get("tick", 0))
                except (ValueError, KeyError, UnicodeDecodeError):
                    return
                self.state = ConnectionState.CONNECTED
                self._channel.pending.clear()
                if self.on_connected is not None:
                    self.on_connected(self.client_id)
            return
        if header.ptype == PacketType.DISCONNECT:
            reason = "host disconnected"
            try:
                reason = str(json.loads(payload.decode("utf-8")).get("reason", reason))
            except (ValueError, UnicodeDecodeError):
                pass
            self._enter_disconnected(reason)
            return
        if header.ptype == PacketType.PING:
            self._send_unreliable(PacketType.PONG, payload, sequenced=False, now=now)
            return
        if header.ptype == PacketType.PONG:
            if len(payload) >= _PING_STRUCT.size:
                (sent_at,) = _PING_STRUCT.unpack_from(payload, 0)
                sample = max(0.0, now - sent_at)
                self.rtt = sample if self.rtt == 0.0 else (self.rtt * 0.8 + sample * 0.2)
            return
        if header.ptype == PacketType.SNAPSHOT:
            try:
                snap = Snapshot.decode(payload)
            except ValueError:
                return
            self.server_tick = snap.tick
            self.latest_snapshot = snap
            if snap.last_acked_input_seq > 0 and self._unacked_inputs:
                acked = snap.last_acked_input_seq
                self._unacked_inputs = [c for c in self._unacked_inputs if c.seq > acked]
            self._snapshots.append(snap)
            if self.on_snapshot is not None:
                self.on_snapshot(snap)
            return
        if header.ptype == PacketType.SPAWN:
            try:
                msg = SpawnMessage.decode(payload)
            except (ValueError, KeyError, UnicodeDecodeError):
                return
            self._spawns.append(msg)
            if self.on_spawn is not None:
                self.on_spawn(msg)
            return
        if header.ptype == PacketType.DESPAWN:
            try:
                msg = DespawnMessage.decode(payload)
            except (ValueError, KeyError, UnicodeDecodeError):
                return
            self._despawns.append(msg)
            if self.on_despawn is not None:
                self.on_despawn(msg)
            return
        if header.ptype == PacketType.EVENT:
            try:
                evt = NetworkEvent.decode(
                    payload, reliable=bool(header.flags & PacketFlags.RELIABLE)
                )
            except (ValueError, KeyError, UnicodeDecodeError):
                return
            self._events.append(evt)
            if self.on_event is not None:
                self.on_event(evt)

    def _enter_disconnected(self, reason: str) -> None:
        self.state = ConnectionState.DISCONNECTED
        self.disconnect_reason = reason
        self.transport.close()
        if self.on_disconnected is not None:
            self.on_disconnected(reason)
