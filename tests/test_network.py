"""Localhost unit and integration tests for engine.network (no display required)."""
from __future__ import annotations

import math
import random
import time

import pytest
from engine.gameobject import GameObject
from engine.network import (
    ConnectionState,
    DespawnMessage,
    EntityState,
    InputButtons,
    InputCommand,
    LanDiscoveryBroadcaster,
    LanDiscoveryClient,
    NetworkClient,
    NetworkEvent,
    NetworkHost,
    NetworkIdentity,
    NetworkManager,
    NetworkTransform,
    PacketFlags,
    PacketType,
    PredictionBuffer,
    Snapshot,
    SnapshotInterpolator,
    SpawnMessage,
    UdpTransport,
    decode_packet,
    encode_packet,
    lerp_angle,
    seq_diff,
    seq_greater,
)


def _pump(host: NetworkHost, clients, steps: int = 30, dt: float = 0.01, sleep: float = 0.002):
    for _ in range(steps):
        host.poll(dt)
        for c in clients:
            c.poll(dt)
        if sleep > 0:
            time.sleep(sleep)


# ---------------------------------------------------------------------------
# Protocol & message serialization
# ---------------------------------------------------------------------------


def test_protocol_header_roundtrip_and_invalid_rejection():
    raw = encode_packet(
        PacketType.INPUT,
        b"hello",
        flags=PacketFlags.RELIABLE | PacketFlags.SEQUENCED,
        client_id=7,
        seq=1234,
        ack=1200,
        ack_bits=0xA55A,
    )
    decoded = decode_packet(raw)
    assert decoded is not None
    hdr, payload = decoded
    assert hdr.ptype == PacketType.INPUT
    assert hdr.flags == (PacketFlags.RELIABLE | PacketFlags.SEQUENCED)
    assert hdr.client_id == 7
    assert hdr.seq == 1234
    assert hdr.ack == 1200
    assert hdr.ack_bits == 0xA55A
    assert payload == b"hello"

    # Invalid magic, version, or truncated datagram
    assert decode_packet(b"SHORT") is None
    assert decode_packet(b"BAD!" + raw[4:]) is None
    assert decode_packet(raw[:4] + bytes([99]) + raw[5:]) is None


def test_sequence_wraparound():
    assert seq_greater(2, 1)
    assert not seq_greater(1, 2)
    assert seq_greater(0, 65535)
    assert seq_greater(5, 65530)
    assert not seq_greater(65530, 5)
    assert seq_diff(0, 65535) == 1
    assert seq_diff(65535, 0) == -1


def test_message_roundtrips():
    cmd = InputCommand(
        seq=42,
        tick=100,
        move_x=-0.5,
        move_z=1.0,
        yaw=1.25,
        pitch=-0.35,
        buttons=int(InputButtons.JUMP | InputButtons.FIRE),
        weapon_slot=2,
        dt=1.0 / 60.0,
    )
    cmd2 = InputCommand.decode(cmd.encode())
    assert cmd2.seq == 42
    assert cmd2.tick == 100
    assert math.isclose(cmd2.move_x, -0.5, abs_tol=1e-5)
    assert math.isclose(cmd2.move_z, 1.0, abs_tol=1e-5)
    assert math.isclose(cmd2.yaw, 1.25, abs_tol=1e-5)
    assert math.isclose(cmd2.pitch, -0.35, abs_tol=1e-5)
    assert cmd2.buttons == int(InputButtons.JUMP | InputButtons.FIRE)
    assert cmd2.weapon_slot == 2

    snap = Snapshot(
        tick=555,
        last_acked_input_seq=42,
        server_time=12.345,
        entities=[
            EntityState(
                net_id=1,
                position=(1.5, 2.0, -3.5),
                rotation=(0.1, 1.5, 0.0),
                velocity=(4.0, 0.0, -2.0),
                health=85.5,
                flags=3,
            ),
            EntityState(net_id=2, position=(-4.0, 1.2, 6.0), health=100.0, flags=1),
        ],
    )
    snap2 = Snapshot.decode(snap.encode())
    assert snap2.tick == 555
    assert snap2.last_acked_input_seq == 42
    assert math.isclose(snap2.server_time, 12.345, abs_tol=1e-6)
    assert len(snap2.entities) == 2
    assert snap2.entities[0].net_id == 1
    assert math.isclose(snap2.entities[0].position[0], 1.5, abs_tol=1e-5)
    assert math.isclose(snap2.entities[0].health, 85.5, abs_tol=1e-4)
    assert snap2.entities[1].net_id == 2

    sp = SpawnMessage(
        net_id=9,
        owner_id=2,
        prefab="player",
        position=(1.0, 2.0, 3.0),
        rotation=(0.0, 90.0, 0.0),
        metadata={"name": "Alice"},
    )
    assert SpawnMessage.decode(sp.encode()) == sp

    dp = DespawnMessage(net_id=9, reason="left")
    assert DespawnMessage.decode(dp.encode()) == dp

    ev = NetworkEvent(name="shot", sender_id=1, target_id=0, payload={"dmg": 25}, reliable=True)
    assert NetworkEvent.decode(ev.encode(), reliable=True) == ev


# ---------------------------------------------------------------------------
# Handshake, server full, disconnect, timeouts
# ---------------------------------------------------------------------------


def test_handshake_client_ids_and_clean_disconnect():
    host = NetworkHost()
    host.start("127.0.0.1", 0, max_clients=2)
    c1 = NetworkClient()
    c2 = NetworkClient()
    c3 = NetworkClient()
    try:
        c1.connect("127.0.0.1", host.port, player_name="Alice")
        c2.connect("127.0.0.1", host.port, player_name="Bob")
        _pump(host, [c1, c2], steps=20)

        assert c1.is_connected and c1.client_id == 1
        assert c2.is_connected and c2.client_id == 2
        assert len(host.peers) == 2

        # Third client should be denied (max_clients=2)
        c3.connect("127.0.0.1", host.port, player_name="Charlie")
        _pump(host, [c1, c2, c3], steps=20)
        assert c3.state == ConnectionState.DISCONNECTED
        assert "full" in c3.disconnect_reason.lower()

        # Clean disconnect
        c1.disconnect("bye")
        _pump(host, [c2], steps=15)
        assert 1 not in host.peers
        assert len(host.peers) == 1
    finally:
        c1.disconnect()
        c2.disconnect()
        c3.disconnect()
        host.stop()


def test_timeouts_host_and_client():
    fake_now = [100.0]

    def clock() -> float:
        return fake_now[0]

    host = NetworkHost(clock=clock)
    host.start("127.0.0.1", 0, timeout=1.0, heartbeat_interval=0.4)
    client = NetworkClient(clock=clock)
    disconnected_host = []
    disconnected_client = []
    host.on_client_disconnected = lambda peer, reason: disconnected_host.append((peer.client_id, reason))
    client.on_disconnected = lambda reason: disconnected_client.append(reason)

    try:
        client.connect("127.0.0.1", host.port, player_name="TimeoutTest", timeout=1.0, heartbeat_interval=0.4)
        for _ in range(15):
            host.poll(0.01)
            client.poll(0.01)
            time.sleep(0.002)
        assert client.is_connected
        assert len(host.peers) == 1

        # Advance clock past timeout while neither side polls packets from the other
        fake_now[0] += 1.5
        host.poll(0.01)
        assert len(host.peers) == 0
        assert disconnected_host == [(1, "timeout")]

        client.poll(0.01)
        assert client.state == ConnectionState.DISCONNECTED
        assert "timeout" in disconnected_client
    finally:
        client.disconnect()
        host.stop()


# ---------------------------------------------------------------------------
# Reliable delivery under simulated packet loss & sequenced filtering
# ---------------------------------------------------------------------------


def test_reliable_delivery_and_resend_under_simulated_loss():
    rng_h = random.Random(12345)
    rng_c = random.Random(67890)
    host = NetworkHost(transport=UdpTransport(simulated_loss=0.4, rng=rng_h))
    host.start("127.0.0.1", 0, resend_interval=0.02, timeout=5.0)
    client = NetworkClient(transport=UdpTransport(simulated_loss=0.4, rng=rng_c))

    received_client_events = []
    received_host_events = []
    client.on_event = lambda e: received_client_events.append(e.payload["idx"])
    host.on_event = lambda e: received_host_events.append(e.payload["idx"])

    try:
        client.connect("127.0.0.1", host.port, player_name="Lossy", resend_interval=0.02, timeout=5.0)
        deadline = time.monotonic() + 3.0
        while not client.is_connected and time.monotonic() < deadline:
            host.poll(0.01)
            client.poll(0.01)
            time.sleep(0.005)
        assert client.is_connected

        # Send 15 reliable events in both directions under 40% loss
        for i in range(15):
            host.send_event("ping_evt", {"idx": i}, reliable=True)
            client.send_event("pong_evt", {"idx": i}, reliable=True)

        deadline = time.monotonic() + 4.0
        while (len(received_client_events) < 15 or len(received_host_events) < 15) and (
            time.monotonic() < deadline
        ):
            host.poll(0.01)
            client.poll(0.01)
            time.sleep(0.005)

        # Every event must arrive exactly once (no drops, no duplicates!)
        assert sorted(received_client_events) == list(range(15))
        assert sorted(received_host_events) == list(range(15))
        assert (host.transport.reliable_resends + client.transport.reliable_resends) > 0
        assert (host.transport.packets_dropped_sim + client.transport.packets_dropped_sim) > 0
    finally:
        client.disconnect()
        host.stop()


def test_unreliable_sequenced_drops_stale_packets():
    from engine.network import ReliabilityChannel

    ch = ReliabilityChannel()
    assert ch.accept_sequenced(PacketType.SNAPSHOT, 10) is True
    assert ch.accept_sequenced(PacketType.SNAPSHOT, 9) is False  # stale
    assert ch.accept_sequenced(PacketType.SNAPSHOT, 10) is False  # duplicate
    assert ch.accept_sequenced(PacketType.SNAPSHOT, 11) is True
    # Wraparound
    assert ch.accept_sequenced(PacketType.SNAPSHOT, 65535) is False
    ch2 = ReliabilityChannel()
    assert ch2.accept_sequenced(PacketType.SNAPSHOT, 65534) is True
    assert ch2.accept_sequenced(PacketType.SNAPSHOT, 1) is True
    assert ch2.accept_sequenced(PacketType.SNAPSHOT, 65535) is False


# ---------------------------------------------------------------------------
# Interpolation & prediction/reconciliation
# ---------------------------------------------------------------------------


def test_snapshot_interpolator_position_and_angle_wrapping():
    interp = SnapshotInterpolator(interpolation_delay=0.05, max_extrapolation=0.1)
    s0 = EntityState(
        net_id=1,
        position=(0.0, 1.0, 0.0),
        rotation=(0.0, math.radians(170.0), 0.0),
        velocity=(10.0, 0.0, 0.0),
        health=100.0,
    )
    s1 = EntityState(
        net_id=1,
        position=(10.0, 1.0, 0.0),
        rotation=(0.0, math.radians(-170.0), 0.0),
        velocity=(10.0, 0.0, 0.0),
        health=50.0,
    )
    interp.push(1.0, s0)
    interp.push(2.0, s1)

    # render_time = 1.55 -> target = 1.50 (exact midpoint)
    mid = interp.sample(1.55)
    assert mid is not None
    assert math.isclose(mid.position[0], 5.0, abs_tol=1e-5)
    assert math.isclose(mid.health, 75.0, abs_tol=1e-5)
    # Shortest path between +170 deg and -170 deg passes through +/-180 deg, NOT 0 deg!
    assert math.isclose(abs(mid.rotation[1]), math.pi, abs_tol=1e-4)
    assert math.isclose(abs(lerp_angle(math.radians(170), math.radians(-170), 0.5)), math.pi, abs_tol=1e-4)

    # Gentle extrapolation past newest sample (target = 2.05 -> dt = 0.05)
    ext = interp.sample(2.10)
    assert ext is not None
    assert math.isclose(ext.position[0], 10.5, abs_tol=1e-5)

    # Clamped at max_extrapolation (0.1s -> x = 11.0)
    ext_clamped = interp.sample(5.0)
    assert ext_clamped is not None
    assert math.isclose(ext_clamped.position[0], 11.0, abs_tol=1e-5)


def test_prediction_buffer_reconciliation():
    buf = PredictionBuffer()
    for seq in range(1, 6):
        buf.record(InputCommand(seq=seq, move_z=1.0), (0.0, 1.0, float(seq)))

    # Small error below smooth_threshold -> no correction, prunes seq <= 2
    pos, err, action = buf.reconcile(2, (0.0, 1.0, 2.02), (0.0, 1.0, 5.0))
    assert action == "none"
    assert buf.pending_count == 3
    assert pos == (0.0, 1.0, 5.0)

    # Moderate error -> smooth blend
    pos, err, action = buf.reconcile(3, (0.0, 1.0, 3.4), (0.0, 1.0, 5.0), smooth_factor=0.5)
    assert action == "smooth"
    assert math.isclose(pos[2], 5.2, abs_tol=1e-5)

    # Huge error -> snap directly to authoritative position
    pos, err, action = buf.reconcile(5, (10.0, 1.0, 10.0), (0.0, 1.0, 5.2), snap_threshold=1.5)
    assert action == "snap"
    assert pos == (10.0, 1.0, 10.0)
    assert buf.pending_count == 0


# ---------------------------------------------------------------------------
# NetworkManager + NetworkIdentity + NetworkTransform replication
# ---------------------------------------------------------------------------


def test_network_manager_spawn_sync_and_replication():
    host_mgr = NetworkManager()
    client_mgr = NetworkManager()
    _, port = host_mgr.start_host("127.0.0.1", 0, snapshot_rate=60, enable_discovery=False)

    host_player = GameObject("HostPlayer")
    host_player.transform.position = (1.0, 1.2, 2.0)
    host_nid = host_mgr.register_object(host_player, owner_id=0, is_local_player=True, prefab="player")

    spawned_on_client = {}

    def on_spawn(msg: SpawnMessage):
        go = GameObject(f"Net_{msg.net_id}")
        go.transform.position = msg.position
        spawned_on_client[msg.net_id] = go
        return go

    client_mgr.on_remote_spawn = on_spawn

    try:
        client_mgr.start_client("127.0.0.1", port, player_name="Tester")
        # Pump until connected and initial spawn arrives
        for _ in range(40):
            host_mgr.step(0.02)
            client_mgr.step(0.02)
            time.sleep(0.002)

        assert client_mgr.client is not None and client_mgr.client.is_connected
        assert host_nid in spawned_on_client

        # Move host player and pump snapshots
        host_player.transform.position = (6.0, 1.2, -3.0)
        for _ in range(30):
            host_mgr.step(0.02)
            client_mgr.step(0.02)
            time.sleep(0.005)

        remote_go = spawned_on_client[host_nid]
        nt = remote_go.get_component(NetworkTransform)
        assert nt is not None
        assert nt.last_state is not None
        assert math.isclose(nt.last_state.position[0], 6.0, abs_tol=1e-4)
        assert math.isclose(nt.last_state.position[2], -3.0, abs_tol=1e-4)
    finally:
        client_mgr.stop()
        host_mgr.stop()


# ---------------------------------------------------------------------------
# LAN discovery over localhost
# ---------------------------------------------------------------------------


def test_lan_discovery_localhost():
    broadcaster = LanDiscoveryBroadcaster(
        game_port=7799,
        name="Test LAN Arena",
        players=2,
        max_players=8,
        map_name="Outpost",
        discovery_port=0,
    )
    disc_port = broadcaster.start("127.0.0.1")
    client = LanDiscoveryClient(discovery_port=disc_port)
    try:
        client.send_probe(discovery_port=disc_port, include_localhost=True)
        found = []
        for _ in range(25):
            broadcaster.poll()
            found = client.poll()
            if found:
                break
            time.sleep(0.005)
        assert len(found) >= 1
        h = found[0]
        assert h.name == "Test LAN Arena"
        assert h.port == 7799
        assert h.players == 2
        assert h.max_players == 8
        assert h.map_name == "Outpost"
    finally:
        client.close()
        broadcaster.stop()
