"""Local (LAN) multiplayer networking for PyEngine.

Built entirely on the Python standard library (non-blocking UDP sockets polled
from the game loop, with no background threads required).

Quick start::

    # Host (listen server)
    host = NetworkHost()
    host.start(port=7777, enable_discovery=True)

    # Client
    client = NetworkClient()
    client.connect("192.168.1.10", 7777, player_name="Alice")

See examples/example_lan_shooter.py for a full first-person LAN shooter.
"""
from .components import (
    ENTITY_FLAG_ALIVE,
    ENTITY_FLAG_CROUCHED,
    NetworkIdentity,
    NetworkTransform,
)
from .discovery import (
    DiscoveredHost,
    LanDiscoveryBroadcaster,
    LanDiscoveryClient,
)
from .interpolation import (
    PredictionBuffer,
    SnapshotInterpolator,
    lerp_angle,
)
from .manager import NetworkManager
from .messages import (
    DespawnMessage,
    EntityState,
    InputButtons,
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
    MAX_PACKET_SIZE,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    PacketFlags,
    PacketHeader,
    PacketType,
    decode_packet,
    encode_packet,
    seq_diff,
    seq_greater,
)
from .session import (
    ConnectionState,
    NetworkClient,
    NetworkHost,
    PeerInfo,
)
from .transport import (
    PendingReliable,
    ReliabilityChannel,
    UdpTransport,
)

__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_DISCOVERY_PORT",
    "MAX_PACKET_SIZE",
    "PROTOCOL_MAGIC",
    "PROTOCOL_VERSION",
    "PacketType",
    "PacketFlags",
    "PacketHeader",
    "encode_packet",
    "decode_packet",
    "seq_greater",
    "seq_diff",
    "InputButtons",
    "InputCommand",
    "encode_input_batch",
    "decode_input_batch",
    "EntityState",
    "Snapshot",
    "SpawnMessage",
    "DespawnMessage",
    "NetworkEvent",
    "PendingReliable",
    "ReliabilityChannel",
    "UdpTransport",
    "ConnectionState",
    "PeerInfo",
    "NetworkHost",
    "NetworkClient",
    "lerp_angle",
    "SnapshotInterpolator",
    "PredictionBuffer",
    "ENTITY_FLAG_ALIVE",
    "ENTITY_FLAG_CROUCHED",
    "NetworkIdentity",
    "NetworkTransform",
    "DiscoveredHost",
    "LanDiscoveryBroadcaster",
    "LanDiscoveryClient",
    "NetworkManager",
]
