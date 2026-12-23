"""Wire protocol constants, packet types, and header encoding for PyEngine LAN networking."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Optional, Tuple

PROTOCOL_MAGIC = b"PYEN"
PROTOCOL_VERSION = 1
DEFAULT_PORT = 7777
DEFAULT_DISCOVERY_PORT = 7778
MAX_PACKET_SIZE = 1400

# Header layout (16 bytes, network byte order):
#   magic(4s) | version(B) | ptype(B) | flags(B) | reserved(B) |
#   client_id(H) | seq(H) | ack(H) | ack_bits(H)
HEADER_STRUCT = struct.Struct("!4sBBBBHHHH")
HEADER_SIZE = HEADER_STRUCT.size  # 16 bytes
SEQ_MODULO = 65536
SEQ_HALF = 32768


class PacketType(IntEnum):
    CONNECT_REQ = 1
    CONNECT_ACC = 2
    CONNECT_DENY = 3
    DISCONNECT = 4
    PING = 5
    PONG = 6
    ACK = 7
    INPUT = 8
    SNAPSHOT = 9
    SPAWN = 10
    DESPAWN = 11
    EVENT = 12


class PacketFlags(IntFlag):
    NONE = 0
    RELIABLE = 1 << 0
    SEQUENCED = 1 << 1


@dataclass(frozen=True)
class PacketHeader:
    version: int
    ptype: PacketType
    flags: PacketFlags
    client_id: int
    seq: int
    ack: int
    ack_bits: int


def seq_greater(a: int, b: int) -> bool:
    """Return True if 16-bit wrapping sequence *a* is newer than *b*."""
    a &= 0xFFFF
    b &= 0xFFFF
    return ((a > b) and (a - b <= SEQ_HALF)) or ((a < b) and (b - a > SEQ_HALF))


def seq_diff(a: int, b: int) -> int:
    """Signed distance (a - b) in 16-bit wrapping sequence space."""
    diff = (a - b) & 0xFFFF
    if diff > SEQ_HALF:
        diff -= SEQ_MODULO
    return diff


def encode_packet(
    ptype: PacketType,
    payload: bytes = b"",
    *,
    flags: PacketFlags = PacketFlags.NONE,
    client_id: int = 0,
    seq: int = 0,
    ack: int = 0,
    ack_bits: int = 0,
) -> bytes:
    """Pack a protocol header and payload into a UDP datagram."""
    header = HEADER_STRUCT.pack(
        PROTOCOL_MAGIC,
        PROTOCOL_VERSION,
        int(ptype),
        int(flags),
        0,
        client_id & 0xFFFF,
        seq & 0xFFFF,
        ack & 0xFFFF,
        ack_bits & 0xFFFF,
    )
    return header + payload


def decode_packet(data: bytes) -> Optional[Tuple[PacketHeader, bytes]]:
    """Decode a UDP datagram into (PacketHeader, payload) or None if invalid."""
    if len(data) < HEADER_SIZE:
        return None
    magic, version, ptype_raw, flags_raw, _res, client_id, seq, ack, ack_bits = (
        HEADER_STRUCT.unpack_from(data, 0)
    )
    if magic != PROTOCOL_MAGIC or version != PROTOCOL_VERSION:
        return None
    try:
        ptype = PacketType(ptype_raw)
    except ValueError:
        return None
    header = PacketHeader(
        version=version,
        ptype=ptype,
        flags=PacketFlags(flags_raw),
        client_id=client_id,
        seq=seq,
        ack=ack,
        ack_bits=ack_bits,
    )
    return header, data[HEADER_SIZE:]
