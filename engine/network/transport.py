"""Non-blocking standard-library UDP transport with reliability and sequencing.

Designed to be polled once per frame from the game loop with zero background
threads, so it stays completely safe with engine.gc_control.
"""
from __future__ import annotations

import errno
import random
import socket
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .protocol import (
    MAX_PACKET_SIZE,
    PacketFlags,
    PacketHeader,
    PacketType,
    decode_packet,
    encode_packet,
    seq_diff,
    seq_greater,
)

Address = Tuple[str, int]


@dataclass
class PendingReliable:
    seq: int
    ptype: PacketType
    payload: bytes
    first_sent: float
    last_sent: float
    retries: int = 0


class ReliabilityChannel:
    """Per-peer reliable delivery (ACK + bitfield + resend) and sequenced filtering."""

    def __init__(self) -> None:
        self.next_reliable_seq: int = 1
        self.pending: Dict[int, PendingReliable] = {}

        # Remote reliable tracking for deduplication and ACK generation
        self.has_remote_reliable: bool = False
        self.remote_reliable_seq: int = 0
        self.received_reliable: Set[int] = set()
        self.needs_ack: bool = False

        # Unreliable sequenced tracking per PacketType
        self._next_unreliable_seq: Dict[PacketType, int] = {}
        self._last_recv_unreliable: Dict[PacketType, int] = {}

    def alloc_reliable_seq(self) -> int:
        seq = self.next_reliable_seq
        self.next_reliable_seq = (seq + 1) & 0xFFFF
        if self.next_reliable_seq == 0:
            self.next_reliable_seq = 1
        return seq

    def alloc_unreliable_seq(self, ptype: PacketType) -> int:
        seq = self._next_unreliable_seq.get(ptype, 1)
        nxt = (seq + 1) & 0xFFFF
        if nxt == 0:
            nxt = 1
        self._next_unreliable_seq[ptype] = nxt
        return seq

    def accept_sequenced(self, ptype: PacketType, seq: int) -> bool:
        """Return True if an unreliable sequenced packet is newer than the last seen."""
        prev = self._last_recv_unreliable.get(ptype)
        if prev is None or seq_greater(seq, prev):
            self._last_recv_unreliable[ptype] = seq & 0xFFFF
            return True
        return False

    def track_outgoing_reliable(
        self, seq: int, ptype: PacketType, payload: bytes, now: float
    ) -> None:
        self.pending[seq] = PendingReliable(
            seq=seq,
            ptype=ptype,
            payload=payload,
            first_sent=now,
            last_sent=now,
            retries=0,
        )

    def record_received_reliable(self, seq: int) -> bool:
        """Record an incoming reliable sequence number.

        Returns True if this packet is new, or False if it is a duplicate.
        """
        seq &= 0xFFFF
        self.needs_ack = True
        if not self.has_remote_reliable:
            self.has_remote_reliable = True
            self.remote_reliable_seq = seq
            self.received_reliable.add(seq)
            return True

        if seq in self.received_reliable:
            return False

        diff = seq_diff(seq, self.remote_reliable_seq)
        if diff > 0:
            self.remote_reliable_seq = seq
            self.received_reliable.add(seq)
            # Prune old entries beyond a 64-packet window
            self.received_reliable = {
                s for s in self.received_reliable if seq_diff(self.remote_reliable_seq, s) <= 64
            }
            return True

        # Out-of-order older packet within window
        if -64 <= diff < 0:
            self.received_reliable.add(seq)
            return True

        # Too old: treat as duplicate
        return False

    def current_ack_fields(self) -> Tuple[int, int]:
        """Return (ack, ack_bits) summarizing received reliable packets."""
        if not self.has_remote_reliable:
            return 0, 0
        ack = self.remote_reliable_seq
        bits = 0
        for offset in range(1, 17):
            candidate = (ack - offset) & 0xFFFF
            if candidate in self.received_reliable:
                bits |= 1 << (offset - 1)
        return ack, bits

    def process_ack(self, ack: int, ack_bits: int, now: float) -> Optional[float]:
        """Remove acknowledged pending packets and return an RTT sample if available."""
        if ack == 0 and ack_bits == 0:
            return None
        acked_seqs = [ack & 0xFFFF]
        for offset in range(1, 17):
            if ack_bits & (1 << (offset - 1)):
                acked_seqs.append((ack - offset) & 0xFFFF)

        rtt_sample: Optional[float] = None
        for s in acked_seqs:
            entry = self.pending.pop(s, None)
            if entry is not None and entry.retries == 0:
                rtt_sample = max(0.0, now - entry.first_sent)
        return rtt_sample

    def due_resends(self, now: float, resend_interval: float) -> List[PendingReliable]:
        due: List[PendingReliable] = []
        for entry in self.pending.values():
            if now - entry.last_sent >= resend_interval:
                due.append(entry)
        return due


class UdpTransport:
    """Thin non-blocking UDP socket wrapper with optional loss/latency simulation."""

    def __init__(
        self,
        *,
        simulated_loss: float = 0.0,
        simulated_latency: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> None:
        self._sock: Optional[socket.socket] = None
        self.simulated_loss: float = max(0.0, min(1.0, float(simulated_loss)))
        self.simulated_latency: float = max(0.0, float(simulated_latency))
        self._rng = rng or random.Random()
        self._delayed: List[Tuple[float, Address, bytes]] = []

        # Diagnostics
        self.packets_sent: int = 0
        self.packets_received: int = 0
        self.bytes_sent: int = 0
        self.bytes_received: int = 0
        self.packets_dropped_sim: int = 0
        self.reliable_resends: int = 0

    def bind(self, host: str = "0.0.0.0", port: int = 0) -> Address:
        self.close()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setblocking(False)
        sock.bind((host, int(port)))
        self._sock = sock
        return self.local_address

    @property
    def is_open(self) -> bool:
        return self._sock is not None

    @property
    def local_address(self) -> Address:
        if self._sock is None:
            return ("", 0)
        addr = self._sock.getsockname()
        return (str(addr[0]), int(addr[1]))

    @property
    def local_port(self) -> int:
        return self.local_address[1]

    def send_raw(self, addr: Address, data: bytes, now: Optional[float] = None) -> bool:
        """Send *data* to *addr*. Returns False if dropped by simulated loss or closed."""
        if self._sock is None:
            return False
        if self.simulated_loss > 0.0 and self._rng.random() < self.simulated_loss:
            self.packets_dropped_sim += 1
            return False
        if self.simulated_latency > 0.0:
            t = time.monotonic() if now is None else now
            self._delayed.append((t + self.simulated_latency, addr, data))
            return True
        return self._send_now(addr, data)

    def _send_now(self, addr: Address, data: bytes) -> bool:
        if self._sock is None:
            return False
        try:
            sent = self._sock.sendto(data, addr)
            self.packets_sent += 1
            self.bytes_sent += sent
            return True
        except (BlockingIOError, OSError):
            return False

    def flush_delayed(self, now: Optional[float] = None) -> None:
        if not self._delayed:
            return
        t = time.monotonic() if now is None else now
        remaining: List[Tuple[float, Address, bytes]] = []
        for deliver_at, addr, data in self._delayed:
            if deliver_at <= t:
                self._send_now(addr, data)
            else:
                remaining.append((deliver_at, addr, data))
        self._delayed = remaining

    def send_packet(
        self,
        addr: Address,
        ptype: PacketType,
        payload: bytes = b"",
        *,
        flags: PacketFlags = PacketFlags.NONE,
        client_id: int = 0,
        seq: int = 0,
        ack: int = 0,
        ack_bits: int = 0,
        now: Optional[float] = None,
    ) -> bool:
        raw = encode_packet(
            ptype,
            payload,
            flags=flags,
            client_id=client_id,
            seq=seq,
            ack=ack,
            ack_bits=ack_bits,
        )
        return self.send_raw(addr, raw, now=now)

    def recv_all(self, max_packets: int = 256) -> List[Tuple[Address, PacketHeader, bytes]]:
        """Drain up to *max_packets* valid datagrams without blocking."""
        if self._sock is None:
            return []
        results: List[Tuple[Address, PacketHeader, bytes]] = []
        for _ in range(max_packets):
            try:
                data, addr = self._sock.recvfrom(MAX_PACKET_SIZE + 512)
            except BlockingIOError:
                break
            except ConnectionResetError:
                # Windows raises WSAECONNRESET on UDP ICMP port-unreachable; ignore.
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                break
            self.packets_received += 1
            self.bytes_received += len(data)
            decoded = decode_packet(data)
            if decoded is not None:
                header, payload = decoded
                results.append(((str(addr[0]), int(addr[1])), header, payload))
        return results

    def close(self) -> None:
        self._delayed.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> UdpTransport:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
