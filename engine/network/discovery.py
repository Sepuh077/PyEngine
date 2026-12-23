"""Zero-configuration UDP broadcast LAN discovery for PyEngine hosts."""
from __future__ import annotations

import errno
import json
import socket
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .protocol import DEFAULT_DISCOVERY_PORT, DEFAULT_PORT, PROTOCOL_VERSION

DISCOVERY_PROBE = b"PYEN_DISCOVER_V1"
DISCOVERY_REPLY_PREFIX = b"PYEN_HOST_V1:"


@dataclass
class DiscoveredHost:
    name: str
    host: str
    port: int
    players: int = 1
    max_players: int = 8
    map_name: str = "Arena"
    version: int = PROTOCOL_VERSION
    last_seen: float = 0.0


class LanDiscoveryBroadcaster:
    """Host-side responder that answers LAN UDP discovery probes without blocking."""

    def __init__(
        self,
        *,
        game_port: int = DEFAULT_PORT,
        name: str = "PyEngine LAN",
        players: int = 1,
        max_players: int = 8,
        map_name: str = "Arena",
        discovery_port: int = DEFAULT_DISCOVERY_PORT,
    ) -> None:
        self.game_port = int(game_port)
        self.name = str(name)
        self.players = int(players)
        self.max_players = int(max_players)
        self.map_name = str(map_name)
        self.discovery_port = int(discovery_port)
        self._sock: Optional[socket.socket] = None

    def start(self, bind_host: str = "") -> int:
        self.stop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.setblocking(False)
        sock.bind((bind_host, self.discovery_port))
        self._sock = sock
        return int(sock.getsockname()[1])

    @property
    def is_running(self) -> bool:
        return self._sock is not None

    @property
    def bound_port(self) -> int:
        if self._sock is None:
            return 0
        return int(self._sock.getsockname()[1])

    def update_info(
        self,
        *,
        name: Optional[str] = None,
        players: Optional[int] = None,
        max_players: Optional[int] = None,
        map_name: Optional[str] = None,
        game_port: Optional[int] = None,
    ) -> None:
        if name is not None:
            self.name = str(name)
        if players is not None:
            self.players = int(players)
        if max_players is not None:
            self.max_players = int(max_players)
        if map_name is not None:
            self.map_name = str(map_name)
        if game_port is not None:
            self.game_port = int(game_port)

    def _build_reply(self) -> bytes:
        payload = json.dumps(
            {
                "name": self.name,
                "port": self.game_port,
                "players": self.players,
                "max_players": self.max_players,
                "map": self.map_name,
                "version": PROTOCOL_VERSION,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return DISCOVERY_REPLY_PREFIX + payload

    def poll(self) -> int:
        """Process pending discovery probes and reply directly to each sender."""
        if self._sock is None:
            return 0
        replied = 0
        for _ in range(32):
            try:
                data, addr = self._sock.recvfrom(512)
            except BlockingIOError:
                break
            except ConnectionResetError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                break
            if data.strip() == DISCOVERY_PROBE:
                try:
                    self._sock.sendto(self._build_reply(), addr)
                    replied += 1
                except OSError:
                    pass
        return replied

    def stop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class LanDiscoveryClient:
    """Client-side scanner that discovers PyEngine LAN hosts via UDP broadcast."""

    def __init__(self, discovery_port: int = DEFAULT_DISCOVERY_PORT) -> None:
        self.discovery_port = int(discovery_port)
        self._sock: Optional[socket.socket] = None
        self._hosts: Dict[Tuple[str, int], DiscoveredHost] = {}

    def open(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setblocking(False)
        sock.bind(("", 0))
        self._sock = sock

    def send_probe(
        self,
        *,
        discovery_port: Optional[int] = None,
        include_localhost: bool = True,
    ) -> None:
        self.open()
        assert self._sock is not None
        port = self.discovery_port if discovery_port is None else int(discovery_port)
        targets = ["255.255.255.255"]
        if include_localhost:
            targets.append("127.0.0.1")
        for target in targets:
            try:
                self._sock.sendto(DISCOVERY_PROBE, (target, port))
            except OSError:
                pass

    def poll(self) -> List[DiscoveredHost]:
        """Collect any replies received so far without blocking."""
        if self._sock is None:
            return []
        now = time.monotonic()
        for _ in range(64):
            try:
                data, addr = self._sock.recvfrom(1024)
            except BlockingIOError:
                break
            except ConnectionResetError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                break
            if not data.startswith(DISCOVERY_REPLY_PREFIX):
                continue
            try:
                obj = json.loads(data[len(DISCOVERY_REPLY_PREFIX) :].decode("utf-8"))
                host_ip = str(addr[0])
                game_port = int(obj.get("port", DEFAULT_PORT))
                entry = DiscoveredHost(
                    name=str(obj.get("name", "PyEngine LAN")),
                    host=host_ip,
                    port=game_port,
                    players=int(obj.get("players", 1)),
                    max_players=int(obj.get("max_players", 8)),
                    map_name=str(obj.get("map", "Arena")),
                    version=int(obj.get("version", PROTOCOL_VERSION)),
                    last_seen=now,
                )
                self._hosts[(host_ip, game_port)] = entry
            except (ValueError, KeyError, TypeError):
                continue
        return list(self._hosts.values())

    def discover(
        self,
        timeout: float = 0.5,
        *,
        discovery_port: Optional[int] = None,
        include_localhost: bool = True,
    ) -> List[DiscoveredHost]:
        """Convenience blocking scan for CLI tools (e.g. --discover)."""
        self._hosts.clear()
        self.send_probe(discovery_port=discovery_port, include_localhost=include_localhost)
        deadline = time.monotonic() + max(0.05, float(timeout))
        while time.monotonic() < deadline:
            self.poll()
            time.sleep(0.02)
        return self.poll()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> LanDiscoveryClient:
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
