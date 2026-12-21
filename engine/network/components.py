"""ECS components for networked objects: NetworkIdentity and NetworkTransform."""
from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

from engine.component import Component, InspectorField, Script
from engine.component_registry import register_component

from .interpolation import PredictionBuffer, SnapshotInterpolator
from .messages import EntityState, InputCommand

ENTITY_FLAG_ALIVE = 1 << 0
ENTITY_FLAG_CROUCHED = 1 << 1


def _vec3_tuple(v) -> Tuple[float, float, float]:
    if hasattr(v, "x"):
        return (float(v.x), float(v.y), float(getattr(v, "z", 0.0)))
    return (float(v[0]), float(v[1]), float(v[2]))


def _get_d3_component(go, module_path: str, class_name: str):
    """Look up an optional 3D component without importing engine.d3 at module load."""
    for comp in getattr(go, "_components", ()):
        if type(comp).__name__ == class_name:
            return comp
    try:
        mod = __import__(module_path, fromlist=[class_name])
        cls = getattr(mod, class_name, None)
        if cls is not None:
            return go.get_component(cls)
    except Exception:
        return None
    return None


@register_component
class NetworkIdentity(Component):
    """Identifies a GameObject across host and clients."""

    net_id = InspectorField(int, default=0)
    owner_id = InspectorField(int, default=0)
    is_local_player = InspectorField(bool, default=False)
    prefab = InspectorField(str, default="")

    def __init__(
        self,
        net_id: int = 0,
        owner_id: int = 0,
        is_local_player: bool = False,
        prefab: str = "",
    ) -> None:
        super().__init__()
        self.net_id = int(net_id)
        self.owner_id = int(owner_id)
        self.is_local_player = bool(is_local_player)
        self.prefab = str(prefab)


@register_component
class NetworkTransform(Script):
    """Captures authoritative state on the host and smooths/reconciles it on clients."""

    interpolation_delay = InspectorField(float, default=0.08, min_value=0.0, max_value=0.5)
    smooth_threshold = InspectorField(float, default=0.08, min_value=0.0, max_value=2.0)
    snap_threshold = InspectorField(float, default=1.5, min_value=0.1, max_value=20.0)
    smooth_factor = InspectorField(float, default=0.25, min_value=0.05, max_value=1.0)

    def __init__(
        self,
        *,
        is_authoritative: bool = False,
        is_local_player: bool = False,
        interpolation_delay: float = 0.08,
    ) -> None:
        super().__init__()
        self.is_authoritative: bool = bool(is_authoritative)
        self.is_local_player: bool = bool(is_local_player)
        self.interpolation_delay = float(interpolation_delay)
        self.interpolator = SnapshotInterpolator(interpolation_delay=self.interpolation_delay)
        self.prediction = PredictionBuffer()
        self.last_state: Optional[EntityState] = None
        self.remote_yaw: float = 0.0
        self.remote_pitch: float = 0.0
        self.remote_health: float = 100.0
        self.remote_flags: int = ENTITY_FLAG_ALIVE
        self._time_offset: Optional[float] = None
        self._pending_local_inputs: List[InputCommand] = []

    def capture_state(self) -> EntityState:
        """Read current GameObject transform, look angles, velocity, and health."""
        go = self.game_object
        if go is None:
            return EntityState(net_id=0)
        ident = go.get_component(NetworkIdentity)
        nid = ident.net_id if ident is not None else 0
        pos = _vec3_tuple(go.transform.position)

        ctrl = _get_d3_component(go, "engine.d3.physics.character", "CharacterController3D")
        if ctrl is not None:
            rot = (float(ctrl.pitch), float(ctrl.yaw), 0.0)
        else:
            rot = _vec3_tuple(go.transform.rotation)

        rb = _get_d3_component(go, "engine.d3.physics.rigidbody", "Rigidbody3D")
        vel = _vec3_tuple(rb.velocity) if rb is not None else (0.0, 0.0, 0.0)

        hp_comp = _get_d3_component(go, "engine.d3.health", "Health")
        health = float(hp_comp.current) if hp_comp is not None else 100.0
        flags = 0
        if hp_comp is None or hp_comp.is_alive:
            flags |= ENTITY_FLAG_ALIVE
        if ctrl is not None and ctrl.is_crouching:
            flags |= ENTITY_FLAG_CROUCHED

        return EntityState(
            net_id=nid,
            position=pos,
            rotation=rot,
            velocity=vel,
            health=health,
            flags=flags,
        )

    def record_local_input(self, cmd: InputCommand) -> None:
        """Immediately record the current local player position for *cmd*."""
        if self.game_object is None:
            return
        self.prediction.record(cmd, _vec3_tuple(self.game_object.transform.position))

    def queue_local_input(self, cmd: InputCommand) -> None:
        """Queue *cmd* so its predicted position is recorded in late_update after physics."""
        self._pending_local_inputs.append(cmd)

    def late_update(self) -> None:
        if not self._pending_local_inputs or self.game_object is None:
            return
        pos = _vec3_tuple(self.game_object.transform.position)
        for cmd in self._pending_local_inputs:
            self.prediction.record(cmd, pos)
        self._pending_local_inputs.clear()

    def apply_snapshot(
        self,
        server_time: float,
        state: EntityState,
        *,
        acked_input_seq: int = 0,
        local_time: Optional[float] = None,
    ) -> None:
        """Feed an incoming authoritative EntityState from the host."""
        self.last_state = state
        self.remote_health = float(state.health)
        self.remote_flags = int(state.flags)

        if self.is_authoritative:
            return

        go = self.game_object
        if go is None:
            return

        hp_comp = _get_d3_component(go, "engine.d3.health", "Health")
        if hp_comp is not None:
            hp_comp.current = float(state.health)

        if self.is_local_player:
            current_pos = _vec3_tuple(go.transform.position)
            corrected, _err, action = self.prediction.reconcile(
                acked_input_seq,
                state.position,
                current_pos,
                smooth_threshold=float(self.smooth_threshold),
                snap_threshold=float(self.snap_threshold),
                smooth_factor=float(self.smooth_factor),
            )
            if action != "none":
                go.transform.position = corrected
            return

        now = time.monotonic() if local_time is None else float(local_time)
        if self._time_offset is None:
            self._time_offset = now - float(server_time)
        sample_ts = float(server_time) + self._time_offset
        self.interpolator.push(sample_ts, state)

    def update(self) -> None:
        if self.is_authoritative or self.is_local_player or self.game_object is None:
            return
        sampled = self.interpolator.sample(time.monotonic())
        if sampled is None:
            return
        self.game_object.transform.position = sampled.position
        self.remote_pitch = float(sampled.rotation[0])
        self.remote_yaw = float(sampled.rotation[1])
        self.remote_health = float(sampled.health)
        self.remote_flags = int(sampled.flags)
        self.game_object.transform.rotation = (0.0, math.degrees(self.remote_yaw), 0.0)
