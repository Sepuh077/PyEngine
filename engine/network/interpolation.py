"""Snapshot interpolation for remote entities and prediction/reconciliation for local players."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .messages import EntityState, InputCommand

Vec3 = Tuple[float, float, float]


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_vec3(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def lerp_angle(a: float, b: float, t: float) -> float:
    """Shortest-path radian interpolation across the [-pi, pi] wrap boundary."""
    diff = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + diff * t


class SnapshotInterpolator:
    """Buffered entity interpolator that smooths remote player motion between snapshots.

    Renders remote entities slightly in the past (by *interpolation_delay* seconds)
    so two bracketing snapshots are almost always available on a LAN.
    """

    def __init__(
        self,
        *,
        interpolation_delay: float = 0.08,
        max_extrapolation: float = 0.10,
        max_samples: int = 32,
    ) -> None:
        self.interpolation_delay: float = max(0.0, float(interpolation_delay))
        self.max_extrapolation: float = max(0.0, float(max_extrapolation))
        self.max_samples: int = max(2, int(max_samples))
        self._buffer: List[Tuple[float, EntityState]] = []

    @property
    def sample_count(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        self._buffer.clear()

    def push(self, timestamp: float, state: EntityState) -> None:
        """Insert a snapshot sample in timestamp order."""
        ts = float(timestamp)
        if not self._buffer or ts > self._buffer[-1][0]:
            self._buffer.append((ts, state))
        elif ts == self._buffer[-1][0]:
            self._buffer[-1] = (ts, state)
        else:
            idx = len(self._buffer) - 1
            while idx > 0 and self._buffer[idx - 1][0] > ts:
                idx -= 1
            self._buffer.insert(idx, (ts, state))

        if len(self._buffer) > self.max_samples:
            del self._buffer[: len(self._buffer) - self.max_samples]

    def sample(self, render_time: float) -> Optional[EntityState]:
        """Return the interpolated EntityState at (render_time - interpolation_delay)."""
        if not self._buffer:
            return None
        if len(self._buffer) == 1:
            return self._buffer[0][1]

        target = float(render_time) - self.interpolation_delay

        if target <= self._buffer[0][0]:
            return self._buffer[0][1]

        newest_ts, newest = self._buffer[-1]
        if target >= newest_ts:
            dt = min(target - newest_ts, self.max_extrapolation)
            if dt <= 1e-6:
                return newest
            vx, vy, vz = newest.velocity
            px, py, pz = newest.position
            return EntityState(
                net_id=newest.net_id,
                position=(px + vx * dt, py + vy * dt, pz + vz * dt),
                rotation=newest.rotation,
                velocity=newest.velocity,
                health=newest.health,
                flags=newest.flags,
            )

        for i in range(len(self._buffer) - 1):
            t0, s0 = self._buffer[i]
            t1, s1 = self._buffer[i + 1]
            if t0 <= target <= t1:
                span = t1 - t0
                alpha = 0.0 if span <= 1e-9 else (target - t0) / span
                return EntityState(
                    net_id=s1.net_id,
                    position=lerp_vec3(s0.position, s1.position, alpha),
                    rotation=(
                        lerp_angle(s0.rotation[0], s1.rotation[0], alpha),
                        lerp_angle(s0.rotation[1], s1.rotation[1], alpha),
                        lerp_angle(s0.rotation[2], s1.rotation[2], alpha),
                    ),
                    velocity=lerp_vec3(s0.velocity, s1.velocity, alpha),
                    health=lerp(s0.health, s1.health, alpha),
                    flags=s1.flags,
                )

        return newest


@dataclass
class _PredictedEntry:
    cmd: InputCommand
    position: Vec3


class PredictionBuffer:
    """Stores unacknowledged local player inputs for client-side reconciliation.

    When the authoritative host acknowledges input sequence *acked_seq* with
    position *auth_pos*, this buffer prunes acknowledged inputs, measures the
    prediction error at that sequence, and computes either no correction, a
    smooth blend, or an immediate snap if the divergence is large.
    """

    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries: int = max(8, int(max_entries))
        self._entries: List[_PredictedEntry] = []

    @property
    def pending_inputs(self) -> List[InputCommand]:
        return [e.cmd for e in self._entries]

    @property
    def pending_count(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def record(self, cmd: InputCommand, predicted_position: Vec3) -> None:
        pos = (
            float(predicted_position[0]),
            float(predicted_position[1]),
            float(predicted_position[2]),
        )
        self._entries.append(_PredictedEntry(cmd=cmd, position=pos))
        if len(self._entries) > self.max_entries:
            del self._entries[: len(self._entries) - self.max_entries]

    def reconcile(
        self,
        acked_seq: int,
        auth_pos: Vec3,
        current_pos: Vec3,
        *,
        smooth_threshold: float = 0.08,
        snap_threshold: float = 1.5,
        smooth_factor: float = 0.25,
    ) -> Tuple[Vec3, float, str]:
        """Compare authoritative position against prediction and return correction.

        Returns (corrected_position, error_distance, action) where action
        is "none", "smooth", or "snap".
        """
        reference_pos = current_pos
        remaining: List[_PredictedEntry] = []
        for entry in self._entries:
            if entry.cmd.seq == acked_seq:
                reference_pos = entry.position
            elif entry.cmd.seq > acked_seq:
                remaining.append(entry)
        self._entries = remaining

        dx = float(auth_pos[0]) - float(reference_pos[0])
        dy = float(auth_pos[1]) - float(reference_pos[1])
        dz = float(auth_pos[2]) - float(reference_pos[2])
        error = math.sqrt(dx * dx + dy * dy + dz * dz)

        if error < smooth_threshold:
            return current_pos, error, "none"

        if error >= snap_threshold:
            return (float(auth_pos[0]), float(auth_pos[1]), float(auth_pos[2])), error, "snap"

        f = max(0.0, min(1.0, float(smooth_factor)))
        corrected = (
            float(current_pos[0]) + dx * f,
            float(current_pos[1]) + dy * f,
            float(current_pos[2]) + dz * f,
        )
        return corrected, error, "smooth"
