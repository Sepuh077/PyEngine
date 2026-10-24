"""
2D Particle system implementation inspired by Unity-style emitters.

Uses lightweight particle data (no GameObjects per particle) for maximum
performance.  Heavy per-frame math is accelerated with Cython when available.

Shapes map from the 3D equivalents:
  - Sphere  → Circle (uniform random direction)
  - Cube/Box → Rect  (spawn on one side, move toward opposite side)
  - Cone    → Cone2D (fan of directions within an angle)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union
import math
import random

import numpy as np

# Particle state is stored as NumPy arrays and stepped with whole-array
# operations (see engine.particle_pool), so this module no longer calls into
# the Cython helpers; they remain in cy_particles for direct use.

from engine.particle_curves import (
    eval_color_curve as _eval_color_curve,
    eval_scalar_curve as _eval_scalar_curve,
    eval_velocity_curve as _eval_velocity_curve,
)
from engine.particle_pool import (
    LightParticlePool as _LightParticlePool,
    LightParticleSequence as _LightParticleSequence,
    LightParticleView2D as _LightParticleView2D,
)
from engine.types.vector2 import Vector2
from engine.types.color import Color, ColorType
from engine.component import Component, Time, InspectorField


# ── Type aliases ──────────────────────────────────────────────────────────
LifetimeFloat = Callable[[float], float]
LifetimeColor = Callable[[float], ColorType]
LifetimeVelocity = Callable[[float], Union[float, 'Vector2', tuple, list]]


# ── Data classes ──────────────────────────────────────────────────────────

@dataclass
class ParticleBurst2D:
    """Burst emission configuration for 2D particles."""
    interval: float = 1.0
    count: int = 10
    randomize: bool = False


class Particle2D(_LightParticleView2D):
    """Lightweight internal particle - no GameObject overhead.

    State lives in the emitter's structure-of-arrays pool (see
    ``engine.particle_pool``); this is a live view onto one row of it, so reads
    and writes go straight to the arrays.  Constructing one with no arguments
    still yields a standalone particle with its own single-row pool.
    """

    __slots__ = ()


# ── Emission shapes (2D) ─────────────────────────────────────────────────

class ParticleShape2D:
    """Base class for 2D emission shapes."""

    def get_spawn_pos_and_dir(
        self, system_pos: Tuple[float, float], rng: random.Random
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        raise NotImplementedError


class CircleShape2D(ParticleShape2D):
    """Spawn at centre, uniform random direction (2D analogue of SphereShape)."""

    def get_spawn_pos_and_dir(self, system_pos, rng):
        angle = rng.uniform(0, 2 * math.pi)
        dx = math.cos(angle)
        dy = math.sin(angle)
        return (system_pos[0], system_pos[1]), (dx, dy)


class ConeShape2D(ParticleShape2D):
    """Spawn at centre, direction within *angle_degrees* of *direction*."""

    def __init__(self, angle_degrees: float = 25.0, direction: Tuple[float, float] = (0.0, 1.0)):
        self.half_angle = math.radians(angle_degrees) / 2.0
        mag = math.hypot(direction[0], direction[1]) or 1.0
        self.base_angle = math.atan2(direction[1] / mag, direction[0] / mag)

    def get_spawn_pos_and_dir(self, system_pos, rng):
        angle = rng.uniform(
            self.base_angle - self.half_angle,
            self.base_angle + self.half_angle,
        )
        dx = math.cos(angle)
        dy = math.sin(angle)
        return (system_pos[0], system_pos[1]), (dx, dy)


class RectShape2D(ParticleShape2D):
    """Spawn on one edge of a rectangle, move toward opposite side (2D analogue of BoxShape)."""

    def __init__(
        self,
        size: Tuple[float, float] = (1.0, 1.0),
        direction: Tuple[float, float] = (0.0, 1.0),
    ):
        self.width = size[0]
        self.height = size[1]
        mag = math.hypot(direction[0], direction[1]) or 1.0
        self.dir_x = direction[0] / mag
        self.dir_y = direction[1] / mag

    def get_spawn_pos_and_dir(self, system_pos, rng):
        hw = self.width * 0.5
        hh = self.height * 0.5
        # Determine dominant axis
        if abs(self.dir_x) >= abs(self.dir_y):
            sign = 1.0 if self.dir_x >= 0 else -1.0
            sx = system_pos[0] - sign * hw
            sy = system_pos[1] + rng.uniform(-hh, hh)
        else:
            sign = 1.0 if self.dir_y >= 0 else -1.0
            sx = system_pos[0] + rng.uniform(-hw, hw)
            sy = system_pos[1] - sign * hh
        return (sx, sy), (self.dir_x, self.dir_y)


# ── Helpers ───────────────────────────────────────────────────────────────

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(start: ColorType, end: ColorType, t: float) -> Tuple[float, ...]:
    s = np.array(start, dtype=np.float32)
    e = np.array(end, dtype=np.float32)
    if s.max() > 1.0:
        s /= 255.0
    if e.max() > 1.0:
        e /= 255.0
    if len(s) == 3:
        s = np.append(s, 1.0)
    if len(e) == 3:
        e = np.append(e, 1.0)
    return tuple(float(lerp(s[i], e[i], t)) for i in range(4))


def linear_size_over_lifetime(start: float, end: float) -> LifetimeFloat:
    def _curve(t: float) -> float:
        return lerp(start, end, t)
    return _curve


def linear_color_over_lifetime(start: ColorType, end: ColorType) -> LifetimeColor:
    def _curve(t: float) -> ColorType:
        return lerp_color(start, end, t)
    return _curve


def linear_velocity_over_lifetime(start: float, end: float) -> LifetimeVelocity:
    def _curve(t: float):
        return lerp(start, end, t)
    return _curve


# ── ParticleSystem2D ──────────────────────────────────────────────────────

class ParticleSystem2D(Component):
    """Unity-style 2D particle system using lightweight particle data.

    Particles are *not* GameObjects.  They are simple data objects stored in
    flat arrays, rendered directly by the 2D window as instanced quads.
    This makes the system orders of magnitude faster for large counts.

    Attach to a GameObject to position the emitter in the scene.
    """

    play_on_awake = InspectorField(bool, default=True, tooltip="Play automatically when scene starts")
    is_local = InspectorField(bool, default=True, tooltip="Emit in local space")
    play_duration = InspectorField(float, default=0.0, min_value=0.0, max_value=60.0, tooltip="Duration (0 = infinite)")
    particle_life = InspectorField(float, default=1.0, min_value=0.01, max_value=30.0, tooltip="Particle lifetime")
    speed = InspectorField(float, default=3.0, min_value=0.0, max_value=100.0, tooltip="Initial speed")
    size = InspectorField(float, default=0.2, min_value=0.01, max_value=10.0, tooltip="Particle size")
    color = InspectorField(Color, default=(1.0, 1.0, 1.0), tooltip="Particle colour")
    loop = InspectorField(bool, default=True, tooltip="Loop the system")
    max_particles = InspectorField(int, default=100, min_value=1, max_value=5000, tooltip="Max particles")
    gravity_scale = InspectorField(float, default=0.0, min_value=-10.0, max_value=10.0, tooltip="Gravity multiplier")
    particle_shape_type = InspectorField(str, default="circle", tooltip="Visual shape: 'circle' or 'rect'")
    sorting_order = InspectorField(
        int,
        default=0,
        tooltip="Draw order vs Object2D (lower = behind). Values < 0 draw before sprites; >= 0 after.",
    )

    def __init__(
        self,
        position: Tuple[float, float] = (0.0, 0.0),
        play_on_awake: bool = True,
        play_duration: float = 0.0,
        particle_life: float = 1.0,
        speed: float = 3.0,
        size: float = 0.2,
        color: Optional[ColorType] = None,
        size_over_lifetime: Optional[LifetimeFloat] = None,
        color_over_lifetime: Optional[LifetimeColor] = None,
        velocity_over_lifetime: Optional[LifetimeVelocity] = None,
        loop: bool = True,
        max_particles: int = 100,
        burst: Optional[ParticleBurst2D] = None,
        gravity_scale: float = 0.0,
        shape: Optional[ParticleShape2D] = None,
        is_local: bool = True,
        particle_shape_type: str = "circle",
        sorting_order: int = 0,
    ):
        super().__init__()
        self._position = (float(position[0]), float(position[1]))
        self.play_on_awake = play_on_awake
        self.is_local = bool(is_local)
        self.play_duration = float(play_duration)
        self.particle_life = float(particle_life)
        self.speed = float(speed)
        self.size = float(size)
        self.color = color
        self.size_over_lifetime = size_over_lifetime
        self.color_over_lifetime = color_over_lifetime
        self.velocity_over_lifetime = velocity_over_lifetime
        self.loop = loop
        self.max_particles = int(max_particles)
        self.burst = burst or ParticleBurst2D()
        self.gravity_scale = float(gravity_scale)
        self.shape = shape or CircleShape2D()
        self.particle_shape_type = particle_shape_type
        self.sorting_order = int(sorting_order)

        self._light_pool: Optional[_LightParticlePool] = None
        self._playing = False
        self._elapsed = 0.0
        self._emit_timer = 0.0
        self._rng = random.Random()
        self._pool_built = False

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def position(self) -> Tuple[float, float]:
        return self._position

    @position.setter
    def position(self, value):
        self._position = (float(value[0]), float(value[1]))

    @property
    def is_playing(self) -> bool:
        return self._playing

    # ── Pool ──────────────────────────────────────────────────────────────

    @property
    def _particles(self) -> _LightParticleSequence:
        """List-like view of the particle pool.

        Kept for compatibility: particle state is stored as NumPy arrays, and
        this hands out live per-particle views only when something iterates or
        indexes it.  Assigning an empty list clears the pool.
        """
        return _LightParticleSequence(self._light_pool)

    @_particles.setter
    def _particles(self, value) -> None:
        if not value:
            self._light_pool = None
            return
        raise TypeError(
            "_particles is backed by a NumPy pool; assign [] to clear it or "
            "call _build_pool() to allocate."
        )

    def _build_pool(self) -> None:
        if self._pool_built and self._light_pool is not None:
            return
        self._light_pool = _LightParticlePool(
            self.max_particles, dims=2, view_cls=Particle2D)
        self._pool_built = True

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def on_attach(self) -> None:
        self._build_pool()
        if self.play_on_awake:
            self.play()

    def play(self) -> None:
        if not self._pool_built:
            self._build_pool()
        self._playing = True
        self._elapsed = 0.0
        self._emit_timer = 0.0
        # Immediate burst
        b = self.burst if isinstance(self.burst, ParticleBurst2D) else ParticleBurst2D()
        count = b.count
        if getattr(b, "randomize", False):
            count = self._rng.randint(0, max(b.count, 0))
        self.emit(max(0, int(count)))

    def stop(self, clear_particles: bool = False) -> None:
        self._playing = False
        if clear_particles and self._light_pool is not None:
            # Whole-pool reset: clearing via the per-particle views would
            # rebuild the free stack once per particle.
            self._light_pool.release_all()

    def destroy(self) -> None:
        self._playing = False
        self._particles = []
        self._pool_built = False

    # ── Emission ──────────────────────────────────────────────────────────

    def emit(self, count: int) -> None:
        if count <= 0:
            return
        if self._light_pool is None:
            self._build_pool()
        self._spawn(count)

    def _emitter_origin(self) -> Tuple[float, float]:
        """Spawn origin, honouring local vs world space for the host object."""
        if self.game_object is None:
            return (self._position[0], self._position[1])
        pos = self.game_object.transform.position
        if self.is_local:
            return (self._position[0], self._position[1])
        return (float(pos.x) + self._position[0], float(pos.y) + self._position[1])

    def _base_color_rgba(self) -> Tuple[float, float, float, float]:
        """Spawn colour as normalised RGBA, from ``self.color`` or white."""
        if self.color is None:
            return (1.0, 1.0, 1.0, 1.0)
        c = np.asarray(self.color, dtype=np.float32)
        if c.size and float(c.max()) > 1.0:
            c = c / 255.0
        if c.size >= 4:
            return (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
        return (float(c[0]), float(c[1]), float(c[2]), 1.0)

    def _scalar_color_at(self, t: float) -> Tuple[float, float, float, float]:
        """Evaluate a colour curve at one ratio, normalising 0-255 values."""
        c = np.asarray(self.color_over_lifetime(t), dtype=np.float32)
        if c.size and float(c[:3].max()) > 1.0:
            c = c.copy()
            c[:3] /= 255.0
            if c.size >= 4 and c[3] > 1.0:
                c[3] /= 255.0
        if c.size >= 4:
            return (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
        return (float(c[0]), float(c[1]), float(c[2]), 1.0)

    @staticmethod
    def _rows(live, pool) -> np.ndarray:
        """Concrete row indices for ``live``, which may be a whole-pool slice."""
        if isinstance(live, slice):
            return np.arange(pool.capacity, dtype=np.int32)
        return live

    def _spawn(self, count: int) -> np.ndarray:
        """Activate up to ``count`` pooled particles. Returns their indices.

        Slots come off the pool's free stack, so this is O(count) rather than
        the old O(pool x count) scan for an inactive particle.
        """
        pool = self._light_pool
        if pool is None or count <= 0:
            return np.empty(0, dtype=np.int32)

        idx = pool.acquire(count)
        n = idx.size
        if n == 0:
            return idx

        emitter_pos = self._emitter_origin()
        shape = self.shape if isinstance(self.shape, ParticleShape2D) else CircleShape2D()
        rng = self._rng

        positions = np.empty((n, 2), dtype=np.float32)
        velocities = np.empty((n, 2), dtype=np.float32)
        for i in range(n):
            spawn_pos, spawn_dir = shape.get_spawn_pos_and_dir(emitter_pos, rng)
            positions[i, 0] = spawn_pos[0]
            positions[i, 1] = spawn_pos[1]
            velocities[i, 0] = spawn_dir[0]
            velocities[i, 1] = spawn_dir[1]
        velocities *= self.speed

        pool.pos[idx] = positions
        pool.vel[idx] = velocities
        pool.age[idx] = 0.0
        pool.life[idx] = self.particle_life
        pool.size[idx] = self.size
        pool.color[idx] = self._base_color_rgba()

        zeros = np.zeros(n, dtype=np.float32)

        if self.size_over_lifetime is not None:
            sizes = _eval_scalar_curve(self.size_over_lifetime, zeros)
            pool.size[idx] = (float(self.size_over_lifetime(0.0))
                              if sizes is None else sizes)

        if self.color_over_lifetime is not None:
            cols = _eval_color_curve(self.color_over_lifetime, zeros)
            pool.color[idx] = (self._scalar_color_at(0.0) if cols is None else cols)

        if self.velocity_over_lifetime is not None:
            self._apply_velocity_curve(idx, zeros)

        return idx

    def _apply_velocity_curve(self, idx, ratios: np.ndarray) -> None:
        """Apply velocity_over_lifetime to the given particles.

        A scalar curve sets the speed while keeping each particle's direction;
        a vector curve replaces the velocity outright.
        """
        pool = self._light_pool
        result = _eval_velocity_curve(self.velocity_over_lifetime, ratios, width=2)

        if result is None:
            for row, t in zip(self._rows(idx, pool), ratios):
                value = self.velocity_over_lifetime(float(t))
                if isinstance(value, (float, int)):
                    v = pool.vel[row]
                    mag = math.hypot(float(v[0]), float(v[1]))
                    if mag > 1e-6:
                        pool.vel[row] = v * (float(value) / mag)
                else:
                    pool.vel[row] = (float(value[0]), float(value[1]))
            return

        kind, data = result
        if kind == 'vector':
            pool.vel[idx] = data
            return

        vel = pool.vel[idx]
        mag = np.sqrt((vel * vel).sum(axis=1))
        safe = mag > 1e-6
        if safe.any():
            scale = np.zeros_like(mag)
            np.divide(data, mag, out=scale, where=safe)
            vel[safe] *= scale[safe, None]
            pool.vel[idx] = vel


    # ── Per-frame update ──────────────────────────────────────────────────

    def update(self) -> None:
        """Tick all particles.

        Everything here is whole-array work on the pool, so the per-frame cost
        is set by NumPy rather than by the particle count in Python.
        """
        dt = Time.delta_time
        if not self._pool_built:
            self._build_pool()

        if self._playing:
            if self.play_duration > 0:
                self._elapsed += dt
                if self._elapsed >= self.play_duration:
                    if self.loop:
                        self._elapsed = 0.0
                    else:
                        self._playing = False

            if self._playing:
                self._emit_timer += dt
                burst = self.burst if isinstance(self.burst, ParticleBurst2D) else ParticleBurst2D()
                interval = max(burst.interval, 1e-6)
                while self._emit_timer >= interval:
                    self._emit_timer -= interval
                    count = burst.count
                    if burst.randomize:
                        count = self._rng.randint(0, max(burst.count, 0))
                    self.emit(count)

        pool = self._light_pool
        if pool is None or pool.capacity == 0:
            return

        active = pool.active
        n_live = int(active.sum())
        if n_live == 0:
            return

        age = pool.age
        life = pool.life
        vel = pool.vel
        pos = pool.pos

        # When the pool is saturated (the steady state for a looping emitter)
        # every particle is live, so plain contiguous array maths beats masking.
        all_live = n_live == pool.capacity

        if all_live:
            age += dt
        else:
            np.add(age, dt, out=age, where=active)

        expired_mask = active & (age >= life)
        if expired_mask.any():
            pool.release(np.flatnonzero(expired_mask))
            n_live = int(active.sum())
            if n_live == 0:
                return
            all_live = n_live == pool.capacity

        grav_dt = -9.81 * self.gravity_scale * dt
        if all_live:
            if grav_dt:
                vel[:, 1] += grav_dt
        elif grav_dt:
            np.add(vel[:, 1], grav_dt, out=vel[:, 1], where=active)

        has_vel_curve = self.velocity_over_lifetime is not None
        has_size_curve = self.size_over_lifetime is not None
        has_color_curve = self.color_over_lifetime is not None

        live = slice(None) if all_live else np.flatnonzero(active)
        ratios = None
        if has_vel_curve or has_size_curve or has_color_curve:
            if all_live:
                ratios = age / np.maximum(life, 1e-6)
            else:
                ratios = age[live] / np.maximum(life[live], 1e-6)

        # The 2D path applies the velocity curve *before* integrating, so a
        # curve that sets speed takes effect on the same frame.
        if has_vel_curve:
            self._apply_velocity_curve(live, ratios)

        if all_live:
            pos += vel * dt
        else:
            np.add(pos, vel * dt, out=pos, where=active[:, None])

        if has_size_curve:
            sizes = _eval_scalar_curve(self.size_over_lifetime, ratios)
            if sizes is None:
                curve = self.size_over_lifetime
                size_arr = pool.size
                for row, t in zip(self._rows(live, pool), ratios):
                    size_arr[row] = float(curve(float(t)))
            else:
                pool.size[live] = sizes

        if has_color_curve:
            cols = _eval_color_curve(self.color_over_lifetime, ratios)
            if cols is None:
                color_arr = pool.color
                for row, t in zip(self._rows(live, pool), ratios):
                    color_arr[row] = self._scalar_color_at(float(t))
            else:
                pool.color[live] = cols


    # ── Rendering data (used by Window2D) ─────────────────────────────────

    def get_active_particles(self) -> List[Particle2D]:
        """Return list of currently active particles for rendering."""
        pool = self._light_pool
        if pool is None:
            return []
        return [pool.view(int(i)) for i in np.flatnonzero(pool.active)]

    def get_render_data(self) -> np.ndarray:
        """Build a NumPy array of (px, py, size, r, g, b, a) for all active particles.

        Used by Window2D to render particles as instanced quads.
        The position returned is the final world position, accounting for
        local-space offset from the owning GameObject.

        Built by slicing the pool's arrays, so packing a full emitter is a few
        array copies instead of a Python loop.
        """
        pool = self._light_pool
        if pool is None or pool.capacity == 0:
            return np.empty((0, 7), dtype=np.float32)

        n_live = int(pool.active.sum())
        if n_live == 0:
            return np.empty((0, 7), dtype=np.float32)

        offset = None
        if self.is_local and self.game_object is not None:
            tr = self.game_object.transform
            lp = getattr(tr, "_local_position", None)
            if lp is not None and hasattr(lp, "_x"):
                ox, oy = float(lp._x), float(lp._y)
            else:
                pos = tr.position
                ox, oy = float(pos.x), float(pos.y)
            if ox or oy:
                offset = (ox, oy)

        data = np.empty((n_live, 7), dtype=np.float32)
        if n_live == pool.capacity:
            src_pos, src_size, src_col = pool.pos, pool.size, pool.color
        else:
            live = np.flatnonzero(pool.active)
            src_pos = pool.pos[live]
            src_size = pool.size[live]
            src_col = pool.color[live]

        # Apply the emitter offset during the copy rather than in a second pass.
        if offset is None:
            data[:, 0:2] = src_pos
        else:
            np.add(src_pos, offset, out=data[:, 0:2])
        data[:, 2] = src_size
        data[:, 3:7] = src_col
        return data
