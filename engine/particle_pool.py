"""Structure-of-arrays storage for lightweight particles (2D and 3D).

The lightweight particle path used to keep one Python object per particle and
step them in a loop.  That makes every field access a Python attribute lookup,
so a 20k-particle emitter spent milliseconds per frame doing arithmetic that
NumPy does in microseconds.

Here all particle state lives in parallel NumPy arrays, so the simulation and
the render-data packing are a handful of whole-array operations whose cost
barely moves with particle count.

The per-particle object API is preserved: :class:`LightParticleView` is a live
view onto one row of the arrays, and :class:`LightParticleSequence` hands those
views out lazily so ``len()``, indexing and iteration keep working for code
(and tests) that holds on to a particle and reads it back after an update.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np

__all__ = [
    "LightParticlePool",
    "LightParticleView",
    "LightParticleView2D",
    "LightParticleSequence",
]


class LightParticlePool:
    """Parallel arrays holding every lightweight particle's state."""

    __slots__ = (
        "capacity", "dims", "pos", "vel", "age", "life", "size", "color",
        "active", "_free", "_free_count", "_views", "_view_cls",
    )

    def __init__(self, capacity: int, dims: int = 3, view_cls: type = None):
        capacity = max(0, int(capacity))
        self.capacity = capacity
        self.dims = int(dims)
        self.pos = np.zeros((capacity, self.dims), dtype=np.float32)
        self.vel = np.zeros((capacity, self.dims), dtype=np.float32)
        self.age = np.zeros(capacity, dtype=np.float32)
        self.life = np.ones(capacity, dtype=np.float32)
        self.size = np.ones(capacity, dtype=np.float32)
        self.color = np.ones((capacity, 4), dtype=np.float32)
        self.active = np.zeros(capacity, dtype=bool)

        # Stack of reusable slots, so emitting is O(count) instead of scanning
        # the whole pool for a free slot once per emitted particle.
        self._free = np.arange(capacity - 1, -1, -1, dtype=np.int32)
        self._free_count = capacity

        # Views are created on demand and cached; most frames never build any.
        # view_cls lets callers hand out their own subclass (the engine uses
        # Particle3DLight) without this module importing it.
        self._view_cls = view_cls if view_cls is not None else LightParticleView
        self._views: dict = {}

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def acquire(self, count: int) -> np.ndarray:
        """Reserve up to ``count`` slots and return their indices."""
        if count <= 0 or self._free_count <= 0:
            return np.empty(0, dtype=np.int32)
        n = min(int(count), self._free_count)
        start = self._free_count - n
        idx = self._free[start:self._free_count].copy()
        self._free_count = start
        self.active[idx] = True
        return idx

    def release(self, indices: np.ndarray) -> None:
        """Return slots to the free stack and mark them inactive."""
        if indices.size == 0:
            return
        self.active[indices] = False
        end = self._free_count + indices.size
        self._free[self._free_count:end] = indices
        self._free_count = end

    def __len__(self) -> int:
        return self.capacity

    def release_all(self) -> None:
        self.active[:] = False
        self._free = np.arange(self.capacity - 1, -1, -1, dtype=np.int32)
        self._free_count = self.capacity

    def set_active(self, index: int, value: bool) -> None:
        """Activate/deactivate one slot, keeping the free stack consistent.

        This exists for the object-style API (``particle.active = False``); the
        simulation uses the vectorised :meth:`acquire` / :meth:`release`.
        """
        value = bool(value)
        if bool(self.active[index]) == value:
            return
        if value:
            # Remove this index from the free stack before handing it out.
            live = self._free[:self._free_count]
            keep = live[live != index]
            self._free[:keep.size] = keep
            self._free_count = keep.size
            self.active[index] = True
        else:
            self.release(np.array([index], dtype=np.int32))

    # ------------------------------------------------------------------
    # Object-style access
    # ------------------------------------------------------------------

    def view(self, index: int) -> "LightParticleView":
        v = self._views.get(index)
        if v is None:
            v = self._view_cls(self, index)
            self._views[index] = v
        return v


class LightParticleView2D:
    """Live view onto a single row of a :class:`LightParticlePool`.

    Reading or writing an attribute goes straight to the backing array, so a
    reference held across an update sees the simulated values.  This base
    exposes the fields common to 2D and 3D; :class:`LightParticleView` adds the
    z components.
    """

    __slots__ = ("_pool", "_index")
    _DIMS = 2

    def __init__(self, pool: Optional[LightParticlePool] = None, index: int = 0):
        if pool is None:
            # Detached particle: its own one-row pool, so constructing a
            # particle with no arguments still works standalone.
            pool = LightParticlePool(1, dims=self._DIMS)
            index = 0
        self._pool = pool
        self._index = index

    @property
    def index(self) -> int:
        return self._index

    # -- position ------------------------------------------------------
    @property
    def px(self) -> float:
        return float(self._pool.pos[self._index, 0])

    @px.setter
    def px(self, v) -> None:
        self._pool.pos[self._index, 0] = v

    @property
    def py(self) -> float:
        return float(self._pool.pos[self._index, 1])

    @py.setter
    def py(self, v) -> None:
        self._pool.pos[self._index, 1] = v

    # -- velocity ------------------------------------------------------
    @property
    def vx(self) -> float:
        return float(self._pool.vel[self._index, 0])

    @vx.setter
    def vx(self, v) -> None:
        self._pool.vel[self._index, 0] = v

    @property
    def vy(self) -> float:
        return float(self._pool.vel[self._index, 1])

    @vy.setter
    def vy(self, v) -> None:
        self._pool.vel[self._index, 1] = v

    # -- lifetime / size ----------------------------------------------
    @property
    def life(self) -> float:
        return float(self._pool.life[self._index])

    @life.setter
    def life(self, v) -> None:
        self._pool.life[self._index] = v

    @property
    def age(self) -> float:
        return float(self._pool.age[self._index])

    @age.setter
    def age(self, v) -> None:
        self._pool.age[self._index] = v

    @property
    def size(self) -> float:
        return float(self._pool.size[self._index])

    @size.setter
    def size(self, v) -> None:
        self._pool.size[self._index] = v

    # -- colour --------------------------------------------------------
    @property
    def r(self) -> float:
        return float(self._pool.color[self._index, 0])

    @r.setter
    def r(self, v) -> None:
        self._pool.color[self._index, 0] = v

    @property
    def g(self) -> float:
        return float(self._pool.color[self._index, 1])

    @g.setter
    def g(self, v) -> None:
        self._pool.color[self._index, 1] = v

    @property
    def b(self) -> float:
        return float(self._pool.color[self._index, 2])

    @b.setter
    def b(self, v) -> None:
        self._pool.color[self._index, 2] = v

    @property
    def a(self) -> float:
        return float(self._pool.color[self._index, 3])

    @a.setter
    def a(self, v) -> None:
        self._pool.color[self._index, 3] = v

    # -- state ---------------------------------------------------------
    @property
    def active(self) -> bool:
        return bool(self._pool.active[self._index])

    @active.setter
    def active(self, v) -> None:
        self._pool.set_active(self._index, v)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(active={self.active}, "
                f"pos=({self.px:.3f}, {self.py:.3f}), "
                f"age={self.age:.3f}/{self.life:.3f})")


class LightParticleView(LightParticleView2D):
    """Three-dimensional particle view: adds the z position/velocity."""

    __slots__ = ()
    _DIMS = 3

    @property
    def pz(self) -> float:
        return float(self._pool.pos[self._index, 2])

    @pz.setter
    def pz(self, v) -> None:
        self._pool.pos[self._index, 2] = v

    @property
    def vz(self) -> float:
        return float(self._pool.vel[self._index, 2])

    @vz.setter
    def vz(self, v) -> None:
        self._pool.vel[self._index, 2] = v

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(active={self.active}, "
                f"pos=({self.px:.3f}, {self.py:.3f}, {self.pz:.3f}), "
                f"age={self.age:.3f}/{self.life:.3f})")


class LightParticleSequence:
    """List-like facade over a pool, yielding :class:`LightParticleView` rows.

    Lets existing code keep treating ``_light_particles`` as a list of particle
    objects without the pool ever materialising one object per particle.
    """

    __slots__ = ("_pool",)

    def __init__(self, pool: Optional[LightParticlePool]):
        self._pool = pool

    @property
    def pool(self) -> Optional[LightParticlePool]:
        return self._pool

    def __len__(self) -> int:
        return 0 if self._pool is None else self._pool.capacity

    def __bool__(self) -> bool:
        return self._pool is not None and self._pool.capacity > 0

    def __getitem__(self, i):
        if self._pool is None:
            raise IndexError("particle pool is empty")
        if isinstance(i, slice):
            return [self._pool.view(j) for j in range(*i.indices(self._pool.capacity))]
        if i < 0:
            i += self._pool.capacity
        if not 0 <= i < self._pool.capacity:
            raise IndexError(i)
        return self._pool.view(i)

    def __iter__(self) -> Iterator[LightParticleView]:
        if self._pool is None:
            return iter(())
        return (self._pool.view(i) for i in range(self._pool.capacity))

    def __repr__(self) -> str:
        return f"<{len(self)} lightweight particles>"
