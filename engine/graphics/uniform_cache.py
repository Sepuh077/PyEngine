"""Fast uniform access for ModernGL programs.

Two costs dominate per-object uniform handling in a Python renderer:

1. **Membership tests.** ``moderngl.Program`` defines no ``__contains__``, so
   ``'name' in program`` falls back to ``__iter__`` and walks every member of
   the program.  The forward shader has ~100 members and the draw loop performs
   roughly ten such tests per object, so a 500-object scene burns half a million
   generator steps per frame just asking which uniforms exist.

2. **Redundant uploads.** Most per-object uniforms (material type, metallic,
   roughness, fog flags, ...) hold the same value for every object in a pass.
   Re-uploading them per object costs a Python call, a struct pack and a GL
   call each time, for no visible change.

``UniformCache`` fixes both: member lookup becomes a dict hit, and writes are
skipped when the value is unchanged since the last :meth:`reset`.

Call :meth:`reset` whenever something outside the cache may have written the
program's uniforms (e.g. the skybox pass), so the cache never assumes state the
GL program no longer has.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = ["UniformCache"]

_MISSING = object()

# Only values we can compare cheaply and unambiguously take part in the
# skip-if-unchanged path.  numpy arrays are excluded on purpose: ``==`` on them
# returns an array, not a bool.
_CACHEABLE = (bool, int, float, tuple, str)


class UniformCache:
    """Cached, change-tracking accessor for a :class:`moderngl.Program`."""

    __slots__ = ("program", "_members", "_last")

    def __init__(self, program):
        self.program = program
        members = getattr(program, "_members", None)
        if not isinstance(members, dict):
            # Older/newer moderngl, or a stub in tests: build the index once by
            # iterating, which is exactly the cost we are avoiding per frame.
            try:
                members = {name: program[name] for name in program}
            except Exception:
                members = {}
        self._members: Dict[str, Any] = members
        self._last: Dict[str, Any] = {}

    def reset(self) -> None:
        """Forget tracked values; the next write of each uniform is unconditional."""
        self._last.clear()

    def has(self, name: str) -> bool:
        """True if the program declares (and did not optimise out) ``name``."""
        return name in self._members

    def get(self, name: str):
        """The member object for ``name``, or None if absent."""
        return self._members.get(name)

    def set(self, name: str, value: Any) -> bool:
        """Assign ``uniform.value``, skipping the write if unchanged.

        Returns True if the program has this uniform (whether or not a write was
        needed), so callers can branch exactly as they did on ``in program``.
        """
        member = self._members.get(name)
        if member is None:
            return False
        if type(value) in _CACHEABLE:
            if self._last.get(name, _MISSING) == value:
                return True
            member.value = value
            self._last[name] = value
        else:
            member.value = value
            # Unknown/uncomparable type: drop any stale entry so a later
            # cacheable write is not compared against it.
            self._last.pop(name, None)
        return True

    def set_always(self, name: str, value: Any) -> bool:
        """Assign ``uniform.value`` unconditionally, bypassing change tracking."""
        member = self._members.get(name)
        if member is None:
            return False
        member.value = value
        self._last.pop(name, None)
        return True

    def write(self, name: str, data: bytes, track: bool = False) -> bool:
        """Write raw bytes to ``name``.

        ``track=True`` skips the write when the bytes are identical to the last
        write.  Use it only for uniforms that genuinely repeat across objects —
        for per-object matrices the comparison costs more than the upload.
        """
        member = self._members.get(name)
        if member is None:
            return False
        if track:
            if self._last.get(name, _MISSING) == data:
                return True
            self._last[name] = data
        member.write(data)
        return True

    def __contains__(self, name: str) -> bool:
        return name in self._members


def uniform_cache_for(owner, attr: str, program) -> Optional[UniformCache]:
    """Return a :class:`UniformCache` for ``program``, memoised on ``owner``.

    Rebuilds if the program object was swapped (shader reload / context reset).
    """
    if program is None:
        return None
    cache = getattr(owner, attr, None)
    if cache is None or cache.program is not program:
        cache = UniformCache(program)
        setattr(owner, attr, cache)
    return cache
