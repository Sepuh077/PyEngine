"""Engine-managed garbage collection policy for smoother frame times."""
from __future__ import annotations

import gc
import time
from typing import Dict, List, Optional, Tuple

__all__ = [
    "GCController",
    "collect_now",
    "freeze_scene",
    "get_gc_stats",
    "get_active_controller",
]

_active_controller: Optional["GCController"] = None


def get_active_controller() -> Optional["GCController"]:
    return _active_controller


class GCController:
    """Manages Python's cyclic GC across a game window's lifecycle."""

    def __init__(self, enabled: bool = True, debug: bool = False):
        self.enabled: bool = bool(enabled)
        self.debug: bool = bool(debug)
        self._active: bool = False
        self._frozen: bool = False
        self._prev_enabled: Optional[bool] = None
        self._callback_installed: bool = False
        self._pause_start: float = 0.0
        self._pauses: List[Tuple[int, float]] = []
        self._total_ms: float = 0.0
        self._max_ms: float = 0.0
        self._by_gen: Dict[int, int] = {0: 0, 1: 0, 2: 0}

    @property
    def active(self) -> bool:
        return self._active

    @property
    def frozen(self) -> bool:
        return self._frozen

    def _gc_callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._pause_start = time.perf_counter()
        elif phase == "stop":
            dt_ms = (time.perf_counter() - self._pause_start) * 1000.0
            gen = int(info.get("generation", 0))
            self._pauses.append((gen, dt_ms))
            self._total_ms += dt_ms
            if dt_ms > self._max_ms:
                self._max_ms = dt_ms
            self._by_gen[gen] = self._by_gen.get(gen, 0) + 1

    def activate(self) -> None:
        global _active_controller
        if not self.enabled or self._active:
            return
        self._prev_enabled = gc.isenabled()
        if self.debug and not self._callback_installed:
            gc.callbacks.append(self._gc_callback)
            self._callback_installed = True
        gc.disable()
        self._active = True
        _active_controller = self

    def on_scene_loaded(self) -> int:
        if not self._active:
            return 0
        if self._frozen and hasattr(gc, "unfreeze"):
            gc.unfreeze()
            self._frozen = False
        collected = gc.collect()
        if hasattr(gc, "freeze"):
            gc.freeze()
            self._frozen = True
        gc.disable()
        return collected

    def end_of_frame(self) -> int:
        if not self._active:
            return 0
        return gc.collect(0)

    def collect_now(
        self, generation: int = 2, *, unfreeze: bool = False, refreeze: bool = False
    ) -> int:
        if (unfreeze or refreeze) and self._frozen and hasattr(gc, "unfreeze"):
            gc.unfreeze()
            self._frozen = False
        collected = gc.collect(generation)
        if refreeze and self._active and hasattr(gc, "freeze"):
            gc.freeze()
            self._frozen = True
        if self._active:
            gc.disable()
        return collected

    def get_stats(self) -> Dict[str, object]:
        return {
            "enabled": self.enabled,
            "active": self._active,
            "frozen": self._frozen,
            "debug": self.debug,
            "collections": len(self._pauses),
            "total_ms": self._total_ms,
            "max_ms": self._max_ms,
            "by_generation": dict(self._by_gen),
        }

    def reset_stats(self) -> None:
        self._pauses.clear()
        self._total_ms = 0.0
        self._max_ms = 0.0
        self._by_gen = {0: 0, 1: 0, 2: 0}

    def restore(self) -> None:
        global _active_controller
        if not self._active:
            return
        try:
            if self._callback_installed:
                try:
                    gc.callbacks.remove(self._gc_callback)
                except ValueError:
                    pass
                self._callback_installed = False
            if self._frozen and hasattr(gc, "unfreeze"):
                gc.unfreeze()
                self._frozen = False
            if self._prev_enabled:
                gc.enable()
            elif self._prev_enabled is False:
                gc.disable()
        finally:
            self._active = False
            self._prev_enabled = None
            if _active_controller is self:
                _active_controller = None


def collect_now(
    generation: int = 2, *, unfreeze: bool = False, refreeze: bool = False
) -> int:
    ctrl = _active_controller
    if ctrl is not None and ctrl.active:
        return ctrl.collect_now(generation, unfreeze=unfreeze, refreeze=refreeze)
    return gc.collect(generation)


def freeze_scene() -> int:
    ctrl = _active_controller
    if ctrl is not None and ctrl.active:
        return ctrl.on_scene_loaded()
    collected = gc.collect()
    if hasattr(gc, "freeze"):
        gc.freeze()
    return collected


def get_gc_stats() -> Dict[str, object]:
    ctrl = _active_controller
    if ctrl is not None:
        return ctrl.get_stats()
    return {
        "enabled": False, "active": False, "frozen": False, "debug": False,
        "collections": 0, "total_ms": 0.0, "max_ms": 0.0,
        "by_generation": {0: 0, 1: 0, 2: 0},
    }
