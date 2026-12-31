"""Registry for component types used by serialization / prefabs.

Avoids hard-coding module path strings for every component class. Classes can
opt in via ``@register_component`` or by calling ``register_component_type``.

Legacy module aliases (``src.engine.*``) are still resolved for old scene files.
"""
from __future__ import annotations
from engine import errors as _err

import importlib
from typing import Dict, Optional, Type, TypeVar, Callable

from engine.component import Component
from engine.log import log_ignored

T = TypeVar("T", bound=Component)

# class_name -> Component subclass (last registration wins for same name)
_BY_NAME: Dict[str, Type[Component]] = {}
# (module, class) aliases for legacy paths
_ALIASES: Dict[tuple, tuple] = {
    ("src.engine.object3d", "Object3D"): ("engine.d3.object3d", "Object3D"),
    ("src.engine.particle", "ParticleSystem"): ("engine.d3.particle", "ParticleSystem"),
    ("src.engine.transform", "Transform"): ("engine.transform", "Transform"),
    ("src.engine.d2.object2d", "Object2D"): ("engine.d2.object2d", "Object2D"),
    ("engine.d3.transform", "Transform"): ("engine.transform", "Transform"),
}

# Skip-key groups by class name for prefab serialization
_SERIALIZE_SKIP: Dict[str, frozenset] = {
    "SkinnedMesh3D": frozenset({
        "_local_min", "_local_max", "_local_radius", "_uv", "_loaded_uses_texture",
        "model_asset", "player", "_parts", "_bind_positions", "_bind_normals", "_skin_colors",
        "_skin_uvs", "_skin_faces", "_corners", "_flat", "_globals", "skinned_positions",
        "skinned_normals", "_skinned_positions", "_skinned_normals", "_animator_driver", "_last_clock",
        "_skin_ctx", "_gpu_skin", "_gpu_skin_dst", "_skin_bind_pos", "_skin_bind_nrm",
        "_skin_joints", "_skin_weights", "_skin_palette", "_skin_offsets", "_skin_rigid",
    }),
    "Object3D": frozenset({
        "_local_min", "_local_max", "_local_radius", "_uv", "_loaded_uses_texture",
    }),
    "Object2D": frozenset({
        "_sprite_surface", "_texture_dirty",
    }),
    "ParticleSystem": frozenset({
        "_particles", "_container", "_playing", "_elapsed", "_emit_timer", "_rng",
    }),
    "ParticleSystem2D": frozenset({
        "_particles", "_container", "_playing", "_elapsed", "_emit_timer", "_rng",
    }),
    "Transform": frozenset({
        "_children",
    }),
    "Weapon": frozenset({
        "rng", "_crosshair", "_crosshair_listeners", "_shot_spread",
    }),
    "Shooter": frozenset({
        "_last_result",
    }),
    "Health": frozenset({
        "on_damaged", "on_died",
    }),
    "Projectile": frozenset({
        "source", "ignore",
    }),
}

_BASE_SKIP = frozenset({
    "game_object",
    "_mesh", "mesh", "_trimesh", "_vao", "_vbo", "_gl_texture", "_gpu_initialized",
    "_mesh_key", "_mesh_cache", "_texture_image",
    "_started", "_awoken",
})

_COLLIDER_SKIP = frozenset({
    "_current_collisions", "mesh_data", "sphere", "obb", "aabb", "cylinder",
    "_transform_dirty",
})


def register_component_type(cls: Type[T], name: Optional[str] = None) -> Type[T]:
    """Register *cls* under *name* (defaults to class name)."""
    key = name or cls.__name__
    _BY_NAME[key] = cls
    return cls


def register_component(cls: Type[T] = None, *, name: Optional[str] = None):
    """Decorator form of :func:`register_component_type`."""
    def deco(c: Type[T]) -> Type[T]:
        return register_component_type(c, name=name)
    if cls is not None:
        return deco(cls)
    return deco


def resolve_component_class(module_name: str, class_name: str) -> Type[Component]:
    """Import and return a component class, applying legacy aliases."""
    mod, cls_name = module_name, class_name
    alias = _ALIASES.get((mod, cls_name))
    if alias:
        mod, cls_name = alias

    import sys

    # Project scripts can be reloaded. Use the class that is live in the
    # currently imported module, and re-import if that module was dropped.
    if mod == "scripts" or mod.startswith("scripts."):
        already = sys.modules.get(mod)
        if already is not None:
            existing_cls = getattr(already, cls_name, None)
            if isinstance(existing_cls, type) and issubclass(existing_cls, Component):
                register_component_type(existing_cls)
                return existing_cls
        else:
            try:
                module = importlib.import_module(mod)
            except ImportError:
                module = None
            comp_cls = getattr(module, cls_name, None) if module is not None else None
            if isinstance(comp_cls, type) and issubclass(comp_cls, Component):
                register_component_type(comp_cls)
                return comp_cls

    # Prefer registry when the class name is registered
    reg = _BY_NAME.get(cls_name)
    if reg is not None and reg.__name__ == cls_name:
        # Only use registry if module matches or was aliased
        if reg.__module__ == mod or (module_name, class_name) in _ALIASES:
            return reg

    import sys

    already = sys.modules.get(mod)
    if already is not None:
        existing_cls = getattr(already, cls_name, None)
        if isinstance(existing_cls, type) and issubclass(existing_cls, Component):
            register_component_type(existing_cls)
            return existing_cls

    if not (
        mod == "engine"
        or mod.startswith("engine.")
        or mod.startswith("src.engine.")
        or mod == "scripts"
        or mod.startswith("scripts.")
    ):
        raise ValueError(
            f"Refusing to import component module '{mod}'. "
            "Only engine.* and project scripts.* are allowed."
        )

    try:
        module = importlib.import_module(mod)
    except ModuleNotFoundError as exc:
        if exc.name and (mod == exc.name or mod.startswith(exc.name + ".")):
            parent, _, leaf = exc.name.rpartition(".")
            names = []
            try:
                import pkgutil
                names = [m.name for m in pkgutil.iter_modules(importlib.import_module(parent).__path__)] if parent else []
            except Exception:
                log_ignored("component_registry: list modules")
            raise ModuleNotFoundError(f"{exc.msg} (needed for component '{cls_name}')."
                                      + (_err.hint(leaf, names, "Modules there") if names else
                                         " Make sure the project folder is on sys.path."), name=exc.name) from None
        raise
    comp_cls = getattr(module, cls_name, None)
    if comp_cls is None:
        names = sorted(n for n, v in vars(module).items()
                       if isinstance(v, type) and issubclass(v, Component) and v.__module__ == module.__name__)
        raise ValueError(f"Component class '{cls_name}' not found in {mod}." + _err.hint(cls_name, names, "Components there"))
    if not isinstance(comp_cls, type) or not issubclass(comp_cls, Component):
        raise TypeError(f"{mod}.{cls_name} is not a Component subclass. Inherit from engine.component.Script or Component.")
    # Auto-register for next time
    register_component_type(comp_cls)
    return comp_cls


def serialize_skip_keys(module_name: str, class_name: str) -> set:
    """Return attribute names to skip when serializing a component."""
    keys = set(_BASE_SKIP)
    extra = _SERIALIZE_SKIP.get(class_name)
    if extra:
        keys |= extra
    # Collider heuristic: physics packages
    if (
        "physics" in module_name
        or module_name.startswith("src.physics")
        or class_name.endswith("Collider")
        or class_name.endswith("Collider2D")
        or class_name.endswith("Collider3D")
    ):
        keys |= _COLLIDER_SKIP
    return keys


def is_class(module_name: str, class_name: str, *candidates: str) -> bool:
    """True if class_name matches any candidate (legacy paths allowed)."""
    if class_name not in candidates:
        return False
    # Accept any module that ends with the expected package path
    return True


__all__ = [
    "register_component",
    "register_component_type",
    "resolve_component_class",
    "serialize_skip_keys",
    "is_class",
]
