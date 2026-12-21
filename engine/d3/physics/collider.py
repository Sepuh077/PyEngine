import numpy as np
from typing import TYPE_CHECKING
from engine.d3.physics.types import CollisionMode, CollisionRelation, PhysicsMaterialCombine
from engine.component import Component, InspectorField
from engine.types import Vector3
from engine.d3.physics.group import ColliderGroup

if TYPE_CHECKING:
    from engine.gameobject import GameObject

# Optional Cython bounds kernels (hot path for every dirty collider each step)
try:
    from engine.cython import is_module_loaded as _is_mod
    if _is_mod("cy_collider_bounds"):
        from engine.cython.cy_collider_bounds import (
            compute_box_bounds as _cy_box_bounds,
            compute_sphere_bounds as _cy_sphere_bounds,
            compute_cylinder_bounds as _cy_cylinder_bounds,
        )
        _USE_BOUNDS_CYTHON = True
    else:
        _USE_BOUNDS_CYTHON = False
except (ImportError, ModuleNotFoundError):
    _USE_BOUNDS_CYTHON = False


_SHAPE_ATTRS = frozenset((
    "_inspector_center", "_inspector_size", "_inspector_radius", "_inspector_height",
    "center", "size", "radius", "height", "type",
))


class Collider3D(Component):
    """Base collider. Subclasses for types (Box, Sphere, Capsule). Contains Object3D ref.

    Includes built-in physics-material properties (like Unity's PhysicMaterial):
    *bounciness*, *static_friction*, *dynamic_friction*, and combine modes that
    control how values are merged when two colliders interact.
    """
    
    # Inspector fields
    center = InspectorField(Vector3, default=(0.0, 0.0, 0.0), tooltip="Center offset of the collider")
    collision_mode = InspectorField(
        CollisionMode,
        default=CollisionMode.NORMAL,
        tooltip="Collision mode: NORMAL=detect+block, CONTINUOUS=sweep, IGNORE=no detection, TRIGGER=detect but pass"
    )

    # -- Physics material properties (built-in, no separate object needed) --
    bounciness = InspectorField(
        float, default=0.0, min_value=0.0, max_value=1.0,
        step=0.05, decimals=2, tooltip="Bounciness (restitution). 0 = no bounce, 1 = perfect bounce",
    )
    static_friction = InspectorField(
        float, default=0.6, min_value=0.0, max_value=1.0,
        step=0.05, decimals=2, tooltip="Static friction coefficient (resists initial sliding)",
    )
    dynamic_friction = InspectorField(
        float, default=0.4, min_value=0.0, max_value=1.0,
        step=0.05, decimals=2, tooltip="Dynamic friction coefficient (resists ongoing sliding)",
    )
    friction_combine = InspectorField(
        PhysicsMaterialCombine, default=PhysicsMaterialCombine.AVERAGE,
        tooltip="How to combine friction when two colliders meet (Average, Min, Max, Multiply)",
    )
    bounce_combine = InspectorField(
        PhysicsMaterialCombine, default=PhysicsMaterialCombine.AVERAGE,
        tooltip="How to combine bounciness when two colliders meet (Average, Min, Max, Multiply)",
    )
    contact_slow = InspectorField(
        float, default=1.0, min_value=0.0, max_value=1.0,
        step=0.05, decimals=2,
        tooltip="Speed scale applied to a CharacterController while touching this collider (1 = none)",
    )

    def __init__(self):
        super().__init__()
        self.center = Vector3.zero()
        self.sphere = None
        self.obb = None
        self.aabb = None
        self.cylinder = None
        self.mesh_data = None
        self.collision_mode = CollisionMode.NORMAL
        # Group for relations (default for all colliders)
        self.group = ColliderGroup._registry.get("default") or ColliderGroup("default")
        # Per-collider collisions tracking
        self._current_collisions: set = set()
        # Dirty flag (shared transform dirty from Object3D)
        self._transform_dirty = True

        # Physics material defaults
        self.bounciness: float = 0.0
        self.static_friction: float = 0.6
        self.dynamic_friction: float = 0.4
        self.contact_slow: float = 1.0
        self.friction_combine: PhysicsMaterialCombine = PhysicsMaterialCombine.AVERAGE
        self.bounce_combine: PhysicsMaterialCombine = PhysicsMaterialCombine.AVERAGE

    def _notify_bvh_dirty(self) -> None:
        """Notify any active scene BVH that this collider's bounds changed."""
        go = self.__dict__.get("game_object")
        if go is not None:
            scene = getattr(go, "_scene", None)
            if scene is not None:
                bvh = getattr(scene, "_bvh3d", None)
                if bvh is not None and not getattr(scene, "_bvh3d_structure_dirty", True):
                    scene._bvh3d_dirty_objects.add(go)

    def _mark_bounds_dirty(self) -> None:
        """Mark cached world bounds stale and notify any active scene BVH."""
        object.__setattr__(self, "_transform_dirty", True)
        self._notify_bvh_dirty()

    def __setattr__(self, name: str, value) -> None:
        object.__setattr__(self, name, value)
        if name in _SHAPE_ATTRS:
            object.__setattr__(self, "_transform_dirty", True)
            self._notify_bvh_dirty()
        elif name == "_transform_dirty":
            if value:
                self._notify_bvh_dirty()
        elif name == "aabb" or name == "mesh_data":
            if self.__dict__.get("game_object") is not None:
                self._notify_bvh_dirty()

    def set_bounds_data(self, sphere, obb, aabb, cylinder, mesh_data=None):
        self.sphere = sphere
        self.obb = obb
        self.aabb = aabb
        self.cylinder = cylinder
        self.mesh_data = mesh_data

    # Shared compute (main part used by all subs; called by their update_bounds)
    # Subs override for their specific (only needed calc/params; no unwanted e.g. radius for Box)
    def _compute_shared(self):
        if not self._transform_dirty or not self.game_object:
            return None
        obj = self.game_object
        from engine.d3.object3d import Object3D
        from engine.d3.physics.types import ColliderType
        obj3d = obj.get_component(Object3D)
        if not obj3d or obj3d.mesh is None:
            self._transform_dirty = False
            return None

        obj.transform._compute_world_transform()

        # Rotation matrix directly from quaternion (avoids gimbal-lock artifacts)
        R = obj.transform._world_quaternion.to_rotation_matrix()
        scale = obj.transform._world_scale.to_numpy()
        position = obj.transform._world_position.to_numpy()

        # Prefer plain float arrays (avoid trimesh TrackedArray wrap overhead)
        lmin = np.asarray(obj3d._local_min, dtype=np.float64)
        lmax = np.asarray(obj3d._local_max, dtype=np.float64)
        local_extents = (lmax - lmin) * 0.5
        extents = local_extents * scale
        local_center = (lmin + lmax) * 0.5
        center_offset = R @ (local_center * scale)
        base_center = position + center_offset
        absR = np.abs(R)
        half_extents = absR @ extents
        aabb_dims = half_extents * 2

        # Collider-specific center offset (local offset scaled/rotated)
        center_vec = self.center if isinstance(self.center, Vector3) else Vector3(self.center)
        local_offset = local_extents * center_vec.to_numpy()
        # Fast zero-check (np.allclose is expensive in multi-contact stacks)
        if (
            abs(float(local_offset[0]))
            + abs(float(local_offset[1]))
            + abs(float(local_offset[2]))
        ) < 1e-12:
            collider_center = base_center
        else:
            collider_center = base_center + (R @ (local_offset * scale))

        # Mesh triangle data is only needed for MESH colliders. Building the
        # model matrix every bounds update was the #1 cost with many cubes.
        if int(getattr(self, "type", -1)) == int(ColliderType.MESH):
            model = obj.transform.get_model_matrix()
            self.mesh_data = (obj3d.mesh.vertices, obj3d.mesh.faces, model)

        self._transform_dirty = False
        self._aabb64 = None
        self._sphere64 = None
        self._c64 = None
        return R, absR, extents, aabb_dims, collider_center

    def update_bounds(self):
        # Base only shared; subs override to add their specific (only needed)
        shared = self._compute_shared()
        if shared is None:
            return
        # (subs extend here)
        pass

    def get_world_sphere(self):
        self.update_bounds()
        return self.sphere

    def get_world_obb(self):
        self.update_bounds()
        return self.obb
    
    def get_world_aabb(self):
        self.update_bounds()
        return self.aabb

    def _get_aabb64(self):
        """Return (min, max) as float64 C-contiguous for fast Cython path, creating cache if needed."""
        if not hasattr(self, '_aabb64') or self._aabb64 is None:
            if self.aabb is None:
                return None
            amin, amax = self.aabb
            self._aabb64 = (
                np.ascontiguousarray(amin, dtype=np.float64),
                np.ascontiguousarray(amax, dtype=np.float64),
            )
        return self._aabb64

    def _get_sphere64(self):
        if not hasattr(self, '_sphere64') or self._sphere64 is None:
            if self.sphere is None:
                return None
            c, r = self.sphere
            self._sphere64 = (np.ascontiguousarray(c, dtype=np.float64), float(r))
        return self._sphere64

    def get_world_cylinder(self):
        self.update_bounds()
        return self.cylinder
    
    def get_mesh_data(self):
        self.update_bounds()
        return self.mesh_data

    # Collision helpers (moved here; collider-centric)
    def check_collision(self, other: 'Collider3D') -> bool:
        if other is None or not self.game_object or not other.game_object:
            return False
        # Use ColliderGroup: IGNORE skips (Trigger=detect/pass, Normal=block)
        if self.group.get_relation(other.group) == CollisionRelation.IGNORE:
            return False
        self.update_bounds()
        other.update_bounds()
        from engine.d3.physics.collision import objects_collide
        return objects_collide(self, other)

    def contains_point(self, point, radius=1.0):
        if not self.game_object:
            return False
        self.update_bounds()
        from engine.d3.physics.collision import collide_point_with_radius
        return collide_point_with_radius(np.array(point, dtype=np.float32), self, radius)

    def OnCollisionEnter(self, other):
        pass

    def OnCollisionExit(self, other):
        pass

    def OnCollisionStay(self, other):
        pass

    def _prepare_bounds_arrays(self):
        """World transform + local mesh AABB as float64 arrays, or None.

        Shared by Cython bounds kernels.  Sets ``_transform_dirty`` False and
        clears ``_aabb64`` / ``_sphere64`` caches when returning a valid pack.
        Caller is responsible for writing shape-specific fields.
        """
        if not self._transform_dirty or not self.game_object:
            return None
        from engine.d3.object3d import Object3D

        obj = self.game_object
        obj3d = obj.get_component(Object3D)
        if not obj3d or obj3d.mesh is None:
            self._transform_dirty = False
            return None

        obj.transform._compute_world_transform()
        position = np.ascontiguousarray(
            obj.transform._world_position.to_numpy(), dtype=np.float64
        )
        R = np.ascontiguousarray(
            obj.transform._world_quaternion.to_rotation_matrix(), dtype=np.float64
        )
        scale = np.ascontiguousarray(
            obj.transform._world_scale.to_numpy(), dtype=np.float64
        )
        lmin = np.ascontiguousarray(obj3d._local_min, dtype=np.float64)
        lmax = np.ascontiguousarray(obj3d._local_max, dtype=np.float64)
        center_vec = self.center if isinstance(self.center, Vector3) else Vector3(self.center)
        center_offset = np.ascontiguousarray(center_vec.to_numpy(), dtype=np.float64)
        return position, R, scale, lmin, lmax, center_offset, obj3d


class BoxCollider3D(Collider3D):
    """Box/OBB collider (replaces old CUBE). Only size/center."""
    
    # Inspector fields
    size = InspectorField(Vector3, default=(1.0, 1.0, 1.0), tooltip="Size of the box collider")

    def __init__(self, center=None, size=None):
        super().__init__()
        if center:
            self.center = Vector3(center) if not isinstance(center, Vector3) else center
        self.size = Vector3(size) if size else Vector3.one()
        self.type = 2  # legacy for compat in collision funcs

    # Override: only Box/OBB (no radius/cylinder)
    def update_bounds(self):
        if _USE_BOUNDS_CYTHON:
            pack = self._prepare_bounds_arrays()
            if pack is None:
                return
            position, R, scale, lmin, lmax, center_offset, _obj3d = pack
            size_vec = self.size if isinstance(self.size, Vector3) else Vector3(self.size)
            size_mul = np.ascontiguousarray(size_vec.to_numpy(), dtype=np.float64)
            center, axes, extents, amin, amax = _cy_box_bounds(
                position, R, scale, lmin, lmax, center_offset, size_mul
            )
            from engine.d3.physics.types import ColliderType
            if int(getattr(self, "type", -1)) == int(ColliderType.MESH):
                model = self.game_object.transform.get_model_matrix()
                self.mesh_data = (_obj3d.mesh.vertices, _obj3d.mesh.faces, model)
            self.obb = (center, axes, extents)
            self.aabb = (amin, amax)
            self._transform_dirty = False
            self._aabb64 = None
            self._sphere64 = None
            self._c64 = None
            return

        shared = self._compute_shared()
        if shared is None:
            return
        R, absR, extents, aabb_dims, collider_center = shared
        # Box-specific
        size_vec = self.size if isinstance(self.size, Vector3) else Vector3(self.size)
        obb_extents = extents * size_vec.to_numpy()
        obb = (collider_center, R, obb_extents)
        half = absR @ obb_extents
        aabb = (collider_center - half, collider_center + half)
        self.obb = obb
        self.aabb = aabb
        # (no sphere/cylinder)


class SphereCollider3D(Collider3D):
    """Sphere collider. Only radius/center."""
    
    # Inspector fields
    radius = InspectorField(float, default=1.0, min_value=0.01, max_value=1000.0, step=0.1, decimals=2, tooltip="Radius of the sphere collider")

    def __init__(self, center=None, radius=1.0):
        super().__init__()
        if center:
            self.center = Vector3(center) if not isinstance(center, Vector3) else center
        self.radius = radius
        self.type = 0  # legacy

    # Override: only Sphere (no size/height)
    def update_bounds(self):
        if _USE_BOUNDS_CYTHON:
            pack = self._prepare_bounds_arrays()
            if pack is None:
                return
            position, R, scale, lmin, lmax, center_offset, obj3d = pack
            center, radius, amin, amax = _cy_sphere_bounds(
                position, R, scale, lmin, lmax, center_offset,
                float(obj3d._local_radius), float(self.radius),
            )
            self.sphere = (center, float(radius))
            self.aabb = (amin, amax)
            self._transform_dirty = False
            self._aabb64 = None
            self._sphere64 = None
            self._c64 = None
            return

        shared = self._compute_shared()
        if shared is None:
            return
        R, absR, extents, aabb_dims, collider_center = shared
        # Sphere-specific
        obj = self.game_object
        from engine.d3.object3d import Object3D
        obj3d = obj.get_component(Object3D)
        radius = obj3d._local_radius * np.max(np.abs(obj.transform._world_scale.to_numpy())) * self.radius
        sphere = (collider_center, float(radius))
        # AABB from sphere approx
        aabb = (collider_center - radius, collider_center + radius)
        self.sphere = sphere
        self.aabb = aabb
        # (no obb/cylinder)


class CapsuleCollider3D(Collider3D):
    """Capsule/cylinder collider. Only radius/height/center."""
    
    # Inspector fields
    radius = InspectorField(float, default=1.0, min_value=0.01, max_value=1000.0, step=0.1, decimals=2, tooltip="Radius of the capsule collider")
    height = InspectorField(float, default=1.0, min_value=0.01, max_value=1000.0, step=0.1, decimals=2, tooltip="Height of the capsule collider")

    def __init__(self, center=None, radius=1.0, height=1.0):
        super().__init__()
        if center:
            self.center = Vector3(center) if not isinstance(center, Vector3) else center
        self.radius = radius
        self.height = height
        self.type = 1  # legacy

    # Override: only Cylinder (no size)
    def update_bounds(self):
        if _USE_BOUNDS_CYTHON:
            pack = self._prepare_bounds_arrays()
            if pack is None:
                return
            position, R, scale, lmin, lmax, center_offset, _obj3d = pack
            center, cyl_r, half_h, amin, amax = _cy_cylinder_bounds(
                position, R, scale, lmin, lmax, center_offset,
                float(self.radius), float(self.height),
            )
            self.cylinder = (center, float(cyl_r), float(half_h))
            self.aabb = (amin, amax)
            self._transform_dirty = False
            self._aabb64 = None
            self._sphere64 = None
            self._c64 = None
            return

        shared = self._compute_shared()
        if shared is None:
            return
        R, absR, extents, aabb_dims, collider_center = shared
        # Cylinder-specific
        obj = self.game_object
        from engine.d3.object3d import Object3D
        obj3d = obj.get_component(Object3D)
        half_ext = (obj3d._local_max - obj3d._local_min) * 0.5 * np.abs(obj.transform._world_scale.to_numpy())
        cyl_radius = float(np.maximum(half_ext[0], half_ext[2])) * self.radius
        half_height = float(half_ext[1]) * self.height
        cylinder = (collider_center, cyl_radius, half_height)
        # AABB approx
        aabb = (collider_center - np.array([cyl_radius, half_height, cyl_radius]), collider_center + np.array([cyl_radius, half_height, cyl_radius]))
        self.cylinder = cylinder
        self.aabb = aabb
        # (no sphere/obb)
