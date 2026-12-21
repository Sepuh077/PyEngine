import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass

from engine.d3.physics.collider import Collider3D
from engine.d3.physics.types import ColliderType
from engine.drawing import get_window

try:
    from engine.cython import CYTHON_ENABLED
    if not CYTHON_ENABLED:
        raise ImportError("Cython disabled via PYENGINE_PURE_PYTHON=1")
    from engine.cython.cy_raycast_3d import (
        ray_sphere_intersection_fast as _cy_ray_sph,
        ray_aabb_intersection_fast as _cy_ray_aabb,
        ray_triangle_intersection_fast as _cy_ray_tri,
        closest_point_on_triangle_fast as _cy_closest_tri,
    )
    _USE_CYTHON = True
except (ImportError, ModuleNotFoundError):
    _USE_CYTHON = False

try:
    from engine.cython import is_module_loaded as _is_mod
    if _is_mod("cy_mesh_bvh"):
        from engine.cython.cy_mesh_bvh import (
            build_bvh as _cy_build_bvh,
            bvh_raycast as _cy_bvh_raycast,
            bvh_sphere_test as _cy_bvh_sphere_test,
        )
        try:
            from engine.cython.cy_mesh_bvh import (
                bvh_sphere_closest as _cy_bvh_sphere_closest,
            )
        except ImportError:
            # Older builds of cy_mesh_bvh may lack the closest-point kernel
            _cy_bvh_sphere_closest = None
        _USE_BVH_CYTHON = True
    else:
        _USE_BVH_CYTHON = False
        _cy_bvh_sphere_test = None
        _cy_bvh_sphere_closest = None
except (ImportError, ModuleNotFoundError):
    _USE_BVH_CYTHON = False
    _cy_bvh_sphere_test = None
    _cy_bvh_sphere_closest = None


def get_or_build_cy_mesh_bvh(collider: Collider3D, vertices, faces):
    """Return cached Cython BVH pack for *collider*, building if needed.

    Returns
    -------
    (verts64, faces32, nb, nc, nts, ntc, ti) or None if Cython BVH is unavailable.

    The pack caches converted float64 / int32 arrays so callers never re-convert
    vertices/faces on every query.
    """
    if not _USE_BVH_CYTHON:
        return None
    cache_key = (id(vertices), id(faces), len(faces))
    pack = getattr(collider, "_cy_bvh_pack", None)
    pack_key = getattr(collider, "_cy_bvh_pack_key", None)
    if pack is not None and pack_key == cache_key:
        return pack
    verts64 = np.ascontiguousarray(vertices, dtype=np.float64)
    faces32 = np.ascontiguousarray(faces, dtype=np.int32)
    nb, nc, nts, ntc, ti = _cy_build_bvh(verts64, faces32)
    pack = (verts64, faces32, nb, nc, nts, ntc, ti)
    collider._cy_bvh_pack = pack
    collider._cy_bvh_pack_key = cache_key
    # Keep legacy attribute names for any external code that inspected them
    collider._cy_bvh = (nb, nc, nts, ntc, ti)
    collider._cy_bvh_key = cache_key
    return pack

@dataclass
class Ray:
    origin: np.ndarray
    direction: np.ndarray

    def __post_init__(self):
        # Ensure direction is normalized
        norm = np.linalg.norm(self.direction)
        if norm > 1e-6:
            self.direction = self.direction / norm
        else:
            self.direction = np.array([0.0, 0.0, 1.0])

@dataclass
class RaycastHit:
    collider: Collider3D
    point: np.ndarray
    normal: np.ndarray
    distance: float

# =========================================================================
# Primitive Intersectors
# =========================================================================

def ray_sphere_intersection(ray: Ray, center: np.ndarray, radius: float) -> Optional[Tuple[float, float]]:
    if _USE_CYTHON:
        return _cy_ray_sph(
            np.ascontiguousarray(ray.origin, dtype=np.float64),
            np.ascontiguousarray(ray.direction, dtype=np.float64),
            np.ascontiguousarray(center, dtype=np.float64),
            radius,
        )
    oc = ray.origin - center
    b = np.dot(oc, ray.direction)
    c = np.dot(oc, oc) - radius * radius
    h = b * b - c
    if h < 0.0: return None
    h = np.sqrt(h)
    return -b - h, -b + h

def _inflate_aabb(min_pt, max_pt, pad: float = 1e-4):
    """Give zero-thickness slabs (floors made from planes) a tiny thickness.

    A plane AABB has min.y == max.y, so the usual t_max <= t_min reject
    treats a real hit as a miss.
    """
    amin = np.array(min_pt, dtype=np.float64, copy=True).reshape(3)
    amax = np.array(max_pt, dtype=np.float64, copy=True).reshape(3)
    for i in range(3):
        if float(amax[i] - amin[i]) < pad:
            mid = 0.5 * (float(amin[i]) + float(amax[i]))
            amin[i] = mid - 0.5 * pad
            amax[i] = mid + 0.5 * pad
    return amin, amax


def ray_aabb_intersection(ray: Ray, min_pt: np.ndarray, max_pt: np.ndarray) -> Optional[Tuple[float, float]]:
    min_pt, max_pt = _inflate_aabb(min_pt, max_pt)
    if _USE_CYTHON:
        return _cy_ray_aabb(
            np.ascontiguousarray(ray.origin, dtype=np.float64),
            np.ascontiguousarray(ray.direction, dtype=np.float64),
            np.ascontiguousarray(min_pt, dtype=np.float64),
            np.ascontiguousarray(max_pt, dtype=np.float64),
        )

    t_min = 0.0
    t_max = float('inf')

    for i in range(3):
        direction = float(ray.direction[i])
        origin = float(ray.origin[i])
        if abs(direction) < 1e-12:
            if origin < float(min_pt[i]) or origin > float(max_pt[i]):
                return None
            continue
        inv_d = 1.0 / direction
        t0 = (float(min_pt[i]) - origin) * inv_d
        t1 = (float(max_pt[i]) - origin) * inv_d
        if inv_d < 0.0:
            t0, t1 = t1, t0
        t_min = max(t0, t_min)
        t_max = min(t1, t_max)
        # Equal t is a hit on a plane; only a crossed interval is a miss.
        if t_max < t_min:
            return None

    return t_min, t_max

def ray_triangle_intersection(ray: Ray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> Optional[Tuple[float, float, float]]:
    if _USE_CYTHON:
        return _cy_ray_tri(
            np.ascontiguousarray(ray.origin, dtype=np.float64),
            np.ascontiguousarray(ray.direction, dtype=np.float64),
            np.ascontiguousarray(v0, dtype=np.float64),
            np.ascontiguousarray(v1, dtype=np.float64),
            np.ascontiguousarray(v2, dtype=np.float64),
        )
    # Möller–Trumbore intersection algorithm
    epsilon = 1e-6
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(ray.direction, edge2)
    a = np.dot(edge1, h)
    
    if -epsilon < a < epsilon:
        return None # Ray parallel to triangle
        
    f = 1.0 / a
    s = ray.origin - v0
    u = f * np.dot(s, h)
    
    if u < 0.0 or u > 1.0:
        return None
        
    q = np.cross(s, edge1)
    v = f * np.dot(ray.direction, q)
    
    if v < 0.0 or u + v > 1.0:
        return None
        
    t = f * np.dot(edge2, q)
    
    if t > epsilon:
        return t, u, v
        
    return None

# =========================================================================
# Collider Raycasts
# =========================================================================

def raycast_sphere(ray: Ray, collider: Collider3D) -> Optional[RaycastHit]:
    center, radius = collider.get_world_sphere()
    hits = ray_sphere_intersection(ray, center, radius)
    
    if not hits: return None
    t1, t2 = hits
    
    t = t1 if t1 >= 0 else (t2 if t2 >= 0 else None)
    if t is None: return None
        
    point = ray.origin + ray.direction * t
    normal = (point - center) / radius
    return RaycastHit(collider, point, normal, t)

def raycast_obb(ray: Ray, collider: Collider3D) -> Optional[RaycastHit]:
    center, axes, extents = collider.get_world_obb()
    extents = np.maximum(np.asarray(extents, dtype=np.float64).reshape(3), 1e-4)

    # Transform ray to OBB local space
    diff = ray.origin - center
    
    # Ray origin in local space
    local_origin = np.array([np.dot(diff, axes[:, i]) for i in range(3)])
    
    # Ray direction in local space
    local_dir = np.array([np.dot(ray.direction, axes[:, i]) for i in range(3)])
    
    # Raycast against AABB in local space
    hits = ray_aabb_intersection(
        Ray(local_origin, local_dir), 
        -extents, 
        extents
    )
    
    if not hits: return None
    t_min, t_max = hits
    
    if t_min < 0: t_min = t_max
    if t_min < 0: return None
    
    point_local = local_origin + local_dir * t_min
    
    # Determine normal in local space (simple AABB normal)
    # Check which face we hit (axis with largest component relative to extent)
    # Or just use the point on surface logic
    
    # Robust normal finding:
    # Find component with largest abs value relative to extent
    # normalized distance from center
    dist_norm = point_local / extents
    idx = np.argmax(np.abs(dist_norm))
    sign = np.sign(dist_norm[idx])
    
    normal_local = np.zeros(3)
    normal_local[idx] = sign
    
    # Transform normal back to world
    normal_world = axes @ normal_local
    point_world = center + axes @ point_local
    
    return RaycastHit(collider, point_world, normal_world, t_min)

def raycast_cylinder(ray: Ray, collider: Collider3D) -> Optional[RaycastHit]:
    # Approximating cylinder raycast is complex.
    # Simplified: transform to local cylinder space (aligned with Y), raycast infinite cylinder + caps
    
    cyl = collider.get_world_cylinder()
    if cyl is None:
        return None
    center, radius, half_height = cyl
    obb = collider.get_world_obb()
    if obb is None:
        axes = np.eye(3, dtype=np.float64)
    else:
        _, axes, _ = obb
    
    # Transform to local space
    diff = ray.origin - center
    local_origin = axes.T @ diff
    local_dir = axes.T @ ray.direction
    
    # 1. Infinite Cylinder intersection (x^2 + z^2 = r^2)
    # P = O + tD
    # (Ox + tDx)^2 + (Oz + tDz)^2 = r^2
    ox, oz = local_origin[0], local_origin[2]
    dx, dz = local_dir[0], local_dir[2]
    
    a = dx*dx + dz*dz
    b = 2 * (ox*dx + oz*dz)
    c = ox*ox + oz*oz - radius*radius
    
    candidates = []
    
    if abs(a) > 1e-6:
        delta = b*b - 4*a*c
        if delta >= 0:
            sqrt_delta = np.sqrt(delta)
            t1 = (-b - sqrt_delta) / (2*a)
            t2 = (-b + sqrt_delta) / (2*a)
            
            for t in [t1, t2]:
                if t >= 0:
                    y = local_origin[1] + local_dir[1] * t
                    if -half_height <= y <= half_height:
                        # Side hit
                        pt_local = local_origin + local_dir * t
                        n_local = np.array([pt_local[0], 0, pt_local[2]]) / radius
                        candidates.append((t, pt_local, n_local))

    # 2. Caps intersection (y = +/- h)
    # y = Oy + tDy => t = (y - Oy) / Dy
    if abs(local_dir[1]) > 1e-6:
        for y_cap in [-half_height, half_height]:
            t = (y_cap - local_origin[1]) / local_dir[1]
            if t >= 0:
                pt_local = local_origin + local_dir * t
                if pt_local[0]**2 + pt_local[2]**2 <= radius**2:
                    # Cap hit
                    n_local = np.array([0, np.sign(y_cap), 0])
                    candidates.append((t, pt_local, n_local))
    
    if not candidates:
        return None
        
    # Find closest positive t
    best = min(candidates, key=lambda x: x[0])
    t, pt_local, n_local = best
    
    pt_world = center + axes @ pt_local
    n_world = axes @ n_local
    
    return RaycastHit(collider, pt_world, n_world, t)

# =========================================================================
# Mesh triangle BVH (local space, rebuilt when mesh data identity changes)
# =========================================================================

class _MeshBVHNode:
    __slots__ = ("min_b", "max_b", "left", "right", "tri_indices")

    def __init__(self, min_b, max_b, left=None, right=None, tri_indices=None):
        self.min_b = min_b
        self.max_b = max_b
        self.left = left
        self.right = right
        self.tri_indices = tri_indices  # list of face indices for leaves


class MeshTriangleBVH:
    """Simple median-split AABB BVH over mesh triangles (local space)."""

    LEAF_SIZE = 8

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        n = len(self.faces)
        if n == 0:
            self.root = None
            return
        # Precompute triangle centroids and bounds
        self._tri_min = np.empty((n, 3), dtype=np.float64)
        self._tri_max = np.empty((n, 3), dtype=np.float64)
        self._centroids = np.empty((n, 3), dtype=np.float64)
        # Pad zero-thickness bounds so flat (coplanar) triangles still
        # produce valid AABBs for ray-slab tests.
        _pad = 1e-5
        for i, face in enumerate(self.faces):
            pts = self.vertices[face]
            tmin = pts.min(axis=0)
            tmax = pts.max(axis=0)
            for a in range(3):
                if tmax[a] - tmin[a] < _pad:
                    tmin[a] -= _pad
                    tmax[a] += _pad
            self._tri_min[i] = tmin
            self._tri_max[i] = tmax
            self._centroids[i] = pts.mean(axis=0)
        indices = list(range(n))
        self.root = self._build(indices)

    def _build(self, indices: List[int]):
        if not indices:
            return None
        tmin = self._tri_min[indices].min(axis=0)
        tmax = self._tri_max[indices].max(axis=0)
        if len(indices) <= self.LEAF_SIZE:
            return _MeshBVHNode(tmin, tmax, tri_indices=indices)
        # Split along longest axis by centroid median
        extent = tmax - tmin
        axis = int(np.argmax(extent))
        indices.sort(key=lambda i: self._centroids[i, axis])
        mid = len(indices) // 2
        if mid == 0 or mid == len(indices):
            return _MeshBVHNode(tmin, tmax, tri_indices=indices)
        left = self._build(indices[:mid])
        right = self._build(indices[mid:])
        return _MeshBVHNode(tmin, tmax, left=left, right=right)

    def raycast(self, ray: Ray) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        """Return (t_local, pt_local, n_local) for closest hit or None."""
        if self.root is None:
            return None
        best = None
        min_dist = float('inf')
        stack = [self.root]
        while stack:
            node = stack.pop()
            if ray_aabb_intersection(ray, node.min_b, node.max_b) is None:
                continue
            if node.tri_indices is not None:
                for fi in node.tri_indices:
                    face = self.faces[fi]
                    v0 = self.vertices[face[0]]
                    v1 = self.vertices[face[1]]
                    v2 = self.vertices[face[2]]
                    hit = ray_triangle_intersection(ray, v0, v1, v2)
                    if hit is None:
                        continue
                    t_local = hit[0]
                    if 0.0 <= t_local < min_dist:
                        min_dist = t_local
                        edge1 = v1 - v0
                        edge2 = v2 - v0
                        n_local = np.cross(edge1, edge2)
                        nlen = np.linalg.norm(n_local)
                        if nlen > 1e-12:
                            n_local = n_local / nlen
                        pt_local = ray.origin + ray.direction * t_local
                        best = (t_local, pt_local, n_local)
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        return best


def _get_or_build_mesh_bvh(collider: Collider3D) -> Optional[MeshTriangleBVH]:
    """Cache a local-space BVH on the collider keyed by mesh_data identity."""
    if collider.mesh_data is None:
        return None
    vertices, faces, _model = collider.mesh_data
    cache_key = (id(vertices), id(faces), len(faces))
    cached = getattr(collider, '_mesh_bvh', None)
    cached_key = getattr(collider, '_mesh_bvh_key', None)
    if cached is not None and cached_key == cache_key:
        return cached
    bvh = MeshTriangleBVH(vertices, faces)
    collider._mesh_bvh = bvh
    collider._mesh_bvh_key = cache_key
    return bvh


def raycast_mesh(ray: Ray, collider: Collider3D) -> Optional[RaycastHit]:
    if collider.mesh_data is None:
        return None
        
    vertices, faces, model_mat = collider.mesh_data
    
    # Transform Ray to Model space (cheaper than transforming all triangles)
    try:
        inv_model = np.linalg.inv(model_mat)
    except np.linalg.LinAlgError:
        return None
        
    # Transform Ray Origin (Point)
    orig_4 = inv_model @ np.append(ray.origin, 1.0)
    local_origin = orig_4[:3]
    
    # Transform Ray Direction (Vector) - ignore translation
    local_dir = (inv_model[:3, :3] @ ray.direction)
    # Normalize local direction (scale changes length)
    local_dir_norm = np.linalg.norm(local_dir)
    if local_dir_norm < 1e-6:
        return None
    local_dir /= local_dir_norm
    
    local_ray = Ray(local_origin, local_dir)

    # BVH-accelerated triangle tests (linear scan for tiny meshes)
    best_hit = None

    # Prefer Cython BVH when available
    if _USE_BVH_CYTHON and len(faces) >= MeshTriangleBVH.LEAF_SIZE:
        pack = get_or_build_cy_mesh_bvh(collider, vertices, faces)
        if pack is not None:
            verts64, faces32, nb, nc, nts, ntc, ti = pack
            result = _cy_bvh_raycast(
                np.ascontiguousarray(local_origin, dtype=np.float64),
                np.ascontiguousarray(local_dir, dtype=np.float64),
                verts64, faces32, nb, nc, nts, ntc, ti,
            )
            if result is not None:
                best_hit = result
    elif len(faces) >= MeshTriangleBVH.LEAF_SIZE:
        bvh = _get_or_build_mesh_bvh(collider)
        if bvh is not None:
            best_hit = bvh.raycast(local_ray)
    else:
        min_dist = float('inf')
        for face in faces:
            v0 = vertices[face[0]]
            v1 = vertices[face[1]]
            v2 = vertices[face[2]]
            hit = ray_triangle_intersection(local_ray, v0, v1, v2)
            if hit:
                t_local = hit[0]
                if t_local < min_dist:
                    min_dist = t_local
                    edge1 = v1 - v0
                    edge2 = v2 - v0
                    n_local = np.cross(edge1, edge2)
                    nlen = np.linalg.norm(n_local)
                    if nlen > 1e-12:
                        n_local = n_local / nlen
                    pt_local = local_origin + local_dir * t_local
                    best_hit = (t_local, pt_local, n_local)

    if not best_hit:
        return None
        
    t_local, pt_local, n_local = best_hit
    
    # Transform back to world
    pt_world_4 = model_mat @ np.append(pt_local, 1.0)
    pt_world = pt_world_4[:3]
    
    # Normal transform (transpose inverse of model matrix upper 3x3)
    norm_mat = inv_model[:3, :3].T
    n_world = norm_mat @ n_local
    nlen = np.linalg.norm(n_world)
    if nlen > 1e-12:
        n_world = n_world / nlen
    
    # Distance: distance from ray origin to hit point
    dist = np.linalg.norm(pt_world - ray.origin)
    
    return RaycastHit(collider, pt_world, n_world, dist)

def raycast(ray: Ray, collider: Collider3D) -> Optional[RaycastHit]:
    """
    Dispatch raycast to specific collider type.
    """
    t = getattr(collider, "type", ColliderType.CUBE)
    
    # Broadphase AABB reject
    aabb = collider.get_world_aabb()
    if aabb is not None:
        min_pt, max_pt = aabb
        if not ray_aabb_intersection(ray, min_pt, max_pt):
            return None
    
    if t == ColliderType.SPHERE:
        return raycast_sphere(ray, collider)
    elif t == ColliderType.CUBE:
        return raycast_obb(ray, collider)
    elif t == ColliderType.CYLINDER:
        return raycast_cylinder(ray, collider)
    elif t == ColliderType.MESH:
        return raycast_mesh(ray, collider)
        
    return raycast_obb(ray, collider) # Fallback

# =========================================================================
# Scene Raycast (Unity-style)
# =========================================================================

def raycast_all(origin: np.ndarray, direction: np.ndarray, objects: List[any], max_distance: float = float('inf')) -> List[RaycastHit]:
    """
    Cast a ray against a list of objects (or a Scene / ColliderBVH) and return all hits sorted by distance.
    """
    get_bvh = getattr(objects, "get_collider_bvh", None)
    if get_bvh is not None:
        return get_bvh().raycast_all(
            origin, direction, max_distance=max_distance, include_ignore_mode=True,
        )
    if hasattr(objects, "raycast_all") and hasattr(objects, "rebuild"):
        return objects.raycast_all(
            origin, direction, max_distance=max_distance, include_ignore_mode=True,
        )
    ray = Ray(np.array(origin, dtype=np.float32), np.array(direction, dtype=np.float32))
    hits = []
    
    for obj in objects:
        cols = []
        if hasattr(obj, "get_components"):
            cols = list(obj.get_components(Collider3D))
        elif hasattr(obj, "collider") and obj.collider is not None:
            cols = [obj.collider]
        elif isinstance(obj, Collider3D):
            cols = [obj]
        for col in cols:
            hit = raycast(ray, col)
            if hit and hit.distance <= max_distance:
                hits.append(hit)
            
    hits.sort(key=lambda h: h.distance)
    return hits

def raycast_closest(origin: np.ndarray, direction: np.ndarray, objects: List[any], max_distance: float = float('inf')) -> Optional[RaycastHit]:
    """
    Return only the closest hit.
    """
    get_bvh = getattr(objects, "get_collider_bvh", None)
    if get_bvh is not None:
        return get_bvh().raycast_closest(
            origin, direction, max_distance=max_distance, include_ignore_mode=True,
        )
    if hasattr(objects, "raycast_closest") and hasattr(objects, "rebuild"):
        return objects.raycast_closest(
            origin, direction, max_distance=max_distance, include_ignore_mode=True,
        )
    hits = raycast_all(origin, direction, objects, max_distance)
    return hits[0] if hits else None


def debug_raycast(ray: Ray, length: float = 10.0, color: Tuple[float, float, float] = (1.0, 0.0, 0.0), width: float = 1.0):
    """
    Draw a ray in the 3D world using the window's debug/collider shader.
    Must be called during the render loop (e.g. in on_draw).
    """
    window = get_window()
    if window is None or not hasattr(window, '_ctx') or not hasattr(window, '_collider_program'):
        return

    start = ray.origin
    end = ray.origin + ray.direction * length
    
    # Create simple line VBO
    vertices = np.array([
        start[0], start[1], start[2],
        end[0], end[1], end[2]
    ], dtype=np.float32)
    
    vbo = window._ctx.buffer(vertices.tobytes())
    vao = window._ctx.vertex_array(
        window._collider_program,
        [(vbo, '3f', 'in_position')]
    )
    
    # Setup uniforms
    if window.current_scene:
        camera = window.current_scene.camera
    else:
        camera = window.camera
        
    view = camera.get_view_matrix()
    proj = camera.get_projection_matrix(window.aspect)
    
    # Vertices are in World Space, so Model matrix is Identity.
    # MVP = View * Proj (assuming row-major multiplication convention from Window3D)
    mvp = view @ proj
    
    window._collider_program['mvp'].write(mvp.tobytes())
    window._collider_program['color'].value = color
    
    # Draw (disable depth test to see through objects)
    ctx = window._ctx
    ctx.disable(ctx.DEPTH_TEST)
    ctx.line_width = width
    vao.render(ctx.LINES)
    ctx.enable(ctx.DEPTH_TEST)
    
    # Cleanup
    vao.release()
    vbo.release()
