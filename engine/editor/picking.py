"""Viewport picking for the editor: find the object under a screen pixel.

3D picking casts a ray from the editor camera through the pixel and returns
the closest visible mesh, collider, or small marker (lights, cameras).
2D picking returns the topmost sprite or collider under the pixel.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import numpy as np

# Screen-space radius used to pick objects that have no mesh or collider.
MARKER_PICK_PX = 12.0


def _vec3(v) -> np.ndarray:
    if hasattr(v, "to_tuple"):
        v = v.to_tuple()
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if arr.size >= 3:
        return arr[:3].copy()
    out = np.zeros(3, dtype=np.float64)
    out[: arr.size] = arr
    return out


def _component_enabled(comp) -> bool:
    return bool(getattr(comp, "enabled", True))


def screen_ray(window, px: float, py: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return a world-space (origin, unit direction) through pixel (px, py).

    (px, py) are physical pixels with the origin at the top-left, matching
    Window3D.project_point().
    """
    camera = window.active_camera_override or (
        window._current_scene.camera if window._current_scene else window.camera
    )
    if camera is None:
        return None
    width = float(max(1, window.width))
    height = float(max(1, window.height))
    view = np.asarray(camera.get_view_matrix(), dtype=np.float64)
    proj = np.asarray(camera.get_projection_matrix(window.aspect), dtype=np.float64)
    vp = view @ proj
    try:
        inv_vp = np.linalg.inv(vp)
    except np.linalg.LinAlgError:
        return None

    ndc_x = (2.0 * float(px) / width) - 1.0
    ndc_y = 1.0 - (2.0 * float(py) / height)

    def unproject(ndc_z: float) -> Optional[np.ndarray]:
        # Row-vector convention: clip = world @ view @ proj.
        h = np.array([ndc_x, ndc_y, ndc_z, 1.0], dtype=np.float64) @ inv_vp
        if abs(h[3]) < 1e-12:
            return None
        return h[:3] / h[3]

    near_pt = unproject(-1.0)
    far_pt = unproject(1.0)
    if near_pt is None or far_pt is None:
        return None
    direction = far_pt - near_pt
    n = float(np.linalg.norm(direction))
    if n < 1e-12:
        return None
    return near_pt, direction / n


def _ray_mesh(origin: np.ndarray, direction: np.ndarray, obj3d) -> Optional[float]:
    """Distance along the world ray to the closest triangle of *obj3d*."""
    mesh = getattr(obj3d, "mesh", None)
    if mesh is None:
        return None
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.size == 0 or faces.size == 0:
        return None
    go = obj3d.game_object
    if go is None or go.transform is None:
        return None
    model = np.asarray(go.transform.get_model_matrix(), dtype=np.float64)
    try:
        inv_model = np.linalg.inv(model)
    except np.linalg.LinAlgError:
        return None

    local_o = np.append(origin, 1.0) @ inv_model
    local_d = np.append(direction, 0.0) @ inv_model
    o = local_o[:3]
    d = local_d[:3]

    # Broad-phase against the local bounds.
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    pad = 1e-6
    t_enter, t_exit = -math.inf, math.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if o[i] < lo[i] - pad or o[i] > hi[i] + pad:
                return None
            continue
        t0 = (lo[i] - pad - o[i]) / d[i]
        t1 = (hi[i] + pad - o[i]) / d[i]
        if t0 > t1:
            t0, t1 = t1, t0
        t_enter = max(t_enter, t0)
        t_exit = min(t_exit, t1)
        if t_exit < t_enter or t_exit < 0.0:
            return None

    v0 = verts[faces[:, 0]]
    e1 = verts[faces[:, 1]] - v0
    e2 = verts[faces[:, 2]] - v0
    pvec = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    ok = np.abs(det) > 1e-12
    inv_det = np.zeros_like(det)
    inv_det[ok] = 1.0 / det[ok]
    tvec = o - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    ok &= (u >= 0.0) & (u <= 1.0)
    qvec = np.cross(tvec, e1)
    v = (qvec @ d) * inv_det
    ok &= (v >= 0.0) & (u + v <= 1.0)
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det
    ok &= t > 1e-6
    if not np.any(ok):
        return None
    # local_d is the image of the unit world direction, so t is in world units.
    return float(t[ok].min())


def _is_editor_camera_object(window, obj) -> bool:
    cam = getattr(window, "active_camera_override", None)
    return cam is not None and getattr(cam, "game_object", None) is obj


def pick_object_3d(window, px: float, py: float, objects: Optional[Iterable] = None):
    """Return the GameObject under pixel (px, py) in a 3D editor viewport."""
    from engine.d3.object3d import Object3D
    from engine.d3.physics import Collider3D
    from engine.d3.physics.raycast import Ray, raycast

    ray = screen_ray(window, px, py)
    if ray is None:
        return None
    origin, direction = ray
    ray_obj = Ray(origin.astype(np.float64), direction.astype(np.float64))

    if objects is None:
        objects = window._active_objects()

    best = None
    best_t = math.inf
    marker = None
    marker_px = MARKER_PICK_PX
    marker_t = math.inf

    for obj in objects:
        if obj is None or _is_editor_camera_object(window, obj):
            continue
        tr = getattr(obj, "transform", None)
        if tr is None:
            continue

        hit_t = None
        meshes = [m for m in obj.get_components(Object3D)
                  if _component_enabled(m) and getattr(m, "visible", True) and getattr(m, "mesh", None) is not None]
        if meshes:
            for m in meshes:
                try:
                    t = _ray_mesh(origin, direction, m)
                except Exception:
                    t = None
                if t is not None and (hit_t is None or t < hit_t):
                    hit_t = t
        else:
            colliders = [c for c in obj.get_components(Collider3D) if _component_enabled(c)]
            if colliders:
                for c in colliders:
                    try:
                        hit = raycast(ray_obj, c)
                    except Exception:
                        hit = None
                    if hit is None:
                        continue
                    t = float(hit.distance)
                    # A ray that starts inside a volume reports distance 0.
                    if t <= 1e-4:
                        continue
                    if hit_t is None or t < hit_t:
                        hit_t = t
            else:
                # Lights, cameras and empty objects: pick near their origin.
                sp = window.project_point(tuple(_vec3(tr.world_position)))
                if sp is not None:
                    dist_px = math.hypot(sp[0] - px, sp[1] - py)
                    if dist_px <= marker_px:
                        depth = float(np.dot(_vec3(tr.world_position) - origin, direction))
                        if dist_px < marker_px or (abs(dist_px - marker_px) < 1e-9 and depth < marker_t):
                            marker = obj
                            marker_px = dist_px
                            marker_t = depth
                continue

        if hit_t is not None and hit_t < best_t:
            best_t = hit_t
            best = obj

    if marker is not None and marker_t < best_t:
        return marker
    return best


def _point_in_aabb_2d(x: float, y: float, lo, hi) -> bool:
    return float(lo[0]) <= x <= float(hi[0]) and float(lo[1]) <= y <= float(hi[1])


def pick_object_2d(window, px: float, py: float, objects: Optional[Iterable] = None):
    """Return the topmost GameObject under pixel (px, py) in a 2D editor viewport."""
    from engine.d2.object2d import Object2D
    try:
        from engine.d2.physics.collider import Collider2D
    except Exception:
        Collider2D = None

    cam = window._get_active_camera() if hasattr(window, "_get_active_camera") else window.active_camera_override
    if cam is None:
        return None
    world = cam.screen_to_world(px, py)
    wx, wy = float(world.x), float(world.y)

    if objects is None:
        objects = window._active_objects()
    objects = list(objects)

    best = None
    best_key = None
    marker = None
    marker_px = MARKER_PICK_PX

    for index, obj in enumerate(objects):
        if obj is None or _is_editor_camera_object(window, obj):
            continue
        tr = getattr(obj, "transform", None)
        if tr is None:
            continue

        sprite = obj.get_component(Object2D)
        if sprite is not None and _component_enabled(sprite) and getattr(sprite, "visible", True):
            pos = tr.position
            scale = tr.scale_xyz
            sx = float(scale[0]) if hasattr(scale, "__getitem__") else float(scale)
            sy = float(scale[1]) if hasattr(scale, "__getitem__") and len(scale) > 1 else sx
            size = sprite.size
            w = abs(float(size.x) * sx)
            h = abs(float(size.y) * sy)
            rot = tr.rotation
            ang = math.radians(float(rot[2]) if hasattr(rot, "__getitem__") and len(rot) > 2 else 0.0)
            dx = wx - float(pos[0])
            dy = wy - float(pos[1])
            c, s = math.cos(ang), math.sin(ang)
            lx = dx * c + dy * s
            ly = -dx * s + dy * c
            inside = False
            if getattr(sprite, "_shape", "rect") == "circle":
                if w > 1e-9 and h > 1e-9:
                    inside = (lx / (w * 0.5)) ** 2 + (ly / (h * 0.5)) ** 2 <= 1.0
            else:
                inside = abs(lx) <= w * 0.5 and abs(ly) <= h * 0.5
            if inside:
                key = tuple(getattr(sprite, "sort_key", (0, 0))) + (index,)
                if best_key is None or key >= best_key:
                    best, best_key = obj, key
            continue

        colliders = []
        if Collider2D is not None:
            colliders = [c for c in obj.get_components(Collider2D) if _component_enabled(c)]
        if colliders:
            for coll in colliders:
                try:
                    coll.update_bounds()
                    aabb = getattr(coll, "aabb", None)
                except Exception:
                    aabb = None
                if aabb is not None and _point_in_aabb_2d(wx, wy, aabb[0], aabb[1]):
                    key = (0, 0, index)
                    if best_key is None or key >= best_key:
                        best, best_key = obj, key
                    break
            continue

        # Window2D draws from the local transform.
        sp = window.project_point(tuple(_vec3(tr.position)))
        if sp is not None:
            dist_px = math.hypot(sp[0] - px, sp[1] - py)
            if dist_px <= marker_px:
                marker = obj
                marker_px = dist_px

    if best is not None:
        return best
    return marker


def pick_object(window, px: float, py: float, objects: Optional[Iterable] = None):
    """Pick the GameObject under pixel (px, py) for a 3D or 2D editor window."""
    from engine.d2.window2d import Window2D
    if isinstance(window, Window2D):
        return pick_object_2d(window, px, py, objects)
    return pick_object_3d(window, px, py, objects)
