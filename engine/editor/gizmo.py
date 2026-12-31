"""Transform gizmos for the editor viewport: move, rotate and scale.

When one or more game-objects are selected the active gizmo appears at the
average world position of the selection.  Dragging a handle moves, rotates or
scales the selection.  All drags are computed in world space and converted
back into each object's local transform, so parented objects behave correctly.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from engine.log import log_ignored

if TYPE_CHECKING:
    from engine.gameobject import GameObject

# ── Axis identifiers ────────────────────────────────────────────────
AXIS_NONE   = 0
AXIS_X      = 1
AXIS_Y      = 2
AXIS_Z      = 3
AXIS_CENTER = 4

MODE_TRANSLATE = "translate"
MODE_ROTATE    = "rotate"
MODE_SCALE     = "scale"
GIZMO_MODES = (MODE_TRANSLATE, MODE_ROTATE, MODE_SCALE)

# Arrow colours                      normal              highlight
_COLORS = {
    AXIS_X: ((0.90, 0.20, 0.20), (1.00, 0.55, 0.55)),
    AXIS_Y: ((0.20, 0.85, 0.20), (0.55, 1.00, 0.55)),
    AXIS_Z: ((0.25, 0.55, 1.00), (0.60, 0.78, 1.00)),
    AXIS_CENTER: ((0.85, 0.85, 0.85), (1.00, 0.90, 0.30)),
}

# World-space unit directions
_DIRECTIONS = {
    AXIS_X: np.array([1, 0, 0], dtype=np.float32),
    AXIS_Y: np.array([0, 1, 0], dtype=np.float32),
    AXIS_Z: np.array([0, 0, 1], dtype=np.float32),
}

_AXIS_INDEX = {AXIS_X: 0, AXIS_Y: 1, AXIS_Z: 2}


def _vec3(v) -> np.ndarray:
    if hasattr(v, "to_tuple"):
        v = v.to_tuple()
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    out = np.zeros(3, dtype=np.float64)
    n = min(3, arr.size)
    out[:n] = arr[:n]
    return out


def _is_2d_window(window) -> bool:
    from engine.d2.window2d import Window2D
    return isinstance(window, Window2D)


def _gizmo_camera(window):
    if _is_2d_window(window) and hasattr(window, "_get_active_camera"):
        return window._get_active_camera()
    return window.active_camera_override or (
        window._current_scene.camera if window._current_scene else window.camera
    )


def _view_projection(window, camera) -> np.ndarray:
    """Row-vector view-projection matrix: clip = [x, y, z, 1] @ vp.

    Uploading this matrix to ModernGL without a transpose matches the
    engine's row-vector convention in both 3D and 2D windows.
    """
    view = np.asarray(camera.get_view_matrix(), dtype=np.float64)
    if _is_2d_window(window) or view.shape == (3, 3):
        view4 = np.eye(4, dtype=np.float64)
        if view.shape == (3, 3):
            view4[:2, :2] = view[:2, :2]
            view4[:2, 3] = view[:2, 2]
        else:
            view4 = view.copy()
        try:
            proj = np.asarray(camera.get_projection_matrix(), dtype=np.float64)
        except TypeError:
            proj = np.asarray(camera.get_projection_matrix(window.aspect), dtype=np.float64)
        # Window2D uploads projection raw and view transposed; the equivalent
        # row-vector product is (proj @ view4).T.
        return (proj @ view4).T
    proj = np.asarray(camera.get_projection_matrix(window.aspect), dtype=np.float64)
    return view @ proj


def _upload_mvp(prog, mvp) -> None:
    # Engine matrices are row-vector; ModernGL reads them as column-major,
    # so upload without a transpose (same as Window3D.draw_collider).
    prog['mvp'].write(np.ascontiguousarray(mvp, dtype=np.float32).tobytes())


def _screen_ray(window, px: float, py: float):
    camera = _gizmo_camera(window)
    if camera is None:
        return None
    vp = _view_projection(window, camera)
    try:
        inv_vp = np.linalg.inv(vp)
    except np.linalg.LinAlgError:
        return None
    width = float(max(1, window.width))
    height = float(max(1, window.height))
    ndc_x = (2.0 * float(px) / width) - 1.0
    ndc_y = 1.0 - (2.0 * float(py) / height)

    def unproject(ndc_z):
        h = np.array([ndc_x, ndc_y, ndc_z, 1.0], dtype=np.float64) @ inv_vp
        if abs(h[3]) < 1e-12:
            return None
        return h[:3] / h[3]

    a = unproject(-1.0)
    b = unproject(1.0)
    if a is None or b is None:
        return None
    d = b - a
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return None
    return a, d / n


def _ray_axis_param(origin, direction, axis_origin, axis_dir) -> Optional[float]:
    """Parameter t of the point on axis_origin + t*axis_dir closest to the ray."""
    w0 = axis_origin - origin
    b = float(np.dot(axis_dir, direction))
    d = float(np.dot(axis_dir, w0))
    e = float(np.dot(direction, w0))
    denom = 1.0 - b * b
    if abs(denom) < 1e-6:
        return None
    return (b * e - d) / denom


def _ray_plane(origin, direction, plane_origin, normal) -> Optional[np.ndarray]:
    denom = float(np.dot(direction, normal))
    if abs(denom) < 1e-6:
        return None
    t = float(np.dot(plane_origin - origin, normal)) / denom
    return origin + direction * t


def _camera_forward(camera) -> np.ndarray:
    try:
        go = camera.game_object
        fwd = _vec3(go.transform.forward)
        n = np.linalg.norm(fwd)
        if n > 1e-9:
            return fwd / n
    except Exception:
        log_ignored("editor.gizmo: camera forward")
    return np.array([0.0, 0.0, -1.0])


def _world_quat(transform):
    transform.get_model_matrix()
    return transform._world_quaternion


def _local_axes(transform) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.asarray(transform.rotation_matrix, dtype=np.float64)
    x = r[:, 0].copy()
    y = r[:, 1].copy()
    z = r[:, 2].copy()
    return x / (np.linalg.norm(x) + 1e-12), y / (np.linalg.norm(y) + 1e-12), z / (np.linalg.norm(z) + 1e-12)


def _rotate_vec(v, axis, angle) -> np.ndarray:
    """Rotate vector v around unit axis by angle (radians), right-handed."""
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def _top_level(objects):
    """Drop objects whose ancestor is also in *objects*."""
    ids = {id(o.transform) for o in objects}
    result = []
    for o in objects:
        p = o.transform.parent
        nested = False
        while p is not None:
            if id(p) in ids:
                nested = True
                break
            p = p.parent
        if not nested:
            result.append(o)
    return result


def _build_cone_mesh(segments: int = 12) -> np.ndarray:
    """Return (N, 3) float32 vertices for a cone of height=1, base-radius=1,
    tip at (0, 1, 0), base centred at origin.  Triangle soup (no indexing)."""
    verts = []
    tip = np.array([0, 1, 0], dtype=np.float32)
    for i in range(segments):
        a0 = 2 * math.pi * i / segments
        a1 = 2 * math.pi * (i + 1) / segments
        b0 = np.array([math.cos(a0), 0, math.sin(a0)], dtype=np.float32)
        b1 = np.array([math.cos(a1), 0, math.sin(a1)], dtype=np.float32)
        verts += [tip, b0, b1]
        verts += [np.zeros(3, dtype=np.float32), b1, b0]
    return np.array(verts, dtype=np.float32)


_CONE_VERTS = _build_cone_mesh(12)


def _build_cube_mesh() -> np.ndarray:
    """Triangle soup for a unit cube centred at the origin."""
    c = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ], dtype=np.float32)
    faces = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (3, 6, 2), (3, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    verts = []
    for f in faces:
        verts += [c[f[0]], c[f[1]], c[f[2]]]
    return np.array(verts, dtype=np.float32)


_CUBE_VERTS = _build_cube_mesh()


class _OverlayState:
    """Turn depth testing and face culling off for an overlay, then restore them."""

    _gl = None

    def __init__(self, ctx):
        import moderngl
        self._moderngl = moderngl
        self.ctx = ctx
        self.depth_test = True
        self.cull_face = False
        self.depth_write = True

    @classmethod
    def _gl_lib(cls):
        if cls._gl is None:
            import ctypes
            import sys
            if sys.platform == "win32":
                lib = ctypes.WinDLL("opengl32")
            elif sys.platform == "darwin":
                lib = ctypes.CDLL("/System/Library/Frameworks/OpenGL.framework/OpenGL")
            else:
                lib = ctypes.CDLL("libGL.so.1")
            lib.glIsEnabled.argtypes = [ctypes.c_uint]
            lib.glIsEnabled.restype = ctypes.c_ubyte
            lib.glGetBooleanv.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_ubyte)]
            lib.glDepthMask.argtypes = [ctypes.c_ubyte]
            cls._gl = lib
        return cls._gl

    def begin(self):
        import ctypes
        gl = self._gl_lib()
        self.depth_test = bool(gl.glIsEnabled(0x0B71))
        self.cull_face = bool(gl.glIsEnabled(0x0B44))
        mask = ctypes.c_ubyte()
        gl.glGetBooleanv(0x0B72, ctypes.byref(mask))
        self.depth_write = bool(mask.value)
        self.ctx.disable(self._moderngl.DEPTH_TEST | self._moderngl.CULL_FACE)
        gl.glDepthMask(0)

    def restore(self):
        gl = self._gl_lib()
        gl.glDepthMask(1 if self.depth_write else 0)
        if self.depth_test:
            self.ctx.enable(self._moderngl.DEPTH_TEST)
        else:
            self.ctx.disable(self._moderngl.DEPTH_TEST)
        if self.cull_face:
            self.ctx.enable(self._moderngl.CULL_FACE)
        else:
            self.ctx.disable(self._moderngl.CULL_FACE)


class TransformGizmo:
    """Move / rotate / scale gizmo shared by the 3D and 2D editor views."""

    SHAFT_LENGTH    = 1.0
    CONE_HEIGHT     = 0.22
    CONE_RADIUS     = 0.07
    CUBE_SIZE       = 0.12
    HIT_RADIUS_PX   = 10
    SCREEN_SIZE_PX  = 110
    RING_SEGMENTS   = 48

    _AXES = (AXIS_X, AXIS_Y, AXIS_Z)
    _IS_2D = False

    def __init__(self):
        self.mode: str = MODE_TRANSLATE
        self.active_axis: int = AXIS_NONE
        self.hovered_axis: int = AXIS_NONE
        self._dragging: bool = False
        self._drag_start_mouse: Optional[Tuple[int, int]] = None
        self._drag_objects: List['GameObject'] = []
        self._drag_start_positions: List[np.ndarray] = []
        self._drag_start_world: List[np.ndarray] = []
        self._drag_start_local: List[tuple] = []
        self._drag_center = np.zeros(3)
        self._drag_start_t = 0.0
        self._drag_start_vec = None
        self._drag_axes = {}
        self._drag_angle = 0.0
        self._drag_last_vec = None

        self._cone_vbo = None
        self._cone_vao = None
        self._cube_vbo = None
        self._cube_vao = None
        self._line_vbo = None
        self._line_vao = None
        self._line_capacity = 0
        self._gpu_ready = False
        self._gpu_ctx = None

    # ── Mode ────────────────────────────────────────────────────────
    def set_mode(self, mode: str) -> None:
        if mode not in GIZMO_MODES:
            raise ValueError(f"unknown gizmo mode: {mode}")
        if self._dragging:
            self.end_drag()
        self.mode = mode
        self.hovered_axis = AXIS_NONE

    # ── GPU ─────────────────────────────────────────────────────────
    def _ensure_gpu(self, ctx, program) -> None:
        if self._gpu_ready and self._gpu_ctx is ctx:
            return
        self._cone_vbo = ctx.buffer(_CONE_VERTS.tobytes())
        self._cone_vao = ctx.vertex_array(program, [(self._cone_vbo, '3f', 'in_position')])
        self._cube_vbo = ctx.buffer(_CUBE_VERTS.tobytes())
        self._cube_vao = ctx.vertex_array(program, [(self._cube_vbo, '3f', 'in_position')])
        self._line_capacity = 512
        self._line_vbo = ctx.buffer(reserve=self._line_capacity * 12)
        self._line_vao = ctx.vertex_array(program, [(self._line_vbo, '3f', 'in_position')])
        self._gpu_ready = True
        self._gpu_ctx = ctx

    def _draw_lines(self, prog, vp, points: np.ndarray, color, width: float) -> None:
        pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        if len(pts) < 2:
            return
        if len(pts) > self._line_capacity:
            self._line_vao.release()
            self._line_vbo.release()
            self._line_capacity = len(pts) * 2
            self._line_vbo = self._gpu_ctx.buffer(reserve=self._line_capacity * 12)
            self._line_vao = self._gpu_ctx.vertex_array(prog, [(self._line_vbo, '3f', 'in_position')])
        self._line_vbo.write(pts.tobytes())
        _upload_mvp(prog, vp)
        prog['color'].value = tuple(float(c) for c in color)
        self._gpu_ctx.line_width = width
        self._line_vao.render(0x0001, vertices=len(pts))

    def _draw_solid(self, prog, vao, model, vp, color) -> None:
        import moderngl
        _upload_mvp(prog, model @ vp)
        prog['color'].value = tuple(float(c) for c in color)
        vao.render(moderngl.TRIANGLES)

    # ── Geometry helpers ────────────────────────────────────────────
    def _drawn_position(self, obj) -> np.ndarray:
        """Position at which *obj* is drawn in this view."""
        return _vec3(obj.transform.world_position)

    def _set_drawn_position(self, obj, pos) -> None:
        obj.transform.world_position = (float(pos[0]), float(pos[1]), float(pos[2]))

    def _drawn_axes(self, obj) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _local_axes(obj.transform)

    def _center(self, objects) -> np.ndarray:
        return np.mean([self._drawn_position(o) for o in objects], axis=0)

    def _axis_direction(self, axis_id: int, objects) -> np.ndarray:
        if self.mode == MODE_SCALE and objects:
            axes = self._drawn_axes(objects[0])
            return np.asarray(axes[_AXIS_INDEX[axis_id]], dtype=np.float64)
        return np.asarray(_DIRECTIONS[axis_id], dtype=np.float64)

    def _screen_scale(self, world_pos, camera, window) -> float:
        """World-space factor so the gizmo keeps a constant on-screen size."""
        sp0 = window.project_point(tuple(world_pos))
        if sp0 is None:
            return 1.0
        best = 0.0
        for d in _DIRECTIONS.values():
            sp1 = window.project_point(tuple(world_pos + d))
            if sp1 is None:
                continue
            best = max(best, math.hypot(sp1[0] - sp0[0], sp1[1] - sp0[1]))
        pixels_per_unit = max(best, 0.0001)
        return self.SCREEN_SIZE_PX / pixels_per_unit

    @staticmethod
    def _cone_model(base_pos, direction, height, radius) -> np.ndarray:
        """Row-vector 4×4 model matrix: unit-cone → scaled/rotated/translated."""
        d = np.asarray(direction, dtype=np.float64)
        d = d / (np.linalg.norm(d) + 1e-9)
        if abs(d[1]) < 0.99:
            up = np.array([0, 1, 0], dtype=np.float64)
        else:
            up = np.array([1, 0, 0], dtype=np.float64)
        right = np.cross(up, d)
        right /= np.linalg.norm(right) + 1e-9
        up2 = np.cross(d, right)

        R = np.eye(4, dtype=np.float64)
        R[0, :3] = right * radius
        R[1, :3] = d * height
        R[2, :3] = up2 * radius
        T = np.eye(4, dtype=np.float64)
        T[3, :3] = base_pos
        return (R @ T).astype(np.float32)

    def _cube_model(self, center, size, axes=None) -> np.ndarray:
        if axes is None:
            axes = (_DIRECTIONS[AXIS_X], _DIRECTIONS[AXIS_Y], _DIRECTIONS[AXIS_Z])
        m = np.eye(4, dtype=np.float64)
        m[0, :3] = np.asarray(axes[0]) * size
        m[1, :3] = np.asarray(axes[1]) * size
        m[2, :3] = np.asarray(axes[2]) * size
        m[3, :3] = center
        return m.astype(np.float32)

    def _ring_points(self, center, axis, radius, segments=None) -> np.ndarray:
        segments = segments or self.RING_SEGMENTS
        axis = np.asarray(axis, dtype=np.float64)
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        helper = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(axis, helper)
        u /= np.linalg.norm(u) + 1e-12
        v = np.cross(axis, u)
        pts = []
        for i in range(segments + 1):
            a = 2.0 * math.pi * i / segments
            pts.append(center + radius * (math.cos(a) * u + math.sin(a) * v))
        return np.asarray(pts, dtype=np.float64)

    def _color(self, axis_id):
        hot = (axis_id == self.active_axis) or (axis_id == self.hovered_axis)
        return _COLORS[axis_id][1] if hot else _COLORS[axis_id][0]

    # ── Drawing ─────────────────────────────────────────────────────
    def draw(self, window, objects: List['GameObject']) -> None:
        if not objects:
            return
        import moderngl

        ctx = window._ctx
        prog = window._collider_program
        self._ensure_gpu(ctx, prog)

        camera = _gizmo_camera(window)
        if not camera:
            return

        center = self._center(objects)
        scale = self._screen_scale(center, camera, window)
        vp = _view_projection(window, camera)

        # Draw the gizmo on top of the scene.  ModernGL uses its own flag bits,
        # so the raw GL_DEPTH_TEST enum (0x0B71) would leave depth testing on
        # and the selected object's geometry would hide the gizmo.
        state = _OverlayState(ctx)
        state.begin()
        try:
            if self.mode == MODE_ROTATE:
                self._draw_rotate(window, objects, center, scale, vp, camera)
            elif self.mode == MODE_SCALE:
                self._draw_scale(window, objects, center, scale, vp)
            else:
                self._draw_translate(window, objects, center, scale, vp)
        finally:
            ctx.line_width = 1.0
            state.restore()

    def _draw_translate(self, window, objects, center, scale, vp) -> None:
        prog = window._collider_program
        for axis_id in self._AXES:
            direction = self._axis_direction(axis_id, objects)
            color = self._color(axis_id)
            hot = (axis_id == self.active_axis) or (axis_id == self.hovered_axis)
            shaft_end = center + direction * self.SHAFT_LENGTH * scale
            self._draw_lines(prog, vp, np.array([center, shaft_end]), color, 3.0 if hot else 2.0)
            h = self.CONE_HEIGHT * scale
            r = self.CONE_RADIUS * scale
            model = self._cone_model(shaft_end, direction, h, r)
            self._draw_solid(prog, self._cone_vao, model, vp, color)
        # Center handle
        model = self._cube_model(center, self.CUBE_SIZE * scale)
        self._draw_solid(prog, self._cube_vao, model, vp, self._color(AXIS_CENTER))

    def _draw_scale(self, window, objects, center, scale, vp) -> None:
        prog = window._collider_program
        axes = self._drawn_axes(objects[0]) if objects else None
        for axis_id in self._AXES:
            direction = self._axis_direction(axis_id, objects)
            color = self._color(axis_id)
            hot = (axis_id == self.active_axis) or (axis_id == self.hovered_axis)
            shaft_end = center + direction * self.SHAFT_LENGTH * scale
            self._draw_lines(prog, vp, np.array([center, shaft_end]), color, 3.0 if hot else 2.0)
            model = self._cube_model(shaft_end, self.CUBE_SIZE * scale, axes)
            self._draw_solid(prog, self._cube_vao, model, vp, color)
        model = self._cube_model(center, self.CUBE_SIZE * scale, axes)
        self._draw_solid(prog, self._cube_vao, model, vp, self._color(AXIS_CENTER))

    def _draw_rotate(self, window, objects, center, scale, vp, camera) -> None:
        prog = window._collider_program
        radius = self.SHAFT_LENGTH * scale
        fwd = _camera_forward(camera) if not self._IS_2D else np.array([0.0, 0.0, -1.0])
        for axis_id in self._rotate_axes():
            axis = self._axis_direction(axis_id, objects)
            ring = self._ring_points(center, axis, radius)
            hot = (axis_id == self.active_axis) or (axis_id == self.hovered_axis)
            color = self._color(axis_id)
            front = []
            back = []
            for i in range(len(ring) - 1):
                a, b = ring[i], ring[i + 1]
                mid = 0.5 * (a + b) - center
                if self._IS_2D or float(np.dot(mid, fwd)) <= 0.0:
                    front.extend((a, b))
                else:
                    back.extend((a, b))
            if back:
                dim = tuple(c * 0.45 for c in color)
                self._draw_lines(prog, vp, np.asarray(back), dim, 1.5)
            if front:
                self._draw_lines(prog, vp, np.asarray(front), color, 3.0 if hot else 2.0)
        if not self._IS_2D:
            # Outer view-aligned ring for free rotation.
            ring = self._ring_points(center, fwd, radius * 1.15)
            segs = []
            for i in range(len(ring) - 1):
                segs.extend((ring[i], ring[i + 1]))
            self._draw_lines(prog, vp, np.asarray(segs), self._color(AXIS_CENTER), 1.5)

    def _rotate_axes(self):
        return self._AXES

    # ── Hit testing ─────────────────────────────────────────────────
    def hit_test(self, mx: int, my: int, window, objects: List['GameObject']) -> int:
        if not objects:
            return AXIS_NONE
        camera = _gizmo_camera(window)
        if not camera:
            return AXIS_NONE

        center = self._center(objects)
        scale = self._screen_scale(center, camera, window)
        origin_scr = window.project_point(tuple(center))
        if origin_scr is None:
            return AXIS_NONE

        if self.mode == MODE_ROTATE:
            return self._hit_rotate(mx, my, window, objects, center, scale, camera)

        center_dist = math.hypot(mx - origin_scr[0], my - origin_scr[1])
        if center_dist <= self.HIT_RADIUS_PX:
            return AXIS_CENTER

        best_axis = AXIS_NONE
        best_dist = float(self.HIT_RADIUS_PX)
        extra = self.CONE_HEIGHT if self.mode == MODE_TRANSLATE else 0.0
        for axis_id in self._AXES:
            direction = self._axis_direction(axis_id, objects)
            tip_world = center + direction * (self.SHAFT_LENGTH + extra) * scale
            tip_scr = window.project_point(tuple(tip_world))
            if tip_scr is None:
                continue
            seg_len = math.hypot(tip_scr[0] - origin_scr[0], tip_scr[1] - origin_scr[1])
            if seg_len < 6.0:
                continue
            dist = _point_to_segment_dist(mx, my, origin_scr[0], origin_scr[1], tip_scr[0], tip_scr[1])
            if dist < best_dist:
                best_dist = dist
                best_axis = axis_id
        return best_axis

    def _hit_rotate(self, mx, my, window, objects, center, scale, camera) -> int:
        radius = self.SHAFT_LENGTH * scale
        best_axis = AXIS_NONE
        best_dist = float(self.HIT_RADIUS_PX)
        fwd = _camera_forward(camera) if not self._IS_2D else np.array([0.0, 0.0, -1.0])
        for axis_id in self._rotate_axes():
            axis = self._axis_direction(axis_id, objects)
            ring = self._ring_points(center, axis, radius)
            prev = None
            for p in ring:
                sp = window.project_point(tuple(p))
                if sp is not None and prev is not None:
                    mid = p - center
                    if self._IS_2D or float(np.dot(mid, fwd)) <= 0.0:
                        dist = _point_to_segment_dist(mx, my, prev[0], prev[1], sp[0], sp[1])
                        if dist < best_dist:
                            best_dist = dist
                            best_axis = axis_id
                prev = sp
        if not self._IS_2D and best_axis == AXIS_NONE:
            ring = self._ring_points(center, fwd, radius * 1.15)
            prev = None
            for p in ring:
                sp = window.project_point(tuple(p))
                if sp is not None and prev is not None:
                    dist = _point_to_segment_dist(mx, my, prev[0], prev[1], sp[0], sp[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_axis = AXIS_CENTER
                prev = sp
        return best_axis

    # ── Drag logic ──────────────────────────────────────────────────
    def begin_drag(self, axis: int, mx: int, my: int, objects: List['GameObject'], window=None) -> None:
        self.active_axis = axis
        self._dragging = True
        self._drag_start_mouse = (mx, my)
        self._drag_objects = _top_level(list(objects))
        self._drag_start_local = []
        self._drag_start_world = []
        self._drag_start_positions = []
        self._drag_start_rot = []
        self._drag_start_scale = []
        for o in self._drag_objects:
            tr = o.transform
            local = (
                tuple(float(x) for x in _vec3(tr.position)),
                tuple(float(x) for x in tr.rotation),
                tuple(float(x) for x in _vec3(tr.scale_xyz)),
            )
            self._drag_start_local.append(local)
            self._drag_start_positions.append(_vec3(tr.position))
            self._drag_start_world.append(self._drawn_position(o))
            self._drag_start_rot.append(self._drawn_rotation_matrix(o))
            self._drag_start_scale.append(_vec3(tr.scale_xyz))
        self._drag_center = self._center(objects)
        self._drag_axes = {a: self._axis_direction(a, objects) for a in (AXIS_X, AXIS_Y, AXIS_Z)}
        self._drag_start_t = 0.0
        self._drag_angle = 0.0
        self._drag_last_vec = None
        self._drag_start_vec = None
        self._drag_window = window
        if window is not None and axis != AXIS_NONE:
            ray = _screen_ray(window, mx, my)
            if ray is not None:
                if axis in self._drag_axes:
                    t = _ray_axis_param(ray[0], ray[1], self._drag_center, self._drag_axes[axis])
                    self._drag_start_t = 0.0 if t is None else t
                if self.mode == MODE_ROTATE:
                    self._drag_start_vec = self._rotate_vector(window, mx, my, axis)
                    self._drag_last_vec = self._drag_start_vec

    def snapshot_local(self):
        """Local transforms captured at the start of the current drag."""
        return list(zip(self._drag_objects, self._drag_start_local))

    def update_drag(self, mx: int, my: int, window) -> None:
        if not self._dragging or self.active_axis == AXIS_NONE:
            return
        camera = _gizmo_camera(window)
        if not camera:
            return
        if self.mode == MODE_ROTATE:
            self._update_rotate(mx, my, window, camera)
        elif self.mode == MODE_SCALE:
            self._update_scale(mx, my, window, camera)
        else:
            self._update_translate(mx, my, window, camera)

    def _axis_delta(self, mx, my, window) -> Optional[float]:
        axis = self.active_axis
        direction = self._drag_axes.get(axis)
        if direction is None:
            return None
        ray = _screen_ray(window, mx, my)
        if ray is not None:
            t = _ray_axis_param(ray[0], ray[1], self._drag_center, direction)
            if t is not None:
                return t - self._drag_start_t
        # Fallback: screen-space projection of the axis.
        ref_pos = self._drag_center
        sp0 = window.project_point(tuple(ref_pos))
        sp1 = window.project_point(tuple(ref_pos + direction))
        if sp0 is None or sp1 is None:
            return None
        axis_scr = np.array([sp1[0] - sp0[0], sp1[1] - sp0[1]], dtype=np.float64)
        axis_len_sq = float(np.dot(axis_scr, axis_scr))
        if axis_len_sq < 1e-9:
            return None
        mouse_delta = np.array([mx - self._drag_start_mouse[0], my - self._drag_start_mouse[1]], dtype=np.float64)
        return float(np.dot(mouse_delta, axis_scr)) / axis_len_sq

    def _plane_offset(self, mx, my, window, camera) -> Optional[np.ndarray]:
        """World-space offset of the cursor on the view plane through the gizmo centre."""
        if self._IS_2D:
            normal = np.array([0.0, 0.0, 1.0])
        else:
            normal = _camera_forward(camera)
        start = _screen_ray(window, *self._drag_start_mouse)
        now = _screen_ray(window, mx, my)
        if start is None or now is None:
            return None
        a = _ray_plane(start[0], start[1], self._drag_center, normal)
        b = _ray_plane(now[0], now[1], self._drag_center, normal)
        if a is None or b is None:
            return None
        return b - a

    def _update_translate(self, mx, my, window, camera) -> None:
        axis = self.active_axis
        if axis == AXIS_CENTER:
            world_offset = self._plane_offset(mx, my, window, camera)
            if world_offset is None:
                return
        else:
            t = self._axis_delta(mx, my, window)
            if t is None:
                return
            world_offset = self._drag_axes[axis] * t
        for obj, start_world in zip(self._drag_objects, self._drag_start_world):
            self._set_drawn_position(obj, start_world + world_offset)

    def _rotate_vector(self, window, mx, my, axis_id):
        camera = _gizmo_camera(window)
        ray = _screen_ray(window, mx, my)
        if ray is None:
            return None
        if axis_id == AXIS_CENTER:
            normal = _camera_forward(camera) if not self._IS_2D else np.array([0.0, 0.0, 1.0])
        else:
            normal = self._drag_axes[axis_id]
        hit = _ray_plane(ray[0], ray[1], self._drag_center, normal)
        if hit is None:
            return None
        v = hit - self._drag_center
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return None
        return v / n

    def _update_rotate(self, mx, my, window, camera) -> None:
        from engine.types.quaternion import Quaternion
        axis = self.active_axis
        if axis == AXIS_CENTER:
            normal = _camera_forward(camera) if not self._IS_2D else np.array([0.0, 0.0, 1.0])
        else:
            normal = self._drag_axes[axis]
        current = self._rotate_vector(window, mx, my, axis)
        if current is None or self._drag_last_vec is None:
            return
        last = self._drag_last_vec
        sin_a = float(np.dot(normal, np.cross(last, current)))
        cos_a = float(np.dot(last, current))
        self._drag_angle += math.atan2(sin_a, cos_a)
        self._drag_last_vec = current
        angle = self._drag_angle
        delta_q = Quaternion.from_axis_angle(tuple(normal), angle)
        for obj, start_world, start_rot in zip(self._drag_objects, self._drag_start_world, self._drag_start_rot):
            offset = _rotate_vec(start_world - self._drag_center, normal, angle)
            self._set_drawn_position(obj, self._drag_center + offset)
            start_q = Quaternion.from_rotation_matrix(start_rot)
            new_q = delta_q * start_q
            self._set_drawn_rotation(obj, new_q)

    def _update_scale(self, mx, my, window, camera) -> None:
        axis = self.active_axis
        if axis == AXIS_CENTER:
            # Uniform scale from the cursor's distance change along the view plane.
            offset = self._plane_offset(mx, my, window, camera)
            if offset is None:
                return
            scale = self._screen_scale(self._drag_center, camera, window)
            # Positive screen-right / screen-up drag grows.
            dx = float(mx - self._drag_start_mouse[0])
            dy = float(self._drag_start_mouse[1] - my)
            factor = 1.0 + (dx + dy) / float(self.SCREEN_SIZE_PX)
            factor = max(factor, 0.01)
            _ = (offset, scale)
            factors = np.array([factor, factor, 1.0 if self._IS_2D else factor])
            world_factor = None
        else:
            t = self._axis_delta(mx, my, window)
            if t is None:
                return
            length = self.SHAFT_LENGTH * self._screen_scale(self._drag_center, camera, window)
            factor = 1.0 + t / max(length, 1e-6)
            factor = max(factor, 0.01)
            factors = np.ones(3)
            factors[_AXIS_INDEX[axis]] = factor
            world_factor = factor
        for obj, start_world, start_scale, start_local in zip(
            self._drag_objects, self._drag_start_world, self._drag_start_scale, self._drag_start_local
        ):
            tr = obj.transform
            new_scale = start_scale * factors
            tr.scale_xyz = (float(new_scale[0]), float(new_scale[1]), float(new_scale[2]))
            if world_factor is None:
                new_world = self._drag_center + (start_world - self._drag_center) * factors
            else:
                direction = self._drag_axes[axis]
                rel = start_world - self._drag_center
                along = float(np.dot(rel, direction))
                new_world = start_world + direction * along * (world_factor - 1.0)
            self._set_drawn_position(obj, new_world)
            _ = start_local

    def _drawn_rotation_matrix(self, obj) -> np.ndarray:
        return np.asarray(obj.transform.rotation_matrix, dtype=np.float64).copy()

    def _set_drawn_rotation(self, obj, quat) -> None:
        obj.transform.world_rotation = tuple(float(x) for x in quat.to_euler_degrees())

    def end_drag(self) -> None:
        self._dragging = False
        self.active_axis = AXIS_NONE
        self._drag_objects = []
        self._drag_start_positions = []
        self._drag_start_world = []

    @property
    def is_dragging(self) -> bool:
        return self._dragging


class TranslateGizmo(TransformGizmo):
    """3D transform gizmo.  Kept under its historical name."""
    _AXES = (AXIS_X, AXIS_Y, AXIS_Z)
    _IS_2D = False


class TranslateGizmo2D(TransformGizmo):
    """2D transform gizmo – X / Y translation and scale, Z rotation."""
    _AXES = (AXIS_X, AXIS_Y)
    _IS_2D = True

    def _rotate_axes(self):
        return (AXIS_Z,)

    def _axis_direction(self, axis_id: int, objects) -> np.ndarray:
        if axis_id == AXIS_Z:
            return np.array([0.0, 0.0, 1.0])
        return super()._axis_direction(axis_id, objects)

    # Window2D draws sprites and colliders from the local transform, so the
    # 2D gizmo reads and writes those same local values.  Using world
    # transforms would leave a parented sprite's gizmo off the sprite.
    def _drawn_position(self, obj) -> np.ndarray:
        pos = _vec3(obj.transform.position)
        pos[2] = 0.0
        return pos

    def _set_drawn_position(self, obj, pos) -> None:
        tr = obj.transform
        current = _vec3(tr.position)
        tr.position = (float(pos[0]), float(pos[1]), float(current[2]))

    def _drawn_rotation_z(self, obj) -> float:
        rot = obj.transform.rotation
        if hasattr(rot, "__getitem__") and len(rot) > 2:
            return math.radians(float(rot[2]))
        return math.radians(float(rot))

    def _drawn_axes(self, obj) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = self._drawn_rotation_z(obj)
        c, s = math.cos(a), math.sin(a)
        return np.array([c, s, 0.0]), np.array([-s, c, 0.0]), np.array([0.0, 0.0, 1.0])

    def _drawn_rotation_matrix(self, obj) -> np.ndarray:
        x, y, z = self._drawn_axes(obj)
        return np.column_stack((x, y, z))

    def _set_drawn_rotation(self, obj, quat) -> None:
        tr = obj.transform
        rot = tuple(float(v) for v in tr.rotation)
        euler = quat.to_euler_degrees()
        tr.rotation = (rot[0], rot[1], float(euler[2]))


def _point_to_segment_dist(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-6:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)
