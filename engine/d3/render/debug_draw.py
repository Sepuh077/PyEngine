"""Collider wireframes and editor overlays.

Mixed into Window3D; methods use the window's state.
"""
import pygame
import numpy as np
from typing import List, Tuple
import moderngl
from engine.gameobject import GameObject
from engine.d3.camera import Camera3D
from engine.d3.physics import Collider3D
from engine.d3.render.common import _f32_buf


class _DebugDrawMixin:
    """Collider wireframes and editor overlays."""

    # =========================================================================
    # Collider debug drawing
    # =========================================================================
    def _create_unit_cube_wire(self):
        v = np.array([
            [-1,-1,-1],[ 1,-1,-1],
            [ 1,-1,-1],[ 1, 1,-1],
            [ 1, 1,-1],[-1, 1,-1],
            [-1, 1,-1],[-1,-1,-1],

            [-1,-1, 1],[ 1,-1, 1],
            [ 1,-1, 1],[ 1, 1, 1],
            [ 1, 1, 1],[-1, 1, 1],
            [-1, 1, 1],[-1,-1, 1],

            [-1,-1,-1],[-1,-1, 1],
            [ 1,-1,-1],[ 1,-1, 1],
            [ 1, 1,-1],[ 1, 1, 1],
            [-1, 1,-1],[-1, 1, 1],
        ], dtype=np.float32)

        vbo = self._ctx.buffer(v.tobytes())
        return self._ctx.vertex_array(
            self._collider_program,
            [(vbo, '3f', 'in_position')]
        )

    def _create_unit_sphere_wire(self, segments):
        verts = []
        angles = np.linspace(0, 2*np.pi, segments, endpoint=False)

        def ring(plane):
            nonlocal verts
            for i, a1 in enumerate(angles):
                a2 = angles[(i+1) % len(angles)]
                if plane == "xy":
                    p1 = (np.cos(a1), np.sin(a1), 0)
                    p2 = (np.cos(a2), np.sin(a2), 0)
                elif plane == "xz":
                    p1 = (np.cos(a1), 0, np.sin(a1))
                    p2 = (np.cos(a2), 0, np.sin(a2))
                else:  # yz
                    p1 = (0, np.cos(a1), np.sin(a1))
                    p2 = (0, np.cos(a2), np.sin(a2))
                verts += [p1, p2]

        ring("xy")
        ring("xz")
        ring("yz")

        v = np.array(verts, dtype=np.float32)
        vbo = self._ctx.buffer(v.tobytes())
        return self._ctx.vertex_array(
            self._collider_program,
            [(vbo, '3f', 'in_position')]
        )

    def _create_unit_cylinder_wire(self, segments):
        verts = []
        angles = np.linspace(0, 2*np.pi, segments, endpoint=False)

        for i, a1 in enumerate(angles):
            a2 = angles[(i+1) % len(angles)]

            x1, z1 = np.cos(a1), np.sin(a1)
            x2, z2 = np.cos(a2), np.sin(a2)

            # top ring (y=1)
            verts += [(x1,1,z1),(x2,1,z2)]
            # bottom ring (y=-1)
            verts += [(x1,-1,z1),(x2,-1,z2)]
            # vertical
            verts += [(x1,-1,z1),(x1,1,z1)]

        v = np.array(verts, dtype=np.float32)
        vbo = self._ctx.buffer(v.tobytes())
        return self._ctx.vertex_array(
            self._collider_program,
            [(vbo, '3f', 'in_position')]
        )

    def _draw_viewport_border(self, vp_x: int, vp_y: int, vp_w: int, vp_h: int):
        """Draw a border around a viewport (for picture-in-picture cameras)."""
        # Draw border on 2D overlay
        border_color = (1.0, 1.0, 1.0)  # White border
        border_width = 2
        
        # Convert from OpenGL coords (bottom-left origin) to pygame coords (top-left origin)
        pygame_y = self.height - vp_y - vp_h
        
        # Draw rectangle border
        self.draw_rectangle(vp_x, pygame_y, vp_w, vp_h, border_color, border_width)

    def _draw_editor_overlays(self):
        active_camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        
        if self.editor_show_axis:
            self._draw_editor_axis(active_camera)
            self._draw_view_axis_indicator(active_camera)
            
        if self.editor_show_camera and self._current_scene:
            for obj in self._current_scene.objects:
                for cam in obj.get_components(Camera3D):
                    if cam != active_camera:
                        self._draw_editor_camera(cam)

        self._draw_editor_colliders()

        # Draw translate gizmo on selected objects
        if self.editor_show_gizmo and self._editor_gizmo and self.editor_selected_objects:
            self._editor_gizmo.draw(self, self.editor_selected_objects)

    def _draw_editor_camera(self, camera: Camera3D):
        cam_go = camera.game_object
        if not cam_go:
            return

        cam_pos = cam_go.transform.world_position
        color = (1.0, 1.0, 1.0)

        # Draw camera icon using 2D overlay
        origin = self.project_point(cam_pos)
        if origin:
            self.draw_circle(origin[0], origin[1], 6, color, border_width=2, aa=True)
            self.draw_text("Camera", origin[0] + 8, origin[1] - 12, color, font_size=14)

        # 3D frustum lines
        forward = cam_go.transform.forward
        right = cam_go.transform.right
        up = cam_go.transform.up

        near = camera.near
        far = min(camera.far, 10.0)
        fov_rad = np.radians(camera.fov)
        half_near = np.tan(fov_rad * 0.5) * near
        half_far = np.tan(fov_rad * 0.5) * far

        near_center = cam_pos + forward * near
        far_center = cam_pos + forward * far

        near_corners = [
            near_center + right * half_near + up * half_near,
            near_center - right * half_near + up * half_near,
            near_center - right * half_near - up * half_near,
            near_center + right * half_near - up * half_near,
        ]
        far_corners = [
            far_center + right * half_far + up * half_far,
            far_center - right * half_far + up * half_far,
            far_center - right * half_far - up * half_far,
            far_center + right * half_far - up * half_far,
        ]

        edges = []
        for i in range(4):
            edges.append((near_corners[i], near_corners[(i + 1) % 4]))
            edges.append((far_corners[i], far_corners[(i + 1) % 4]))
            edges.append((near_corners[i], far_corners[i]))

        self._draw_editor_lines_3d(edges, color, line_width=1.5)

    def _draw_editor_lines_3d(self, edges: List[Tuple[np.ndarray, np.ndarray]], color: Tuple[float, float, float], line_width: float = 1.0):
        camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        if not camera:
            return

        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(self.aspect)
        vp = view @ projection

        self._ctx.line_width = line_width
        self._collider_program['color'].value = tuple(color)

        for start, end in edges:
            verts = np.array([start, end], dtype=np.float32)
            vbo = self._ctx.buffer(verts.tobytes())
            vao = self._ctx.vertex_array(
                self._collider_program,
                [(vbo, '3f', 'in_position')]
            )
            mvp = vp
            self._collider_program['mvp'].write(_f32_buf(mvp))
            vao.render(moderngl.LINES)
            vao.release()
            vbo.release()

        # Restore line width after custom drawing
        self._ctx.line_width = 1.0

    def _draw_editor_axis(self, camera: Camera3D):
        return

    def _draw_editor_colliders(self):
        """Draw collider wireframes for the selected objects only."""
        from engine.d3.physics import Collider3D
        selected = getattr(self, "editor_selected_objects", None) or ()
        if not selected:
            return
        active = {id(obj) for obj in self._active_objects()}
        for obj in selected:
            if obj is None or id(obj) not in active:
                continue
            if obj.get_components(Collider3D):
                self.draw_collider(obj, color=(1.0, 0.0, 0.0), line_width=1.5)

    def _draw_editor_gizmo(self, obj: GameObject):
        origin = self.project_point(tuple(obj.transform.world_position))
        if not origin:
            return
        gizmo_length = 1.0
        axes = {
            "X": obj.transform.right,
            "Y": obj.transform.up,
            "Z": obj.transform.forward,
        }
        colors = {
            "X": (1.0, 0.2, 0.2),
            "Y": (0.2, 1.0, 0.2),
            "Z": (0.2, 0.6, 1.0),
        }
        for axis, direction in axes.items():
            endpoint = obj.transform.world_position + direction * gizmo_length
            end_screen = self.project_point(tuple(endpoint))
            if not end_screen:
                continue
            self.draw_line(origin[:2], end_screen[:2], colors[axis], width=3, aa=True)
            self.draw_circle(end_screen[0], end_screen[1], 4, colors[axis], border_width=0, aa=True)
            self.draw_text(axis, end_screen[0] + 6, end_screen[1] + 4, colors[axis], font_size=12)

    def _draw_view_axis_indicator(self, camera: Camera3D):
        if not camera or not camera.game_object:
            return

        origin_px = np.array([60.0, self.height - 60.0], dtype=np.float32)
        axis_len = 28.0
        colors = {
            "X": (1.0, 0.3, 0.3),
            "Y": (0.3, 1.0, 0.3),
            "Z": (0.3, 0.3, 1.0),
        }

        view = camera.get_view_matrix()
        rot = view[:3, :3].T

        basis = {
            "X": rot[:, 0],
            "Y": rot[:, 1],
            "Z": rot[:, 2],
        }

        for axis, direction in basis.items():
            end_px = origin_px + np.array([direction[0], -direction[1]]) * axis_len
            self.draw_line(tuple(origin_px), tuple(end_px), colors[axis], width=2, aa=True)
            self.draw_text(axis, int(end_px[0] + 4), int(end_px[1] - 4), colors[axis], font_size=12)
