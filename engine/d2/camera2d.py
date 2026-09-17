"""
Camera2D - Orthographic camera for 2D rendering.
"""
import math
import numpy as np
from typing import Optional, Tuple

from engine.component import Component, InspectorField
from engine.types.vector2 import Vector2


class Camera2D(Component):
    """Orthographic camera for 2D scenes.

    The camera defines a rectangular viewport in world space.
    Position and rotation come from the attached GameObject's Transform (z ignored).
    Use orthographic_size (Unity style) or legacy zoom.

    To make the camera follow a player:
        # Simplest (every frame in Scene2D.on_update or Script.update)
        scene.main_camera.position = player.transform.position   # or Vector2(player_pos)

        # Or with a little lookahead/offset:
        scene.main_camera.position = (player.transform.position.x + 2, player.transform.position.y)

    The follow() helper below provides a convenient one-liner with optional offset and smoothing.
    """

    zoom = InspectorField(float, default=1.0, min_value=0.01, max_value=100.0,
                          step=0.1, decimals=2, tooltip="Legacy zoom (prefer orthographic_size)")

    orthographic_size = InspectorField(float, default=5.0, min_value=0.1, max_value=1000.0,
                                       step=0.1, decimals=2, tooltip="Orthographic size (Unity-style: half the vertical world units visible)")

    viewport_x = InspectorField(float, default=0.0, min_value=0.0, max_value=1.0,
                                step=0.01, tooltip="Viewport X (normalized 0-1, like Unity Camera.rect)")
    viewport_y = InspectorField(float, default=0.0, min_value=0.0, max_value=1.0,
                                step=0.01, tooltip="Viewport Y (normalized 0-1)")
    viewport_width = InspectorField(float, default=1.0, min_value=0.0, max_value=1.0,
                                    step=0.01, tooltip="Viewport width (normalized 0-1)")
    viewport_height = InspectorField(float, default=1.0, min_value=0.0, max_value=1.0,
                                     step=0.01, tooltip="Viewport height (normalized 0-1)")

    def __init__(self, zoom: float = 1.0, orthographic_size: float = 5.0, is_main: bool = True,
                 viewport_x: float = 0.0, viewport_y: float = 0.0,
                 viewport_width: float = 1.0, viewport_height: float = 1.0):
        super().__init__()
        self.zoom = zoom
        self.orthographic_size = orthographic_size
        self._is_main = is_main
        self.viewport_x = viewport_x
        self.viewport_y = viewport_y
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self._screen_width = 800
        self._screen_height = 600

    def on_attach(self):
        scene = self.scene
        cams = getattr(scene, "_cameras", None) if scene is not None else None
        if cams is not None and self not in cams:
            cams.append(self)
            if getattr(scene, "_main_camera", None) is None:
                scene._main_camera = self

    @property
    def is_main(self) -> bool:
        return self._is_main

    @is_main.setter
    def is_main(self, value: bool):
        self._is_main = value

    @property
    def position(self) -> Vector2:
        if self.game_object:
            pos = self.game_object.transform.position
            return Vector2(pos.x, pos.y)
        return Vector2.zero()

    @position.setter
    def position(self, value):
        if self.game_object:
            v = Vector2(value)
            self.game_object.transform.position = (v.x, v.y, 0.0)

    def follow(self, target, offset: Optional[Vector2] = None, smooth: float = 1.0):
        """Convenience helper to make this camera follow a target.

        target: GameObject, Transform, Vector2/Vector3, or tuple/list (x, y)
        offset: world-space offset added to target (e.g. Vector2(0, 1.5) for "over the shoulder")
        smooth: 1.0 = snap immediately. Use e.g. 0.1 for a laggy follow, or compute as
                1.0 - exp(-speed * dt) for nice frame-rate independent smoothing.

        Typical usage in a Scene2D subclass:
            def on_update(self):
                self.main_camera.follow(self.player, offset=Vector2(0, 0.5), smooth=0.15)
        """
        if offset is None:
            offset = Vector2.zero()
        else:
            offset = Vector2(offset)

        # Resolve various target types to a Vector2 position
        if hasattr(target, "transform"):
            p = target.transform.position
            tpos = Vector2(p.x, p.y)
        elif hasattr(target, "position"):
            p = target.position
            tpos = Vector2(p)
        else:
            tpos = Vector2(target)

        desired = tpos + offset

        if smooth <= 0.0 or smooth >= 1.0:
            self.position = desired
        else:
            cur = self.position
            self.position = Vector2.lerp(cur, desired, smooth)

    @property
    def rotation(self) -> float:
        """Rotation around the Z axis in degrees (2D rotation)."""
        if self.game_object:
            rot = self.game_object.transform.rotation
            return rot[2] if isinstance(rot, tuple) else float(rot)
        return 0.0

    @rotation.setter
    def rotation(self, value: float):
        if self.game_object:
            self.game_object.transform.rotation = (0.0, 0.0, float(value))

    def set_screen_size(self, width: int, height: int):
        self._screen_width = width
        self._screen_height = height

    def _get_view_scale(self) -> float:
        """Effective scale factor for the view matrix.
        Uses orthographic_size (Unity-style) for resolution-independent viewport size.
        Falls back to legacy zoom.
        """
        size = getattr(self, 'orthographic_size', 5.0)
        if size > 0 and self._screen_height > 0:
            return self._screen_height / (2.0 * size)
        z = getattr(self, 'zoom', 1.0)
        return z if z > 0 else 1.0

    def get_view_matrix(self) -> np.ndarray:
        """Return the 3x3 view matrix (inverse of camera transform)."""
        pos = self.position
        angle = math.radians(self.rotation) if self.game_object else 0.0
        z = self._get_view_scale()

        c, s = math.cos(-angle), math.sin(-angle)
        tx, ty = -pos.x, -pos.y

        # Scale → Rotate → Translate (inverse of TRS)
        return np.array([
            [z * c,  z * s, z * (c * tx + s * ty)],
            [z * -s, z * c, z * (-s * tx + c * ty)],
            [0,      0,     1],
        ], dtype=np.float32)

    def get_projection_matrix(self) -> np.ndarray:
        """Return a 4x4 orthographic projection for use with OpenGL (NDC)."""
        # Support Unity-like viewport rect by using effective screen size for this camera's output area.
        eff_w = self._screen_width * max(0.0001, getattr(self, 'viewport_width', 1.0))
        eff_h = self._screen_height * max(0.0001, getattr(self, 'viewport_height', 1.0))
        hw = eff_w / 2.0
        hh = eff_h / 2.0

        # Projection maps the (effective) screen rect to NDC. Zoom/size handled in view matrix.
        return np.array([
            [1.0 / hw, 0,        0, 0],
            [0,        1.0 / hh, 0, 0],
            [0,        0,       -1, 0],
            [0,        0,        0, 1],
        ], dtype=np.float32)

    # =========================================================================
    # Coordinate conversion
    # =========================================================================

    def screen_to_world(self, screen_x: float, screen_y: float) -> Vector2:
        """Convert screen pixel coordinates to world coordinates."""
        # Screen center is (0, 0) in camera space
        cx = screen_x - self._screen_width / 2.0
        cy = -(screen_y - self._screen_height / 2.0)  # flip Y

        z = self._get_view_scale()
        cx /= z
        cy /= z

        # Undo camera rotation
        angle = math.radians(-self.rotation)
        c, s = math.cos(angle), math.sin(angle)
        wx = c * cx - s * cy
        wy = s * cx + c * cy

        pos = self.position
        return Vector2(wx + pos.x, wy + pos.y)

    def world_to_screen(self, world_x: float, world_y: float) -> Tuple[float, float]:
        """Convert world coordinates to screen pixel coordinates."""
        pos = self.position
        dx = world_x - pos.x
        dy = world_y - pos.y

        angle = math.radians(self.rotation)
        c, s = math.cos(angle), math.sin(angle)
        cx = c * dx + s * dy
        cy = -s * dx + c * dy

        z = self._get_view_scale()
        cx *= z
        cy *= z

        sx = cx + self._screen_width / 2.0
        sy = -cy + self._screen_height / 2.0
        return (sx, sy)