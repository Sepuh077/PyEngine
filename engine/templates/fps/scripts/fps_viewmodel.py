"""Weapon viewmodel kept fixed relative to the first-person camera.

The viewmodel is not parented to the camera. Each frame it is placed from the
camera's current transform, so it stays locked to the view.
"""
import numpy as np

from engine.component import Script, InspectorField
from engine.d3.object3d import Object3D


class FpsViewmodel(Script):
    """Places a weapon model in camera space and exposes its barrel tip."""

    weapon_index = InspectorField(int, default=0, min_value=0, max_value=8,
                                  tooltip="Shooter weapon slot shown by this model")
    offset_x = InspectorField(float, default=0.24, tooltip="Camera-space offset, right")
    offset_y = InspectorField(float, default=-0.20, tooltip="Camera-space offset, up")
    offset_z = InspectorField(float, default=-0.46, tooltip="Camera-space offset, forward is -Z")
    barrel_x = InspectorField(float, default=0.24, tooltip="Barrel tip in camera space, right")
    barrel_y = InspectorField(float, default=-0.17, tooltip="Barrel tip in camera space, up")
    barrel_z = InspectorField(float, default=-0.66, tooltip="Barrel tip in camera space, forward is -Z")

    def set_active_viewmodel(self, active: bool) -> None:
        go = self.game_object
        if go is None:
            return
        mesh = go.get_component(Object3D)
        if mesh is not None:
            mesh.visible = bool(active)

    def place(self, cam_pos, right, up, forward, cam_rotation) -> None:
        go = self.game_object
        if go is None:
            return
        x, y, z = float(self.offset_x), float(self.offset_y), float(self.offset_z)
        p = cam_pos + right * x + up * y + forward * (-z)
        go.transform.position = (float(p[0]), float(p[1]), float(p[2]))
        go.transform.rotation = tuple(float(v) for v in cam_rotation)

    def barrel_world(self, camera) -> np.ndarray:
        from scripts.fps_player import camera_basis
        pos, right, up, forward = camera_basis(camera)
        x, y, z = float(self.barrel_x), float(self.barrel_y), float(self.barrel_z)
        return pos + right * x + up * y + forward * (-z)
