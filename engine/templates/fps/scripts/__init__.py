"""
FPS starter scripts.

These scripts are attached to objects in scenes/main.scene. The editor
discovers them here.
"""
from .fps_player import FpsPlayer
from .fps_viewmodel import FpsViewmodel
from .fps_target import FpsTarget
from .fps_bullet import FpsBullet

__all__ = ["FpsPlayer", "FpsViewmodel", "FpsTarget", "FpsBullet"]
