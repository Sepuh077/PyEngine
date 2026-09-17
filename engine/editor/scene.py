from engine.d3.scene import Scene3D
from engine.d2.scene2d import Scene2D

import json


class EditorScene(Scene3D):
    def __init__(self) -> None:
        super().__init__()
        self.editor_label = "Untitled Scene"


class EditorScene2D(Scene2D):
    """2D editor scene with save/load support."""

    def __init__(self) -> None:
        super().__init__()
        self.editor_label = "Untitled Scene"

    # -- Serialization ------------------------------------------------------

    def save(self, path: str) -> None:
        data = self._to_scene_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "EditorScene2D":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls._from_scene_dict(data)

    def _to_scene_dict(self) -> dict:
        return Scene2D._to_scene_dict(self)

    @classmethod
    def _from_scene_dict(cls, data: dict) -> "EditorScene2D":
        return super()._from_scene_dict(data)
