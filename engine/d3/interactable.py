"""Use / pickup targets for first-person interaction.

Attach :class:`Interactable` to a GameObject. The character controller
probes from the eye each frame and calls :meth:`use` or picks the object up
when the player presses the use key.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from engine.component import Component, InspectorField
from engine.component_registry import register_component
from engine.events import listening as _listening, emit_from as _emit


@register_component
class Interactable(Component):
    """Something the player can use or pick up via an eye ray."""

    prompt = InspectorField(str, default="Use")
    max_distance = InspectorField(float, default=2.5, min_value=0.2, max_value=20.0)
    holdable = InspectorField(bool, default=False)

    def __init__(
        self,
        prompt: str = "Use",
        holdable: bool = False,
        max_distance: float = 2.5,
        on_use: Optional[Callable[["Interactable", Any], None]] = None,
    ):
        super().__init__()
        self.prompt = prompt
        self.holdable = holdable
        self.max_distance = max_distance
        self.on_use = on_use
        self._focused = False
        self._saved_color = None

    @property
    def is_focused(self) -> bool:
        return self._focused

    def can_use(self, user: Any) -> bool:
        return bool(self.enabled)

    def use(self, user: Any) -> None:
        if not self.can_use(user):
            return
        if _listening and ("before_interact" in _listening or "*" in _listening):
            if _emit(self, "before_interact", target=self.game_object, interactable=self,
                     user=user).cancelled:
                return
        if self.on_use is not None:
            self.on_use(self, user)
        if _listening and ("interact" in _listening or "*" in _listening):
            _emit(self, "interact", target=self.game_object, interactable=self, user=user,
                  scene=getattr(user, "scene", None))

    def on_focus(self, user: Any) -> None:
        self._focused = True
        go = self.game_object
        if go is None:
            return
        from engine.d3.object3d import Object3D
        mesh = go.get_component(Object3D)
        if mesh is None:
            return
        self._saved_color = mesh.color
        c = mesh.color
        mesh.color = (
            min(1.0, float(c[0]) * 0.45 + 0.7),
            min(1.0, float(c[1]) * 0.45 + 0.75),
            min(1.0, float(c[2]) * 0.25 + 0.15),
        )

    def on_blur(self, user: Any) -> None:
        self._focused = False
        go = self.game_object
        if go is None or self._saved_color is None:
            return
        from engine.d3.object3d import Object3D
        mesh = go.get_component(Object3D)
        if mesh is not None:
            mesh.color = self._saved_color
        self._saved_color = None
