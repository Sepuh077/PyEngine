"""Health / damage for shooters and other combat.

Attach :class:`Health` to any GameObject. Hitscan, projectiles, and splash
all go through :meth:`Health.apply_damage`.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from engine.component import Component, InspectorField
from engine.component_registry import register_component
from engine.events import listening as _listening, emit_from as _emit


# Legacy observers (health, amount, source, killed, projectile). Prefer engine.events.
_damage_observers: list = []
_active_projectile = None


def _notify(health, amount, source, killed):
    for fn in list(_damage_observers):
        fn(health, amount, source, killed, _active_projectile)


@register_component
class Health(Component):
    """Hit points, teams, and death.

    *team* is an integer. Matching teams do not hurt each other unless
    *friendly_fire* is True on the *target*.
    """

    max_health = InspectorField(float, default=100.0, min_value=1.0, max_value=10000.0)
    current = InspectorField(float, default=100.0, min_value=0.0, max_value=10000.0)
    team = InspectorField(int, default=0, min_value=0, max_value=32)
    friendly_fire = InspectorField(bool, default=False)
    destroy_on_death = InspectorField(bool, default=False)
    invuln_time = InspectorField(float, default=0.0, min_value=0.0, max_value=5.0)
    head_multiplier = InspectorField(float, default=1.8, min_value=1.0, max_value=5.0)
    head_frac = InspectorField(
        float, default=0.28, min_value=0.05, max_value=0.6,
        tooltip="Upper fraction of the collider treated as a headshot",
    )

    def __init__(
        self,
        max_health: float = 100.0,
        team: int = 0,
        destroy_on_death: bool = False,
        on_damaged: Optional[Callable[["Health", float, Any], None]] = None,
        on_died: Optional[Callable[["Health", Any], None]] = None,
    ):
        super().__init__()
        self.max_health = float(max_health)
        self.current = float(max_health)
        self.team = int(team)
        self.destroy_on_death = bool(destroy_on_death)
        self.on_damaged = on_damaged
        self.on_died = on_died
        self._invuln = 0.0
        self._alive = True

    def _after_deserialize(self) -> None:
        if self.on_damaged is not None and not callable(self.on_damaged):
            self.on_damaged = None
        if self.on_died is not None and not callable(self.on_died):
            self.on_died = None

    @property
    def is_alive(self) -> bool:
        return self._alive and float(self.current) > 0.0

    @property
    def normalized(self) -> float:
        m = float(self.max_health)
        if m <= 1e-8:
            return 0.0
        return max(0.0, min(1.0, float(self.current) / m))

    def tick(self, dt: float) -> None:
        if self._invuln > 0.0:
            self._invuln = max(0.0, self._invuln - float(dt))

    def heal(self, amount: float) -> float:
        if not self.is_alive:
            return 0.0
        before = float(self.current)
        self.current = min(float(self.max_health), before + max(0.0, float(amount)))
        healed = float(self.current) - before
        if healed > 0.0 and _listening and ("heal" in _listening or "*" in _listening):
            _emit(self, "heal", target=self.game_object, health=self, amount=healed)
        return healed

    def revive(self, amount: Optional[float] = None) -> None:
        """Bring a dead (or hurt) object back to *amount* health, full by default."""
        self._alive = True
        self._invuln = 0.0
        self.current = float(self.max_health if amount is None else amount)
        if _listening and ("revive" in _listening or "*" in _listening):
            _emit(self, "revive", target=self.game_object, health=self)

    def apply_damage(
        self,
        amount: float,
        *,
        hit=None,
        source: Any = None,
        headshot: Optional[bool] = None,
    ) -> float:
        """Subtract health. Returns the amount actually applied (0 if ignored)."""
        if not self.is_alive or float(amount) <= 0.0:
            return 0.0
        if self._invuln > 0.0:
            return 0.0
        if not self.friendly_fire and self._same_team(source):
            return 0.0

        dmg = float(amount)
        is_head = bool(headshot) if headshot is not None else _is_headshot(
            hit, float(self.head_frac),
        )
        if is_head:
            dmg *= float(self.head_multiplier)
        if _listening and ("before_damage" in _listening or "*" in _listening):
            e = _emit(self, "before_damage", target=self.game_object, health=self, amount=dmg,
                      source=source, hit=hit, headshot=is_head, projectile=_active_projectile)
            dmg = float(e.amount)
            is_head = bool(e.headshot)
            if e.cancelled or dmg <= 0.0 or not self.is_alive:
                return 0.0
        applied = min(float(self.current), dmg)
        self.current = float(self.current) - applied
        if float(self.invuln_time) > 0.0:
            self._invuln = float(self.invuln_time)

        if self.on_damaged is not None:
            self.on_damaged(self, applied, source)

        died = float(self.current) <= 0.0 and self._alive
        if _damage_observers:
            _notify(self, applied, source, died)
        if _listening and ("damage" in _listening or "*" in _listening):
            _emit(self, "damage", target=self.game_object, health=self, amount=applied,
                  source=source, hit=hit, headshot=is_head, killed=died,
                  projectile=_active_projectile)
        if float(self.current) <= 0.0:
            self._die(source)
        return applied

    def kill(self, source: Any = None) -> None:
        if not self.is_alive:
            return
        self.current = 0.0
        if _damage_observers:
            _notify(self, 0.0, source, True)
        self._die(source)

    def _same_team(self, source: Any) -> bool:
        other = _health_of(source)
        if other is None:
            return False
        return int(other.team) == int(self.team) and int(self.team) != 0

    def _die(self, source: Any) -> None:
        if not self._alive:
            return
        self._alive = False
        self.current = 0.0
        if self.on_died is not None:
            self.on_died(self, source)
        if _listening and ("death" in _listening or "*" in _listening):
            _emit(self, "death", target=self.game_object, health=self, source=source,
                  killer=getattr(source, "game_object", None) or source,
                  projectile=_active_projectile)
        if self.destroy_on_death and self.game_object is not None:
            scene = self.game_object.scene
            if scene is not None and hasattr(scene, "destroy"):
                scene.destroy(self.game_object)


def _health_of(source: Any) -> Optional[Health]:
    if source is None:
        return None
    if isinstance(source, Health):
        return source
    go = getattr(source, "game_object", None) or source
    getter = getattr(go, "get_component", None)
    if getter is None:
        return None
    return getter(Health)


def _is_headshot(hit, head_frac: float) -> bool:
    if hit is None:
        return False
    col = getattr(hit, "collider", None)
    point = getattr(hit, "point", None)
    if col is None or point is None:
        return False
    aabb = getattr(col, "aabb", None)
    if aabb is None:
        update = getattr(col, "update_bounds", None)
        if update is not None:
            update()
        aabb = getattr(col, "aabb", None)
    if aabb is None:
        return False
    amin, amax = aabb
    span = float(amax[1]) - float(amin[1])
    if span < 1e-6:
        return False
    return float(point[1]) >= float(amax[1]) - span * float(head_frac)
