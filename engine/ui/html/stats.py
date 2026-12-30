"""Expose stats from Health, Weapon and Shooter components to HTML bindings."""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

from .binding import Stats


def _owner(obj):
    return getattr(obj, "game_object", None) or obj


class ShooterStats:
    """Keeps a Stats store in sync with a player's Health and weapons.

    Keys: health, max_health, health_pct (0-100), alive, weapon, ammo,
    magazine, reserve, reloading, kills, deaths, score, shots, hits,
    accuracy (0-100), damage, kd, time, fps.
    """

    def __init__(self, player=None, stats: Optional[Stats] = None, *, points_per_kill: int = 100,
                 fps_interval: float = 0.5, on_kill: Optional[Callable[[Any], None]] = None,
                 prefix: str = ""):
        from engine.d3 import health as health_mod
        from engine.d3 import weapon as weapon_mod
        self._hm, self._wm = health_mod, weapon_mod
        self.stats = stats if stats is not None else Stats()
        self.prefix = prefix
        self.points_per_kill = points_per_kill
        self.fps_interval = fps_interval
        self.on_kill = on_kill
        self.player = self.shooter = self.health = self.weapon = None
        if isinstance(player, weapon_mod.Shooter):
            self.shooter, self.player = player, player.game_object
        elif isinstance(player, weapon_mod.Weapon):
            self.weapon, self.player = player, player.game_object
        elif isinstance(player, health_mod.Health):
            self.health, self.player = player, player.game_object
        elif player is not None:
            self.player = player
        if self.player is not None:
            self.shooter = self.shooter or self.player.get_component(weapon_mod.Shooter)
            self.health = self.health or self.player.get_component(health_mod.Health)
            if self.shooter is None and self.weapon is None:
                self.weapon = self.player.get_component(weapon_mod.Weapon)
        self._last = {}
        self._frames = 0
        self._fps_t = 0.0
        self._fps_clock = time.perf_counter()
        self._proj_hit = None
        self.reset()
        from engine.events import events, GameEvent
        self._subs = [
            events.on(GameEvent.DAMAGE, self._damage_event, priority=100),
            events.on(GameEvent.DEATH, self._death_event, priority=100),
            events.on(GameEvent.FIRE, self._fire_event, priority=100),
        ]
        self._pending_kill = None

        # Code written against the old observer list still reaches this tracker.
        def bridge(weapon, source, result):
            self._on_fire(weapon, source, result)
        bridge._event_bridge = True
        self._bridge = bridge
        weapon_mod._fire_observers.append(bridge)
        self.stats.add_updater(self)
        self.update(0.0)

    def _put(self, key, value):
        if self._last.get(key, self) != value:
            self._last[key] = value
            self.stats.set(self.prefix + key, value)

    def _get(self, key):
        return self.stats.get(self.prefix + key, 0)

    def _set(self, key, value):
        self.stats.set(self.prefix + key, value)

    def reset(self):
        self.kills = self.deaths = self.shots = self.hits = 0
        self.damage = 0.0
        self.elapsed = 0.0
        self._last.clear()
        self._set("score", 0)
        self._set("fps", 0)
        self._publish()

    def _mine(self, source):
        if source is None:
            return False
        if source is self.shooter or source is self.player or source is self.health or source is self.weapon:
            return True
        return self.player is not None and _owner(source) is self.player

    def _fire_event(self, e):
        self._on_fire(e.weapon, e.source, e.result)

    def _damage_event(self, e):
        self._pending_kill = e.health if e.killed else None
        self._on_damage(e.health, e.amount, e.source, e.killed, e.projectile)

    def _death_event(self, e):
        if self._pending_kill is e.health:
            self._pending_kill = None
            return
        # Health.kill() ends a life without a damage event.
        self._on_damage(e.health, 0.0, e.source, True, e.projectile)

    def _on_fire(self, weapon, source, result):
        if weapon is self.weapon or self._mine(source) or (
                self.player is not None and weapon.game_object is self.player):
            self.shots += 1
            if result.damage > 0:
                self.hits += 1
            self._publish()

    def _on_damage(self, health, amount, source, killed, projectile=None):
        if health is self.health:
            if killed:
                self.deaths += 1
                self._publish()
            return
        if not self._mine(source):
            return
        self.damage += amount
        if projectile is not None and projectile is not self._proj_hit:
            self._proj_hit = projectile
            self.hits += 1
        if killed:
            self.add_kill(health)
            if self.on_kill is not None:
                self.on_kill(health)
        else:
            self._publish()

    def add_kill(self, victim=None, points: Optional[int] = None):
        self.kills += 1
        self.add_score(self.points_per_kill if points is None else points)

    def add_score(self, points):
        self._set("score", self._get("score") + points)
        self._publish()

    def _publish(self):
        put = self._put
        put("kills", self.kills)
        put("deaths", self.deaths)
        put("shots", self.shots)
        put("hits", self.hits)
        put("damage", int(round(self.damage)))
        put("accuracy", round(100.0 * min(self.hits, self.shots) / self.shots, 1) if self.shots else 0.0)
        put("kd", round(self.kills / max(1, self.deaths), 2))

    def update(self, dt: float = 0.0):
        put = self._put
        hp = self.health
        if hp is not None:
            cur, mx = float(hp.current), float(hp.max_health)
            put("health", int(math.ceil(cur - 1e-6)))
            put("max_health", int(round(mx)))
            put("health_pct", round(100.0 * cur / mx, 1) if mx > 0 else 0.0)
            put("alive", hp.is_alive)
        gun = self.shooter.current if self.shooter is not None else self.weapon
        if gun is not None:
            put("weapon", str(gun.display_name))
            put("ammo", int(gun.ammo))
            put("magazine", int(gun.magazine_size))
            put("reserve", int(gun.reserve))
            put("reloading", gun.is_reloading)
        self.elapsed += dt
        put("time", int(self.elapsed))
        self._frames += 1
        now = time.perf_counter()
        span = now - self._fps_clock
        if span >= self.fps_interval:
            self._set("fps", int(round(self._frames / span)))
            self._frames = 0
            self._fps_clock = now

    def detach(self):
        for s in self._subs:
            s.unsubscribe()
        self._subs = []
        if self._bridge in self._wm._fire_observers:
            self._wm._fire_observers.remove(self._bridge)
        self.stats.remove_updater(self)


def track_shooter(player, stats: Optional[Stats] = None, **kw) -> ShooterStats:
    """Publish a player's combat stats into stats every frame."""
    return ShooterStats(player, stats, **kw)
