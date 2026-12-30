"""Gameplay event bus.

Systems announce what happened ("damage", "death", "pickup", ...) and any
other code reacts without being wired to them::

    from engine.events import events, GameEvent

    events.on(GameEvent.DEATH, lambda e: print(e.target.name, "died"))

    @events.intercept("damage")
    def armor(e):
        e.amount *= 0.5          # runs before the damage is applied

Scopes: "events" is global, "scene.events" hears everything in one scene and
"game_object.events" hears events about one object. An event emitted on an
object travels object -> scene -> global. Higher priority runs first; on
equal priority the innermost scope runs first.

Subscriptions made by a bound method of a Component, GameObject or Scene (or
with owner=...) are removed when that object is destroyed, the component is
removed or the scene is unloaded.
"""
from __future__ import annotations
from engine import errors as _err

import inspect
import itertools
import threading
import weakref
from collections import deque
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

ANY = "*"
BEFORE = "before_"


class GameEvent:
    """Names of the events the engine emits."""
    BEFORE_DAMAGE = "before_damage"
    DAMAGE = "damage"
    DEATH = "death"
    HEAL = "heal"
    REVIVE = "revive"
    BEFORE_FIRE = "before_fire"
    FIRE = "fire"
    BEFORE_RELOAD = "before_reload"
    RELOAD = "reload"
    RELOAD_COMPLETE = "reload_complete"
    BEFORE_WEAPON_SWITCH = "before_weapon_switch"
    WEAPON_SWITCH = "weapon_switch"
    HIT = "hit"
    EXPLOSION = "explosion"
    BEFORE_INTERACT = "before_interact"
    INTERACT = "interact"
    FOCUS = "focus"
    BEFORE_PICKUP = "before_pickup"
    PICKUP = "pickup"
    DROP = "drop"
    BEFORE_JUMP = "before_jump"
    JUMP = "jump"
    LAND = "land"


# event name -> number of live subscriptions across every bus.
# Engine code checks this before building an event, so unused events are free.
listening: Dict[str, int] = {}
# id(owner) -> list of subscriptions owned by that object
_owned: Dict[int, list] = {}
# id(owner) -> scoped bus
_buses: Dict[int, "EventBus"] = {}
# id(scene) -> scene while that scene is hidden
_hidden: Dict[int, Any] = {}
_queue: deque = deque()
_queue_lock = threading.Lock()
_order = itertools.count()
# Other systems (input callbacks) that hold per-owner state.
_cleanup_hooks: List[Callable[[Any], None]] = []
_active_hooks: Dict[str, Any] = {}


def has_listeners(name: str) -> bool:
    return name in listening or ANY in listening


class Event:
    """One occurrence. Payload fields are readable and writable as attributes."""

    __slots__ = ("name", "data", "cancelled", "stopped", "bus")

    def __init__(self, name: str, data: Optional[dict] = None, **kw):
        put = object.__setattr__
        put(self, "name", name)
        if data is None:
            data = kw
        elif kw:
            data = dict(data, **kw)
        put(self, "data", data)
        put(self, "cancelled", False)
        put(self, "stopped", False)
        put(self, "bus", None)

    def __getattr__(self, key):
        data = object.__getattribute__(self, "data")
        try:
            return data[key]
        except KeyError:
            if key.startswith("__"):
                raise AttributeError(f"event '{self.name}' has no field '{key}'") from None
            raise AttributeError(f"event '{self.name}' has no field '{key}'." + _err.hint(key, data, "Fields")) from None

    def __setattr__(self, key, value):
        if key in Event.__slots__:
            object.__setattr__(self, key, value)
        else:
            self.data[key] = value

    def __getitem__(self, key):
        try:
            return self.data[key]
        except KeyError:
            raise _err.LookupMessage(f"event '{self.name}' has no field '{key}'." + _err.hint(key, self.data, "Fields")) from None

    def __setitem__(self, key, value):
        self.data[key] = value

    def __contains__(self, key):
        return key in self.data

    def get(self, key, default=None):
        return self.data.get(key, default)

    def cancel(self) -> None:
        """Veto the action behind a cancellable event and skip later listeners."""
        self.cancelled = True
        self.stopped = True

    def stop(self) -> None:
        """Skip the remaining listeners without vetoing the action."""
        self.stopped = True

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in self.data.items())
        return f"Event({self.name}{', cancelled' if self.cancelled else ''}: {fields})"


def _takes_arg(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for p in sig.parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL):
            return True
    return False


def _kind(obj) -> str:
    """'object', 'component', 'scene' or '' without importing engine modules."""
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return ""
    if "_components_by_type" in d and "components" in d:
        return "object"
    if "_objects_set" in d and "objects" in d:
        return "scene"
    if "game_object" in d and "_started" in d:
        return "component"
    return ""


def _scene_of(obj):
    kind = _kind(obj)
    if kind == "scene":
        return obj
    if kind == "component":
        obj = obj.game_object
        kind = "object" if obj is not None else ""
    if kind == "object":
        return getattr(obj, "_scene", None)
    return None


def _object_of(obj):
    kind = _kind(obj)
    if kind == "object":
        return obj
    if kind == "component":
        return obj.game_object
    return None


def _infer_owner(fn):
    owner = getattr(fn, "__self__", None)
    return owner if owner is not None and _kind(owner) else None


class Subscription:
    """Handle returned by subscribe(). Call unsubscribe() (or the handle)."""

    __slots__ = ("bus", "name", "callback", "priority", "once", "owner", "where",
                 "active", "_takes", "_seq", "_depth")

    def __init__(self, bus, name, callback, priority, once, owner, where):
        self.bus = bus
        self.name = name
        self.callback = callback
        self.priority = priority
        self.once = once
        self.owner = owner
        self.where = where
        self.active = True
        self._takes = _takes_arg(callback)
        self._seq = next(_order)
        self._depth = bus._depth

    def unsubscribe(self) -> bool:
        if not self.active:
            return False
        self.active = False
        self.bus._remove(self)
        if self.owner is not None:
            lst = _owned.get(id(self.owner))
            if lst is not None:
                if self in lst:
                    lst.remove(self)
                if not lst:
                    del _owned[id(self.owner)]
        return True

    __call__ = unsubscribe

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.unsubscribe()


def _sort_key(s):
    return (-s.priority, s._depth, s._seq)


_BUILTIN = tuple(v for k, v in vars(GameEvent).items() if k.isupper())
_CANCELLABLE = tuple(n[len(BEFORE):] for n in _BUILTIN if n.startswith(BEFORE))
_EVENT_ALIASES = {"killed": "death", "died": "death", "die": "death", "dead": "death",
                  "shoot": "fire", "fired": "fire", "damaged": "damage",
                  "healed": "heal", "jumped": "jump",
                  "landed": "land", "reloaded": "reload_complete"}


def _check_event_name(name):
    if name in _BUILTIN or name == ANY:
        return
    alias = _EVENT_ALIASES.get(name.lower())
    if alias:
        _err.warn(f"The engine emits no '{name}' event. Did you mean '{alias}'? "
                  f"Ignore this if your game emits '{name}' itself.", "events")
    else:
        _err.typo("Event", name, _BUILTIN, 0.8, "events")


class EventBus:
    """A publish/subscribe hub. Create your own for isolated systems."""

    def __init__(self, parent: Optional["EventBus"] = None, owner: Any = None, name: str = ""):
        self.parent = parent
        self.owner = owner
        self.name = name
        self._subs: Dict[str, Tuple[Subscription, ...]] = {}
        if owner is not None:
            self._depth = 1 if _kind(owner) == "scene" else 0
        else:
            self._depth = 2 if parent is None else parent._depth - 1
        self.raise_errors = True
        # Only buses that engine events can reach are counted globally.
        self._counted = owner is not None
        self.history: Optional[deque] = None

    # -- subscribing -------------------------------------------------------
    def subscribe(self, name: Union[str, Iterable[str]], callback: Optional[Callable] = None, *,
                  priority: int = 0, once: bool = False, owner: Any = None,
                  where: Optional[Callable[[Event], bool]] = None):
        """Listen for *name* ("*" hears everything). Usable as a decorator."""
        if callback is None:
            def deco(fn):
                self.subscribe(name, fn, priority=priority, once=once, owner=owner, where=where)
                return fn
            return deco
        if not isinstance(name, str):
            if not hasattr(name, "__iter__"):
                raise TypeError(f"event name must be a string or a list of strings, got {type(name).__name__}. "
                                "Usage: events.on('death', callback).")
            return [self.subscribe(n, callback, priority=priority, once=once, owner=owner, where=where)
                    for n in name]
        if not callable(callback):
            raise TypeError(f"event callback must be callable, got {type(callback).__name__} for '{name}'. "
                            "Pass the function itself, without calling it.")
        if self._counted:
            _check_event_name(name)
        if owner is None:
            owner = _infer_owner(callback)
        sub = Subscription(self, name, callback, priority, once, owner, where)
        subs = list(self._subs.get(name, ()))
        subs.append(sub)
        subs.sort(key=_sort_key)
        self._subs[name] = tuple(subs)
        if self._counted:
            listening[name] = listening.get(name, 0) + 1
        if owner is not None:
            _owned.setdefault(id(owner), []).append(sub)
        return sub

    on = subscribe

    def once(self, name, callback=None, **kw):
        kw["once"] = True
        return self.subscribe(name, callback, **kw)

    def intercept(self, name: str, callback=None, **kw):
        """Listen to the cancellable "before_<name>" phase of an event."""
        if isinstance(name, str) and self._counted:
            base = name[len(BEFORE):] if name.startswith(BEFORE) else name
            if base in _BUILTIN and base not in _CANCELLABLE:
                _err.warn(f"'{base}' cannot be intercepted. Cancellable events: {_err.listing(_CANCELLABLE)}. "
                          f"Use events.on('{base}', ...) to observe it.", "events")
        return self.subscribe(name if name.startswith(BEFORE) else BEFORE + name, callback, **kw)

    def _remove(self, sub):
        subs = tuple(s for s in self._subs.get(sub.name, ()) if s is not sub)
        if subs:
            self._subs[sub.name] = subs
        else:
            self._subs.pop(sub.name, None)
        if not self._counted:
            return
        left = listening.get(sub.name, 0) - 1
        if left > 0:
            listening[sub.name] = left
        else:
            listening.pop(sub.name, None)

    def unsubscribe(self, target, callback=None) -> bool:
        """Remove a Subscription, or every match of (name, callback)."""
        if isinstance(target, Subscription):
            return target.unsubscribe()
        if isinstance(target, (list, tuple)):
            return any([s.unsubscribe() for s in target])
        removed = False
        for s in self._subs.get(target, ()):
            if callback is None or s.callback == callback:
                removed = s.unsubscribe() or removed
        return removed

    off = unsubscribe

    def clear(self) -> None:
        for subs in list(self._subs.values()):
            for s in subs:
                s.unsubscribe()
        if _queue:
            with _queue_lock:
                keep = [q for q in _queue if q[0] is not self]
                _queue.clear()
                _queue.extend(keep)

    def count(self, name: Optional[str] = None) -> int:
        if name is None:
            return sum(len(v) for v in self._subs.values())
        return len(self._subs.get(name, ()))

    def has_listeners(self, name: str) -> bool:
        b = self
        while b is not None:
            if name in b._subs or ANY in b._subs:
                return True
            b = b._parent()
        return False

    # -- emitting ----------------------------------------------------------
    def _parent(self):
        if self.parent is None and self._depth == 0 and self.owner is not None:
            scene = getattr(self.owner, "_scene", None)
            return _buses.get(id(scene), events) if scene is not None else events
        return self.parent

    def _collect(self, name):
        subs = self._subs.get(name, ())
        wild = self._subs.get(ANY)
        merged = list(subs) + list(wild) if wild else None
        b = self._parent()
        while b is not None:
            for key in (name, ANY):
                more = b._subs.get(key)
                if more:
                    if merged is None:
                        if not subs:
                            subs = more
                            continue
                        merged = list(subs)
                    merged.extend(more)
            b = b._parent()
        if merged is not None:
            merged.sort(key=_sort_key)
            return merged
        return subs

    def emit(self, name, _data: Optional[dict] = None, /, **payload) -> Event:
        """Deliver an event now. Returns the Event so the caller can read
        "cancelled" and any fields listeners changed."""
        if isinstance(name, Event):
            event = name
        else:
            event = Event(name, dict(_data, **payload) if _data else payload)
        event.bus = self
        if self.history is not None:
            self.history.append(event)
        if events.history is not None and self is not events:
            events.history.append(event)
        for sub in self._collect(event.name):
            if not sub.active:
                continue
            if _hidden and sub.owner is not None and id(_scene_of(sub.owner)) in _hidden:
                continue
            try:
                if sub.where is not None and not sub.where(event):
                    continue
                if sub.once:
                    sub.unsubscribe()
                if sub._takes:
                    sub.callback(event)
                else:
                    sub.callback()
            except Exception:
                if self.raise_errors and events.raise_errors:
                    raise
                from engine.log import get_logger
                get_logger("events").exception("listener for '%s' failed", event.name)
            if event.stopped:
                break
        return event

    def queue(self, name, _data: Optional[dict] = None, /, **payload) -> Event:
        """Deliver on the next flush (once per frame). Safe from other threads."""
        event = name if isinstance(name, Event) else Event(name, _data, **payload)
        with _queue_lock:
            _queue.append((self, event))
        return event

    post = queue

    def flush(self) -> int:
        """Deliver queued events. Events queued meanwhile wait for the next flush."""
        return flush()

    def record(self, limit: int = 200):
        """Keep the last *limit* events in "history" for debugging."""
        self.history = deque(maxlen=limit) if limit else None
        return self.history


events = EventBus(name="global")
events._counted = True


def flush() -> int:
    if not _queue:
        return 0
    with _queue_lock:
        batch = list(_queue)
        _queue.clear()
    for b, event in batch:
        b.emit(event)
    return len(batch)


def pending() -> int:
    return len(_queue)


# -- scopes ----------------------------------------------------------------
def bus_for(owner) -> EventBus:
    """The scoped bus of a GameObject (or a component's object) or a Scene."""
    kind = _kind(owner)
    if kind == "component":
        owner = owner.game_object
        if owner is None:
            return events
        kind = "object"
    if not kind:
        return events
    b = _buses.get(id(owner))
    if b is None:
        b = EventBus(parent=events if kind == "scene" else None, owner=owner,
                     name=getattr(owner, "name", "") or type(owner).__name__)
        _buses[id(owner)] = b
    return b


def emit_from(origin, name: str, _data: Optional[dict] = None, /, scene=None, **payload) -> Event:
    """Emit an event about *origin* through its object, scene and global buses."""
    b = events
    if _buses:
        obj = _object_of(origin)
        b = _buses.get(id(obj)) if obj is not None else None
        if b is None:
            sc = _scene_of(origin)
            if sc is None:
                sc = scene
            b = _buses.get(id(sc), events)
    return b.emit(name, _data, **payload)


# -- lifetime --------------------------------------------------------------
def release(owner) -> None:
    """Drop every subscription owned by *owner* and its scoped bus."""
    key = id(owner)
    for s in list(_owned.get(key, ())):
        s.unsubscribe()
    b = _buses.pop(key, None)
    if b is not None:
        b.clear()
    if _active_hooks:
        for fn in _cleanup_hooks:
            fn(owner)


def _object_removed(obj) -> None:
    if not (_owned or _buses or _active_hooks):
        return
    for comp in list(getattr(obj, "components", ()) or ()):
        release(comp)
    release(obj)


def _scene_cleared(scene) -> None:
    if not (_owned or _buses or _active_hooks):
        return
    for obj in list(getattr(scene, "objects", ()) or ()):
        _object_removed(obj)


def _scene_hidden(scene) -> None:
    key = id(scene)
    _hidden[key] = weakref.ref(scene, lambda _r, k=key: _hidden.pop(k, None))


def _scene_shown(scene) -> None:
    _hidden.pop(id(scene), None)


def unload_scene(scene) -> None:
    """Permanently drop all subscriptions tied to *scene* and its objects."""
    _hidden.pop(id(scene), None)
    _scene_cleared(scene)
    release(scene)


def reset() -> None:
    """Remove every subscription on every bus and empty the queue."""
    events.clear()
    events.history = None
    events.raise_errors = True
    for b in list(_buses.values()):
        b.clear()
    for lst in list(_owned.values()):
        for s in list(lst):
            s.unsubscribe()
    _buses.clear()
    _owned.clear()
    _hidden.clear()
    with _queue_lock:
        _queue.clear()


__all__ = ["Event", "EventBus", "GameEvent", "Subscription", "events", "bus_for",
           "emit_from", "flush", "pending", "release", "unload_scene", "reset", "has_listeners"]
