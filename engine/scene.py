"""
Scene - Base scene class shared by both 2D and 3D engines.
Provides object management, lifecycle, input handling, and UI canvas.
"""
from engine import errors as _err
from typing import List, Optional, Tuple, Union, Callable, TYPE_CHECKING
import json
import threading
import time

from engine.gameobject import GameObject
from engine import events as _ev
from engine.component import Script
from engine.types import Color, ColorType

if TYPE_CHECKING:
    from engine.ui.manager import UIManager


class Scene:
    """
    Base scene that can hold GameObjects and receive lifecycle / input callbacks.

    Subclass this (or Scene3D / Scene2D) to create different scenes
    (menu, game, pause screen, etc.).
    """

    def __init__(self):
        self.window = None
        self.objects: List[GameObject] = []
        self._objects_set: set = set()              # O(1) membership mirror
        # Updatables is a (usually much smaller) list of GameObjects that have
        # Scripts, Rigidbodies, Animators or active coroutines.  The Cython
        # game loop and other simulation code iterate only this list for very
        # large scenes full of passive objects.
        self._updatables: List[GameObject] = []
        self._updatables_set: set = set()          # O(1) membership mirror
        # Opt-in phase lists (only objects whose scripts override the method)
        self._fixed_updatables: List[GameObject] = []
        self._fixed_updatables_set: set = set()    # O(1) membership mirror
        self._late_updatables: List[GameObject] = []
        self._late_updatables_set: set = set()     # O(1) membership mirror
        # Optional Cython-backed fast container (used for scans/rebuilds and
        # future direct C-level iteration).
        self._entity_container = None
        # Deferred instantiation / destruction queues (flushed at end of frame)
        self._deferred_add: List[Tuple[GameObject, dict]] = []
        self._deferred_destroy: List[GameObject] = []
        self._setup_done = False
        # Lazy-init canvas to avoid import issues at module level
        self._canvas: Optional['UIManager'] = None
        # Scene-level physics settings (gravity, solver, warm-start, islands)
        from engine.physics.world import PhysicsWorld
        self.physics = PhysicsWorld()
        # Scene-level component caches (avoid per-frame / per-step full-scene scans)
        self._colliders3d_cache: List = []
        self._colliders3d_dirty: bool = True
        self._colliders3d_cached_obj_count: int = -1
        self._interactable_colliders3d_cache: List = []
        self._interactables_dirty: bool = True
        self._interactables_cached_obj_count: int = -1
        self._audio_listeners_cache: List = []
        self._audio_listeners_dirty: bool = True
        self._audio_listeners_cached_obj_count: int = -1
        # Lazy 3D collider BVH for O(log N) raycasts
        self._bvh3d = None
        self._bvh3d_structure_dirty: bool = True
        self._bvh3d_dirty_objects: set = set()

    # -- UI canvas (lazy) ---------------------------------------------------

    @property
    def canvas(self):
        if self._canvas is None:
            from engine.ui.manager import UIManager
            self._canvas = UIManager(self)
        return self._canvas

    @canvas.setter
    def canvas(self, value):
        self._canvas = value

    # -- Window attachment --------------------------------------------------

    @property
    def events(self):
        """Event bus scoped to this scene; events bubble to the global bus."""
        return _ev.bus_for(self)

    def unload(self):
        """Drop event subscriptions and input callbacks tied to this scene."""
        _ev.unload_scene(self)

    def _attach_window(self, window):
        self.window = window
        _ev._scene_shown(self)
        if not self._setup_done:
            self.setup()
            self._setup_done = True

    def _detach_window(self):
        self.on_hide()
        # Subscriptions owned by a hidden scene sleep until it is shown again.
        _ev._scene_hidden(self)

    # -- Object management --------------------------------------------------

    def add_object(self, obj: GameObject, **kwargs) -> GameObject:
        position = kwargs.pop('position', None)
        rotation = kwargs.pop('rotation', None)
        scale = kwargs.pop('scale', None)

        if not isinstance(obj, GameObject):
            obj = GameObject(str(obj))

        if obj in self._objects_set:
            return obj

        if position is not None:
            obj.transform.position = position
        if rotation is not None:
            obj.transform.rotation = rotation
        if scale is not None:
            obj.transform.scale = scale

        self.objects.append(obj)
        self._objects_set.add(obj)
        obj._scene = self
        # ParticleSystem needs the scene to build its GameObject pool. If the
        # component was attached before add_object, on_attach had no scene yet.
        ps = getattr(obj, "_particle_system", None)
        if ps is not None and hasattr(ps, "_on_host_added_to_scene"):
            ps._on_host_added_to_scene(self)
        # Register for fast simulation path if this object carries behavior
        self._register_updatable_if_needed(obj)
        self.invalidate_component_caches()
        return obj

    def remove_object(self, obj: GameObject):
        if obj not in self._objects_set:
            return
        # Remove descendants first
        descendants = []
        def _collect(transform):
            for child in transform.children:
                if child.game_object in self._objects_set:
                    descendants.append(child.game_object)
                    _collect(child)
        _collect(obj.transform)
        for desc in descendants:
            if desc in self._objects_set:
                _ev._object_removed(desc)
                self.objects.remove(desc)
                self._objects_set.discard(desc)
                if hasattr(desc, '_scene'):
                    desc._scene = None
                self._unregister_updatable(desc)
                self._unregister_fixed_updatable(desc)
                self._unregister_late_updatable(desc)
        _ev._object_removed(obj)
        self.objects.remove(obj)
        self._objects_set.discard(obj)
        if hasattr(obj, '_scene'):
            obj._scene = None
        self._unregister_updatable(obj)
        self._unregister_fixed_updatable(obj)
        self._unregister_late_updatable(obj)
        self.invalidate_component_caches()

    def clear_objects(self):
        _ev._scene_cleared(self)
        for obj in self.objects:
            if hasattr(obj, '_scene'):
                obj._scene = None
        self.objects.clear()
        self._objects_set.clear()
        if hasattr(self, '_updatables'):
            self._updatables.clear()
        if hasattr(self, '_updatables_set'):
            self._updatables_set.clear()
        if hasattr(self, '_fixed_updatables'):
            self._fixed_updatables.clear()
        if hasattr(self, '_fixed_updatables_set'):
            self._fixed_updatables_set.clear()
        if hasattr(self, '_late_updatables'):
            self._late_updatables.clear()
        if hasattr(self, '_late_updatables_set'):
            self._late_updatables_set.clear()
        if hasattr(self, '_deferred_add'):
            self._deferred_add.clear()
        if hasattr(self, '_deferred_destroy'):
            self._deferred_destroy.clear()
        self.invalidate_component_caches()

    # -- Cached component lists & 3D collider BVH --------------------------

    def invalidate_component_caches(self) -> None:
        """Mark cached collider, interactable, audio-listener, and BVH caches dirty."""
        self._colliders3d_dirty = True
        self._interactables_dirty = True
        self._audio_listeners_dirty = True
        self._bvh3d_structure_dirty = True
        dirty_objs = getattr(self, "_bvh3d_dirty_objects", None)
        if dirty_objs is not None:
            dirty_objs.clear()

    def get_colliders_3d(self) -> List:
        """Return cached list of all 3D colliders in this scene."""
        if (
            not getattr(self, "_colliders3d_dirty", True)
            and len(self.objects) == getattr(self, "_colliders3d_cached_obj_count", -1)
        ):
            return self._colliders3d_cache
        from engine.d3.physics.collider import Collider3D
        found = []
        for obj in self.objects:
            cols = obj._components_by_type.get(Collider3D)
            if cols:
                found.extend(cols)
        self._colliders3d_cache = found
        self._colliders3d_cached_obj_count = len(self.objects)
        self._colliders3d_dirty = False
        return found

    def get_interactable_colliders_3d(self) -> List:
        """Return cached list of 3D colliders on Interactable objects."""
        if (
            not getattr(self, "_interactables_dirty", True)
            and len(self.objects) == getattr(self, "_interactables_cached_obj_count", -1)
        ):
            return self._interactable_colliders3d_cache
        from engine.d3.interactable import Interactable
        from engine.d3.physics.collider import Collider3D
        found = []
        for obj in self.objects:
            by_type = obj._components_by_type
            if not by_type.get(Interactable):
                continue
            cols = by_type.get(Collider3D)
            if cols:
                found.extend(cols)
        self._interactable_colliders3d_cache = found
        self._interactables_cached_obj_count = len(self.objects)
        self._interactables_dirty = False
        return found

    def get_audio_listeners(self) -> List:
        """Return cached list of AudioListener components in this scene."""
        if (
            not getattr(self, "_audio_listeners_dirty", True)
            and len(self.objects) == getattr(self, "_audio_listeners_cached_obj_count", -1)
        ):
            return self._audio_listeners_cache
        from engine.audio import AudioListener
        found = []
        for obj in self.objects:
            listeners = obj._components_by_type.get(AudioListener)
            if listeners:
                found.extend(listeners)
        self._audio_listeners_cache = found
        self._audio_listeners_cached_obj_count = len(self.objects)
        self._audio_listeners_dirty = False
        return found

    def get_audio_listener(self):
        """Return the first AudioListener in this scene, or None."""
        listeners = self.get_audio_listeners()
        return listeners[0] if listeners else None

    def get_collider_bvh(self):
        """Return an up-to-date :class:`ColliderBVH` for this scene's 3D colliders."""
        from engine.d3.physics.bvh import ColliderBVH
        from engine.d3.physics.collider import Collider3D

        bvh = getattr(self, "_bvh3d", None)
        struct_dirty = getattr(self, "_bvh3d_structure_dirty", True)
        obj_count_changed = len(self.objects) != getattr(self, "_colliders3d_cached_obj_count", -1)
        if bvh is None or struct_dirty or obj_count_changed:
            cols = self.get_colliders_3d()
            if bvh is None:
                bvh = ColliderBVH(cols)
                self._bvh3d = bvh
            else:
                bvh.rebuild(cols)
            self._bvh3d_structure_dirty = False
            dirty_objs = getattr(self, "_bvh3d_dirty_objects", None)
            if dirty_objs is not None:
                dirty_objs.clear()
            return bvh

        dirty_objs = getattr(self, "_bvh3d_dirty_objects", None)
        if dirty_objs:
            if len(dirty_objs) > max(32, len(self._colliders3d_cache) // 4):
                bvh.rebuild(self.get_colliders_3d())
            else:
                dirty_cols = []
                for go in dirty_objs:
                    cols = go._components_by_type.get(Collider3D)
                    if cols:
                        dirty_cols.extend(cols)
                if dirty_cols and not bvh.refit_colliders(dirty_cols):
                    bvh.rebuild(self.get_colliders_3d())
            dirty_objs.clear()
        return bvh

    def raycast_closest(self, origin, direction, max_distance: float = float("inf"), **kwargs):
        """BVH-accelerated closest raycast against this scene's 3D colliders."""
        return self.get_collider_bvh().raycast_closest(
            origin, direction, max_distance=max_distance, **kwargs
        )

    def raycast_all(self, origin, direction, max_distance: float = float("inf"), **kwargs):
        """BVH-accelerated raycast returning all hits in this scene sorted by distance."""
        return self.get_collider_bvh().raycast_all(
            origin, direction, max_distance=max_distance, **kwargs
        )

    # -- Fast entity/component container support ---------------------------

    def _register_updatable(self, obj: 'GameObject'):
        """Register a GameObject as requiring per-frame simulation work.

        This is called automatically when Scripts, Rigidbodies, Animators or
        coroutines are added.  The Cython fast path will iterate only the
        much smaller _updatables list instead of every object in the scene.

        Uses a companion set for O(1) membership checks so that scenes with
        thousands of objects don't pay linear scan costs on every registration.
        """
        if not hasattr(self, '_updatables'):
            self._updatables = []
        if not hasattr(self, '_updatables_set'):
            self._updatables_set = set(self._updatables)
        if obj not in self._updatables_set:
            self._updatables.append(obj)
            self._updatables_set.add(obj)

        # Also feed the Cython container when present (for advanced use / rebuilds)
        if self._entity_container is not None:
            try:
                self._entity_container._ensure_updatable(obj)
            except Exception as exc:
                from engine.log import get_logger
                get_logger("scene").debug("entity_container ensure failed: %s", exc)

    def _unregister_updatable(self, obj: 'GameObject'):
        """Remove an object from the updatables fast list (called on remove)."""
        if not hasattr(self, '_updatables_set'):
            self._updatables_set = set(self._updatables) if hasattr(self, '_updatables') else set()
        if obj in self._updatables_set:
            self._updatables_set.discard(obj)
            try:
                self._updatables.remove(obj)
            except ValueError:
                pass

    def _register_fixed_updatable(self, obj: 'GameObject'):
        if not hasattr(self, '_fixed_updatables'):
            self._fixed_updatables = []
        if not hasattr(self, '_fixed_updatables_set'):
            self._fixed_updatables_set = set(self._fixed_updatables)
        if obj not in self._fixed_updatables_set:
            self._fixed_updatables.append(obj)
            self._fixed_updatables_set.add(obj)

    def _unregister_fixed_updatable(self, obj: 'GameObject'):
        if not hasattr(self, '_fixed_updatables_set'):
            self._fixed_updatables_set = set(self._fixed_updatables) if hasattr(self, '_fixed_updatables') else set()
        if obj in self._fixed_updatables_set:
            self._fixed_updatables_set.discard(obj)
            try:
                self._fixed_updatables.remove(obj)
            except ValueError:
                pass

    def _register_late_updatable(self, obj: 'GameObject'):
        if not hasattr(self, '_late_updatables'):
            self._late_updatables = []
        if not hasattr(self, '_late_updatables_set'):
            self._late_updatables_set = set(self._late_updatables)
        if obj not in self._late_updatables_set:
            self._late_updatables.append(obj)
            self._late_updatables_set.add(obj)

    def _unregister_late_updatable(self, obj: 'GameObject'):
        if not hasattr(self, '_late_updatables_set'):
            self._late_updatables_set = set(self._late_updatables) if hasattr(self, '_late_updatables') else set()
        if obj in self._late_updatables_set:
            self._late_updatables_set.discard(obj)
            try:
                self._late_updatables.remove(obj)
            except ValueError:
                pass

    def _register_updatable_if_needed(self, obj: 'GameObject'):
        """Check object state and register only if it has behavioral components."""
        # Delegate to GameObject so phase lists stay consistent
        if hasattr(obj, '_refresh_updatable_registration'):
            # Temporarily attach scene if not set (add_object sets it first)
            obj._refresh_updatable_registration()
            return
        if (getattr(obj, '_scripts_update', None) and len(obj._scripts_update) > 0) or \
           (getattr(obj, '_scripts', None) and len(obj._scripts) > 0) or \
           getattr(obj, '_active_coroutines', None) or \
           getattr(obj, '_end_of_frame_coroutines', None) or \
           getattr(obj, '_rigidbody', None) is not None or \
           getattr(obj, '_animator', None) is not None or \
           getattr(obj, '_particle_system', None) is not None:
            self._register_updatable(obj)

    # -- Deferred instantiation / destruction (safe mid-frame) ---------------

    def instantiate(self, obj: 'GameObject', **kwargs) -> 'GameObject':
        """Queue a GameObject for addition at the end of the current frame.

        This is the safe way to spawn objects during ``update`` / ``fixed_update``
        without mutating the objects list while it is being iterated.  The
        object is actually added when :meth:`_flush_deferred` runs (called
        automatically by the window after all per-frame work is done).

        Returns the *same* GameObject so callers can keep a reference.
        """
        from engine.component import Component
        if obj is None or isinstance(obj, (Component, type)) or type(obj).__name__ == "Prefab":
            raise TypeError(f"scene.instantiate() needs a GameObject, got {type(obj).__name__}. "
                            "For prefabs use prefab.instantiate(scene).")
        self._deferred_add.append((obj, kwargs))
        return obj

    def destroy(self, obj: 'GameObject') -> None:
        """Queue a GameObject for removal at the end of the current frame.

        Like ``instantiate``, this avoids mutating the objects list while the
        frame is in progress.  Actual removal happens in :meth:`_flush_deferred`.
        """
        from engine.component import Component
        if isinstance(obj, (str, Component)):
            raise TypeError(f"scene.destroy() needs a GameObject, got {type(obj).__name__}. "
                            "Inside a script use self.scene.destroy(self.game_object).")
        self._deferred_destroy.append(obj)

    def _flush_deferred(self) -> None:
        """Process all queued instantiate / destroy requests.

        Called once per frame by the window **after** all update phases and
        end-of-frame coroutines have completed, but before rendering.
        """
        # Process destroys first — an object queued for both add and destroy
        # in the same frame should end up removed.
        if self._deferred_destroy:
            pending = list(self._deferred_destroy)
            self._deferred_destroy.clear()
            for obj in pending:
                self.remove_object(obj)

        if self._deferred_add:
            pending = list(self._deferred_add)
            self._deferred_add.clear()
            destroyed = set(self._deferred_destroy)
            for obj, kwargs in pending:
                if obj in destroyed:
                    continue
                self.add_object(obj, **kwargs)

    def _ensure_entity_container(self):
        """Lazily create the Cython fast entity container if acceleration is on."""
        if self._entity_container is not None:
            return
        try:
            from engine.cython import CYTHON_ENABLED
            if not CYTHON_ENABLED:
                return
            from engine.cython.cy_entities import EntityContainer
            self._entity_container = EntityContainer()
            # Seed it with whatever we already have
            for o in self._updatables:
                self._entity_container._ensure_updatable(o)
        except Exception as exc:
            from engine.log import get_logger
            get_logger("scene").debug("entity container init failed: %s", exc)
            self._entity_container = None

    def get_objects_by_name(self, name: str) -> List[GameObject]:
        return [o for o in self.objects if o.name == name]

    def require_object(self, name: str) -> GameObject:
        """The first object called *name*, or LookupError listing the names present."""
        for o in self.objects:
            if o.name == name:
                return o
        names = list(dict.fromkeys(o.name for o in self.objects))
        raise LookupError(f"No object named '{name}' in the scene." + _err.hint(name, names, "Objects"))

    def get_objects_by_tag(self, tag: str) -> List[GameObject]:
        return [o for o in self.objects if o.tag == tag]

    # -- Script lifecycle ---------------------------------------------------

    def start_components(self):
        for obj in self.objects:
            obj.start_components()

    def awake_components(self):
        for obj in self.objects:
            obj.awake_components()

    # -- Lifecycle (override) -----------------------------------------------

    def setup(self):
        pass

    def on_show(self):
        pass

    def on_hide(self):
        pass

    def on_update(self):
        pass

    def on_late_update(self):
        """Called after every LateUpdate, just before the frame is rendered."""
        pass

    def on_draw(self):
        pass

    def _draw_script_overlays(self, window):
        """Call ``on_draw(window)`` on every playing script that overrides it."""
        from engine.component import Script
        for obj in list(self.objects):
            if not getattr(obj, "active", True):
                continue
            for comp in list(getattr(obj, "_scripts", ()) or ()):
                if not getattr(comp, "_started", False) or not getattr(comp, "enabled", True):
                    continue
                if type(comp).on_draw is Script.on_draw:
                    continue
                try:
                    comp.on_draw(window)
                except Exception:
                    from engine.log import get_logger
                    get_logger("scene").exception("on_draw failed on %r", comp)

    # -- Input (override) ---------------------------------------------------

    def _dispatch_script_input(self, hook: str, *args) -> None:
        """Forward an input event to playing scripts that override *hook*."""
        from engine.component import Script
        for obj in list(self.objects):
            if not getattr(obj, "active", True):
                continue
            for comp in list(getattr(obj, "_scripts", ()) or ()):
                if not getattr(comp, "_started", False) or not getattr(comp, "enabled", True):
                    continue
                method = getattr(type(comp), hook, None)
                if method is None or method is getattr(Script, hook, None):
                    continue
                try:
                    method(comp, *args)
                except Exception:
                    from engine.log import get_logger
                    get_logger("scene").exception("%s failed on %r", hook, comp)

    def on_key_press(self, key: int, modifiers: int):
        self._dispatch_script_input("on_key_press", key, modifiers)

    def on_key_release(self, key: int, modifiers: int):
        self._dispatch_script_input("on_key_release", key, modifiers)

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int):
        self._dispatch_script_input("on_mouse_press", x, y, button, modifiers)

    def on_cursor_recapture(self):
        self._dispatch_script_input("on_cursor_recapture")

    def on_cursor_release(self):
        self._dispatch_script_input("on_cursor_release")

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int):
        self._dispatch_script_input("on_mouse_release", x, y, button, modifiers)

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int):
        self._dispatch_script_input("on_mouse_motion", x, y, dx, dy)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: int, scroll_y: int):
        self._dispatch_script_input("on_mouse_scroll", x, y, scroll_x, scroll_y)

    def on_resize(self, width: int, height: int):
        pass

    # -- 2D drawing helpers (delegate to window) ----------------------------

    def draw_text(self, text, x, y, color=Color.WHITE, font_size=24,
                  font_name=None, anchor_x='left', anchor_y='top',
                  baseline_adjust=True):
        if self.window:
            self.window.draw_text(text, x, y, color, font_size, font_name,
                                  anchor_x, anchor_y, baseline_adjust)

    def draw_rectangle(self, x, y, width, height, color, border_width=0):
        if self.window:
            self.window.draw_rectangle(x, y, width, height, color, border_width)

    def draw_circle(self, x, y, radius, color, border_width=2, aa=True):
        if self.window:
            self.window.draw_circle(x, y, radius, color, border_width, aa)

    def draw_ellipse(self, x, y, width, height, color, border_width=2, aa=True):
        if self.window:
            self.window.draw_ellipse(x, y, width, height, color, border_width, aa)

    def draw_polygon(self, points, color, border_width=2, aa=True):
        if self.window:
            self.window.draw_polygon(points, color, border_width, aa)

    def draw_line(self, start, end, color, width=2, aa=True):
        if self.window:
            self.window.draw_line(start, end, color, width, aa)

    def draw_image(self, image, x, y, scale=1.0, alpha=1.0):
        if self.window:
            self.window.draw_image(image, x, y, scale, alpha)

    # -- Fast Cython entity/component container support ---------------------

    def rebuild_updatables(self):
        """
        Rebuild the _updatables list by scanning all objects.

        Uses the Cython EntityContainer (from cy_entities) for a fast C-level
        scan when Cython acceleration is available.  This is the main hook
        for the "fast container for very large numbers of objects".
        """
        self._ensure_entity_container()
        if self._entity_container is not None:
            try:
                self._updatables = self._entity_container.collect_updatables(self.objects)
            except Exception:
                from engine.log import get_logger
                get_logger("scene").debug(
                    "EntityContainer.collect_updatables failed, falling back to pure-Python",
                    exc_info=True,
                )
                self._entity_container = None

        if self._entity_container is None:
            self._updatables = [
                obj for obj in self.objects
                if hasattr(obj, "_has_frame_behavior") and obj._has_frame_behavior()
            ]
        self._updatables_set = set(self._updatables)
        self._fixed_updatables = [
            obj for obj in self.objects if getattr(obj, "_scripts_fixed", None)
        ]
        self._fixed_updatables_set = set(self._fixed_updatables)
        self._late_updatables = [
            obj for obj in self.objects if getattr(obj, "_scripts_late", None)
        ]
        self._late_updatables_set = set(self._late_updatables)


def _read_scene_file(path):
    import json
    with _err.open_hinted(path, "Scene file", (".scene", ".json"), encoding="utf-8") as handle:
        try:
            return json.load(handle)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(f"Scene file {path} is not valid JSON: {exc.msg}", exc.doc, exc.pos) from None


class SceneManager:
    """
    Manages scene loading with both synchronous and asynchronous options.
    """
    ProgressCallback = Callable[[float], None]

    def __init__(self):
        self._current_load: Optional[threading.Thread] = None
        self._loading_progress: float = 0.0
        self._loaded_scene: Optional[Scene] = None
        self._loading_error: Optional[Exception] = None
        self._pending_callbacks: list = []
        self._lock = threading.Lock()

    def poll(self):
        with self._lock:
            callbacks = list(self._pending_callbacks)
            self._pending_callbacks.clear()
        for cb in callbacks:
            cb()

    @staticmethod
    def load_scene(path: str) -> 'Scene':
        data = _read_scene_file(path)
        if data.get("_mode") != "2d":
            from pathlib import Path
            from engine.d3.object3d import set_model_search_roots, _MODEL_SEARCH_ROOTS
            scene_dir = Path(path).resolve().parent
            previous = list(_MODEL_SEARCH_ROOTS)
            set_model_search_roots([scene_dir.parent, scene_dir, *previous])
            try:
                from engine.d3.scene import Scene3D
                return Scene3D._from_scene_dict(data)
            finally:
                set_model_search_roots(previous)
        if data.get("_mode") == "2d":
            from engine.d2.scene2d import Scene2D
            return Scene2D._from_scene_dict(data)
        from engine.d3.scene import Scene3D
        return Scene3D._from_scene_dict(data)

    def load_scene_async(self, path, on_progress=None, on_complete=None, on_error=None):
        from engine.d3.scene import Scene3D
        self._loading_progress = 0.0
        self._loaded_scene = None
        self._loading_error = None

        def _load():
            try:
                self._loading_progress = 0.1
                if on_progress:
                    on_progress(0.1)
                scene = SceneManager.load_scene(path)
                self._loading_progress = 1.0
                self._loaded_scene = scene
                if on_progress:
                    on_progress(1.0)
                if on_complete:
                    with self._lock:
                        self._pending_callbacks.append(lambda: on_complete(scene))
            except Exception as e:
                self._loading_error = e
                if on_error:
                    # Python unbinds `e` when the except block ends.
                    error = e
                    with self._lock:
                        self._pending_callbacks.append(lambda: on_error(error))

        self._current_load = threading.Thread(target=_load, daemon=True)
        self._current_load.start()

    def get_loading_progress(self) -> float:
        if self._current_load is None or not self._current_load.is_alive():
            return 1.0 if self._loaded_scene else 0.0
        return self._loading_progress

    def is_loading(self) -> bool:
        return self._current_load is not None and self._current_load.is_alive()

    def get_loaded_scene(self):
        return self._loaded_scene

    def get_loading_error(self):
        return self._loading_error
