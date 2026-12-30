"""
Scene3D - A 3D scene that extends the shared Scene base.
"""
from typing import Dict, List, Optional, Tuple, Union, TYPE_CHECKING, Callable
import json
import uuid
import pygame

from engine import Transform
from engine.scene import Scene, SceneManager  # noqa: F401 – re-export SceneManager
from engine.gameobject import GameObject
from engine.d3.object3d import Object3D
from engine.d3.camera import Camera3D
from engine.d3.light import DirectionalLight3D, PointLight3D, Light3D
from engine.audio import AudioListener
from engine.types import Color, ColorType

if TYPE_CHECKING:
    from .window import Window3D


class Scene3D(Scene):
    """
    A 3D scene that can be displayed in a Window3D.
    
    Subclass this to create different scenes (menu, game, pause screen, etc.)
    
    Example:
        class GameScene(Scene3D):
            def setup(self):
                self.player = self.add_object("player.obj")
                
            def on_update(self):
                self.player.rotation_y += Time.delta_time * 30
                
            def on_key_press(self, key, modifiers):
                if key == Keys.ESCAPE:
                    self.window.show_scene(MenuScene())
        
        class MenuScene(Scene3D):
            def setup(self):
                self.title = self.add_object("title.obj")
    """
    
    def __init__(self):
        """Initialize the 3D scene."""
        super().__init__()
        
        # Camera setup
        self._cameras: List[Camera3D] = []
        self._main_camera: Optional[Camera3D] = None

        # Light caches (invalidated on object/component add/remove)
        self._lights_dirty: bool = True
        self._lights_cached_obj_count: int = -1
        self._cached_directional_lights: List[DirectionalLight3D] = []
        self._cached_point_lights: List[PointLight3D] = []
        self._cached_primary_light: Optional[DirectionalLight3D] = None
        
        # Create default main camera
        cam_obj = GameObject("Main Camera")
        camera = Camera3D(is_main=True)
        cam_obj.add_component(camera)
        cam_obj.add_component(AudioListener())
        cam_obj.transform.position = (0, 5, 10)
        cam_obj.transform.look_at((0, 0, 0))
        self.add_object(cam_obj)
        self._main_camera = camera
    
    @property
    def main_camera(self) -> Camera3D:
        """Get the main camera."""
        if self._main_camera:
            return self._main_camera
        # If no main camera, find first camera with is_main flag
        for cam in self._cameras:
            if cam.is_main:
                self._main_camera = cam
                return cam
        # If no main flag, find first camera
        if self._cameras:
            return self._cameras[0]
        # Fallback (shouldn't happen if initialized correctly)
        cam = Camera3D()
        return cam

    @main_camera.setter
    def main_camera(self, camera: Camera3D):
        """Set the main camera."""
        # Clear is_main flag on all existing cameras
        for cam in self._cameras:
            cam._is_main = False
        
        # Set the new main camera
        if camera in self._cameras:
            camera._is_main = True
            self._main_camera = camera
        else:
            # Auto-add if the camera's game object is in the scene
            if camera.game_object and camera.game_object in self.objects:
                self._cameras.append(camera)
                camera._is_main = True
                self._main_camera = camera

    @property
    def camera(self) -> Camera3D:
        """Alias for main_camera (backward compatibility)."""
        return self.main_camera
    
    @camera.setter
    def camera(self, value: Camera3D):
        """Set main camera (backward compatibility)."""
        self.main_camera = value
    
    @property
    def cameras(self) -> List[Camera3D]:
        """Get all cameras in the scene."""
        return self._cameras.copy()
    
    def get_cameras_sorted(self) -> List[Camera3D]:
        """
        Get all cameras sorted by priority (render order).
        
        Lower priority values render first (background).
        Higher priority values render last (overlay/on top).
        
        Returns:
            List of cameras sorted by priority (ascending).
        """
        return sorted(self._cameras, key=lambda cam: cam.priority)
    
    def add_camera(self, 
                   name: str = "Camera",
                   position: Tuple[float, float, float] = (0, 0, 0),
                   look_at: Optional[Tuple[float, float, float]] = None,
                   fov: float = 60.0,
                   viewport = None,
                   priority: int = 0,
                   is_main: bool = False) -> Camera3D:
        """
        Create and add a new camera to the scene.
        
        Args:
            name: Name for the camera GameObject
            position: Camera position in world space
            look_at: Point the camera should look at (optional)
            fov: Field of view in degrees
            viewport: Viewport for this camera (Viewport object or None for fullscreen)
            priority: Render priority (lower = render first)
            is_main: Whether this is the main camera
            
        Returns:
            The created Camera3D component
        """
        cam_obj = GameObject(name)
        camera = Camera3D(fov=fov, viewport=viewport, priority=priority, is_main=is_main)
        cam_obj.add_component(camera)
        cam_obj.transform.position = position
        
        if look_at:
            cam_obj.transform.look_at(look_at)
        
        self.add_object(cam_obj)
        
        if is_main:
            self.main_camera = camera
        
        return camera
    
    def create_minimap_camera(self,
                              position: Tuple[float, float, float] = (0, 50, 0),
                              look_at: Tuple[float, float, float] = (0, 0, 0),
                              corner: str = 'top-right',
                              size: float = 0.25,
                              fov: float = 60.0) -> Camera3D:
        """
        Create a minimap camera (top-down view in a corner).
        
        Args:
            position: Camera position (high up for top-down view)
            look_at: Point to look at (usually player or scene center)
            corner: 'top-right', 'top-left', 'bottom-right', or 'bottom-left'
            size: Viewport size (0.0 to 1.0)
            fov: Field of view
            
        Returns:
            The created Camera3D component
        """
        from engine.d3.camera import Viewport
        viewport = Viewport.minimap(corner, size)
        return self.add_camera(
            name="Minimap Camera",
            position=position,
            look_at=look_at,
            fov=fov,
            viewport=viewport,
            priority=100  # Render on top
        )
    
    def create_mirror_camera(self,
                             position: Tuple[float, float, float] = (0, 2, -5),
                             look_at: Tuple[float, float, float] = (0, 2, 5),
                             position_str: str = 'top',
                             width: float = 0.3,
                             height: float = 0.15) -> Camera3D:
        """
        Create a rear-view mirror camera.
        
        Args:
            position: Camera position (behind the player)
            look_at: Point to look at (behind the player)
            position_str: 'top', 'top-left', or 'top-right'
            width: Viewport width (0.0 to 1.0)
            height: Viewport height (0.0 to 1.0)
            
        Returns:
            The created Camera3D component
        """
        from engine.d3.camera import Viewport
        viewport = Viewport.mirror(position_str, width, height)
        return self.add_camera(
            name="Mirror Camera",
            position=position,
            look_at=look_at,
            fov=60.0,
            viewport=viewport,
            priority=50  # Render after main but before UI
        )
    
    def remove_camera(self, camera: Camera3D):
        """
        Remove a camera from the scene.
        
        Args:
            camera: The camera to remove
        """
        if camera in self._cameras:
            self._cameras.remove(camera)
            if self._main_camera == camera:
                # Find new main camera
                self._main_camera = None
                for cam in self._cameras:
                    if cam.is_main:
                        self._main_camera = cam
                        break
                if self._main_camera is None and self._cameras:
                    self._main_camera = self._cameras[0]
            if camera.game_object:
                go = camera.game_object
                extras = [
                    c for c in go.components
                    if not isinstance(c, (Camera3D, Transform))
                    and type(c).__name__ != "AudioListener"
                ]
                if not extras:
                    self.remove_object(go)

    def invalidate_light_cache(self) -> None:
        """Mark cached light lists dirty so they are rebuilt on next query."""
        self._lights_dirty = True

    def _ensure_light_cache(self) -> None:
        if not self._lights_dirty and len(self.objects) == self._lights_cached_obj_count:
            return
        dir_lights: List[DirectionalLight3D] = []
        pt_lights: List[PointLight3D] = []
        for obj in self.objects:
            by_type = obj._components_by_type
            db = by_type.get(DirectionalLight3D)
            if db:
                dir_lights.append(db[0])
            pb = by_type.get(PointLight3D)
            if pb:
                pt_lights.extend(pb)
        self._cached_directional_lights = dir_lights
        self._cached_point_lights = pt_lights
        self._cached_primary_light = dir_lights[0] if dir_lights else None
        self._lights_cached_obj_count = len(self.objects)
        self._lights_dirty = False

    def _get_point_lights_cached(self) -> List[PointLight3D]:
        """Internal read-only view of cached point lights (avoids per-frame copy)."""
        self._ensure_light_cache()
        return self._cached_point_lights

    @property
    def light(self) -> Optional[DirectionalLight3D]:
        """Get the first DirectionalLight3D component in the scene, or None if none exists."""
        self._ensure_light_cache()
        return self._cached_primary_light
    
    def get_shadow_casting_lights(self) -> List[Light3D]:
        """Get all lights that cast shadows (directional first, then point, max 4)."""
        from engine.graphics.shadow import MAX_SHADOW_LIGHTS
        self._ensure_light_cache()
        lights: List[Light3D] = []
        for light in self._cached_directional_lights:
            if getattr(light, 'cast_shadows', False):
                lights.append(light)
                if len(lights) >= MAX_SHADOW_LIGHTS:
                    return lights
        for light in self._cached_point_lights:
            if getattr(light, 'cast_shadows', False):
                lights.append(light)
                if len(lights) >= MAX_SHADOW_LIGHTS:
                    return lights
        return lights
    
    def get_all_directional_lights(self) -> List[DirectionalLight3D]:
        """Get all directional lights in the scene."""
        self._ensure_light_cache()
        return list(self._cached_directional_lights)
    
    def get_all_point_lights(self) -> List[PointLight3D]:
        """Get all point lights in the scene."""
        self._ensure_light_cache()
        return list(self._cached_point_lights)
    
    # =========================================================================
    # Object management (3D override)
    # =========================================================================
    
    def add_object(self, obj_or_filename, **kwargs) -> GameObject:
        position = kwargs.pop('position', None)
        rotation = kwargs.pop('rotation', None)
        scale = kwargs.pop('scale', None)

        if isinstance(obj_or_filename, GameObject):
            go = obj_or_filename
        elif isinstance(obj_or_filename, Object3D):
            go = GameObject()
            go.add_component(obj_or_filename)
        else:
            from engine.component import Component
            if obj_or_filename is None or isinstance(obj_or_filename, (Component, type)):
                kind = type(obj_or_filename).__name__
                raise TypeError(f"Scene3D.add_object() needs a GameObject, an Object3D or a model path, got {kind}. "
                                f"Wrap components first: go = GameObject(); go.add_component({kind}_instance).")
            go = GameObject()
            obj3d = Object3D(obj_or_filename, **kwargs)
            go.add_component(obj3d)
        
        if position is not None:
            go.transform.position = position
        if rotation is not None:
            go.transform.rotation = rotation
        if scale is not None:
            go.transform.scale = scale
            
        self.objects.append(go)
        self._objects_set.add(go)
        
        # Set scene reference on the GameObject for components like ParticleSystem
        go._scene = self

        # ParticleSystem needs the scene to own its pooled particle GameObjects.
        # If the component was attached before add_object, on_attach had no scene
        # and may have failed to build the pool (or built it on the Window, which
        # is never rendered — Window3D draws current_scene.objects only).
        ps = getattr(go, "_particle_system", None)
        if ps is not None and hasattr(ps, "_on_host_added_to_scene"):
            ps._on_host_added_to_scene(self)
        
        # Initialize GPU if window is available
        if self.window and self.window._ctx:
            obj3d_comp = go.get_component(Object3D)
            if obj3d_comp:
                self.window._ensure_mesh(obj3d_comp)
            # Also ensure meshes for any particle pool objects just added
            if ps is not None:
                for particle in getattr(ps, "_particles", []) or []:
                    p3d = particle.obj.get_component(Object3D) if particle.obj else None
                    if p3d and not getattr(p3d, "_gpu_initialized", False):
                        self.window._ensure_mesh(p3d)
        
        # Note: awake_components() and start_components() should NOT be called here
        # They should only be called when play mode begins
        
        # Register cameras
        for cam in go.get_components(Camera3D):
            if cam not in self._cameras:
                self._cameras.append(cam)
                if self._main_camera is None:
                    self._main_camera = cam
        
        # Keep the fast updatable container in sync (for large scenes)
        self._register_updatable_if_needed(go)
        self._lights_dirty = True
        self.invalidate_component_caches()
        
        return go
    
    def remove_object(self, obj: GameObject):
        """Remove object from scene, including all its children recursively."""
        if obj not in self._objects_set:
            return
        
        # Collect all descendants (children, grandchildren, etc.) first
        descendants = []
        def collect_descendants(transform):
            for child in transform.children:  # children is a property, not a method
                if child.game_object in self._objects_set:
                    descendants.append(child.game_object)
                    collect_descendants(child)
        
        collect_descendants(obj.transform)
        
        # Remove all descendants first (bottom-up)
        from engine import events as _ev
        for descendant in descendants:
            if descendant in self._objects_set:
                _ev._object_removed(descendant)
                # Release GPU resources
                desc_obj3d = descendant.get_component(Object3D)
                if desc_obj3d:
                    if self.window:
                        self.window._release_mesh(desc_obj3d)
                    else:
                        desc_obj3d._release_gpu()
                
                # Unregister cameras
                for cam in descendant.get_components(Camera3D):
                    if cam in self._cameras:
                        self._cameras.remove(cam)
                        if self._main_camera == cam:
                            self._main_camera = self._cameras[0] if self._cameras else None
                
                self.objects.remove(descendant)
                self._objects_set.discard(descendant)
                if hasattr(descendant, '_scene'):
                    descendant._scene = None
                self._unregister_updatable(descendant)
                self._unregister_fixed_updatable(descendant)
                self._unregister_late_updatable(descendant)
        
        # Now remove the main object
        obj3d = obj.get_component(Object3D)
        if obj3d:
            if self.window:
                self.window._release_mesh(obj3d)
            else:
                obj3d._release_gpu()
        
        # Unregister cameras
        for cam in obj.get_components(Camera3D):
            if cam in self._cameras:
                self._cameras.remove(cam)
                if self._main_camera == cam:
                    self._main_camera = self._cameras[0] if self._cameras else None

        _ev._object_removed(obj)
        self.objects.remove(obj)
        self._objects_set.discard(obj)
        if hasattr(obj, '_scene'):
            obj._scene = None
        self._unregister_updatable(obj)
        self._unregister_fixed_updatable(obj)
        self._unregister_late_updatable(obj)
        self._lights_dirty = True
        self.invalidate_component_caches()
    
    def clear_objects(self):
        """Remove all objects from scene."""
        from engine import events as _ev
        _ev._scene_cleared(self)
        for obj in self.objects:
            obj3d = obj.get_component(Object3D)
            if obj3d:
                if self.window:
                    self.window._release_mesh(obj3d)
                else:
                    obj3d._release_gpu()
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
        # Drop any pending deferred work so a cleared scene stays empty
        if hasattr(self, '_deferred_add'):
            self._deferred_add.clear()
        if hasattr(self, '_deferred_destroy'):
            self._deferred_destroy.clear()
        self._lights_dirty = True
        self.invalidate_component_caches()
        self._cameras.clear()
        self._main_camera = None
    
    def load_object(self, filename: str, **kwargs) -> GameObject:
        """
        Load and add a 3D object from file.
        
        Alias for add_object() with a filename.
        """
        return self.add_object(filename, **kwargs)

    def setup(self):
        """Set up the 3D scene with default light if none exists."""
        if self.light is None:
            light_obj = GameObject("Directional Light")
            light_obj.add_component(DirectionalLight3D())
            light_obj.transform.rotation = (-45, 30, 0)
            self.add_object(light_obj)

    # =========================================================================
    # Serialization
    # =========================================================================

    def save(self, path: str) -> None:
        """
        Save this scene (camera, light, objects) to a scene file.
        """
        data = self._to_scene_dict()
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)

    @classmethod
    def load(cls, path: str) -> "Scene3D":
        """
        Load a scene file and return the created Scene3D.
        """
        from engine.scene import _read_scene_file
        data = _read_scene_file(path)
        from pathlib import Path
        from .object3d import set_model_search_roots, _MODEL_SEARCH_ROOTS
        scene_dir = Path(path).resolve().parent
        previous = list(_MODEL_SEARCH_ROOTS)
        set_model_search_roots([scene_dir.parent, scene_dir, *previous])
        try:
            return cls._from_scene_dict(data)
        finally:
            set_model_search_roots(previous)

    def _to_scene_dict(self) -> dict:
        # Handle Vector3 or numpy array for camera position/target
        cam_pos = self.camera.position
        cam_target = self.camera.target
        if hasattr(cam_pos, 'to_list'):
            cam_pos = cam_pos.to_list()
        elif hasattr(cam_pos, 'tolist'):
            cam_pos = cam_pos.tolist()
        if hasattr(cam_target, 'to_list'):
            cam_target = cam_target.to_list()
        elif hasattr(cam_target, 'tolist'):
            cam_target = cam_target.tolist()
            
        # Filter out internal particle system particles (they're managed by ParticleSystem)
        visible_objects = [obj for obj in self.objects 
                           if not getattr(obj, '_is_particle_system_particle', False)]
        
        return {
            "_mode": "3d",
            "camera": {
                "position": cam_pos,
                "target": cam_target,
                "fov": self.camera.fov,
                "near": self.camera.near,
                "far": self.camera.far,
            },
            "objects": [obj._to_prefab_dict() for obj in visible_objects],
        }

    def clone(self) -> "Scene3D":
        """
        Create a deep copy of this scene.
        """
        data = self._to_scene_dict()
        new_scene = self.__class__._from_scene_dict(data)
        # Copy editor specific labels if any
        if hasattr(self, 'editor_label'):
            new_scene.editor_label = self.editor_label
        return new_scene

    @classmethod
    def _from_scene_dict(cls, data: dict) -> "Scene3D":
        scene = cls()
        scene.clear_objects()

        go_registry: Dict[str, GameObject] = {}
        loaded: List[GameObject] = []
        for obj_data in data.get("objects", []):
            obj = GameObject._from_prefab_dict(obj_data)
            if obj._id in go_registry:
                obj._id = str(uuid.uuid4())
            go_registry[obj._id] = obj
            loaded.append(obj)

        for obj in loaded:
            cls._resolve_component_references(obj, go_registry)

        for obj in loaded:
            scene.add_object(obj)

        GameObject._relink_transform_hierarchy(loaded)

        from .particle import ParticleSystem
        for obj in scene.objects:
            for comp in obj.components:
                if isinstance(comp, ParticleSystem) and comp._container is not scene:
                    old_container = comp._container
                    for p in comp._particles:
                        if (old_container is not None
                                and hasattr(old_container, 'objects')
                                and p.obj in old_container.objects):
                            old_container.objects.remove(p.obj)
                    comp._particles = []
                    comp._container = scene

        camera_data = data.get("camera", {})
        if camera_data and scene._main_camera is not None:
            cam = scene._main_camera
            if "position" in camera_data:
                cam.position = camera_data["position"]
            if "target" in camera_data:
                cam.target = camera_data["target"]
            cam.fov = camera_data.get("fov", cam.fov)
            cam.near = camera_data.get("near", cam.near)
            cam.far = camera_data.get("far", cam.far)

        light_data = data.get("light", {})
        if light_data:
            light_obj = GameObject("Legacy Light")
            light = DirectionalLight3D()
            light.direction = light_data.get("direction", light.direction)
            light.color = light_data.get("color", light.color)
            light.intensity = light_data.get("intensity", light.intensity)
            light.ambient = light_data.get("ambient", light.ambient)
            light_obj.add_component(light)
            scene.add_object(light_obj)

        return scene
    
    @staticmethod
    def _resolve_component_references(obj: GameObject, go_registry: Dict[str, GameObject]) -> None:
        """
        Second pass: Resolve component references in all components of an object.
        This is needed because component references point to other objects/components
        that may not exist during the first pass of deserialization.
        """
        from ..gameobject import GameObject
        
        for component in obj.components:
            # Check if this component has serialized state that needs resolution
            serialized_state = getattr(component, '_serialized_state', None)
            if serialized_state:
                # Re-deserialize with the registry to resolve component references
                restored_state = GameObject._deserialize_value(serialized_state, go_registry)
                component.__dict__.update(restored_state)
                # Clean up the temporary attribute
                delattr(component, '_serialized_state')
                hook = getattr(component, "_after_deserialize", None)
                if hook is not None:
                    hook()


# SceneManager is re-exported from engine.scene at the top of this file.
