# PyEngine API reference

Generated from the engine source by `python -m engine.apiref`. Do not edit by hand.

Signatures omit type hints. Internal and rarely used members are left out; read the engine source for those. `Fields` are tunable values you can assign after construction.

Sections: Window and scenes | Objects and components | Rendering | Physics | Character and combat | Input | Gameplay events | HTML UI | Animation | Assets and audio | Testing | Math

## Window and scenes

### WindowBase(width=800, height=600, title="Engine", resizable=False, project_root=".", auto_load_scriptable_assets=True, background_color=(0.1, 0.1, 0.15), use_pygame_window=True, use_pygame_events=True, vsync=False, manage_gc=None, gc_debug=False, splash=None)

`from engine.window_base import WindowBase`. Abstract base for both 2D and 3D engine windows.

Attributes: `splash`, `current_scene`, `fps`, `delta_time`, `size`, `aspect`, `mouse_position`, `width`, `height`, `title`, `background_color`, `show_profiler`, `objects`

- `set_caption(title)`
- `is_key_pressed(key)`
- `is_key_down(key)`
- `is_key_up(key)`
- `is_mouse_button_pressed(button)`
- `is_mouse_button_down(button)`
- `is_mouse_button_up(button)`
- `draw_text(text, x, y, color=Color.WHITE, font_size=24, font_name=None, anchor_x='left', anchor_y='top', baseline_adjust=True)`
- `draw_rectangle(x, y, width, height, color, border_width=0)`
- `draw_circle(x, y, radius, color, border_width=2, aa=True)`
- `draw_ellipse(x, y, width, height, color, border_width=2, aa=True)`
- `draw_polygon(points, color, border_width=2, aa=True)`
- `draw_line(start, end, color, width=2, aa=True)`
- `draw_image(image, x, y, scale=1.0, alpha=1.0)`
- `setup()`
- `on_update()`
- `on_draw()`
- `on_key_press(key, modifiers)`
- `on_key_release(key, modifiers)`
- `on_mouse_press(x, y, button, modifiers)`
- `on_mouse_release(x, y, button, modifiers)`
- `on_mouse_motion(x, y, dx, dy)`
- `on_mouse_scroll(x, y, scroll_x, scroll_y)`
- `on_resize(width, height)`
- `start(start_components=True)`
- `tick(fps=None, simulate=True)`
- `run(fps=60)`
- `close()`

### Window3D(width=800, height=600, title="3D Engine", resizable=False, project_root=".", auto_load_scriptable_assets=True, vsync=False, background_color=(0.1, 0.1, 0.15), use_pygame_window=True, use_pygame_events=True, manage_gc=None, gc_debug=False, splash=None)

`from engine.d3 import Window3D`, extends `WindowBase`. Main application window for 3D rendering.

Attributes: `light`, `enable_instancing`, `enable_culling`, `fog_enabled`, `fog_color`, `fog_density`, `fog_start`, `fog_end`, `fog_mode`, `shadows_enabled`, `camera`

- `add_object(obj_or_filename, **kwargs)`
- `load_object(filename, **kwargs)`: Load and add a 3D object from file.
- `remove_object(obj)`: Remove object from scene.
- `clear_objects()`: Remove all objects from scene.
- `move_object(obj, delta)`: Move an object by delta.
- `show_scene(scene, start_components=True)`: Switch to a different scene.
- `project_point(world_pos)`: Project a 3D world position to screen space.
- `screen_ray(x, y)`: Return the world-space (origin, direction) ray through screen pixel (x, y).
- `setup()`: Called once when the application starts.
- `draw_collider(obj, color=(0, 1, 0), line_width=1.0)`

Reach it as `window.splash`. `Window3D(splash=False)` turns it off and `splash=4` sets seconds. Projects set the same fields in `[tool.pyengine.splash]`.

### SplashScreen(enabled=True, duration=2.5, fade=0.4, background="#0b1527", skippable=False)

`from engine.splash import SplashScreen`. Settings of the "Powered by PyEngine" screen shown before the game starts.

Fields: `enabled=True`, `duration=2.5`, `fade=0.4`, `background=...`, `skippable=False`

Attributes: `active`

- `configure(**settings)`: Change several settings at once: enabled, duration, fade, background, skippable.

`Scene` also has the `draw_*` helpers of `WindowBase`.

### Scene()

`from engine.d3 import Scene`. Base scene that can hold GameObjects and receive lifecycle / input callbacks.

Attributes: `canvas`, `events`, `window`, `objects`, `physics`

- `unload()`: Drop event subscriptions and input callbacks tied to this scene.
- `add_object(obj, **kwargs)`
- `remove_object(obj)`
- `clear_objects()`
- `get_colliders_3d()`: Return cached list of all 3D colliders in this scene.
- `get_audio_listener()`: Return the first AudioListener in this scene, or None.
- `raycast_closest(origin, direction, max_distance=float("inf"), **kwargs)`: BVH-accelerated closest raycast against this scene's 3D colliders.
- `raycast_all(origin, direction, max_distance=float("inf"), **kwargs)`: BVH-accelerated raycast returning all hits in this scene sorted by distance.
- `instantiate(obj, **kwargs)`: Queue a GameObject for addition at the end of the current frame.
- `destroy(obj)`: Queue a GameObject for removal at the end of the current frame.
- `get_objects_by_name(name)`
- `require_object(name)`: The first object called *name*, or LookupError listing the names present.
- `get_objects_by_tag(tag)`
- `setup()`
- `on_show()`
- `on_hide()`
- `on_update()`
- `on_late_update()`: Called after every LateUpdate, just before the frame is rendered.
- `on_draw()`
- `on_key_press(key, modifiers)`
- `on_key_release(key, modifiers)`
- `on_mouse_press(x, y, button, modifiers)`
- `on_mouse_release(x, y, button, modifiers)`
- `on_mouse_motion(x, y, dx, dy)`
- `on_mouse_scroll(x, y, scroll_x, scroll_y)`
- `on_resize(width, height)`

### SceneManager()

`from engine.d3 import SceneManager`. Manages scene loading with both synchronous and asynchronous options.

- `staticmethod load_scene(path)`
- `load_scene_async(path, on_progress=None, on_complete=None, on_error=None)`

### Scene3D()

`from engine.d3 import Scene3D`, extends `Scene`. A 3D scene that can be displayed in a Window3D.

Attributes: `main_camera`, `camera`, `cameras`, `light`

- `add_camera(name="Camera", position=(0, 0, 0), look_at=None, fov=60.0, viewport=None, priority=0, is_main=False)`: Create and add a new camera to the scene.
- `create_minimap_camera(position=(0, 50, 0), look_at=(0, 0, 0), corner='top-right', size=0.25, fov=60.0)`: Create a minimap camera (top-down view in a corner).
- `remove_camera(camera)`: Remove a camera from the scene.
- `add_object(obj_or_filename, **kwargs)`
- `remove_object(obj)`: Remove object from scene, including all its children recursively.
- `clear_objects()`: Remove all objects from scene.
- `load_object(filename, **kwargs)`: Load and add a 3D object from file.
- `setup()`: Set up the 3D scene with default light if none exists.
- `save(path)`: Save this scene (camera, light, objects) to a scene file.
- `classmethod load(path)`: Load a scene file and return the created Scene3D.
- `clone()`: Create a deep copy of this scene.

## Objects and components

### GameObject(name="GameObject")

`from engine.d3 import GameObject`.

Attributes: `scene`, `events`, `render_layer`, `tag`, `name`, `components`, `transform`

- `add_component(component)`
- `remove_component(component)`: Remove a component from this GameObject.
- `start_coroutine(routine)`: Starts a coroutine on this GameObject.
- `get_component(component_type)`: Return the first component of the given type (or a subclass).
- `require_component(component_type)`: Like get_component(), but raise LookupError listing what is attached when missing.
- `get_components(component_type)`
- `save(path)`: Save this GameObject (components + start values) to a prefab file.
- `classmethod load(path, position=None, rotation=None)`: Load a GameObject prefab from disk and return the created GameObject.
- `classmethod get_by_tag(scene, tag)`: Find the first GameObject with the specified tag in a scene.
- `classmethod get_all_by_tag(scene, tag)`: Find all GameObjects with the specified tag in a scene.
- `classmethod get_by_type(scene, component_type)`: Find the first GameObject that has a component of the specified type.
- `classmethod get_all_by_type(scene, component_type)`: Find all GameObjects that have a component of the specified type.
- `classmethod find_by_name(scene, name)`: Find the first GameObject with the specified name in a scene.
- `classmethod find_all_by_name(scene, name)`: Find all GameObjects with the specified name in a scene.

### Prefab(path)

`from engine.d3 import Prefab`. A prefab represents a template GameObject that can be instantiated multiple times.

Attributes: `name`, `instances`

- `classmethod create_from_gameobject(game_object, path)`: Create a new prefab from a GameObject and save it to disk.
- `classmethod load(path)`: Load a prefab from a file path.
- `reload()`: Reload the prefab from disk and update all instances.
- `instantiate(scene=None, position=None, rotation=None, parent=None)`: Create a new instance of this prefab.
- `save()`: Save the current prefab data to disk.

### Component()

`from engine.d3 import Component`. Base for attachable components like Transform, Object3D, Collider, Rigidbody.

Attributes: `transform`, `scene`, `game_object`, `enabled`

- `awake()`: Called once when the script is first created, before start().
- `start()`: Called once when play mode begins.
- `listen(event, callback=None, *, local=False, **kw)`: Subscribe to a gameplay event for as long as this component lives.
- `emit_event(event, /, **payload)`: Emit a gameplay event about this component's object.
- `add_component(component)`
- `get_component(component_type)`
- `get_components(component_type)`

### Script()

`from engine.d3 import Script`, extends `Component`. Base class for user-defined scripts/components.

- `update()`: Called every rendered frame when overridden.
- `fixed_update()`: Called on each physics step when overridden.
- `late_update()`: Called once per frame after `update` and fixed physics when overridden.
- `on_draw(window)`: Called once per frame after the 3D pass, when overridden.
- `on_key_press(key, modifiers)`: Called when a key is pressed while this script is playing.
- `on_key_release(key, modifiers)`: Called when a key is released while this script is playing.
- `on_mouse_press(x, y, button, modifiers)`: Called when a mouse button is pressed while this script is playing.
- `on_mouse_release(x, y, button, modifiers)`: Called when a mouse button is released while this script is playing.
- `on_mouse_motion(x, y, dx, dy)`: Called for each mouse-motion event while this script is playing.
- `on_mouse_scroll(x, y, scroll_x, scroll_y)`: Called when the mouse wheel moves while this script is playing.
- `on_collision_enter(other)`: Called when this object's collider starts touching another collider.
- `on_collision_stay(other)`: Called every frame while this object's collider is touching another collider.
- `on_collision_exit(other)`: Called when this object's collider stops touching another collider.
- `start_coroutine(routine)`: Starts a coroutine.

### Time

`from engine.d3 import Time`. Global time utility similar to Unity's Time class.

Fields: `delta_time=0.0`, `unscaled_delta_time=0.0`, `scale=1.0`, `time=0.0`, `maximum_delta_time=0.1`, `fixed_delta_time=1.0 / 60.0`, `maximum_physics_steps=8`, `fixed_time=0.0`

### InspectorField(field_type, default=None, *, min_value=None, max_value=None, step=None, decimals=None, enum_options=None, tooltip=None, list_item_type=None)

`from engine.d3 import InspectorField`. Descriptor for defining inspector-visible fields on components.

### WaitForSeconds(seconds)

`from engine.d3 import WaitForSeconds`. Yield instruction to wait for a specified number of seconds.

### WaitEndOfFrame

`from engine.d3 import WaitEndOfFrame`. Yield instruction to resume at the end of the current frame.

### Transform()

`from engine.d3 import Transform`, extends `Component`. Component storing position, rotation, and scale.

Attributes: `parent`, `children`, `local_position`, `local_rotation`, `local_scale`, `world_position`, `world_rotation`, `world_scale`, `position`, `x`, `y`, `z`, `rotation`, `rotation_x`, `rotation_y`, `rotation_z`, `scale`, `scale_xyz`, `forward`, `backward`, `right`, `left`, `up`, `down`

- `add_child(child)`: Add a child transform.
- `remove_child(child)`: Remove a child transform.
- `detach_from_parent()`: Detach this transform from its parent.
- `move(dx=0, dy=0, dz=0)`
- `rotate(dx=0, dy=0, dz=0)`
- `get_model_matrix()`
- `look_at(target, world_up=(0, 1, 0))`: Look at a target position.

## Rendering

Functions in `engine.d3`:

- `create_cube(size=1.0, position=(0, 0, 0), color=None)`
- `create_sphere(radius=1.0, subdivisions=2, position=(0, 0, 0), color=None)`
- `create_plane(width=10.0, height=10.0, position=(0, 0, 0), color=None)`

### Object3D(filename=None, color=None, cast_shadows=True, receive_shadows=True)

`from engine.d3 import Object3D`, extends `Component`.

Attributes: `mesh`, `vertices`, `color`, `visible`, `material`

- `load(filename)`
- `show()`: Make object visible.
- `hide()`: Make object invisible.
- `get_model_matrix()`

### Camera3D(fov=60.0, near=0.1, far=1000.0, viewport=None, priority=0, is_main=False, clear_flags=None, background_color=None)

`from engine.d3 import Camera3D`, extends `Component`. 3D Camera component.

Fields: `skybox=None`, `fov=60.0`, `near=0.1`, `far=1000.0`, `priority=0`, `clear_flags=...`, `background_color=(0.1, 0.1, 0.15)`, `render_mask=RenderLayer.ALL`

Attributes: `is_main`, `viewport`, `position`, `target`, `forward`, `right`, `up`

- `set_minimap(corner='top-right', size=0.25)`: Set viewport as a minimap in a corner.
- `look_at(target)`: Point camera at a target.
- `orbit(dx, dy)`: Orbit the camera around its target.
- `zoom(amount)`: Zoom the camera towards or away from its target.
- `move(dx=0, dy=0, dz=0)`: Move camera by offset.
- `move_forward(distance)`: Move camera forward.
- `move_right(distance)`: Move camera right.
- `move_up(distance)`: Move camera up.
- `screen_ray(x, y, width=None, height=None)`: Return the world-space (origin, direction) ray through a screen pixel.

### Light3D(color=(1.0, 1.0, 1.0), intensity=1.0)

`from engine.d3 import Light3D`, extends `Component`. Base class for all lights.

Fields: `color=(1.0, 1.0, 1.0)`, `intensity=1.0`

### DirectionalLight3D(color=(1.0, 1.0, 1.0), intensity=1.0, ambient=0.2, cast_shadows=True, shadow_resolution=1024, shadow_distance=50.0, shadow_bias=0.0025, normal_bias=0.02)

`from engine.d3 import DirectionalLight3D`, extends `Light3D`. Directional light for 3D scenes.

Fields: `ambient=0.2`, `cast_shadows=True`, `shadow_resolution=1024`, `shadow_distance=50.0`, `shadow_bias=0.0025`, `normal_bias=0.02`

Attributes: `direction`

- `point_from(position, target=(0, 0, 0))`: Aim the light from a position towards a target.

### PointLight3D(color=(1.0, 1.0, 1.0), intensity=1.0, range=50.0, cast_shadows=True, shadow_resolution=512, shadow_bias=0.001, shadow_near=0.1, shadow_far=50.0)

`from engine.d3 import PointLight3D`, extends `Light3D`. Point light that emits in all directions from a position.

Fields: `range=50.0`, `cast_shadows=True`, `shadow_resolution=512`, `shadow_bias=0.001`, `shadow_near=0.1`, `shadow_far=50.0`

Attributes: `position`, `x`, `y`, `z`

### Material(color=Color.WHITE, alpha=1.0, color_map=None)

`from engine.d3 import Material`. Base class for all materials.

Attributes: `color`

- `save(path)`: Save this material to a .mat3d file.
- `classmethod load(path)`: Load a material from a .mat3d file.

### UnlitMaterial(color=Color.WHITE, alpha=1.0, color_map=None)

`from engine.d3 import UnlitMaterial`, extends `Material`. Material that ignores lighting and is always visible with its color.

### LitMaterial(color=Color.WHITE, alpha=1.0, metallic=0.0, roughness=0.5, ao=1.0, normal_map=None, mra_map=None, normal_scale=1.0, color_map=None)

`from engine.d3 import LitMaterial`, extends `Material`. Physically-inspired lit material (GGX PBR-lite in the default pipeline).

Attributes: `metallic`, `roughness`, `ao`, `normal_map`, `mra_map`, `normal_scale`

### EmissiveMaterial(color=Color.WHITE, alpha=1.0, intensity=1.0, color_map=None)

`from engine.d3 import EmissiveMaterial`, extends `Material`. Material that glows and ignores lights around it.

Attributes: `intensity`

### TransparentMaterial(color=Color.WHITE, alpha=0.5, metallic=0.0, roughness=0.5, color_map=None)

`from engine.d3 import TransparentMaterial`, extends `Material`. Material with explicit alpha transparency (lit with alpha blend).

Attributes: `metallic`, `roughness`, `ao`

### PBRMaterial(color=Color.WHITE, alpha=1.0, metallic=0.0, roughness=0.5, ao=1.0, normal_map=None, mra_map=None, normal_scale=1.0, color_map=None)

`from engine.d3 import PBRMaterial`, extends `LitMaterial`. Explicit PBR material (same shader path as LitMaterial with metallic/roughness).

### ParticleSystem(position=(0.0, 0.0, 0.0), play_on_awake=True, play_duration=0.0, particle_life=1.0, speed=3.0, size=1.0, particle_object=None, color=None, size_over_lifetime=None, color_over_lifetime=None, velocity_over_lifetime=None, loop=True, max_particles=100, burst=None, ...)

`from engine.d3 import ParticleSystem`, extends `Component`. Unity-style particle system.

Fields: `max_particles=100`

Attributes: `position`, `is_playing`, `burst`, `shape`

- `play()`
- `stop(clear_particles=False)`
- `destroy()`: Remove all particle objects from the scene and clear the pool.
- `emit(count)`
- `active_count()`: Number of currently active particles (lightweight or GameObject pool).

## Physics

### Rigidbody3D(use_gravity=True, is_kinematic=False, is_static=False, drag=0.0)

`from engine.d3.physics import Rigidbody3D`, extends `Component`. Physics body for velocity, forces etc.

Fields: `use_gravity=True`, `is_kinematic=False`, `is_static=False`, `mass=1.0`, `drag=0.0`, `angular_drag=0.25`, `restitution=0.3`, `friction=0.5`, `max_angular_velocity=25.0`, `sleep_threshold=0.08`, `sleep_time=0.35`, `freeze_rotation=False`, `never_sleep=False`

Attributes: `is_sleeping`, `velocity`, `angular_velocity`

- `wake()`: Wake a sleeping body so it participates in simulation again.
- `sleep()`: Force the body to sleep (zeros residual velocity).
- `add_force(force, as_impulse=True)`: Apply a force to this body.
- `add_torque(torque, as_impulse=True)`: Apply world-space torque using the inverse inertia tensor.

### Collider3D()

`from engine.d3.physics import Collider3D`, extends `Component`. Base collider.

Fields: `center=(0.0, 0.0, 0.0)`, `collision_mode=CollisionMode.NORMAL`, `bounciness=0.0`, `static_friction=0.6`, `dynamic_friction=0.4`, `friction_combine=...`, `bounce_combine=...`, `contact_slow=1.0`

- `update_bounds()`
- `get_world_aabb()`
- `check_collision(other)`
- `contains_point(point, radius=1.0)`

### BoxCollider3D(center=None, size=None)

`from engine.d3.physics import BoxCollider3D`, extends `Collider3D`. Box/OBB collider (replaces old CUBE).

Fields: `size=(1.0, 1.0, 1.0)`

### SphereCollider3D(center=None, radius=1.0)

`from engine.d3.physics import SphereCollider3D`, extends `Collider3D`. Sphere collider.

Fields: `radius=1.0`

### CapsuleCollider3D(center=None, radius=1.0, height=1.0)

`from engine.d3.physics import CapsuleCollider3D`, extends `Collider3D`. Capsule/cylinder collider.

Fields: `radius=1.0`, `height=1.0`

### CollisionMode

`from engine.d3.physics import CollisionMode`, extends `IntEnum`.

Constants: `NORMAL`, `CONTINUOUS`, `IGNORE`, `TRIGGER`

### RaycastHit

`from engine.d3.physics.raycast import RaycastHit`.

Fields: `collider`, `point`, `normal`, `distance`

## Character and combat

Functions in `engine.d3`:

- `create_character(position=(0.0, 1.0, 0.0), color=None, walk_speed=10.0, height=1.8, radius=0.35, visible=False)`: GameObject with mesh, capsule, rigidbody, and `CharacterController3D`.
- `create_crate(position=(0.0, 0.5, 0.0), mass=20.0, size=0.7, color=None, holdable=True, name="Crate", friction=None, contact_slow=1.0)`: Dynamic box the player can push (and optionally pick up).

### CharacterController3D(walk_speed=10.0, jump_speed=7.5, radius=0.35, height=1.8)

`from engine.d3 import CharacterController3D`, extends `Script`. Dynamic rigidbody character (FPS / adventure).

Fields: `walk_speed=10.0`, `sprint_speed=16.0`, `ground_accel=90.0`, `ground_decel=70.0`, `air_accel=14.0`, `air_control=0.5`, `jump_speed=7.5`, `coyote_time=0.12`, `jump_buffer=0.12`, `slope_limit=50.0`, `step_height=0.35`, `ground_snap=0.28`, `skin_width=0.06`, `eye_height=0.65`, `crouch_eye_height=0.2`, `radius=0.35`, `height=1.8`, `crouch_height=1.0`, `crouch_speed=5.0`, `crouch_rate=8.0`, `mass=80.0`, `push_accel=28.0`, `interact_distance=2.6`, `hold_distance=1.35`, `throw_speed=6.0`, `sticky_friction=0.85`, `sticky_speed_scale=0.18`, `use_actions=False`, `look_sensitivity=1.0`

Attributes: `is_grounded`, `is_crouching`, `focused`, `held`, `speed_scale`, `prompt_text`, `yaw`, `pitch`, `look_forward`, `planar_forward`, `planar_right`

- `enable_actions(actions=None, mapping=None)`: Drive this controller from input actions.
- `disable_actions()`
- `apply_actions(actions)`: Apply one frame of input actions.
- `set_move_input(x, z, sprint=False)`: Strafe *x* (right +) and planar forward *z*.
- `set_look(yaw, pitch)`: Yaw / pitch in radians.
- `add_look(dyaw, dpitch)`
- `jump()`
- `set_crouch(crouched)`
- `attach_camera(camera, hide_body=True)`: Drive *camera* from the eyes.
- `use()`: Use the focused target, or drop whatever is held.
- `pickup(target)`
- `drop(throw=True)`
- `eye_position()`
- `draw_prompt(window)`: Crosshair + use/pickup prompt on the HUD overlay.

Functions in `engine.d3`:

- `create_shooter(position=(0.0, 1.2, 0.0), *, health=100.0, team=1, weapons=("rifle", "shotgun", "rocket"), color=None, use_actions=False, **character_kwargs)`: First-person body with health, a shooter, and the named weapon presets.
- `create_target(position=(0.0, 1.0, -6.0), *, health=40.0, size=0.7, color=None, name="Target", dynamic=False, team=2)`: Shootable dummy.

### Shooter()

`from engine.d3 import Shooter`, extends `Script`. Fire / reload / switch the `Weapon` components on this object.

Fields: `recover=10.0`, `use_actions=False`

Attributes: `crosshair`, `weapons`, `current`, `health`

- `select(index)`
- `cycle(step=1)`
- `reload()`
- `muzzle()`: World origin + forward for the current shot.
- `fire(held=False)`
- `release()`
- `enable_actions(actions=None, mapping=None)`: Drive this shooter from input actions.
- `disable_actions()`
- `apply_actions(actions)`: Apply one frame of input actions.
- `aim_health()`: Health under the crosshair, if any.
- `draw_hud(window)`: Ammo, health, hitmarker.

### Weapon(display_name="Rifle")

`from engine.d3 import Weapon`, extends `Component`. One gun.

Fields: `display_name="Rifle"`, `fire_mode=FireMode.HITSCAN`, `automatic=True`, `damage=18.0`, `fire_rate=9.0`, `magazine_size=30`, `reserve=90`, `reload_time=1.6`, `spread=0.7`, `range=80.0`, `impulse=6.0`, `recoil_pitch=0.7`, `recoil_yaw=0.18`, `pellets=1`, `projectile_speed=28.0`, `projectile_life=3.0`, `projectile_radius=0.09`, `projectile_gravity=False`, `explosion_radius=0.0`, `muzzle=0.25`

Attributes: `is_reloading`, `can_fire`, `ammo`, `rng`

- `set_crosshair(base_angle=None, style=None, **kwargs)`: Set this weapon crosshair base angle, style, and bloom options.
- `tick(dt)`
- `release_trigger()`
- `reload()`
- `fire(origin, direction, scene, *, source=None, ignore=None, held=False)`: Try to shoot.
- `classmethod rifle(**kwargs)`
- `classmethod shotgun(**kwargs)`
- `classmethod pistol(**kwargs)`
- `classmethod sniper(**kwargs)`
- `classmethod rocket(**kwargs)`

### FireMode

`from engine.d3 import FireMode`.

Constants: `HITSCAN="hitscan"`, `PROJECTILE="projectile"`

### FireResult

`from engine.d3 import FireResult`.

Fields: `fired=False`, `hits`, `damage=0.0`, `recoil_pitch=0.0`, `recoil_yaw=0.0`, `projectile=None`

### Projectile(velocity=None, damage=20.0, life=3.0, impulse=4.0, explosion_radius=0.0, source=None, ignore=None)

`from engine.d3 import Projectile`, extends `Script`. Swept-sphere shot.

Functions in `engine.d3`:

- `spawn_projectile(scene, origin, direction, weapon, *, source=None, ignore=None)`: Create a visible projectile and add it to *scene*.
- `hitscan(origin, direction, scene, *, max_distance=80.0, ignore=None, spread=0.0, rng=None)`: Closest collider hit along a (optionally spread) ray.
- `apply_hit(hit, damage, *, impulse=0.0, direction=None, source=None)`: Damage + optional rigidbody kick at *hit*.
- `apply_explosion(center, radius, damage, scene, *, impulse=0.0, source=None, ignore=None)`: Falloff damage in a sphere.
- `apply_spread(direction, degrees, rng=None)`: Unit vector inside a cone of *degrees* around *direction*.

### Health(max_health=100.0, team=0, destroy_on_death=False, on_damaged=None, on_died=None)

`from engine.d3 import Health`, extends `Component`. Hit points, teams, and death.

Fields: `max_health=100.0`, `current=100.0`, `team=0`, `friendly_fire=False`, `destroy_on_death=False`, `invuln_time=0.0`, `head_multiplier=1.8`, `head_frac=0.28`

Attributes: `is_alive`, `normalized`, `on_damaged`, `on_died`

- `tick(dt)`
- `heal(amount)`
- `revive(amount=None)`: Bring a dead (or hurt) object back to *amount* health, full by default.
- `apply_damage(amount, *, hit=None, source=None, headshot=None)`: Subtract health.
- `kill(source=None)`

### Interactable(prompt="Use", holdable=False, max_distance=2.5, on_use=None)

`from engine.d3 import Interactable`, extends `Component`. Something the player can use or pick up via an eye ray.

Fields: `prompt="Use"`, `max_distance=2.5`, `holdable=False`

Attributes: `is_focused`, `on_use`

- `can_use(user)`
- `use(user)`
- `on_focus(user)`
- `on_blur(user)`

### Crosshair(base_angle=None, style=None, *, weapon=None, shooter=None, bloom_per_shot=None, max_bloom=None, recovery_speed=None, recovery_delay=None, movement_spread=None, jump_spread=None, drive_spread=None, color=None, outline_color=None, ...)

`from engine.d3 import Crosshair`. A reusable weapon crosshair.

Attributes: `base_angle`, `style`, `angle`, `visible`, `enabled`

- `configure(**kwargs)`: Set any crosshair option.
- `show()`
- `hide()`
- `on_fire(amount=None)`: Grow the crosshair after a shot.
- `reset()`: Drop bloom so the crosshair is back at its base angle.
- `set_motion(move_amount=0.0, airborne=False)`: Manually describe movement for a standalone crosshair.
- `draw(window=None, x=None, y=None)`: Draw the crosshair on window's HUD.
- `set_hostile(hostile)`

### CrosshairSettings

`from engine.d3 import CrosshairSettings`. Per-weapon crosshair tuning.

Fields: `base_angle=1.25`, `style="cross"`, `bloom_per_shot=0.55`, `max_bloom=3.0`, `recovery_speed=5.0`, `recovery_delay=0.05`, `movement_spread=0.6`, `jump_spread=1.2`, `drive_spread=False`, `look`

- `copy()`

Functions in `engine.d3`:

- `list_crosshair_styles()`: Names of the registered crosshair styles.
- `crosshair_preset(weapon_name)`: Return a fresh CrosshairSettings for a weapon preset name.

## Input

Key constants are in `Keys` (`Keys.W`, `Keys.SPACE`, `Keys.KEY_1`) and `MouseButtons` (`LEFT`, `MIDDLE`, `RIGHT`).

### Input

`from engine.input import Input`. Global input state, similar to Unity's Input class.

- `classmethod get_action(name)`: The named input action from the global action map.
- `classmethod get_key(key)`: Returns True while the user holds down the key identified by name.
- `classmethod get_key_down(key)`: Returns True during the frame the user starts pressing down the key.
- `classmethod get_key_up(key)`: Returns True during the frame the user releases the key.
- `classmethod get_mouse_button(button)`: Returns True whether the given mouse button is held down.
- `classmethod get_mouse_button_down(button)`: Returns True during the frame the user pressed the given mouse button.
- `classmethod get_mouse_button_up(button)`: Returns True during the frame the user releases the given mouse button.
- `classmethod get_mouse_position()`: The current mouse position in pixel coordinates.
- `classmethod get_mouse_delta()`: The mouse movement delta since last frame.
- `classmethod get_mouse_scroll_delta()`: The current mouse scroll delta.
- `classmethod set_cursor_visible(visible)`: Show or hide the mouse cursor.
- `classmethod set_cursor_locked(locked)`: Lock or release the mouse inside the game view.
- `classmethod set_cursor(visible=None, locked=None)`: Set the game's cursor request.
- `classmethod get_cursor_visible()`
- `classmethod get_cursor_locked()`
- `classmethod reset_cursor()`: Restore the default cursor request: visible and unlocked.

`actions` is the global `InputMap`.

### InputMap(preset=None, *, gamepad=None, keyboard_mouse=True, auto_update=True)

`from engine.input import InputMap`. A set of contexts and actions.

Attributes: `listening`, `last_device`, `revision`

- `dispose()`: Stop updating this map and drop its callbacks.
- `clear()`
- `use_preset(name="fps")`: Replace all actions with a built-in preset ("fps", "generic", "topdown").
- `context(name, priority=None, enabled=None, block=None, respect_ui=None)`: Get a context, creating it when missing.
- `add(name, bindings=(), type=None, context=None, **kw)`: Define an action.
- `enable(context)`
- `disable(context)`
- `switch(context)`: Enable only this context.
- `push(context)`
- `pop()`
- `is_active(context)`
- `find(name)`
- `get(name)`
- `pressed(name)`
- `just_pressed(name)`
- `just_released(name)`
- `value(name)`
- `vector(name)`
- `display(name, group=None)`
- `on(name, callback=None, phase="pressed", owner=None)`: Register a callback.
- `off(name, callback=None)`
- `override(name, value)`
- `simulate(spec, value=1.0, tap=False)`: Hold a control from code (tests, tutorials, replays).
- `tap(spec)`
- `conflicts(spec, action=None, *, index=None, part=None, all_contexts=False)`: Other bindings that use the same control.
- `all_conflicts()`
- `rebind(action, spec, index=None, part=None, on_conflict="allow")`: Replace a binding.
- `bind(action, spec, **kw)`
- `unbind(action, index=None)`
- `reset_bindings(action=None)`
- `listen(callback=None, *, devices=None, cancel="escape", timeout=None, allow_axes=True)`: Wait for the next key, button, wheel step or gamepad input.
- `listen_rebind(action, callback=None, *, index=None, part=None, on_conflict="allow", **kw)`: Listen for the next input and bind it to *action*.
- `overrides()`: Only what differs from the defaults; good for player settings.
- `load_dict(data, merge=False)`: Load a full map or an overrides file.
- `save(path, overrides_only=False)`
- `load(path, merge=False)`

### Action(name, kind=BUTTON, bindings=(), *, context=None, sensitivity=1.0, deadzone=None, invert=False, invert_x=False, invert_y=False, threshold=PRESS_POINT, clamp=True, label=None, rebindable=True)

`from engine.input import Action`. A named input.

Attributes: `pressed`, `just_pressed`, `just_released`, `value`, `vector`, `name`, `type`, `bindings`, `enabled`, `sensitivity`, `deadzone`, `invert_y`, `label`

- `display(group=None)`: Label of the first binding, preferring the last used device.
- `on(callback, phase="pressed", owner=None)`: Call callback(action) on "pressed", "released", "held" or "changed".
- `off(callback=None)`
- `override(value)`: Force a value (AI, replays, touch controls).
- `reset_bindings()`

### InputContext(name, priority=0, enabled=True, block="none", respect_ui=None, map=None)

`from engine.input import InputContext`. A group of actions switched on and off together ("gameplay", "menu").

Attributes: `enabled`, `active`

- `enable()`
- `disable()`
- `add(name, bindings=(), type=None, **kw)`
- `remove(name)`

Functions in `engine.input.presets`:

- `register_preset(name, data)`

## Gameplay events

`events` is the global `EventBus`. `scene.events` and `obj.events` are scoped buses.

### GameEvent

`from engine.events import GameEvent`. Names of the events the engine emits.

Constants: `BEFORE_DAMAGE="before_damage"`, `DAMAGE="damage"`, `DEATH="death"`, `HEAL="heal"`, `REVIVE="revive"`, `BEFORE_FIRE="before_fire"`, `FIRE="fire"`, `BEFORE_RELOAD="before_reload"`, `RELOAD="reload"`, `RELOAD_COMPLETE="reload_complete"`, `BEFORE_WEAPON_SWITCH="before_weapon_switch"`, `WEAPON_SWITCH="weapon_switch"`, `HIT="hit"`, `EXPLOSION="explosion"`, `BEFORE_INTERACT="before_interact"`, `INTERACT="interact"`, `FOCUS="focus"`, `BEFORE_PICKUP="before_pickup"`, `PICKUP="pickup"`, `DROP="drop"`, `BEFORE_JUMP="before_jump"`, `JUMP="jump"`, `LAND="land"`

### EventBus(parent=None, owner=None, name="")

`from engine.events import EventBus`. A publish/subscribe hub.

Aliases: `on = subscribe`, `off = unsubscribe`, `post = queue`

- `subscribe(name, callback=None, *, priority=0, once=False, owner=None, where=None)`: Listen for *name* ("*" hears everything).
- `once(name, callback=None, **kw)`
- `intercept(name, callback=None, **kw)`: Listen to the cancellable "before_<name>" phase of an event.
- `unsubscribe(target, callback=None)`: Remove a Subscription, or every match of (name, callback).
- `clear()`
- `count(name=None)`
- `has_listeners(name)`
- `emit(name, _data=None, /, **payload)`: Deliver an event now.
- `queue(name, _data=None, /, **payload)`: Deliver on the next flush (once per frame).
- `flush()`: Deliver queued events.
- `record(limit=200)`: Keep the last *limit* events in "history" for debugging.

### Event(name, data=None, **kw)

`from engine.events import Event`. One occurrence.

Attributes: `name`, `data`, `cancelled`

- `get(key, default=None)`
- `cancel()`: Veto the action behind a cancellable event and skip later listeners.
- `stop()`: Skip the remaining listeners without vetoing the action.

### Subscription(bus, name, callback, priority, once, owner, where)

`from engine.events import Subscription`. Handle returned by subscribe().

Attributes: `active`

- `unsubscribe()`

## HTML UI

`scene.canvas` is a `UIManager`.

### UIManager(scene)

`from engine.ui import UIManager`. Manages all UI elements in the application.

Attributes: `html_captures_input`

- `load_html(path, css=None, **kwargs)`: Load an .html file and show it on this canvas.
- `add_html(doc, css=None, **kwargs)`: Add an HtmlDocument, or build one from an HTML string.
- `remove_html(doc)`
- `add(element)`: Add a UI element to the root canvas.
- `remove(element)`: Remove a UI element from the hierarchy.
- `clear()`: Remove all UI elements from the root.

### HtmlDocument(html="", css=None, *, stats=None, base_dir=None, size=(1280, 720), modal=False, layer=0, visible=True, handlers=None, interactive_when_locked=False)

`from engine.ui.html import HtmlDocument`. A UI document.

Attributes: `visible`, `animating`, `captures_input`, `stats`, `modal`, `layer`

Aliases: `from_file = load`, `query_selector = query`, `query_selector_all = query_all`

- `classmethod load(path, css=None, **kw)`: Load an .html file.
- `classmethod from_string(html, css=None, **kw)`
- `add_css(css)`
- `query(selector)`
- `query_all(selector)`
- `get(element_id)`
- `create(tag, text="", **attrs)`
- `on(selector_or_event, event=None, callback=None)`: ui.on("#resume", "click", fn), ui.on("#resume", fn) or ui.on("resume_game", fn) for a handler named in markup with...
- `bind_handlers(obj)`: Expose public methods of obj (or a dict) to data-on-* attributes.
- `show()`
- `hide()`
- `toggle()`
- `close()`: Remove the document from its canvas and stop listening to stats.
- `set_image(name, surface)`: Register a pygame Surface usable as <img src="name">.
- `resize(width, height)`
- `render()`: Return the premultiplied-alpha surface, repainting only what changed.
- `draw(surface)`: Composite onto another pygame surface (straight alpha).
- `to_surface()`: Copy of the rendered UI with straight alpha.
- `hit_test(x, y)`: Topmost element under (x, y) that takes pointer input, or None.
- `mouse_move(x, y)`
- `mouse_down(x, y, button=1)`: Returns True when the UI consumed the press.
- `mouse_up(x, y, button=1)`

### Element(tag, attrs=None)

`from engine.ui.html import Element`. One HTML element.

Attributes: `document`, `children`, `text`, `html`, `dataset`, `data`, `classes`, `style`, `computed_style`, `visible`, `rect`, `value`, `max`, `fraction`, `checked`, `disabled`, `hovered`, `id`, `tag`

Aliases: `query_selector = query`, `query_selector_all = query_all`, `get_attribute = get`, `set_attribute = set`, `remove_attribute = remove_attr`, `class_list = classes`, `add_event_listener = on`

- `query(selector)`
- `query_all(selector)`
- `matches(selector)`
- `closest(selector)`
- `append(child)`: Append an Element or an HTML string.
- `insert(index, child)`
- `remove()`
- `clear()`
- `clone()`
- `get(name, default=None)`
- `set(name, value)`
- `remove_attr(name)`
- `add_class(*names)`
- `remove_class(*names)`
- `toggle_class(name, force=None)`
- `has_class(name)`
- `show()`
- `hide()`
- `toggle(force=None)`
- `on(event, callback=None)`: Register a callback.
- `off(event, callback=None)`
- `on_click(callback=None)`
- `on_change(callback=None)`
- `dispatch(event, bubble=True)`
- `click()`: Activate the element as if the user clicked it.

### Event(type, target, x=0, y=0, button=0, value=None)

`from engine.ui.html import Event`. Passed to event callbacks that take an argument.

Attributes: `element`, `data`, `type`, `target`, `x`, `y`, `button`, `value`

- `stop_propagation()`

### Stats(initial=None, **values)

`from engine.ui.html import Stats`. Key/value store of game stats that HTML bindings listen to.

Aliases: `increment = add`

- `get(key, default=None)`
- `keys()`
- `set(key, value)`: Store value.
- `add(key, amount=1, *, max=None, min=None)`: Increment a numeric stat and return the new value.
- `toggle(key)`
- `push(key, item, *, limit=None, front=False)`: Append to a list stat, dropping the oldest entries beyond limit.
- `touch(key)`: Notify bindings after editing a list or dict stat in place.
- `clear()`
- `compute(key, fn, deps=())`: Derived stat recomputed whenever one of deps changes (or any key).
- `subscribe(fn)`
- `unsubscribe(fn)`

Functions in `engine.ui.html`:

- `register_format(name, fn)`: Add a named format usable as {{value:name}}.

Functions in `engine.ui.html`:

- `track_shooter(player, stats=None, **kw)`: Publish a player's combat stats into stats every frame.

### ShooterStats(player=None, stats=None, *, points_per_kill=100, fps_interval=0.5, on_kill=None, prefix="")

`from engine.ui.html import ShooterStats`. Keeps a Stats store in sync with a player's Health and weapons.

Attributes: `stats`, `kills`

- `reset()`
- `add_kill(victim=None, points=None)`
- `add_score(points)`
- `detach()`

## Animation

### SkinnedMesh3D(filename=None, *, model=None, height=None, autoplay="auto", fade=0.2, color=None, cast_shadows=True, receive_shadows=True, skinning="auto")

`from engine.d3 import SkinnedMesh3D`, extends `Object3D`. A renderable skinned mesh with skeletal clip playback.

Attributes: `skinning_backend`, `skeleton`, `clips`, `clip_names`, `current_clip_name`

- `load(filename)`
- `set_model(model)`
- `play(clip, *, fade=None, loop=None, speed=1.0, restart=False)`: Play a clip on the base layer.
- `crossfade(clip, duration=None, *, loop=None, speed=1.0)`: Crossfade into a clip on the base layer.
- `blend(clip_a, clip_b, weight, *, fade=0.0, speed=1.0)`: Blend two clips on the base layer.
- `set_blend_weight(weight)`
- `play_overlay(clip, *, bones=None, weight=1.0, fade=0.15, loop=None, speed=1.0)`: Play a clip on top of the base layer, optionally only on bones.
- `stop_overlay(fade=0.15)`
- `seek(time)`
- `advance(dt)`: Advance playback by dt seconds and re-skin.
- `bone_matrix(bone)`: Model-space 4x4 matrix of a bone (after normalisation).
- `bone_position(bone)`
- `animator_state(name, clip, *, fade=None, loop=None, speed=1.0)`: Create an AnimatorState that plays clip on this mesh.

Functions in `engine.d3`:

- `character_asset(name)`: Path of a bundled skinned character model.

### Animator(update_mode=AnimatorUpdateMode.UNSCALED)

`from engine.animation import Animator`, extends `Component`. Component that runs a finite state-machine of animation clips.

Attributes: `current_state`

- `register_parameter(name_or_param, is_trigger=True, value=None)`: Register a parameter by name or from an `AnimatorParameter` instance.
- `register_state(state, is_initial=False)`: Add a state to the animator.
- `set_parameter(name, value=None)`: Update a parameter and potentially trigger a state transition.
- `get_parameter_value(name)`

### AnimatorState(name, clip)

`from engine.animation import AnimatorState`. A named node in the animator state-machine graph.

- `add_transition(to, parameters, condition)`: Register a conditional transition to another state.

### SkeletalAnimator(target=None, update_mode=AnimatorUpdateMode.SCALED)

`from engine.animation import SkeletalAnimator`, extends `Animator`. Animator that drives a SkinnedMesh3D.

- `add_clip_state(name, clip, *, is_initial=False, fade=0.2, loop=None, speed=1.0)`
- `play_state(name)`

## Assets and audio

### Resources

`from engine import Resources`. Unity-like resource loading system.

- `classmethod set_assets_path(path)`: Set the root path for assets.
- `classmethod get_assets_path()`: Get the current assets path.
- `classmethod load(resource_type, path, **kwargs)`: Load a single resource from the Assets folder.
- `classmethod load_all(resource_type, path="", recursive=True, **kwargs)`: Load all resources of a type from a folder in Assets.
- `classmethod exists(path, resource_type=None)`: Check if a resource exists at the given path.
- `classmethod resolve_path(path)`: Resolve a relative asset path to an absolute path.
- `classmethod get_full_path(path, resource_type=None)`: Get the full path for a resource.

### AudioClip(file_path)

`from engine.d3 import AudioClip`. A loaded audio asset (WAV, OGG, MP3, etc.).

Attributes: `duration`

- `classmethod load(file_path)`: Load a clip (cached – same path returns the same object).
- `classmethod clear_cache()`

### AudioSource(clip=None, *, volume=1.0, pitch=1.0, loop=False, play_on_awake=False, mute=False, spatial_blend=0.0, min_distance=1.0, max_distance=50.0)

`from engine.d3 import AudioSource`, extends `Component`. Plays an `AudioClip` from the position of its GameObject.

Fields: `volume=1.0`, `pitch=1.0`, `loop=False`, `play_on_awake=False`, `mute=False`, `spatial_blend=0.0`, `min_distance=1.0`, `max_distance=50.0`

Attributes: `is_playing`, `clip`

- `play(clip=None)`: Play the assigned clip (or *clip* if given).
- `stop()`
- `pause()`
- `unpause()`

### AudioListener(volume=1.0)

`from engine.d3 import AudioListener`, extends `Component`. Represents the "ears" in the scene.

Fields: `volume=1.0`

Attributes: `world_position`, `forward`, `right`

## Testing

Functions in `engine.testing`:

- `run_game(target=".", *, frames=None, input=None, screenshot=None, report=None, fps=None, seed=None, size=None, render=None, args=None, show=False, quiet=True, output_dir=None, expect=None)`: Run a game script, project folder, .scene file or factory and return its report.
- `expose(name, value)`: Add a value, or a zero-argument function returning one, to the test report's "state".
- `is_testing()`: True while a scripted test run is active.

### GameHarness(target=None, *, fps=60, size=None, render=None, seed=0, show=False, raise_errors=True, max_objects=100, max_events=100, output_dir=None, reset=True, _start=True)

`from engine.testing import GameHarness`. Drive a scene, window or game function one fixed step at a time.

Attributes: `scene`, `running`, `state`, `frame`, `window`, `errors`, `warnings`, `checks`, `screenshots`, `snapshots`, `event_counts`, `event_log`, `rendering`

- `step(frames=1)`: Advance the game by *frames* fixed steps.
- `wait(seconds)`
- `press(key)`: Hold a key or control ("w", "space", "mouse:left") until released.
- `release(key)`
- `hold(key, frames=1)`: Hold *key* for *frames* steps, then release it.
- `tap(key)`: Press and release *key* (one step).
- `hold_action(name, value=None, frames=1)`: Activate an input action for *frames* steps.
- `tap_action(name, value=None)`
- `click(button="left", at=None, frames=1)`: Click a mouse button, optionally moving to *at* first.
- `look(dx, dy=0)`: Relative mouse motion for the next step.
- `move_to(x, y)`: Move the mouse to window pixel (x, y).
- `scroll(dy, dx=0)`
- `find_ui(selector)`: First element matching *selector* in a visible HTML document.
- `click_ui(selector)`: Click an HTML element in a visible document.
- `find(name)`: First object with this name, or None.
- `find_all(tag)`
- `report()`: The run so far as a JSON-ready dict.
- `save_report(path)`
- `expect(expectations)`: Check {"state.score": {">=": 10}, "events.jump": 1}. Results go to the report.
- `screenshot(path)`: Render the current frame to a PNG. Returns the path, or None without rendering.
- `schedule(script)`: Queue an input script.
- `play(script, frames=None)`: Run an input script to completion.
- `close()`: Shut the window down and restore global engine state.

## Math

### Vector3(x=0.0, y=None, z=None)

`from engine.types import Vector3`. A 3D vector class with Unity-like API.

Attributes: `x`, `y`, `z`, `magnitude`, `normalized`

- `staticmethod distance(a, b)`: Calculate the distance between two points.
- `staticmethod dot(a, b)`: Calculate the dot product of two vectors.
- `staticmethod cross(a, b)`: Calculate the cross product of two vectors.
- `staticmethod lerp(a, b, t)`: Linearly interpolate between two vectors.
- `normalize()`: Normalize this vector in-place.
- `to_tuple()`: Convert to tuple.

### Color

`from engine.types import Color`. Predefined colors and color utilities.

Constants: `WHITE`, `BLACK`, `RED`, `GREEN`, `BLUE`, `YELLOW`, `CYAN`, `MAGENTA`, `GRAY`, `DARK_GRAY`, `LIGHT_GRAY`, `ORANGE`, `PINK`, `PURPLE`, `BROWN`, `GOLD`, `SILVER`, `SKY_BLUE`, `FOREST_GREEN`, `OCEAN_BLUE`, `SAND`

- `staticmethod from_rgb(r, g, b, a=255)`: Create color from RGB(A) values (0-255).
- `staticmethod from_hex(hex_color)`: Create color from hex string (e.g., '#FF5500', 'FF5500', '#FF550080').
- `staticmethod random(alpha=False)`: Generate a random color.
- `staticmethod random_bright(alpha=False)`: Generate a random bright color.
- `staticmethod lerp(color1, color2, t)`: Linearly interpolate between two colors.
- `staticmethod with_alpha(color, alpha)`: Return a new color with the specified alpha value.
