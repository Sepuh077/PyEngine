## Core concepts

- `Window3D(width, height, title)` owns the window and the main loop. `window.show_scene(scene)` then `window.run(fps=60)`.
- `Scene3D` holds objects, a default `camera`, a default `light` and a UI `canvas`. Subclass it for code-built levels, or load a `.scene` file with `SceneManager.load_scene(path)`.
- `GameObject(name)` always has a `transform`. Behavior comes from components: `obj.add_component(Health(50))`, `obj.get_component(Health)`.
- `Script` is the base class for your own behavior. Declare editable values with `speed = InspectorField(float, default=5.0)`.
- `create_cube`, `create_sphere`, `create_plane` and `scene.load_object(path)` return a `GameObject`. The mesh is its `Object3D` component.
- World units are meters. +Y is up, forward is -Z. `transform.rotation` is in degrees; `CharacterController3D.set_look(yaw, pitch)` is in radians. Positive yaw turns left.
- Colors are float tuples in 0..1, or `Color.RED`, `Color.from_hex("#ff8800")` from `engine.types`.
- Most 3D names import from `engine.d3`. Colliders and rigidbodies import from `engine.d3.physics`.

## Lifecycle

`Scene.setup()` runs once, when the scene is first shown. `self.window` is available there. Components get `awake()` then `start()`; objects added later start on their first update.

Each frame:

1. Input events (`on_key_press`, `on_mouse_press`, ...) and input actions, which drive `use_actions` components.
2. `Scene.on_update()`, then `Window.on_update()`.
3. Zero or more fixed steps (60 Hz): `Script.fixed_update()`, rigidbodies, collisions.
4. `Script.update()`, coroutines, UI update.
5. `Script.late_update()` (the character controller moves the camera here).
6. Queued `scene.instantiate()` / `scene.destroy()` and queued events.
7. `Scene.on_late_update()`.
8. Render, then `Scene.on_draw()` and `Script.on_draw(window)` for 2D overlays.

Hooks take no `dt` argument. Read `Time.delta_time`. `Time.scale = 0` pauses simulation.

## Recipes

### Minimal game

```python
from engine.d3 import Scene3D, Time, Window3D, create_cube

class Game(Scene3D):
    def setup(self):
        super().setup()                      # adds the default light
        self.cube = self.add_object(create_cube(color=(0.9, 0.5, 0.1)))
        self.camera.position = (0, 3, 8)
        self.camera.look_at((0, 0, 0))

    def on_update(self):
        self.cube.transform.rotation_y += 45 * Time.delta_time

if __name__ == "__main__":
    window = Window3D(1280, 720, "Game")
    window.show_scene(Game())
    window.run(fps=60)
```

### Solid level geometry

```python
from engine.d3.physics import BoxCollider3D, Rigidbody3D

def block(scene, pos, size, color=(0.5, 0.5, 0.55)):
    go = scene.add_object(create_cube(1.0, color=color))
    go.transform.position = pos
    go.transform.scale_xyz = size
    go.add_component(Rigidbody3D(is_static=True, use_gravity=False))
    go.add_component(BoxCollider3D())        # fits the mesh
    return go

block(scene, (0, -0.5, 0), (40, 1, 40))      # floor with its top at y=0
```

### First-person player with input actions

```python
from engine.d3 import CharacterController3D, Health, Shooter, create_shooter, create_target
from engine.input import Input, actions

actions.use_preset("fps")                    # move, look, jump, fire, reload, interact, pause...
actions.add("dash", ["q"])
self.player = self.add_object(create_shooter((0, 1, 0), weapons=("rifle", "shotgun"), use_actions=True))
self.ctrl = self.player.get_component(CharacterController3D)
self.ctrl.attach_camera(self.camera)
self.shooter = self.player.get_component(Shooter)
Input.set_cursor(visible=False, locked=True)
self.add_object(create_target((0, 1.5, -8), health=50))
# in on_update: if actions.just_pressed("dash"): ...
# in on_draw:   self.shooter.draw_hud(self.window)
```

For walking without weapons use `create_character(pos)` and `ctrl.enable_actions()`.

### A script on an object

```python
from engine.d3 import InspectorField, Script, Time, WaitForSeconds

class Spinner(Script):
    speed = InspectorField(float, default=90.0)

    def start(self):
        self.listen("death", self.on_death, local=True)
        self.start_coroutine(self.later())

    def update(self):
        self.transform.rotation_y += self.speed * Time.delta_time

    def on_death(self, e):
        self.enabled = False

    def later(self):
        yield WaitForSeconds(2.0)
        self.speed *= 2

    def on_collision_enter(self, other):     # other is a collider
        print(other.game_object.name)
```

### Gameplay events

```python
self.events.on("death", lambda e: print(e.target.name, "killed by", e.killer))
self.events.intercept("damage", lambda e: setattr(e, "amount", e.amount * 0.5))
self.events.emit("wave_started", wave=2)
```

Built-in events include `fire`, `hit`, `damage`, `death`, `heal`, `reload`, `weapon_switch`, `interact`, `pickup`, `jump`, `land`. Use `scene.events` or `script.listen()` so listeners are cleaned up.

### HTML HUD

```python
from engine.ui.html import Stats, track_shooter

self.stats = Stats(wave=1)
self.tracker = track_shooter(self.player, self.stats)   # fills health, ammo, kills, score...
self.hud = self.canvas.add_html(
    '<div id="hud">Wave {{wave}} | HP {{health}} | {{ammo}}/{{reserve}}</div>',
    css="#hud { position: absolute; left: 20px; bottom: 20px; color: white; font-size: 24px; }",
    stats=self.stats)
self.stats["wave"] = 2
```

Use `self.canvas.load_html("assets/ui/hud.html", stats=...)` for files and `modal=True, visible=False` for menus.

### Viewmodel that follows the camera

```python
def on_late_update(self):
    import numpy as np
    cam = self.camera.game_object.transform
    p = np.array([0.25, -0.22, -0.5, 1.0]) @ np.asarray(cam.get_model_matrix(), dtype=float)
    self.gun.transform.position = (float(p[0]), float(p[1]), float(p[2]))
    self.gun.transform.rotation = cam.world_rotation
```

### Raycast

```python
hit = self.raycast_closest(origin, direction, max_distance=50, ignore=[self.player])
if hit is not None:
    target = hit.collider.game_object        # also hit.point, hit.normal, hit.distance
```

## Pitfalls

- Place viewmodels and other camera-attached objects in `Scene.on_late_update()`. In `on_update()` the camera is one frame behind and the weapon jitters.
- `use_actions` is opt-in. Without `create_shooter(..., use_actions=True)` or `enable_actions()` the controller and shooter ignore input.
- `actions.disable("x")` disables a whole context. For one action use `actions["x"].enabled = False`.
- Call `super().setup()` in `Scene3D.setup()`, or `self.light` is `None`. Call `super().__init__()` in custom `__init__` methods.
- Subclass `Script`, not `Component`. `update()` on a plain `Component` is never called.
- Objects created with `create_*` are not in the scene until `scene.add_object(obj)`. During updates prefer `scene.instantiate(obj)` and `scene.destroy(obj)`. There is no `obj.destroy()`.
- Meshes have no collision. Add a collider and a `Rigidbody3D`. A character needs a floor with a collider or it falls forever.
- `create_character` positions are the body center, so spawn about 1 m above the floor.
- Overriding `Scene.on_key_press` (or other input hooks) stops scripts from receiving that event unless you call `super()`.
- `Weapon("SMG")` takes only a name. Set fields afterwards or use `Weapon.rifle(damage=10, fire_rate=14)`. After changing `magazine_size` also set `ammo`.
- Digit keys are `Keys.KEY_1`, not `Keys.NUM_1`.
- `draw_text` and friends only work inside `on_draw`.
- HTML UI ignores the mouse while the cursor is locked. Release the cursor when opening a menu.
- Use `transform.scale_xyz = (x, y, z)` for non-uniform scale. `transform.scale` reads back a single number.
- Don't stack thin coplanar meshes for decals; they z-fight. Keep `camera.near` as large as you can.
- Keep game logic off wall-clock time (`time.time()`) and use `Time.delta_time`, so test runs are repeatable.
