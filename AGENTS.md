# AGENTS.md

Guide for coding agents working in the PyEngine repository. PyEngine is a Python 3D (and 2D) game engine focused on first-person games, rendered with ModernGL and pygame.

- API reference: [docs/api-reference.md](docs/api-reference.md)
- Guides: [core workflow](docs/core-workflow.md), [weapons and combat](docs/weapons-combat.md), [HTML UI](docs/html-ui.md), [input actions](docs/input-actions.md), [gameplay events](docs/gameplay-events.md)
- Working code: `examples/`. Start with [`examples/example_drone_arena.py`](examples/example_drone_arena.py), a complete small game.

## Repository layout

| Path | Contents |
|------|----------|
| `engine/` | Core: `gameobject.py`, `component.py`, `scene.py`, `transform.py`, `window_base.py`, `splash.py`, `events.py`, `cli.py`, `build.py` |
| `engine/assets/splash/` | Images for the startup splash screen |
| `engine/d3/` | 3D window (`window.py`), renderer parts in `render/`, collision step in `physics/world_step.py`, `scene.py`, `object3d.py`, `camera.py`, `weapon.py`, `health.py`, `crosshair.py`, `skinned.py` |
| `engine/d3/physics/` | Colliders, rigidbodies, raycasts, `character.py` |
| `engine/d2/` | 2D stack |
| `engine/input/` | Raw `Input`, `actions.py`, `presets.py`, gamepads |
| `engine/ui/html/` | HTML/CSS UI and stats binding |
| `engine/animation/` | Keyframe and skeletal animation |
| `engine/network/` | LAN multiplayer |
| `engine/editor/` | PySide6 editor |
| `engine/cython/` | Optional compiled hot paths |
| `engine/templates/` | Files used by `pyengine startproject` |
| `examples/`, `example/` | Demo scripts and their sample assets |
| `docs/`, `tests/` | Guides and the pytest suite |

To start a separate game: `pyengine startproject --fps mygame` (or without `--fps` for an empty 3D project).

## Core concepts

- `Window3D(width, height, title)` owns the window and the main loop. `window.show_scene(scene)` then `window.run(fps=60)`.
- A "Powered by PyEngine" [splash screen](docs/core-workflow.md#splash-screen) shows from window creation until `run()` starts the game, 2.5 s by default. Configure it in `[tool.pyengine.splash]` of the project's `pyproject.toml` (`enabled`, `duration`, `fade`, `background`, `skippable`) or in code with `Window3D(splash=False)`, `splash=4` or `window.splash.configure(...)`.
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

`setup()`, `awake()` and `start()` run behind the splash screen. Frames begin after it fades out.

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
- Aim a directional light with `light.direction = (x, y, z)`; y must be negative to light floors. Texture a material with `LitMaterial(color_map="path.png")`.
- To pick what is under the mouse, use `scene.raycast_closest(*window.screen_ray(x, y))`.
- Keep game logic off wall-clock time (`time.time()`) and use `Time.delta_time`, so test runs are repeatable.

## Run and verify

Don't open an interactive window to check a change. Use the test runner, which plays a fixed number of frames with a fixed timestep and writes a JSON report:

```bash
pyengine test-run examples/example_drone_arena.py --frames 300 --report .pyengine-test/report.json
pyengine test-run examples/example_drone_arena.py --input examples/drone_arena/smoke.json --screenshot .pyengine-test/shot.png
pyengine test-run examples/example_drone_arena.py --no-render          # simulation only, fastest
```

`python -m engine.cli test-run ...` works when `pyengine` is not on PATH. The exit code is 0 on success and 1 on an error or failed expectation. Exit code 2 means a bad command or input script. The game renders only when a screenshot is requested (or with `--render`); without a display it simulates and skips screenshots. Pass game arguments after `--`.

An input script is a JSON list of steps, or an object with `frames`, `steps` and `expect`:

```json
{
  "frames": 240,
  "steps": [
    {"frame": 10, "key": "w", "hold": 60},
    {"frame": 20, "action": "jump"},
    {"frame": 40, "action": "move", "value": [1, 0], "hold": 30},
    {"frame": 80, "look": [120, 0]},
    {"frame": 90, "click": "left", "hold": 30},
    {"frame": 130, "click_ui": "#resume"},
    {"frame": 140, "call": "spawn_wave", "args": [2]},
    {"frame": 150, "screenshot": "mid.png"},
    {"frame": 200, "expect": {"state.score": {">=": 10}}}
  ],
  "expect": {"events.jump": {">=": 1}}
}
```

Other step fields: `time` and `seconds` instead of `frame` and `hold`, `move_to: [x, y]`, `at: [x, y]` with `click`, `scroll`, `emit` with `data`, `snapshot`. `look` is pixels per frame. `expect` paths can also use `player.*`, `stats.*`, `objects.<name>.*`, `scene.*` and `timing.*`, with `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `contains`, `approx`.

Expose game state for the report by defining `test_state()` on the scene, window or a script, or by calling `engine.testing.expose(name, fn)`:

```python
def test_state(self):
    return {"score": self.score, "enemies": len(self.enemies)}
```

The report always includes errors, frame timing, object positions and event counts. `player` holds the position, health and ammo of the player when the scene has one, and `stats` holds HTML UI stats when they are used. From Python:

```python
from engine.testing import GameHarness

with GameHarness(MyScene(), render=False) as game:
    game.hold("w", frames=60)
    game.tap_action("jump")
    game.step(30)
    assert game.state["score"] == 0
```

`run_game(target, frames=..., input=...)` returns the same report as the command. `is_testing()` tells game code that a test run is active. Test runs, pytest and the editor never show the splash screen. For other scripted launches set `PYENGINE_SPLASH=0`.

## Changing the engine

- Run tests: `python -m pytest tests/ -q`. CI covers Python 3.10 to 3.12. Linux CI runs the suite with and without Cython (`PYENGINE_PURE_PYTHON=1` turns it off) and sets `PYENGINE_REQUIRE_WINDOW_TESTS=1`, which fails instead of skipping when no OpenGL window opens. `PYENGINE_SKIP_WINDOW_TESTS=1` skips window tests; Windows CI uses it. Every `examples/example_*.py` is smoke-tested by `tests/test_examples_smoke.py`.
- Mark tests that need a real window with `@pytest.mark.window` and use the `window3d` fixture. Prefer `GameHarness(..., render=False)` for gameplay tests.
- Keep Python 3.10 compatibility. Read and write text as UTF-8 and keep console output safe for Windows cp1252.
- Hot paths in `window_base.py`, `gameobject.py` and physics have Cython equivalents. Keep behavior identical in both modes and avoid per-frame allocations.
- After changing public API, run `python -m engine.apiref` to regenerate the reference. A test fails when it is stale.
- `engine/splash.py` holds the splash screen. `engine/build.py` bakes its settings into built games. To see it in a test, set `engine.splash._allow_under_pytest` as `tests/test_splash.py` does.
- New package data must be listed in `pyproject.toml` and `MANIFEST.in`.
- `*.png`, `*.wav` and `*.mp3` go to Git LFS unless `.gitattributes` exempts them.
- New engine errors should say what was wrong and list valid options. Use the helpers in `engine/errors.py`.
