# Core workflow

How to build, run and test a 3D game with PyEngine. [Drone Arena](../examples/example_drone_arena.py) is a complete small game that uses everything on this page. See also [weapons and combat](weapons-combat.md), [HTML UI](html-ui.md), [input actions](input-actions.md), [gameplay events](gameplay-events.md) and the [API reference](api-reference.md).

## 1. Start a project

```bash
pyengine startproject mygame        # empty 3D project (--fps for a shooter, --2d for 2D)
cd mygame
pyengine run
```

The project contains `main.py`, `settings.py`, folders for `scripts/`, `scenes/` and `assets/`, plus `AGENTS.md` and `PYENGINE_API.md` for coding agents. A single script works too.

## 2. The pieces

| Piece | Role |
|-------|------|
| `Window3D` | Owns the window and runs the loop |
| `Scene3D` | One level: objects, `camera`, `light`, UI `canvas`, `events` |
| `GameObject` | A named thing with a `transform` and components |
| `Component` | Data or engine behavior (`Object3D`, `Health`, colliders) |
| `Script` | Your own per-frame behavior |

```python
from engine.d3 import Scene3D, Script, Time, Window3D, create_cube


class Spin(Script):
    def update(self):
        self.transform.rotation_y += 90 * Time.delta_time


class Game(Scene3D):
    def setup(self):
        super().setup()  # adds the default light
        cube = self.add_object(create_cube(color=(0.9, 0.5, 0.1)))
        cube.name = "Cube"
        cube.add_component(Spin())
        self.camera.position = (0, 3, 8)
        self.camera.look_at((0, 0, 0))


if __name__ == "__main__":
    window = Window3D(1280, 720, "My game")
    window.show_scene(Game())
    window.run(fps=60)
```

Units are meters, +Y is up and forward is -Z. `transform.rotation` is in degrees. Use `transform.scale_xyz` for non-uniform scale.

## 3. Lifecycle

`Scene.setup()` runs once, the first time the scene is shown. Each script then gets `awake()` and `start()`. Every frame runs in this order:

1. Input events and input actions
2. `Scene.on_update()`
3. `Script.fixed_update()` and physics, at 60 Hz
4. `Script.update()`, coroutines, UI
5. `Script.late_update()`
6. Queued spawns, removals and events
7. `Scene.on_late_update()`
8. Rendering, then `Scene.on_draw()` and `Script.on_draw(window)`

Hooks take no `dt`. Read `Time.delta_time`. `Time.scale = 0` pauses the simulation. For timed sequences use a generator: `self.start_coroutine(self.later())` with `yield WaitForSeconds(2.0)`.

### Splash screen

Every 3D and 2D game opens with a "Powered by PyEngine" splash screen. It fades in as soon as the window is created and stays up while shaders, assets and the scene load, instead of a black window. Loading time counts toward the duration. `window.run()` waits for whatever is left, fades out and then starts the game.

Set it in the project's `pyproject.toml`. Projects made with `pyengine startproject` already have this section, and `pyengine build` carries it into the executable:

```toml
[tool.pyengine.splash]
enabled = true            # false turns it off
duration = 2.5            # seconds in total, fades included (0 turns it off)
fade = 0.4                # seconds for the fade in and for the fade out
background = "#0b1527"    # light colors get the dark version of the logo
skippable = false         # true lets a key press or click skip it
```

Or set it in code, which overrides `pyproject.toml`. `window.splash` is a [`SplashScreen`](api-reference.md):

```python
window = Window3D(1280, 720, "Game", splash=False)   # off
window = Window3D(1280, 720, "Game", splash=4)       # 4 seconds
window = Window3D(1280, 720, "Game", splash={"duration": 4, "skippable": True})

window.splash.duration = 3                           # any time before window.run()
window.splash.configure(background="#ffffff", fade=0.5)
```

To turn it off, pass `splash=False` to the constructor. Setting `window.splash.enabled = False` later also skips the wait, but the logo has already appeared by then.

For a single build use `pyengine build --no-splash` or `pyengine build --splash-duration 4`. These flags win over code. The environment variable `PYENGINE_SPLASH` wins over everything: `0` or `off` disables the splash, `on` enables it and a number sets its length in seconds.

- `setup()`, `awake()` and `start()` run behind the splash. No frames, updates or physics run until it ends, and the first frame gets a normal `Time.delta_time`.
- Keys and clicks during the splash don't reach the game. Closing the window during it quits.
- If loading takes longer than `duration`, the splash stays until loading is done and then fades out.
- It plays once per process. It never appears in the editor, in `pyengine test-run` or `engine.testing`, or under pytest. Loops that call `window.tick()` directly don't wait for it.
- Load heavy content after creating the window so the splash covers it. If the logo can't be loaded, the game starts without a splash.

## 4. Objects and physics

```python
from engine.d3 import Object3D, create_cube
from engine.d3.physics import BoxCollider3D, CollisionMode, Rigidbody3D

floor = scene.add_object(create_cube(1.0, position=(0, -0.5, 0), color=(0.3, 0.3, 0.35)))
floor.transform.scale_xyz = (40, 1, 40)
floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
floor.add_component(BoxCollider3D())        # fits the mesh

floor.get_component(Object3D).color = (0.4, 0.4, 0.4)
```

- Meshes don't collide by themselves. Add a collider and a `Rigidbody3D`.
- `create_cube`, `create_sphere` and `create_plane` return objects you still have to add. `scene.load_object("assets/tree.glb")` loads and adds a model.
- During play use `scene.instantiate(obj)` and `scene.destroy(obj)`. Both take effect at the end of the frame.
- Find things with `scene.get_objects_by_tag("Enemy")` and `obj.get_component(Health)`. `scene.require_object(name)` and `obj.require_component(Health)` raise a helpful error when something is missing.
- Scripts get `on_collision_enter(other)`, where `other` is a collider. Set `collider.collision_mode = CollisionMode.TRIGGER` to detect without blocking.
- `scene.raycast_closest(origin, direction, max_distance=50, ignore=[player])` returns a hit with `collider`, `point`, `normal` and `distance`, or `None`. For mouse picking, pass `*window.screen_ray(x, y)`.
- `scene.light.direction = (0.4, -1.0, -0.3)` aims the sun. Add more `DirectionalLight3D` components for extra lights (up to 4).
- `obj.get_component(Object3D).material = LitMaterial(color_map="assets/wood.png")` textures an object. Loaded glTF models bring their own textures.
- `scene.save(path)` and `SceneManager.load_scene(path)` store and load levels. `pyengine editor` edits them visually.

## 5. Input and events

```python
from engine.input import Input, actions

actions.use_preset("fps")                   # or "generic", "topdown"
actions.add("dash", ["q", "pad:lb"])
actions.on("dash", self.dash)               # or poll actions.just_pressed("dash")
Input.set_cursor(visible=False, locked=True)

self.events.on("death", self.on_death)      # e.target, e.killer
self.events.emit("wave_started", wave=1)    # now
self.events.queue("wave_cleared", wave=1)   # later this frame
```

Inside a script use `self.listen("death", fn, local=True)` and `self.emit_event("alarm")`. Listeners tied to a scene or script are cleaned up for you; call `scene.unload()` when you discard a scene.

## 6. Test without playing

`pyengine test-run` plays the game with a fixed timestep and a fixed random seed, then reports what happened.

```bash
pyengine test-run . --frames 300
pyengine test-run game.py --input smoke.json --report out/report.json
pyengine test-run game.py --frames 120 --screenshot out/shot.png
pyengine test-run game.py --report - -- --level 2    # JSON on stdout, game args after --
```

The target is a script, a project folder or a `.scene` file. The game only renders when a screenshot is requested or with `--render`. Without a display it simulates and skips screenshots. Other options: `--fps`, `--seed`, `--size 1280x720`, `--out`, `--no-render`, `--show`, `--verbose`. Exit codes: 0 passed, 1 error or failed check, 2 bad command or script.

### Input scripts

```json
{
  "frames": 300,
  "steps": [
    {"frame": 10, "key": "w", "hold": 60},
    {"time": 1.5, "action": "jump"},
    {"frame": 100, "look": [20, 0], "hold": 5},
    {"frame": 120, "click": "left", "hold": 30},
    {"frame": 160, "expect": {"state.score": {">=": 100}}},
    {"frame": 170, "key": "escape"},
    {"frame": 180, "click_ui": "#resume"},
    {"frame": 200, "call": "spawn_wave", "args": [2]}
  ],
  "expect": {"events.jump": 1, "player.alive": true}
}
```

| Step | Meaning |
|------|---------|
| `key` | Press a key or list of keys ("w", "space", "mouse:left") |
| `action`, `value` | Activate an input action, optionally with a value such as `[1, 0]` |
| `click`, `at` | Click a mouse button, optionally at a pixel |
| `look` | Mouse motion `[dx, dy]` in pixels per frame |
| `move_to`, `scroll`, `release` | Move the mouse, turn the wheel, let go of a key |
| `click_ui` | Click an HTML element by selector |
| `call`, `args` | Call a public method on the scene or window |
| `emit`, `data` | Emit a gameplay event |
| `expect`, `snapshot`, `screenshot` | Check values, record state, save a PNG |

Time steps with `frame` or `time` and lengthen them with `hold` (frames) or `seconds`. Top-level keys are `frames`, `fps`, `seed`, `size`, `args`, `steps`, `expect` and `description`.

### Report and checks

The report has `ok`, `frames`, `sim_time`, `timing`, `errors`, `warnings`, `checks`, `state`, `player`, `stats` (HTML UI stats), `events`, `scene`, `objects`, `screenshots` and `snapshots`.

Checks use dotted paths such as `state.score`, `player.health`, `player.position.2`, `stats.ammo`, `events.death`, `objects.Player.health`, `scene.object_count` and `errors`. Operators: `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `contains`, `approx`.

Fill `state` by adding `def test_state(self): return {...}` to a scene, window or script, or call `engine.testing.expose("score", lambda: score)`. `is_testing()` is true during a run. Keep gameplay on `Time.delta_time` and the seeded `random` module so runs repeat.

### From Python

```python
from engine.testing import GameHarness, run_game
from main import MainScene


def test_smoke():
    report = run_game("main.py", input="smoke.json", render=False)
    assert report["ok"], report["errors"] or report["checks"]


def test_walking():
    with GameHarness(MainScene, render=False) as game:
        player = game.find("Player")
        z = player.transform.z
        game.hold("w", frames=60)
        assert player.transform.z < z
```

`GameHarness` takes a scene class or instance, a window class, or a function that returns one. It has `step`, `wait`, `press`, `release`, `hold`, `tap`, `tap_action`, `hold_action`, `click`, `look`, `click_ui`, `find`, `find_all`, `find_ui`, `expect`, `screenshot` and `report`, plus `scene`, `state` and `event_counts`. Errors in the game are raised in the test.

## 7. Common mistakes

- Forgetting `super().setup()` leaves `self.light` as `None`.
- `update()` only runs on `Script` subclasses, not plain `Component`s.
- There is no `obj.destroy()`. Use `self.scene.destroy(self.game_object)`.
- Place camera-attached objects in `Scene.on_late_update()` to avoid jitter.
- `actions.disable()` takes a context. For one action use `actions["jump"].enabled = False`.
- Overriding `Scene.on_key_press` hides the event from scripts unless you call `super()`.
- Read the `warnings` in a test report. Misspelled events, weapon options and CSS show up there.

Package the finished game with `pyengine build`.
