<table>
<tr>
<td width="220" valign="middle">
  <img src="images/logo/app-icon.png" alt="PyEngine logo" width="200">
</td>
<td valign="middle">

# PyEngine — Open Source 2D/3D Game Engine for Python

PyEngine is a beginner-friendly **2D/3D game engine for Python**, inspired by [Arcade](https://api.arcade.academy/) and Unity-style workflows. It uses a component–entity model, GPU rendering via **ModernGL**, optional **Cython** acceleration, and a **PySide6** editor.

</td>
</tr>
</table>

**Status:** Alpha (`0.1.0`) · **License:** [MIT](LICENSE) · **Python:** 3.10–3.12 (tested)

**Guides:** [Core workflow](docs/core-workflow.md) · [Weapons & combat](docs/weapons-combat.md) · [HTML UI](docs/html-ui.md) · [Input actions](docs/input-actions.md) · [Gameplay events](docs/gameplay-events.md) · [API reference](docs/api-reference.md) · [Guide for coding agents](AGENTS.md)

```bash
pip install -e ".[dev]"   # from a clone
pyengine --version
python -m pytest tests/ -q
```

---

## Features

| Area | Highlights |
|------|------------|
| **API** | Arcade-like `Window` / `Scene` style; `GameObject` + `Component` / `Script` |
| **Rendering** | ModernGL (OpenGL 3.3+), materials, textures, custom GLSL, multiple lights with shadows, multi-camera viewports, instancing |
| **2D & 3D** | Parallel stacks (`engine.d2` / `engine.d3`): sprites, cameras, physics, scenes |
| **Scripts** | Unity-like lifecycle: `awake` / `start` / `fixed_update` / `update` / `late_update` (empty hooks are **not** called) |
| **Physics** | Colliders, rigidbodies, friction/bounce materials, continuous collision, raycasts, collider groups |
| **Shooter** | Hitscan + projectile weapons, health/damage, magazines, recoil, splash, first-person `Shooter` |
| **Networking** | LAN multiplayer over UDP (`engine.network`): host/client sessions, LAN discovery, snapshot interpolation, client prediction |
| **Input & events** | Named input actions with rebinding and gamepad support; scoped gameplay event bus |
| **Animation** | Keyframes, clips, Animator state machine (parameters & transitions), skeletal animation from glTF / GLB |
| **Particles** | Pooled emitters, shapes (sphere/cone/box), lifetime curves, bursts |
| **UI** | Labels, buttons, checkboxes, sliders, progress bars, panels (`scene.canvas`); HTML/CSS UI with live game-stat binding, CSS transitions and animations |
| **Audio** | `AudioClip`, `AudioSource`, `AudioListener` (pygame.mixer, 2D/3D blend) |
| **Data** | Prefabs, ScriptableObjects (`.asset`), scene JSON, resources |
| **Tooling** | `pyengine` CLI (startproject / run / build / editor), configurable startup splash screen, Cython hot paths, tests + window integration tests |
| **Editor** | Hierarchy, inspector, viewport, gizmos, undo/redo, project browser (optional `[editor]`) |

---

## Requirements

- **Python 3.10–3.12** is tested in CI. Newer versions are not blocked by the installer and may work, but they are untested and can need `pygame-ce` where official pygame wheels are missing.
- A working **OpenGL** driver (for games and window tests)
- Optional: C compiler for Cython acceleration when installing from source

---

## Installation

### From source (recommended for development)

```bash
git clone https://github.com/Sepuh077/PyEngine.git
cd PyEngine
python -m venv venv

# Windows
.\venv\Scripts\activate
# Linux / macOS
# source venv/bin/activate

pip install -e .
```

This installs the package and **builds Cython extensions** when a C compiler is available. Without a compiler the install still succeeds (pure-Python fallbacks).

```bash
pip install -e ".[editor]"   # + PySide6 editor
pip install -e ".[dev]"      # + pytest (+ Cython for rebuilds)
pip install -e ".[all]"      # editor + dev
```

### Pure-Python mode (no native extensions)

```bash
# Windows PowerShell
$env:PYENGINE_PURE_PYTHON = "1"
python your_script.py

# Linux / macOS
PYENGINE_PURE_PYTHON=1 python your_script.py
```

### Building Cython from source (optional)

You need a C compiler + Python headers:

| OS | Tools |
|----|--------|
| Linux | `build-essential`, `python3-dev` |
| macOS | `xcode-select --install` |
| Windows | [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) |

Then `pip install -e .` is enough. Benchmark:

```bash
python bench_cython.py
```

### Dependencies

Declared in `pyproject.toml`: **pygame**, **numpy**, **pillow**, **trimesh**, **moderngl**.  
**tomli** is added on Python 3.10.  
Optional: **PySide6** (editor), **pytest** / **ruff** / **pytest-cov** (`[dev]`).  
`requirements.txt` pins useful versions for local installs.

---

## CLI

After install, the `pyengine` command is available:

```bash
pyengine startproject mygame      # scaffold a 3D project
pyengine --2d startproject my2d  # scaffold a 2D project
pyengine startproject --fps myfps # scaffold a first-person shooter project
pyengine --fps startproject myfps # same starter, flag before the command
pyengine startproject --no-venv mygame # skip the project's own .venv
cd mygame
pyengine run
pyengine test-run --frames 300   # headless scripted run with a JSON report
pyengine editor
pyengine build                   # PyInstaller directory
pyengine build --onefile
pyengine build --backend nuitka
pyengine --version
```

Scaffold layout:

```
mygame/
  .venv/
  main.py
  settings.py
  README.md
  AGENTS.md
  PYENGINE_API.md
  requirements.txt
  pyproject.toml
  build.py
  assets/
  scenes/
  scripts/
  .gitignore
```

### Project virtual environment

`pyengine startproject` creates a `.venv` inside the new project and installs PyEngine and its dependencies from the generated `requirements.txt`. This applies to the default 3D project, `--2d`, and `--fps`.

Activate it before running the game:

```bash
source .venv/bin/activate          # Unix
.venv\Scripts\activate            # Windows
```

Pass `--no-venv` before or after `startproject` to skip this and reuse an environment you already have:

```bash
pyengine startproject --no-venv mygame
pyengine --no-venv startproject mygame
```

When `startproject` runs from a local PyEngine checkout, `requirements.txt` installs that checkout in editable mode. When PyEngine is an installed package, the new project reuses the source that package was installed from. If that package has no recorded source, `startproject` copies the installed distribution into the project as a wheel under `.pyengine/`. The project's `.gitignore` ignores `.venv/`.

If creating the environment or installing PyEngine fails, `startproject` removes the incomplete `.venv` and exits with an error. The project files stay in place.

### First-person starter

    pyengine startproject --fps myfps
    pyengine --fps startproject myfps

The FPS starter copies a built first-person arena into scenes/main.scene.
The floor, walls, cover, lights, camera, player, weapon viewmodels and targets
are objects in that scene file, with their colliders and scripts attached.
main.py loads scenes/main.scene instead of building the scene in code.
pyengine editor opens scenes/main.scene on startup, so the built arena and its
components are visible in the editor. The gameplay scripts live in scripts/.
Weapon models are copied into assets/weapons/.

> Built executables that include Cython modules may need the **Visual C++ Redistributable** on end-user Windows machines. Test on a clean PC/VM.

---

## Quick start

```python
from engine.d3 import Window3D, Scene3D, Object3D, create_cube, Time
from engine.input import Keys
from engine.types import Color

class MyGame(Scene3D):
    def setup(self):
        super().setup()
        self.cube = create_cube(size=1.0, color=Color.ORANGE)
        self.add_object(self.cube)
        self.camera.position = (0, 5, 10)
        self.camera.look_at((0, 0, 0))

    def on_update(self):
        self.cube.transform.rotation_y += 30 * Time.delta_time

    def on_key_press(self, key, modifiers):
        if key == Keys.ESCAPE:
            self.window.close()

window = Window3D(800, 600, "My 3D Game")
window.show_scene(MyGame())
window.run()  # e.g. window.run(fps=200) for a higher render cap
```

2D entry point: `from engine.d2 import Window2D, Scene2D` (see `examples/example_2d_game.py`).

---

## Splash screen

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

Or set it in code, which overrides `pyproject.toml`:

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

---

## Scripts & timing

### Lifecycle (Unity-like)

```python
from engine.component import Script

class Player(Script):
    def awake(self): ...
    def start(self): ...

    def fixed_update(self):
        # Physics rate (default 60 Hz). Time.delta_time == Time.fixed_delta_time
        ...

    def update(self):
        # Once per rendered frame (variable dt)
        ...

    def late_update(self):
        # After update + fixed steps (camera follow, etc.)
        ...
```

**Frame order:** `fixed_update` × N → `update` → `late_update` → end-of-frame coroutines → render.

Empty base methods are **not** invoked: a script is only registered for a phase if it overrides that method.

Coroutines: `yield WaitForSeconds(1)`, `WaitForFrames(n)`, `WaitEndOfFrame()` via `game_object.start_coroutine(...)`.

### Time

| Setting | Default | Meaning |
|---------|---------|---------|
| `Time.delta_time` | — | Last frame duration (scaled) |
| `Time.maximum_delta_time` | `0.1` | Ceiling for **slow** frames only (hitches). Does **not** limit high FPS |
| `Time.fixed_delta_time` | `1/60` | Physics / `fixed_update` step. Set to `0` for one variable-dt physics step per frame |
| `Time.maximum_physics_steps` | `8` | Max fixed sub-steps per frame |

At 200 FPS, `delta_time ≈ 0.005` and is never clamped by `maximum_delta_time`. Cap render rate with `window.run(fps=200)`.

---

## Editor

```bash
pip install -e ".[editor]"
pyengine editor
# or: python -c "from engine.d3 import run_editor; run_editor('.')"
```

- **Hierarchy** — scene graph  
- **Viewport** — play view, gizmos, selection  
- **Inspector** — components & `InspectorField`s  
- **Project browser** — assets, prefabs, scriptable objects  
- **Undo / redo**, console  

Editor modules live under `engine/editor/` (`window`, `hierarchy`, `project_browser`, `console`, `widgets`, …).

---

## Examples

Runnable demos in `examples/`:

| Script | Topic |
|--------|--------|
| `example_drone_arena.py` | **Start here.** A complete small shooter with input actions, events, HTML UI and a scripted test |
| `example_basic.py` | Load mesh, camera, particles |
| `example_game.py` / `example_fps_camera.py` | Gameplay-style input |
| `example_character.py` | First-person walk, crouch, push, pick up |
| `example_shooter.py` | Hitscan / shotgun / rockets, health, recoil |
| `example_weapon_shooter.py` | First-person shooter with 3D weapon viewmodels |
| `example_lan_shooter.py` | LAN multiplayer shooter (host, join by IP or discover) |
| `example_script.py` | `Script` lifecycle and collision callbacks |
| `example_hierarchy.py` | Parent-child transforms |
| `example_collision.py` / `example_collision_groups.py` | Physics & groups |
| `example_rotational_physics.py` / `example_rotational_physics_2d.py` | Linear and angular collision response in 3D and 2D |
| `example_shadows.py` / `example_materials.py` / `example_shaders.py` | Lighting & materials |
| `example_multi_camera.py` | Minimap / multi-view |
| `example_many_objects.py` | Moving and rendering many objects |
| `example_particles.py` / `example_particles_2d.py` | 3D and 2D particle systems |
| `example_animation.py` | Animator state machine |
| `example_skeletal_fps.py` | Skinned characters in a first-person range |
| `example_html_ui.py` | Animated HTML/CSS HUD, stats screen and pause menu (markup in `examples/html_ui/`) |
| `example_input_events.py` | Input actions, live rebinding and gameplay events |
| `example_2d_game.py` / `example_2d_ui.py` / `example_2d_shaders.py` | 2D stack |
| `example_audio.py` | Audio |
| `example_scriptable_object.py` / `example_serialization.py` | Data & save/load |
| `example_serializable.py` | Nested data with `@serializable` (console output) |
| `example_resources.py` | Loading assets with `Resources` (console output) |
| `example_scene_loading.py` | Scene files |

```bash
python examples/example_basic.py
```

Sample meshes live under `example/` (e.g. `stairs_modular_right.obj`).

---

## Snippets

### Physics

```python
from engine.d3 import create_cube
from engine.d3.physics import BoxCollider3D, Rigidbody3D

ground = create_cube(position=(0, -1, 0))
ground.transform.scale = (20, 1, 20)
ground.add_component(BoxCollider3D())
ground.add_component(Rigidbody3D(is_static=True, use_gravity=False))

ball = create_cube(position=(0, 5, 0))
ball.add_component(BoxCollider3D())
ball.add_component(Rigidbody3D(use_gravity=True))
```

Use `ColliderGroup` + `CollisionRelation` for ignore/trigger/solid filtering (`examples/example_collision_groups.py`).

### First-person shooter

```python
from engine.d3 import Scene3D
from engine.d3.weapon import Shooter, create_shooter, create_target
from engine.input import MouseButtons

class Range(Scene3D):
    def setup(self):
        super().setup()
        self.player = self.add_object(create_shooter(position=(0, 1.2, 0)))
        self.shooter = self.player.get_component(Shooter)
        self.add_object(create_target(position=(0, 1, -8), health=50))

    def on_update(self):
        if self.window.is_mouse_button_pressed(MouseButtons.LEFT):
            self.shooter.fire(held=True)
        else:
            self.shooter.release()
```

`create_shooter` is a first-person body plus `Health`, rifle / shotgun / rocket presets, and `Shooter` (fire, reload, switch). `hitscan()` and `apply_hit()` are public if you want a custom gun. See `examples/example_shooter.py` and the [weapons and combat guide](docs/weapons-combat.md).

### Skeletal animation

`SkinnedMesh3D` loads a skinned glTF / GLB character: bone hierarchy, skin weights and animation clips. Clips can be played, crossfaded, blended and layered on part of the skeleton.

```python
from engine.d3 import GameObject, SkinnedMesh3D, character_asset

hero = GameObject("Hero")
body = SkinnedMesh3D(character_asset("kenney_medium.glb"), height=1.8, autoplay="Idle")
hero.add_component(body)

body.play("Walk", fade=0.2)                 # crossfade into Walk
body.blend("Walk", "Run", 0.35)             # phase-synced locomotion blend
body.play_overlay("Shoot", bones=["Chest"]) # upper-body layer over the legs
```

Skinning runs on the GPU with transform feedback when the context supports it, and falls back to the CPU otherwise. Pass `skinning="cpu"` to `SkinnedMesh3D`, or set `PYENGINE_SKINNING=cpu`, to force the CPU path. `mesh.skinning_backend` reports which path deformed the mesh.

`SkeletalAnimator` drives a `SkinnedMesh3D` from the existing Animator state machine. Bundled characters and their licenses are listed in `engine/d3/assets/characters/CREDITS.md`. See `examples/example_skeletal_fps.py`.

### Crosshair

Every `Shooter` has a `Crosshair`. Each weapon has a resting **base angle**
(degrees) and a **style** (the sprite in the middle). Firing widens the
crosshair, and it settles back to the base angle over time.

| Weapon | Base angle | Style |
| --- | --- | --- |
| Sniper | 0.0° | `sniper` |
| Pistol | 0.45° | `plus` |
| Rifle | 1.15° | `cross` |
| Shotgun | 4.0° | `brackets` |
| Rocket | 1.7° | `target` |

`Shooter.draw_hud(window)` draws the shooter's crosshair. Customize it per weapon:

```python
from engine.d3 import Crosshair, CrosshairStyle, register_crosshair_style

shooter.current.set_crosshair(base_angle=0.0, style="sniper")
shooter.weapons[1].set_crosshair(
    base_angle=4.0, style="brackets",
    bloom_per_shot=1.6, recovery_speed=4.0,
    color=(0.9, 0.95, 1.0),
)

# Or tune the shooter's crosshair directly
ch = shooter.crosshair
ch.color = (1.0, 0.9, 0.4)
ch.thickness = 3
ch.arm_style = "x"          # cross, t, x, circle, brackets, none
```

Bundled styles: `dot`, `plus`, `cross`, `x`, `ring`, `scope`,
`circle_cross`, `hex`, `brackets`, `circle`, `eye`, `diamond`,
`target`, `chevron`, `sniper`, and six `reactor_*` styles. The sprites in
`engine/d3/assets/crosshairs/` are CC0.

For a fully custom crosshair, register a style or draw it yourself:

```python
register_crosshair_style(CrosshairStyle(
    "laser", sprite="my_dot.png", arm_style="x", color=(1.0, 0.2, 0.2),
))
shooter.current.set_crosshair(style="laser")

def draw_my_crosshair(crosshair, window):
    crosshair.draw_default(window)   # optional: keep the built-in look
    # ... draw anything else with crosshair.angle, crosshair.gap_pixels(window)

shooter.crosshair.draw_callback = draw_my_crosshair

# Standalone, without a Shooter
crosshair = Crosshair(base_angle=1.25, style="cross")
crosshair.on_fire()
crosshair.update(dt)
crosshair.draw(window)
```

Look overrides such as `color` and `thickness` stay when the style changes.
Set `drive_spread=True` if the crosshair angle should also drive bullet spread.

### Multi-camera

```python
self.create_minimap_camera(position=(0, 50, 0), corner="top-right", size=0.25)
```

### UI

```python
from engine.ui import Label, Button, ProgressBar

self.canvas.add(Label(10, 10, text="Health"))
self.canvas.add(ProgressBar(10, 40, width=200, value=75, max_value=100))
btn = Button(10, 80, text="Restart")
btn.on("click", lambda *_: print("restart"))
self.canvas.add(btn)
```

### HTML & CSS UI

In-game HUDs, menus and scoreboards can be written in a subset of HTML and CSS. The engine lays them out and draws them itself, with no browser or extra dependency. See `examples/example_html_ui.py`, `examples/html_ui/` and the [HTML UI guide](docs/html-ui.md).

```html
<!-- ui/hud.html -->
<link rel="stylesheet" href="hud.css">
<div id="vitals" class="panel" data-class-low="health < 30">
  <span id="hp">{{health}} / {{max_health}}</span>
  <progress data-bind="health" data-bind-max="max_health"></progress>
</div>
<div>{{ammo}} / {{reserve}} &middot; {{accuracy:.1f}}% &middot; {{time:time}}</div>
<div data-show="reloading">Reloading</div>
<div data-each="row in players">{{row.name}} {{row.kills}}</div>
<button id="resume">Resume</button>
```

```python
from engine.ui import Stats, track_shooter

stats = Stats(players=[])
ui = self.canvas.load_html("ui/hud.html", stats=stats)   # or canvas.add_html("<div>...</div>", css="...")
tracker = track_shooter(self.player, stats)              # health, ammo, reserve, kills, score, accuracy, fps...

ui.query("#hp").text = "80"
ui.query("#vitals").classes.toggle("low", True)
ui.query("#vitals").style.opacity = 0.8
ui.on("#resume", "click", lambda: print("resume"))
stats["players"] = [{"name": "Ann", "kills": 3}]

menu = self.canvas.load_html("ui/menu.html", stats=stats, modal=True, layer=10, visible=False)
```

**API.** Documents: `query` / `query_all` (or `ui["#id"]`), `show()` / `hide()` / `toggle()`, `visible`, `add_css()`, `set_image(name, surface)`, `close()`. Elements: `el.text`, `el.html`, `el.classes` (`add`, `remove`, `toggle`), `el.style`, `el.visible` / `show()` / `hide()`, `el.value`, `el.checked`, `el.rect`, `el.computed_style`, `el.on(event, fn)`. Events: `click`, `change`, `input`, `mousedown`, `mouseup`, `mouseenter`, `mouseleave`, `transitionend`, `animationend`. Callbacks take an event or no argument. `data-on-click="name"` calls a function from `ui.bind_handlers({...})`.

**Input.** Only buttons, inputs, links, elements with input handlers and elements with `pointer-events: auto` take mouse input, so a plain HUD never blocks firing. A `modal=True` document swallows clicks and the mouse wheel while visible. Consumed clicks never reach `Input` or `on_mouse_press`. The UI ignores the mouse while the cursor is locked, unless created with `interactive_when_locked=True`.

**Binding.**

| Markup | Effect |
|--------|--------|
| `{{expr}}`, `{{expr:.1f}}` | Text, or any attribute value |
| `data-bind="expr"` `data-format=","` | Text, progress value, or two-way input value |
| `data-bind-max="expr"` | Any attribute |
| `data-class-low="health < 30"` | Toggle a class |
| `data-show` / `data-hide` | Visibility |
| `data-style-width="hp + '%'"` | Inline style |
| `data-each="(row, i) in rows"` | Repeat the element per list item (optional `data-key`) |

Formats are Python format specs or `int`, `comma`, `time`, `mmss`, `percent` (0.5 → 50%), `compact`, `signed`, `upper`; add more with `register_format` from `engine.ui.html`. Expressions support arithmetic, comparisons, `and`/`or`/`not` and helpers such as `min`, `max`, `round`, `clamp`, `len` and `pct(value, total)`. `Stats` ignores unchanged values and only the bindings that use a changed key run again. Besides `stats[key] = value` there are `stats.update(...)`, `stats.add(key, n)`, `stats.push(key, item, limit=5, front=True)` and `stats.compute(key, fn, deps)`. After editing a list or dict in place call `stats.touch(key)`. `track_shooter` publishes `health`, `max_health`, `health_pct`, `alive`, `weapon`, `ammo`, `magazine`, `reserve`, `reloading`, `kills`, `deaths`, `score`, `shots`, `hits`, `accuracy`, `damage`, `kd`, `time` and `fps`. Health and weapon keys need `Health` and `Shooter`/`Weapon` components on the player. `health_pct` and `accuracy` are 0–100. The returned tracker has `add_kill()`, `add_score(n)`, `reset()` and `detach()`.

**Supported CSS.** Tag, `.class`, `#id`, attribute, descendant, child and sibling selectors; `:hover`, `:active`, `:checked`, `:disabled`, `:first-child`, `:nth-child()`. Box model (border-box by default), `position` relative/absolute/fixed, flexbox, `gap`, colors, linear gradients, borders, `border-radius`, `box-shadow`, `text-shadow`, `opacity`, fonts, `text-align`, `transform`, `var()`, simple `calc()` and width/height media queries. Units: `px`, `%`, `em`, `rem`, `vw`, `vh`, `vmin`, `vmax`. Unsupported CSS logs one warning and is skipped. `<img src="engine:crosshairs/kenney_cross.png">` loads a bundled engine asset.

**Percentage sizing.** `%` sizes are relative to the parent's content box. `body` fills the window, so `width: 50%; height: 100%` on a direct child covers half the screen, and layout follows window resizes. A percentage `height` needs a parent with a definite height; otherwise it acts like `auto`. Use `vw`/`vh` to size against the window from anywhere, e.g. `width: calc(100vw - 40px)`. For a custom bar, bind `data-style-width="health_pct + '%'"`.

**Transitions and animations.**

```css
button { background: #273145; transition: background-color 0.15s ease-out, transform 0.15s ease-out; }
button:hover { background: #34425c; transform: translateX(4px); }

.menu { animation: fade-in 0.25s ease-out both; }
.low  { animation: pulse 0.9s ease-in-out infinite alternate; }
@keyframes fade-in { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }
@keyframes pulse   { from { opacity: 1; } to { opacity: 0.55; } }
```

- `transition` and its longhands (`-property`, `-duration`, `-delay`, `-timing-function`), including comma-separated lists. Transitions start when a class, `:hover`/`:active`, inline style or binding changes a value. Interrupting one continues from the current value.
- `@keyframes` with `from`, `to` and percentages, and `animation` with `-name`, `-duration`, `-timing-function`, `-delay`, `-iteration-count` (or `infinite`), `-direction`, `-fill-mode` and `-play-state`. An animation restarts each time its element or document is shown.
- Easing: `linear`, `ease`, `ease-in`, `ease-out`, `ease-in-out`, `cubic-bezier()`, `steps()`.
- Animatable: `opacity`, `transform` (`translate`, `scale`, `rotate`), `color`, `background-color`, `border-color`, shadows, `width`, `height`, offsets, `margin`, `padding`, `gap`, `font-size` and other numeric properties.
- Events `transitionend` (`e.property_name`) and `animationend` (`e.animation_name`), also as `data-on-animationend="name"`.
- Add `data-key="row.id"` to a `data-each` row so each row keeps its element when items are inserted or removed, and only new rows play their entrance animation.

Animations run on real time, so menus keep animating while `Time.scale = 0`. Outside a window, call `ui.advance(dt)`. `ui.animating` tells whether anything is running and `ui.animations_enabled = False` (set before the first frame) turns them off. Prefer `opacity` and `transform`: they reuse a cached image of the element and never recompute layout. Animating `width` or `margin` recomputes layout every frame.

Not supported: JavaScript, grid, floats, `transform-origin` (always the center), skew, transitions to or from `auto`, animated gradients, pseudo-elements, scrolling and text inputs.

Layout is cached and only changed regions are repainted and uploaded, so an idle HUD costs almost nothing per frame.

### Scriptable objects

```python
from engine import ScriptableObject, InspectorField

class WeaponData(ScriptableObject):
    damage = InspectorField(float, default=10.0)

sword = WeaponData.create("IronSword")
sword.damage = 25.0
sword.save("assets/iron_sword.asset")
```

### Input

```python
from engine.input import Input, Keys

if Input.get_key(Keys.W):
    ...
if Input.get_key_down(Keys.SPACE):
    ...

# Hide and capture the mouse. The editor mirrors this in play mode.
Input.set_cursor(visible=False, locked=True)
Input.set_cursor(visible=True, locked=False)
```

### Input actions

Ask for named actions instead of keys. Bindings cover keyboard, mouse, wheel and gamepads, and players can rebind them. See `examples/example_input_events.py` and the full **[Input actions guide](docs/input-actions.md)**.

```python
from engine.input import actions
from engine.d3.weapon import create_shooter

actions.use_preset("fps")            # or "generic", "topdown"

if actions.just_pressed("jump"):     # also pressed(), just_released(), value()
    print("jump")
x, y = actions.vector("move")        # x right, y forward/up
actions.on("interact", lambda: print("open door"))   # phases: pressed, released, held, changed

# Let the built-in components read actions themselves
player = create_shooter(use_actions=True)
# or: controller.enable_actions(); shooter.enable_actions()
```

`use_actions` is off by default, so code that calls `set_move_input()` or `shooter.fire()` keeps working. You can also tick it in the inspector. The `fps` preset has `move`, `look`, `jump`, `sprint`, `crouch`, `interact`, `fire`, `aim`, `reload`, `next_weapon`, `prev_weapon`, `weapon_1`–`weapon_5`, `scoreboard` and `pause`. See [Presets](docs/input-actions.md#presets) for every binding.

**Add, change or disable actions** after loading a preset:

```python
from engine.input import actions

actions.use_preset("fps")
actions.add("dash", ["q", "pad:lb"])                       # button
actions.add("lean", {"negative": "z", "positive": "x"})    # axis
actions.add("steer", ["wasd", {"input": "pad:left_stick", "deadzone": 0.2}])  # vector
actions["look"].sensitivity = 1.5
actions["crouch"].enabled = False    # switch one action off
actions.unbind("aim")                # remove its bindings
```

`actions.disable()` takes a context name such as `"gameplay"`, not an action. The same kind of changes work in a JSON file loaded with `actions.load("input.json")`. `null` removes an action. An `input.json` in the project root loads automatically when a component enables actions and none are loaded.

```json
{"preset": "fps", "actions": {"dash": ["q", "pad:lb"], "crouch": null, "look": {"invert_y": true}}}
```

To change controls for one character, use `enable_actions(mapping={"fire": "primary"})` or override `apply_actions(actions)` in a subclass. See [Changing or disabling preset actions](docs/input-actions.md#changing-or-disabling-preset-actions).

Control names look like `w`, `space`, `shift`, `mouse:left`, `mouse:delta`, `wheel:up`, `pad:a`, `pad:rt`, `pad:left_stick` and `wasd`. See [Binding syntax](docs/input-actions.md#binding-syntax) and [JSON files](docs/input-actions.md#json-files).

**Contexts.** The presets have `gameplay` and a disabled `menu` context that blocks everything below it. `actions.enable("menu")`, `disable`, `switch`, `push` and `pop` change them. While a modal HTML document is open, gameplay actions are silent. See [Contexts](docs/input-actions.md#contexts).

**Rebinding.**

```python
from engine.input import actions

actions.use_preset("fps")
actions.rebind("move", "i", part="up")       # on_conflict: allow, reject, swap, unbind
actions.display("jump")                      # "Space", for prompts
actions.save("user_bindings.json", overrides_only=True)
actions.load("user_bindings.json")
actions.listen_rebind("jump", lambda r: print(r.control, r.conflicts), on_conflict="swap")
```

See [Rebinding and saving](docs/input-actions.md#rebinding-and-saving), and [Custom processing, simulation and local multiplayer](docs/input-actions.md#custom-processing-simulation-and-local-multiplayer) for `processor`, `override()`, `simulate()` and extra `InputMap`s.

### Gameplay events

Systems announce what happened and other code reacts without direct references. See the full **[Gameplay events guide](docs/gameplay-events.md)**.

```python
from engine.events import events, GameEvent

events.on(GameEvent.DEATH, lambda e: print(e.target.name, "died"))
events.once("door_opened", lambda e: print("door", e.door))
sub = events.on("hit", lambda e: print("sparks at", e.point), priority=10, where=lambda e: e.damage > 0)
sub.unsubscribe()

events.emit("door_opened", door="north")
events.queue("wave_done", wave=3)            # delivered later this frame

@events.intercept("damage")                  # same as events.on("before_damage", ...)
def armor(e):
    e.amount *= 0.5                          # or e.cancel()
```

**Scopes.** `game_object.events` hears events about one object, `scene.events` hears a whole scene, and `events` hears everything. Events travel from object to scene to global, highest priority first.

**Per-enemy reactions.** Route by `e.target.tag` in one listener, filter with `where=`, or give each enemy a script that calls `self.listen("death", self.on_death, local=True)`. `e.killer` is the object that made the kill. See [Different reactions per enemy type](docs/gameplay-events.md#different-reactions-per-enemy-type).

**Built-in events.** `damage`, `death`, `heal`, `revive`, `fire`, `reload`, `reload_complete`, `weapon_switch`, `hit`, `explosion`, `interact`, `focus`, `pickup`, `drop`, `jump` and `land`. The `before_` versions of `damage`, `fire`, `reload`, `weapon_switch`, `jump`, `interact` and `pickup` can be changed or cancelled. See [Built-in events](docs/gameplay-events.md#built-in-events) for every field. Existing callbacks such as `on_damaged` still run, and events nobody listens to cost almost nothing.

**Cleanup.** Bound methods of a component, object or scene are unsubscribed when that object is destroyed, the component is removed or `scene.unload()` is called. Pass `owner=self` for lambdas. Inside a script, `self.listen()` does this for you and `self.emit_event()` sends an event about the script's object. See [Cleanup](docs/gameplay-events.md#cleanup) and [Errors and debugging](docs/gameplay-events.md#errors-and-debugging).

### LAN multiplayer

`engine.network` provides local multiplayer on the Python standard library, with no extra dependency. It uses non-blocking UDP sockets that the game loop polls once per frame.

```python
from engine.network import NetworkClient, NetworkHost

host = NetworkHost()
host.start(port=7777, enable_discovery=True)

client = NetworkClient()
client.connect("192.168.1.10", 7777, player_name="Alice")

# Once per frame in each game
host.poll(dt)
client.poll(dt)
```

`NetworkManager`, `NetworkIdentity` and `NetworkTransform` connect this to scene objects. `SnapshotInterpolator` smooths remote entities and `PredictionBuffer` supports client prediction. See `examples/example_lan_shooter.py`, which takes `--host`, `--join <ip>` or `--discover`.

### Primitives & color

```python
from engine.d3 import create_cube, create_sphere, create_plane
from engine.types import Color

create_cube(size=2.0, position=(0, 1, 0), color=Color.RED)
Color.from_hex("#FF8800")
```

---

## Testing

To test your own game headlessly with scripted input, use `pyengine test-run` or `engine.testing.GameHarness`. See [Test without playing](docs/core-workflow.md#6-test-without-playing).

```bash
pyengine test-run examples/example_drone_arena.py --input examples/drone_arena/smoke.json
```

Engine tests:

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

- Unit tests cover physics, scripts lifecycle, UI, audio, prefabs, math, coroutines, etc.
- **Window integration tests** (`tests/test_window_integration.py`, mark `window`) open a small OpenGL window, tick a few frames, and close it.
  - They **run by default** when a real GL context can be created (normal desktop Windows/Linux/macOS).
  - They **skip** only if GL cannot open, or if you set `PYENGINE_SKIP_WINDOW_TESTS=1` (headless CI).
  - Set `PYENGINE_REQUIRE_WINDOW_TESTS=1` to fail instead of skip when GL cannot open. Linux CI uses this. macOS CI runs the window tests as an advisory step.
  - `tests/test_review_render.py` checks lights, shadows, colors and textures in rendered pictures.
  - Other tests must not leave `SDL_VIDEODRIVER=dummy` set; the suite cleans that up before window tests.
- `tests/test_examples_smoke.py` runs every example for 60 frames without rendering.

```bash
# Window tests only
python -m pytest tests/test_window_integration.py -v
# or
python -m pytest -m window -v
```

Benchmark Cython vs pure Python:

```bash
python bench_cython.py
```

---

## API overview

Full signatures are in the [API reference](docs/api-reference.md).

### Core

| Symbol | Role |
|--------|------|
| `Window3D` / `Window2D` | App window, main loop, rendering |
| `Scene3D` / `Scene2D` | Scene content + lifecycle hooks |
| `GameObject` | Entity; always has `Transform` |
| `Component` / `Script` | Attachable behaviour |
| `Time` | `delta_time`, fixed step, hitch clamp |
| `Tag` | Named tags for queries |
| `SplashScreen` | Startup splash settings (`window.splash`, `engine.splash`) |
| `Resources` | Loads prefabs, ScriptableObjects, materials and scenes from the assets folder |
| `actions` / `InputMap` | Named input actions and rebinding |
| `events` / `EventBus` | Gameplay event bus |
| `Prefab` | Reusable object templates |
| `ScriptableObject` | Data assets (`.asset`) |

### Rendering & lights

`Object3D`, `SkinnedMesh3D`, `Camera3D`, `Viewport`, `ClearFlags`, `RenderLayer`, materials (`Unlit`, `Lit`, `Specular`, `Emissive`, `Transparent`, `Skybox`), `Shader` / `ShaderMaterial`, `DirectionalLight3D`, `PointLight3D`, shadow maps. `camera.screen_ray(x, y)` returns the `(origin, direction)` ray under a pixel, ready for `scene.raycast_closest(*ray)`.

### Physics (3D)

`Rigidbody3D`, `BoxCollider3D`, `SphereCollider3D`, `CapsuleCollider3D`, `ColliderGroup`, raycast helpers, continuous collision modes, physics materials (bounciness / friction).

### Physics (2D)

`Rigidbody2D`, `BoxCollider2D`, `CircleCollider2D`, … under `engine.d2.physics`.

### UI

`UIManager` (`scene.canvas`), `Label`, `Button`, `CheckBox`, `Slider`, `ProgressBar`, `Panel`. HTML UI: `canvas.load_html` / `add_html` / `remove_html`, `HtmlDocument`, `Element`, `Event`, `Stats`, `ShooterStats`, `track_shooter`, `register_format` (`engine.ui.html`).

### Audio

`AudioClip`, `AudioSource`, `AudioListener`.

### Networking

`NetworkHost`, `NetworkClient`, `NetworkManager`, `NetworkIdentity`, `NetworkTransform`, `LanDiscoveryClient`, `SnapshotInterpolator`, `PredictionBuffer` under `engine.network`.

Version: `from engine import __version__` (also `engine.version`).

---

## Project layout

```
engine/
  version.py, log.py, errors.py, window_base.py, cli.py, build.py
  testing.py, apiref.py, agentdocs.py   # headless test runs, API reference, AGENTS.md for new projects
  gl_context.py, gc_control.py          # OpenGL context setup, garbage collection policy
  splash.py, assets/splash/             # startup splash screen and its images
  particle_pool.py, particle_curves.py  # shared particle storage and lifetime curves
  component.py, component_registry.py, gameobject.py, transform.py
  events.py, scene.py, resources.py, scriptable_object.py, drawing.py, audio.py
  d2/                 # Window2D, Scene2D, sprites, 2D physics
  d3/                 # Window3D, Scene3D, Object3D, lights, particles, 3D physics
    render/           # renderer, mesh cache, shadow pass, sky, debug drawing
    physics/          # colliders, rigidbodies, character controller, collision step
    shaders/          # default pipeline GLSL (.vert / .frag)
    assets/           # bundled crosshairs and skinned characters
  rendering/          # shared RenderLayer, Viewport, ClearFlags
  physics/            # PhysicsWorld + shared solver constants
  animation/          # clips + Animator + skeletal animation
  graphics/           # materials, shaders, shadows, textures
  network/            # LAN multiplayer: sessions, discovery, interpolation
  ui/                 # canvas widgets
    html/             # HTML/CSS UI, stat binding, CSS animations
  editor/             # PySide6 editor + mixins/ (play, inspector, prefab, …)
  input/              # Input, Keys, input actions, gamepads
  types/              # Vector2/3, Color, Quaternion
  templates/          # files used by `pyengine startproject`
  cython/             # accelerated .pyx modules (generated .c gitignored)
examples/             # demos
  drone_arena/        # markup and test script for example_drone_arena.py
  html_ui/            # markup and styles for example_html_ui.py
  input_events/       # bindings and markup for example_input_events.py
tests/                # pytest suite (+ optional window tests)
example/              # sample assets (meshes, glTF)
docs/                 # guides and API reference
images/logo/          # PyEngine logos (PNG, SVG, ICO)
benchmarks/           # frame, update and particle benchmarks
bench_cython.py
AGENTS.md             # guide for coding agents
pyproject.toml
setup.py / setup_cython.py
```

---

## Packaging games

```bash
pyengine build
pyengine build --onefile
pyengine build --backend nuitka
pyengine build --no-splash           # or --splash-duration 4
```

The [splash screen](#splash-screen) settings in `[tool.pyengine.splash]` are built into the executable.

Uses project `pyproject.toml` `[tool.pyengine.build]` when present. `.html` and `.css` files outside `include_assets` are bundled automatically (set `include_ui_files = false` to disable). So are input binding files such as `input.json`, `*.input.json` and any file saved by `actions.save()` (`include_input_files = false`). Prefer testing the build on a machine without your toolchain installed.

---

## Development tooling

```bash
pip install -e ".[dev]"
ruff check engine tests          # lint for likely bugs
python -m pytest tests/ -q      # unit + window tests
python -m pytest --cov=engine --cov-report=term-missing -q
pyengine --version              # includes Cython acceleration status
```

The ruff config checks for likely bugs, such as syntax errors and undefined names. It does not enforce style or import order.

Generated Cython ``.c`` / ``.so`` / ``.pyd`` files are gitignored; ``pip install -e .``
compiles from ``.pyx`` when a C compiler is available.

### Debug logging

PyEngine logs under the `pyengine` logger and shows warnings and errors by default.
Set `PYENGINE_LOG_LEVEL=DEBUG` (or `INFO`, `WARNING`, `ERROR`, `CRITICAL`) to see
diagnostics, including errors that best-effort code ignores. Each of those is
reported once, with its traceback.

```bash
# Windows PowerShell
$env:PYENGINE_LOG_LEVEL = "DEBUG"
python your_script.py

# Linux / macOS
PYENGINE_LOG_LEVEL=DEBUG python your_script.py
```

From code, `logging.basicConfig(level=logging.DEBUG)` works too. In engine code,
call `log_ignored("area: what failed")` from `engine.log` instead of
`except Exception: pass`.

---

## Performance & graphics notes

- Prefer GPU path (ModernGL) over software drawing for many objects.
- Cython speeds up math, transforms, collision, game loop, particles when built.
- **GPU instancing** is on by default (`enable_instancing`, `instancing_min`,
  `instancing_auto_min_objects`). Opaque objects that share a mesh and have
  matching material properties are drawn in a single call, and the shadow pass
  batches by mesh alone. Grouping is by material *content*, not identity, so
  objects created separately still batch as long as they look the same — give
  objects the same colour and material settings to get long batches. Custom
  `ShaderMaterial` objects and transparent objects use the per-object path.
- **Frustum culling** is on by default (`enable_culling`, auto thresholds).
  Call `build_static_batches()` after placing static rigidbodies.
- `show_profiler = True` reports live counts as
  `objs visible/total culled N inst <objects>x<batches> single N static N <cpu>ms`,
  which is the quickest way to confirm your scene is actually batching.
- **Particles** (2D and 3D lightweight emitters) keep their state in NumPy
  arrays rather than one object per particle, so a frame costs a handful of
  whole-array operations regardless of particle count — tens of thousands of
  particles fit comfortably in a frame budget. `ParticleSystem.max_particles`
  sizes the pool up front; emitting reuses slots from a free list.
  `size_over_lifetime` / `color_over_lifetime` / `velocity_over_lifetime` are
  evaluated for every live particle in a single call when the curve accepts a
  NumPy array (most arithmetic lambdas do). A curve that cannot — one that
  branches on `t` or calls `math.*` — still works, just per particle, so write
  curves with array-friendly arithmetic (`np.sin(t)`, not `math.sin(t)`) when
  emitting a lot of particles.
- Benchmarks live in `benchmarks/`:
  `bench_frame.py` (draw submission), `bench_update.py` (scripts + transforms),
  `bench_particles.py` (particle simulate + pack, 2D and 3D),
  `verify_instancing.py` (checks the instanced path is pixel-identical to the
  per-object path), `verify_particles.py` (checks that a fixed-seed run of the
  pooled particle system still matches recorded reference values), and
  `compare_baseline.sh` (compares frame times with git HEAD, or with the
  previous commit when `engine/` has no local changes; pass another revision
  as an argument).
- **Shadows:** on by default (`window.shadows_enabled`, and `cast_shadows` per light). The default directional shadow map is 1024²; change it with `shadow_resolution` on the light. Directional shadows use soft 3×3 PCF with depth and normal bias (`shadow_bias`, `normal_bias`). Up to 4 lights cast shadows at once. All point light shadow faces share one texture atlas, so the renderer stays within the 16 texture units OpenGL 3.3 guarantees.
- **Lights:** up to 4 `DirectionalLight3D` and 4 `PointLight3D` light a scene. Each directional light has its own shadow; ambient light comes from the first one. A directional light shines along its object's forward axis. Aim it with `light.direction = (0.4, -1.0, -0.3)` or `light.game_object.transform.look_at(target)`.
- **Upgrade note:** earlier versions read the directional light's axis from the wrong side of the transform matrix, which flipped its pitch (and its yaw, when the light was also rotated around Y), and ignored `light.direction = ...` on attached lights. Lights that were rotated by hand to compensate now point the wrong way. Re-aim them with `light.direction = (x, y, z)`. Negating the X rotation restores the old direction only when the Y and Z rotations are 0.
- **Materials:** `LitMaterial` / `PBRMaterial` use GGX lighting with `metallic`, `roughness` and `ao`. `SpecularMaterial` is Blinn-Phong. Every built-in surface material (`Unlit`, `Lit`, `PBR`, `Specular`, `Emissive`, `Transparent`) takes a `color_map` (image path, PIL image or NumPy array) that is multiplied with `color`, e.g. `LitMaterial(color_map="assets/wood.png")`. `SkyboxMaterial` has no `color_map`; use its `texture_path` or face arguments. Meshes without UVs, including the built-in primitives, get generated UVs.
- **Model textures:** glTF, GLB and OBJ models, and `SkinnedMesh3D` characters, render their base color textures directly. Models with several textures are packed into one atlas. The sampled colors remain available as `mesh.visual.vertex_colors`.
- **Normal and MRA maps:** `normal_map` (with `normal_scale`) and `mra_map` (metal/rough/AO in R/G/B) take the same kinds of input as `color_map`.
- **Fog** (default off): set `window.fog_enabled = True` and tune `fog_color`, `fog_density`, `fog_start`, `fog_end` and `fog_mode` (`0` exponential, `1` linear).
- **Post-process** (planned, not active): the renderer draws straight to the screen with gamma correction. The HDR path with SSAO, bloom, ACES tonemapping and FXAA exists only as unused shaders in `engine/d3/shaders/`. The `post_process_enabled`, `bloom_enabled`, `ssao_enabled`, `fxaa_enabled` and `exposure` attributes on `Window3D` are reserved for it and currently have no effect.
- Scripts: only override the lifecycle methods you need.

---

## Contributing / development

```bash
pip install -e ".[all]"
python -m pytest tests/ -q
python bench_cython.py
```

Issues: [GitHub Issues](https://github.com/Sepuh077/PyEngine/issues).

---

## License

[MIT License](LICENSE) — © PyEngine contributors.
