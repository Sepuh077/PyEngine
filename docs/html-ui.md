# HTML UI

HUDs and menus are written in a subset of HTML and CSS and drawn by the engine. Game state flows in through a `Stats` store, and clicks call Python. See [Drone Arena's UI](../examples/drone_arena/) and [the larger UI example](../examples/html_ui/).

## Quick start

```html
<!-- assets/ui/hud.html -->
<style>
  #hud { position: absolute; left: 20px; bottom: 20px; width: 240px; padding: 12px;
         background: rgba(0, 0, 0, 0.6); border-radius: 8px; color: white; }
  #hud.low { color: #ff6b6b; }
  progress { width: 100%; height: 10px; accent-color: #4ade80; }
</style>
<div id="hud" data-class-low="hp < 30">
  <div>HP {{hp}} &middot; Score {{score:comma}}</div>
  <progress data-bind="hp" max="100"></progress>
</div>
```

```python
from engine.ui.html import Stats

self.stats = Stats(hp=100, score=0)
self.hud = self.canvas.load_html("assets/ui/hud.html", stats=self.stats)
self.stats["hp"] = 60          # the HUD updates by itself
self.stats.add("score", 100)
```

`self.canvas.add_html("<div>...</div>", css="...", stats=self.stats)` builds one from a string. Options: `css`, `stats`, `handlers`, `layer` (higher is on top), `visible`, `modal`. Build file paths from `Path(__file__).parent` so they work from any working directory.

## Stats

```python
stats.update(hp=80, ammo=12)
stats.add("hp", -10, min=0)
stats.toggle("muted")
stats.push("feed", {"id": 7, "text": "Drone down"}, limit=5, front=True)
stats.compute("hp_pct", lambda s: s["hp"] / s["max_hp"] * 100, deps=["hp", "max_hp"])
stats["feed"][0]["text"] = "Edited"
stats.touch("feed")            # needed after editing a list or dict in place
```

For shooters, `track_shooter(player, stats)` fills in `health`, `max_health`, `health_pct`, `alive`, `weapon`, `ammo`, `magazine`, `reserve`, `reloading`, `kills`, `deaths`, `score`, `shots`, `hits`, `accuracy`, `damage`, `kd`, `time` and `fps`. `health_pct` and `accuracy` run from 0 to 100. The tracker it returns has `add_score(n)`, `add_kill()`, `reset()` and `detach()`.

## Bindings

| Markup | Effect |
|--------|--------|
| `{{expr}}`, `{{expr:.1f}}` | Text or attribute value, with optional format |
| `data-bind="key"` | Text, progress value, or two-way slider/checkbox value |
| `data-bind-max="expr"` | Any attribute (here `max`) |
| `data-show`, `data-hide` | Visibility |
| `data-class-low="hp < 30"` | Toggle the class `low` |
| `data-style-width="pct(hp, 200) + '%'"` | Inline style |
| `data-each="row in rows"` | Repeat the element; `(row, i) in rows` adds the index |
| `data-key="row.id"` | Keep each row's element stable across updates |
| `data-on-click="name"` | Call a registered handler |

Formats: any Python format spec, or `int`, `floor`, `ceil`, `comma`, `time`, `mmss`, `hhmmss`, `percent` (0.5 becomes 50%), `compact`, `signed`, `upper`, `lower`, `onoff`. Add your own with `register_format(name, fn)`.

Expressions allow arithmetic, comparisons, `and`/`or`/`not`, attribute and index access, and `min`, `max`, `abs`, `round`, `int`, `float`, `str`, `len`, `bool`, `sum`, `clamp`, `floor`, `ceil`, `fmt`, `default`, `pct`. Give every key a starting value in `Stats`.

## Menus and input

```html
<div class="screen"><div class="card">
  <button id="resume" data-on-click="resume">Resume</button>
  <input type="range" min="0.2" max="3" step="0.1" data-bind="sensitivity">
  <input type="checkbox" data-bind="invert_y">
  <button data-each="item in shop" data-on-click="buy">{{item.name}}</button>
</div></div>
```

```python
self.menu = self.canvas.load_html("assets/ui/menu.html", stats=self.stats,
                                  modal=True, layer=10, visible=False)
self.menu.bind_handlers({"resume": self.resume, "buy": self.buy})
self.menu.on("#resume", "click", lambda: print("also works"))

def buy(self, e):
    print(e.data["name"])      # the row's item inside data-each

def pause(self):
    Time.scale = 0
    actions.enable("menu")     # "back" and "confirm" from the preset
    Input.set_cursor(visible=True, locked=False)
    self.menu.show()
```

Undo those steps to resume. Callbacks take an event or nothing. Events: `click`, `change`, `input`, `mousedown`, `mouseup`, `mouseenter`, `mouseleave`, `transitionend`, `animationend`.

- Only buttons, inputs, links, elements with handlers and `pointer-events: auto` take the mouse. A plain HUD never blocks firing.
- A visible `modal=True` document swallows clicks and silences gameplay actions.
- The UI ignores the mouse while the cursor is locked, unless created with `interactive_when_locked=True`.

## Direct access

```python
el = self.hud["#hud"]          # raises with suggestions; query() returns None
el.text = "Hello"
el.add_class("low")
el.style.opacity = 0.5
el.hide()
self.hud.close()
```

## CSS

Supported: common selectors and `:hover`, `:active`, `:checked`, `:disabled`, `:nth-child()`; flexbox and `gap`; `position` and `inset`; borders, `border-radius`, shadows, gradients, `opacity`, `transform`; `var()`, simple `calc()` and media queries. Units are `px`, `%`, `em`, `rem`, `vw`, `vh`. Boxes are border-box by default.

```css
.center { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); }
.screen { position: absolute; inset: 0; display: flex; justify-content: center; align-items: center; }
button { transition: background-color 0.15s ease-out; }
.card { animation: fade 0.2s ease-out; }
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
```

Animate `opacity` and `transform` for the lowest cost. Animations keep running while `Time.scale = 0`. `<img src="engine:crosshairs/kenney_cross.png">` loads a bundled image.

Not supported: JavaScript, grid, floats, scrolling, text inputs, pseudo-elements. Unsupported CSS logs a warning and is skipped.

## Testing UI

Every `Stats` value appears under `stats` in a test report. Use `{"frame": 30, "click_ui": "#resume"}` in a script, or in Python:

```python
game.tap("escape")
game.step(10)
game.click_ui("#resume")
assert game.find_ui("#score").text == "0"
```
