## Core concepts

- `Window2D(width, height, title)` owns the window and loop. `window.show_scene(scene)` then `window.run(fps=60)`.
- `Scene2D` holds objects and a `camera`. `create_rect`, `create_circle` and `create_sprite` from `engine.d2` return a `GameObject`.
- `GameObject` has a `transform`; positions are `(x, y, 0)`. Add behavior with `obj.add_component(MyScript())`.
- `Script` and `Time` import from `engine.component`, input from `engine.input`, events from `engine.events`.

## Lifecycle

`Scene.setup()` runs once when the scene is first shown. Each frame: input events and actions, `Scene.on_update()`, fixed steps (`Script.fixed_update()` and physics), `Script.update()`, `Script.late_update()`, queued spawns and events, `Scene.on_late_update()`, render and `on_draw()`. Hooks take no `dt`; read `Time.delta_time`.

## Recipes

```python
from engine.component import Script, Time
from engine.d2 import Scene2D, Window2D, create_rect
from engine.input import actions

class Mover(Script):
    def update(self):
        x, y = actions.vector("move")
        self.transform.x += x * 5 * Time.delta_time
        self.transform.y += y * 5 * Time.delta_time

class Game(Scene2D):
    def setup(self):
        super().setup()
        actions.use_preset("topdown")
        self.player = self.add_object(create_rect(1.0, 1.0, color=(0.2, 0.8, 0.9)))
        self.player.add_component(Mover())
        self.events.on("scored", lambda e: print(e.points))

if __name__ == "__main__":
    window = Window2D(1280, 720, "Game")
    window.show_scene(Game())
    window.run(fps=60)
```

For UI, `self.canvas.add_html("<div>{{score}}</div>", stats=stats)` with `Stats` from `engine.ui.html`.

## Pitfalls

- Subclass `Script`, not `Component`, and call `super().__init__()` in custom constructors.
- Created objects are not in the scene until `add_object`. During updates use `scene.instantiate` and `scene.destroy`.
- Digit keys are `Keys.KEY_1`. `actions.disable()` takes a context; use `actions["x"].enabled = False` for one action.
- Overriding a scene input hook stops scripts receiving it unless you call `super()`.
- Use `Time.delta_time` instead of wall-clock time so test runs are repeatable.
