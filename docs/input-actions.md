# Input actions

Input actions let game code ask for `"jump"` or `"fire"` instead of a specific key. One action can be bound to several keys, mouse buttons and gamepad controls, and players can rebind them at runtime.

A complete example is in [`examples/example_input_events.py`](../examples/example_input_events.py).

- [Quick start](#quick-start)
- [Reading actions](#reading-actions)
- [Presets](#presets)
- [Changing or disabling preset actions](#changing-or-disabling-preset-actions)
- [Defining actions](#defining-actions)
- [Binding syntax](#binding-syntax)
- [JSON files](#json-files)
- [Contexts](#contexts)
- [Rebinding and saving](#rebinding-and-saving)
- [Driving characters and weapons](#driving-characters-and-weapons)
- [Custom processing, simulation and local multiplayer](#custom-processing-simulation-and-local-multiplayer)

## Quick start

```python
from engine.input import actions
from engine.d3.weapon import create_shooter

actions.use_preset("fps")
player = create_shooter(use_actions=True)   # moves, looks and shoots from the actions
```

`actions` is the global `InputMap`. The game window updates it once per frame, before `Scene.on_update()`. Without a window, call `actions.update(dt)` yourself.

## Reading actions

```python
from engine.input import actions

actions.use_preset("fps")

held = actions.pressed("fire")              # True while held
started = actions.just_pressed("jump")      # True on the frame it went down
ended = actions.just_released("jump")       # True on the frame it went up
trigger = actions.value("fire")             # 0.0 to 1.0, analog on a gamepad trigger
x, y = actions.vector("move")               # x is right, y is forward (or up)
```

`value()` returns a float for button and axis actions and an `(x, y)` tuple for vector actions. `vector()` always returns a tuple.

Querying an unknown name raises `KeyError`. Use `"dash" in actions` or `actions.find("dash")` to check first, or set `actions.strict = False` to get neutral values instead.

### Callbacks

```python
from engine.input import actions

actions.use_preset("fps")

def open_door():
    print("door opened")

handle = actions.on("interact", open_door)
actions.on("scoreboard", lambda: print("scoreboard closed"), "released")

@actions.on("reload")
def on_reload(action):
    print(action.name, "from", action.device)

handle.unsubscribe()        # or actions.off("interact", open_door)
```

| Phase | When it runs |
|-------|--------------|
| `pressed` (default) | The frame the action starts |
| `released` | The frame the action ends |
| `held` | Every frame the action is active |
| `changed` | Every frame the value changes |

A callback may take the `Action` or no argument. Callbacks that are methods of a component, object or scene are removed together with their owner. For lambdas, pass `owner=self`.

## Presets

`actions.use_preset(name)` replaces every action in the map with a preset.

### `fps`

| Action | Type | Keyboard and mouse | Gamepad |
|--------|------|--------------------|---------|
| `move` | vector | WASD, arrow keys | left stick |
| `look` | vector | mouse motion | right stick |
| `jump` | button | Space | A |
| `sprint` | button | Left Shift | left stick click |
| `crouch` | button | C, Left Ctrl | B |
| `interact` | button | E | X |
| `fire` | button | left mouse | right trigger |
| `aim` | button | right mouse | left trigger |
| `reload` | button | R | RB |
| `next_weapon` | button | wheel down | Y |
| `prev_weapon` | button | wheel up | D-pad left |
| `weapon_1` … `weapon_5` | button | 1 … 5 | |
| `scoreboard` | button | Tab | Back |
| `pause` | button | Esc, P | Start |

`aim`, `scoreboard` and `pause` are provided for your own code. The built-in components don't use them.

`look` is in radians: 0.003 per mouse pixel and 3.2 per second at full stick tilt. Positive x turns right and positive y looks up.

### `generic` and `topdown`

| Action | Type | Keyboard and mouse | Gamepad |
|--------|------|--------------------|---------|
| `move` | vector | WASD, arrow keys | left stick, D-pad |
| `look` (`generic` only) | vector | mouse motion | right stick |
| `aim_direction` (`topdown` only) | vector | IJKL | right stick |
| `jump` | button | Space | A |
| `primary` | button | left mouse | right trigger |
| `secondary` | button | right mouse | left trigger |
| `interact` | button | E | X |
| `sprint` | button | Left Shift | left stick click |
| `zoom` | axis | wheel | LB / RB |
| `pause` | button | Esc | Start |

### Menu context (every preset)

| Action | Type | Keyboard | Gamepad |
|--------|------|----------|---------|
| `navigate` | vector | arrow keys, WASD | D-pad, left stick |
| `confirm` | button | Enter, Space | A |
| `back` | button | Esc, Backspace | B, Start |

The `menu` context starts disabled. See [Contexts](#contexts).

## Changing or disabling preset actions

Load the preset first, then adjust it.

```python
from engine.input import actions

actions.use_preset("fps")

actions["crouch"].enabled = False        # switch one action off, keeping its bindings
actions["crouch"].enabled = True         # and back on

actions.unbind("aim")                    # remove all of its bindings
actions.unbind("jump", 1)                # remove only the second binding (gamepad A)

actions.rebind("interact", "f")          # replace the keyboard binding
actions.bind("interact", "enter")        # add another binding
actions.add("dash", ["q", "pad:lb"])     # add a new action
actions.context("gameplay").remove("scoreboard")   # delete an action entirely
```

| You want to | Use | Querying it afterwards |
|-------------|-----|------------------------|
| Pause one action for a while | `actions["crouch"].enabled = False` | Works, returns neutral values |
| Leave it unbound | `actions.unbind("crouch")` | Works, returns neutral values |
| Delete it | `actions.context("gameplay").remove("crouch")` or `null` in JSON | Raises `KeyError` |

The built-in components skip missing actions, so deleting one is safe for them.

> `actions.disable()` and `actions.enable()` take a **context** name such as `"gameplay"` or `"menu"`. `actions.disable("crouch")` does not turn off crouching; it creates an empty context named `crouch`.

The same changes in a JSON file, for example `input.json`:

```json
{
  "preset": "fps",
  "actions": {
    "crouch": null,
    "jump": ["j", "pad:a"],
    "look": {"sensitivity": 1.5, "invert_y": true},
    "dash": {"type": "button", "label": "Dash", "bindings": ["q", "pad:lb"]}
  }
}
```

`null` removes an action. A list replaces all bindings of that action. An object without `bindings` changes only the options it names. A new name adds an action. Load the file with `actions.load("input.json")` instead of calling `use_preset()`.

To change controls for a single character only, see [Driving characters and weapons](#driving-characters-and-weapons).

## Defining actions

```python
from engine.input import actions

actions.add("dash", ["q", "pad:lb"])
actions.add("lean", {"negative": "z", "positive": "x"})
actions.add("steer", ["wasd", "pad:left_stick"])
actions.add("throttle", "pad:rt", type="axis")
actions.add("camera", [{"input": "pad:right_stick", "scale": 2.0, "per_second": True}],
            clamp=False, invert_y=True)
```

The type is `button`, `axis` or `vector`. When omitted it is guessed from the bindings.

| Option | Default | Meaning |
|--------|---------|---------|
| `sensitivity` | 1.0 | Multiplier for axis and vector values; a `[x, y]` pair is allowed |
| `deadzone` | 0.15 | Gamepad stick and trigger deadzone |
| `invert`, `invert_x`, `invert_y` | false | Flip the value |
| `threshold` | 0.5 | How far an analog control must move to press a button action |
| `clamp` | true | Limit a vector's length to 1 |
| `label` | from the name | Display name in `action.label` |
| `rebindable` | true | A flag for your own menu to check |
| `context` | `"gameplay"` | Context to add the action to (`actions.add()` only) |

## Binding syntax

Names are case-insensitive.

| Device | Examples |
|--------|----------|
| Keyboard | `a`–`z`, `0`–`9`, `f1`–`f12`, `space`, `enter`, `escape` (`esc`), `tab`, `backspace`, `delete`, `up` `down` `left` `right`, `lshift` (`shift`), `lctrl` (`ctrl`), `lalt` (`alt`) and their `r…` versions, `home`, `end`, `pageup`, `pagedown`, `insert`, `comma`, `period`, `minus`, `equals`. Any other pygame key works as `key:<code>` |
| Mouse | `mouse:left` (`lmb`), `mouse:right` (`rmb`), `mouse:middle` (`mmb`), `mouse:x1`, `mouse:x2` |
| Mouse motion | `mouse:delta` (vector), `mouse:x`, `mouse:y`, in pixels |
| Wheel | `wheel:up`, `wheel:down` (buttons), `wheel` (axis) |
| Gamepad buttons | `pad:a` `pad:b` `pad:x` `pad:y`, `pad:lb` `pad:rb`, `pad:ls` `pad:rs`, `pad:start` `pad:back` `pad:guide`, `pad:dpad_up` and so on |
| Gamepad axes | `pad:left_stick`, `pad:right_stick`, `pad:lt`, `pad:rt`, `pad:left_x`, `pad:left_y`, `pad:right_x`, `pad:right_y`. Add `+` or `-` for one direction, as in `pad:left_x-` |
| Ready-made composites | `wasd`, `arrows`, `ijkl`, `pad:dpad` |

PlayStation names (`pad:cross`, `pad:l1`, `pad:r2`) are accepted too.

A binding can also be an object:

```json
[
  {"up": "w", "down": "s", "left": "a", "right": "d"},
  {"negative": "q", "positive": "e"},
  {"input": "mouse:delta", "scale": 0.003, "invert_y": true},
  {"input": "pad:right_stick", "scale": [3.0, 2.0], "per_second": true, "deadzone": 0.2, "curve": 1.6}
]
```

| Binding option | Meaning |
|----------------|---------|
| `scale` | Multiplier, or an `[x, y]` pair |
| `deadzone` | Overrides the action's deadzone |
| `invert`, `invert_x`, `invert_y` | Flip this binding |
| `per_second` | Multiply by frame time, so a stick gives a frame-rate independent speed |
| `curve` | Exponent applied to the value; above 1 gives finer control near the center |

Key combinations such as Ctrl+S aren't supported.

## JSON files

A file either extends a preset, as shown [above](#changing-or-disabling-preset-actions), or describes everything itself:

```json
{
  "pyengine_input": 1,
  "default_context": "gameplay",
  "contexts": {
    "gameplay": {
      "priority": 0,
      "actions": {
        "move": {"type": "vector", "bindings": ["wasd", "pad:left_stick"]},
        "fire": ["mouse:left", "pad:rt"]
      }
    },
    "inventory": {
      "priority": 50,
      "enabled": false,
      "block": "all",
      "actions": {"close": ["i", "escape"]}
    }
  }
}
```

A top-level `"actions"` object goes into the default context. `actions.load(path, merge=True)` adds to the current map instead of replacing it. `actions.load_dict({...})` takes the same structure from code, and `actions.save(path)` writes the full map.

Relative paths are looked up in the working directory, the window's project root, the assets folder and the folder of the main script.

**Automatic loading.** When a component enables actions and the map is still empty, the engine loads `input.json`, `input_actions.json` or `bindings.json` from those places, or falls back to the `fps` preset. The file needs a `"preset"`, `"contexts"` or `"pyengine_input"` key to be recognized.

**Builds.** `pyengine build` bundles these files, plus `input_bindings.json`, `controls.json`, `keybinds.json`, `*.input.json`, `*.bindings.json`, `*_input.json`, `*_bindings.json` and any JSON file containing `"pyengine_input"`. Set `include_input_files = false` in the build config to turn this off.

## Contexts

A context is a group of actions that is switched on or off together. Higher priority comes first.

```python
from engine.input import actions

actions.use_preset("fps")

actions.enable("menu")       # blocks gameplay
actions.disable("menu")      # gameplay is back

vehicle = actions.context("vehicle", priority=10, enabled=False, block="shared")
vehicle.add("exit", "e")     # takes E away from "interact" while driving
vehicle.add("horn", "h")

actions.push("vehicle")
actions.pop()
print(actions.is_active("gameplay"))
```

| `block` | Effect on lower-priority contexts |
|---------|-----------------------------------|
| `"none"` | Nothing |
| `"shared"` | They don't receive controls this context binds |
| `"all"` (or `true`) | They are fully silenced |

`actions.switch("name")` enables one context and disables all others. A button already held when its context becomes active is ignored until it is released, so confirming a menu doesn't also jump.

If two contexts share an action name, the active one with the highest priority answers. Use `"menu/back"` to pick one explicitly.

While a modal HTML document is open, actions in contexts with `respect_ui` are silent. `respect_ui` defaults to true, except for contexts with `block="all"`. In editor play mode, Esc releases the editor cursor, so bind a second key such as `p` for pausing.

## Rebinding and saving

```python
from engine.input import actions

actions.use_preset("fps")

def rebound(result):
    if result.cancelled:
        print("cancelled")
    elif result.applied:
        print("now bound to", result.control)
        for c in result.conflicts:
            print("was also used by", c.action)

actions.listen_rebind("jump", rebound, on_conflict="swap", timeout=5)
actions.tap("r")       # stands in for the player pressing R
actions.update()       # the window does this every frame
```

`listen_rebind` waits for the next key, mouse button, wheel step or gamepad input. Esc cancels (`cancel=`), and other actions stay silent meanwhile. Limit devices with `devices=["kbm"]` or `devices=["gamepad"]`. `actions.listen(callback)` only reports the control name. Mouse clicks and wheel steps over a modal HTML menu are captured too, so start listening from the click handler.

Without `index`, rebinding replaces the first binding of the same device group (keyboard and mouse, or gamepad). For composites pass `part=`, as in `actions.rebind("move", "i", part="up")`.

| `on_conflict` | Result |
|---------------|--------|
| `"allow"` (default) | Both actions keep the control |
| `"reject"` | Nothing changes and `result.applied` is false |
| `"swap"` | The other action gets this action's old control |
| `"unbind"` | The other action loses the control |

Conflicts are checked within one context. `actions.conflicts("r", "jump")` and `actions.all_conflicts()` report them without changing anything.

```python
import os
from engine.input import actions

actions.use_preset("fps")
if os.path.exists("user_bindings.json"):
    actions.load("user_bindings.json")

actions.rebind("jump", "j")
actions.save("user_bindings.json", overrides_only=True)   # only the changed bindings
print("Press", actions.display("jump"), "to jump")
actions.reset_bindings()                                  # or reset_bindings("jump")
```

An overrides file stores bindings only. Save settings such as sensitivity with your other game settings, or use a full `actions.save(path)`. For a shipped game, write player bindings to a per-user folder.

`actions.display(name)` returns a short label for the device used last. `actions.on_change.append(fn)` calls `fn(actions)` whenever bindings change.

## Driving characters and weapons

`CharacterController3D` and `Shooter` read actions only when asked, so code that calls `set_move_input()` or `fire()` directly is unaffected.

```python
from engine.input import actions
from engine.d3.physics.character import CharacterController3D
from engine.d3.weapon import Shooter, create_shooter

actions.use_preset("fps")
player = create_shooter()
controller = player.get_component(CharacterController3D)
shooter = player.get_component(Shooter)

controller.enable_actions()
shooter.enable_actions()
controller.look_sensitivity = 0.8
```

`create_shooter(use_actions=True)` and the **use actions** checkbox in the inspector do the same. `disable_actions()` hands control back to your code.

- `CharacterController3D` reads `move`, `look`, `sprint`, `crouch`, `jump` and `interact`.
- `Shooter` reads `fire` (or `primary`), `reload`, `next_weapon`, `prev_weapon` and `weapon_1` to `weapon_9`. It ignores input while its `Health` is dead.

### Per-component mapping

`mapping` renames the actions one component reads. Map an action to a name that doesn't exist to switch it off for that component only.

```python
from engine.input import actions
from engine.d3.physics.character import CharacterController3D
from engine.d3.weapon import Shooter, create_shooter

actions.use_preset("fps")
actions.add("trigger", "f")
player = create_shooter()

player.get_component(Shooter).enable_actions(mapping={"fire": "trigger"})
player.get_component(CharacterController3D).enable_actions(mapping={"crouch": "none"})
```

Mappings live only at runtime, so set them again in a script's `start()` when loading from a scene file. `Shooter` falls back to `primary` when its `fire` action is missing, so map `"primary"` too if your map has one.

### Overriding `apply_actions`

Subclass the component and override `apply_actions(actions)`, which runs once per frame.

```python
from engine.input import actions
from engine.d3.physics.character import CharacterController3D, create_character
from engine.d3.weapon import Shooter, Weapon


class HeavyController(CharacterController3D):
    def apply_actions(self, actions):
        super().apply_actions(actions)
        x, y = actions.vector("move")
        self.set_move_input(x * 0.5, y * 0.5, sprint=False)


class TapShooter(Shooter):
    """One shot per click, even with an automatic weapon."""
    def apply_actions(self, actions):
        if actions.just_pressed("fire"):
            return self.fire()
        self.release()


actions.use_preset("fps")
# Swap the stock controller for ours, keeping the collider and rigidbody
player = create_character()
player.remove_component(player.get_component(CharacterController3D))
player.add_component(HeavyController()).enable_actions()

player.add_component(Weapon.rifle())
player.add_component(TapShooter()).enable_actions()
```

## Custom processing, simulation and local multiplayer

```python
from engine.input import InputMap, actions

actions.use_preset("fps")

actions["move"].processor = lambda v, action: (v[0] * 0.5, v[1] * 0.5)  # reshape every value
actions.override("move", (0.0, 1.0))    # force a value, e.g. for a cutscene
actions.override("move", None)          # give control back

actions.simulate("w")                   # hold W from the next update
actions.update(1 / 60)
print(actions.vector("move"))           # (0.0, 0.5)
actions.simulate("w", 0)
actions.tap("space")                    # press for one frame

player_two = InputMap("fps", gamepad=1, keyboard_mouse=False)
player_two.dispose()                    # when no longer needed
```

Pass a second map to `enable_actions(player_two)`. `actions.reader = fn` can replace how any single control is read. `fn` receives a control (use `control.name`) and returns a value, or `None` to keep the normal reading. `engine.input.presets.register_preset(name, data)` adds your own preset.

Connected gamepads are in `engine.input.gamepads.pads`, and `pad.rumble(0.5, 0.5, 0.2)` works where the device supports it.
