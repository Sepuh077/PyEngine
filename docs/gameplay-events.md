# Gameplay events

The event bus lets one part of a game announce what happened and any number of other parts react. A weapon doesn't need to know about the score, the kill feed or the sound system. Each of them just listens.

A complete example is in [`examples/example_input_events.py`](../examples/example_input_events.py).

- [How it works](#how-it-works)
- [Different reactions per enemy type](#different-reactions-per-enemy-type)
- [Scopes](#scopes)
- [Subscribing](#subscribing)
- [Changing or cancelling events](#changing-or-cancelling-events)
- [Custom and queued events](#custom-and-queued-events)
- [Built-in events](#built-in-events)
- [Cleanup](#cleanup)
- [Errors and debugging](#errors-and-debugging)

## How it works

1. Something happens, for example a `Health` component reaches zero.
2. The engine builds an `Event` named `"death"` with fields such as `target` and `killer`.
3. Every listener for `"death"` on that object, in its scene and on the global bus is called immediately, before `apply_damage()` returns.

```python
from engine.events import events, GameEvent
from engine.gameobject import GameObject
from engine.d3.health import Health


def on_death(e):
    print(e.target.name, "died")


sub = events.on(GameEvent.DEATH, on_death)   # GameEvent.DEATH is just "death"

enemy = GameObject("Grunt")
health = enemy.add_component(Health(max_health=50))
health.apply_damage(100)                     # prints "Grunt died"

sub.unsubscribe()
```

Read fields as `e.target` or `e["target"]`. Use `e.get("target")` when a field may be missing. `e.name` is the event name and `e.data` is the whole dictionary. A listener can take the event or no arguments.

## Different reactions per enemy type

`create_target()` tags every target `"Enemy"`, so give each kind its own tag. `GameObject.tag` holds a single string.

### One listener and a handler table

Best for central logic such as scoring.

```python
from engine.events import events
from engine.d3.health import Health
from engine.d3.weapon import create_shooter, create_target

player = create_shooter()
score = {"points": 0}


def on_grunt_killed(e):
    score["points"] += 100


def on_boss_killed(e):
    score["points"] += 1000
    print("The boss dropped a key")


KILL_HANDLERS = {"Grunt": on_grunt_killed, "Boss": on_boss_killed}


@events.on("death")
def on_death(e):
    if e.target is None or e.killer is not player:
        return                      # only count the player's kills
    handler = KILL_HANDLERS.get(e.target.tag)
    if handler is not None:
        handler(e)


boss = create_target(name="Warlord")
boss.tag = "Boss"
boss.get_component(Health).apply_damage(500, source=player)
print(score["points"])              # 1000
```

`e.source` is whatever caused the damage. For weapon fire that is the `Shooter` component. `e.killer` is the `GameObject` that owns it, which makes it the easier one to compare. Both are `None` when no source was given.

### A separate listener per type with `where`

```python
from engine.events import events
from engine.d3.health import Health
from engine.d3.weapon import create_shooter, create_target

player = create_shooter()


def killed_by_player(tag):
    return lambda e: e.killer is player and e.target is not None and e.target.tag == tag


events.on("death", lambda e: print("+100"), where=killed_by_player("Grunt"))
events.on("death", lambda e: print("Boss defeated"), where=killed_by_player("Boss"))

grunt = create_target()
grunt.tag = "Grunt"
grunt.get_component(Health).kill(source=player)
```

### Behavior on the enemy itself

Put what belongs to one enemy type, such as loot or an explosion, in that enemy's script. `local=True` hears only events about the script's own object.

```python
from engine.component import Script
from engine.d3.health import Health
from engine.d3.weapon import create_target


class Bomber(Script):
    def start(self):
        self.listen("death", self.explode, local=True)

    def explode(self, e):
        print(self.game_object.name, "explodes")


class Medic(Script):
    def start(self):
        self.listen("death", self.drop_medkit, local=True)

    def drop_medkit(self, e):
        print("medkit dropped")


bomber = create_target(name="Bomber")
bomber.add_component(Bomber()).start()      # the engine calls start() in a running game
medic = create_target(name="Medic")
medic.add_component(Medic()).start()

bomber.get_component(Health).kill()         # only "Bomber explodes"
```

These approaches combine well: each enemy script handles its own effects while one global listener keeps score.

## Scopes

| Bus | Hears |
|-----|-------|
| `game_object.events` | Events about that object |
| `scene.events` | Events from every object in the scene |
| `events` | Everything |

An event travels from the object to its scene and then to the global bus. It never travels down, so `events.emit()` doesn't reach object or scene listeners.

```python
from engine.events import events
from engine.scene import Scene
from engine.gameobject import GameObject
from engine.d3.health import Health

scene = Scene()
enemy = scene.add_object(GameObject("Enemy"))
enemy.add_component(Health())

enemy.events.on("damage", lambda e: print("object"))
scene.events.on("damage", lambda e: print("scene"))
events.on("damage", lambda e: print("global"))

enemy.get_component(Health).apply_damage(10)    # object, scene, global
```

Most built-in events start at `e.target`. `focus` starts at the character's object and `explosion` at its source, so a `local=True` listener on an item doesn't hear `focus`.

## Subscribing

```python
from engine.events import events

events.on("alarm", lambda e: print("alarm"))                    # same as subscribe()
events.once("alarm", lambda e: print("only the first time"))
events.on(["alarm", "all_clear"], lambda e: print(e.name))
events.on("*", lambda e: print("anything:", e.name))
events.on("alarm", lambda e: print("first"), priority=10)
events.on("alarm", lambda e: print("loud"), where=lambda e: e.level > 5)

events.emit("alarm", level=8)
```

- **Priority.** Higher numbers run first, across all scopes. The default is 0. On a tie the innermost scope goes first, then subscription order.
- **`where`.** The listener is skipped when the filter returns false. A `once` listener waits for the first event that passes.
- **Unsubscribing.** `sub.unsubscribe()`, `events.off("alarm", callback)` or `events.off("alarm")` for all. A subscription also works in a `with` block.

## Changing or cancelling events

Several actions have a `before_…` phase that runs first. Listeners there can edit fields or veto the action. `events.intercept("damage", fn)` is shorthand for `events.on("before_damage", fn)`.

```python
from engine.events import events
from engine.gameobject import GameObject
from engine.d3.health import Health

player = GameObject("Player")
health = player.add_component(Health(max_health=100))


@player.events.intercept("damage")
def armor(e):
    e.amount *= 0.5


health.apply_damage(40)
print(health.current)                                   # 80.0

shield = player.events.intercept("damage", lambda e: e.cancel(), priority=10, once=True)
health.apply_damage(40)                                 # blocked
print(health.current)                                   # 80.0
```

`e.cancel()` vetoes the action and skips the remaining listeners. `e.stop()` skips the remaining listeners but lets the action happen. Calling `cancel()` on a notification such as `damage` or `death` can't undo what already happened.

## Custom and queued events

Any string works as an event name, and keyword arguments become fields.

```python
from engine.events import events

events.on("door_opened", lambda e: print("opened", e.door))
events.emit("door_opened", door="north")

events.queue("door_opened", door="south")   # delivered later this frame
events.flush()                              # the window calls this; needed only without one

# Your own cancellable event
events.intercept("buy", lambda e: e.cancel() if e.price > 50 else None)
e = events.emit("before_buy", item="rifle", price=80)
if not e.cancelled:
    print("bought", e.item)
```

`queue()` (also called `post()`) is safe to call from other threads. Queued events are delivered once per frame, after script `late_update()` and deferred destruction, and before `Scene.on_late_update()`. Events queued during delivery wait for the next frame. Use it to break long chains of reactions or to report from a background thread.

Avoid the field names `name`, `data`, `bus`, `cancelled`, `stopped`, `get`, `cancel` and `stop`, which belong to `Event` itself. `e["name"]` still reaches such a field.

Inside a component:

```python
from engine.component import Script
from engine.gameobject import GameObject
from engine.events import events


class Alarm(Script):
    def start(self):
        self.listen("intruder", self.ring)

    def ring(self, e):
        self.emit_event("alarm", level=3)   # adds target= and source= automatically


guard = GameObject("Guard")
guard.add_component(Alarm()).start()
events.on("alarm", lambda e: print(e.target.name, "raised alarm", e.level))
events.emit("intruder")
```

`self.listen()` listens globally by default. `local=True` listens on the object's own bus. For fully separate systems, create an `EventBus()` of your own.

## Built-in events

`target` is the `GameObject` involved, or `None` for a component that isn't attached.

| Event | When | Fields |
|-------|------|--------|
| `damage` | After damage was applied | `target`, `health`, `amount`, `source`, `hit`, `headshot`, `killed`, `projectile` |
| `death` | Health reached zero or `kill()` was called | `target`, `health`, `source`, `killer`, `projectile` |
| `heal` | `heal()` restored health | `target`, `health`, `amount` |
| `revive` | `revive()` was called | `target`, `health` |
| `fire` | After a shot was fired | `target`, `weapon`, `source`, `result`, `origin`, `direction` |
| `reload` | A reload started | `target`, `weapon`, `duration` |
| `reload_complete` | A reload finished | `target`, `weapon`, `amount` |
| `weapon_switch` | `Shooter` changed weapon | `target`, `shooter`, `weapon`, `previous`, `index` |
| `hit` | A shot or projectile hit an object | `target`, `hit`, `point`, `normal`, `damage`, `source`, `health`, `projectile` |
| `explosion` | After splash damage (`damage` is the total dealt) | `center`, `radius`, `damage`, `source` |
| `interact` | An `Interactable` was used | `target`, `interactable`, `user` |
| `focus` | The character looks at another interactable | `target`, `interactable`, `previous`, `user` |
| `pickup` | The character picked something up | `target`, `interactable`, `user` |
| `drop` | The character let go | `target`, `user`, `thrown` |
| `jump` | The character jumped | `target`, `controller`, `speed` |
| `land` | The character landed after more than 0.1 s in the air | `target`, `controller`, `speed`, `air_time`, `point` |

- `damage.amount` is the health actually removed. `Health.kill()` emits `death` without `damage`.
- For a hitscan shot the order is `before_fire`, `before_damage`, `damage`, `death`, `hit`, `fire`.
- `hit` also fires for walls, where `health` is `None` and `damage` is 0. Each shotgun pellet is its own `hit`.
- `user` is the `CharacterController3D`. In `focus`, `previous` is the `Interactable` that lost focus, and `target` is `None` when nothing is focused anymore.
- `fire` and reload events use the object the `Weapon` component is attached to. `create_shooter()` attaches its weapons to the player.
- `land.speed` is the fastest downward speed during the fall.

### Cancellable events

| Event | Fields you can change | Other fields |
|-------|-----------------------|--------------|
| `before_damage` | `amount` (after the headshot multiplier), `headshot` | `target`, `health`, `source`, `hit`, `projectile` |
| `before_fire` | `origin`, `direction`, `spread` (`None` keeps the weapon's) | `target`, `weapon`, `source` |
| `before_reload` | `duration` | `target`, `weapon` |
| `before_weapon_switch` | `index` | `target`, `shooter`, `weapon`, `previous` |
| `before_jump` | `speed` | `target`, `controller` |
| `before_interact` | none | `target`, `interactable`, `user` |
| `before_pickup` | none | `target`, `interactable`, `user` |

Changing `headshot` in `before_damage` only changes the flag reported later; adjust `amount` yourself. A cancelled `before_fire` uses no ammo.

Existing callbacks such as `Health.on_damaged`, `on_died` and `Interactable.on_use` still run, just before the matching event. The engine skips building events nobody listens to. `track_shooter` listens at priority 100, so stats are already updated when default-priority listeners run.

## Cleanup

| Subscription made by | Removed when |
|----------------------|--------------|
| A method of a component, or `self.listen()` | The component is removed or its object is destroyed |
| A method of a `GameObject` | The object is destroyed or removed from the scene |
| Any listener on `game_object.events` | That object is destroyed |
| A method of a `Scene`, or any listener on `scene.events` | `scene.unload()` is called, or the window closes while that scene is active |

Lambdas and plain functions have no owner and stay until you unsubscribe. Tie them to an owner with `owner=`:

```python
from engine.events import events
from engine.scene import Scene
from engine.gameobject import GameObject

scene = Scene()
crate = scene.add_object(GameObject("Crate"))
events.on("explosion", lambda e: print("rattle"), owner=crate)

scene.remove_object(crate)   # scene.destroy(crate) does the same at the end of the frame
print(events.count("explosion"))   # 0
```

When the window switches to another scene, subscriptions owned by the old scene and its objects pause and resume if it is shown again. Unowned listeners on `scene.events` keep running. Call `scene.unload()` to drop them for good. `engine.events.reset()` clears every bus. Stopping editor play mode clears all subscriptions.

## Errors and debugging

By default an exception in a listener propagates to the code that emitted the event, and later listeners don't run. To log errors and carry on:

```python
from engine.events import events

events.raise_errors = False
history = events.record(100)     # keeps the last 100 events; record(0) turns it off
events.emit("ping")
print([e.name for e in history])
```

`record()` only sees built-in events that have at least one listener. Subscribe to `"*"` to capture them all.
