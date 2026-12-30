# Weapons and combat

Players, guns, health and enemies. Everything here imports from `engine.d3`. [Drone Arena](../examples/example_drone_arena.py) puts it together in one file.

## Quick start

```python
from engine.d3 import CharacterController3D, Scene3D, Shooter, create_shooter, create_target
from engine.input import Input, actions


class Range(Scene3D):
    def setup(self):
        super().setup()
        # ... add a floor with a collider first (see core-workflow.md)
        actions.use_preset("fps")
        self.player = self.add_object(create_shooter((0, 1, 0), health=100,
                                                     weapons=("rifle", "shotgun"), use_actions=True))
        self.ctrl = self.player.get_component(CharacterController3D)
        self.ctrl.attach_camera(self.camera)
        self.shooter = self.player.get_component(Shooter)
        Input.set_cursor(visible=False, locked=True)
        self.add_object(create_target((0, 1.5, -8), health=50))

    def on_draw(self):
        self.shooter.draw_hud(self.window)   # crosshair, hit marker, ammo, health
```

`create_shooter` builds a body with `CharacterController3D`, `Health` (team 1), the named weapons and a `Shooter`. The position is the body center, so spawn about 1 m above the floor. Without `use_actions=True` the player ignores input.

## Player movement

`CharacterController3D` fields include `walk_speed`, `sprint_speed`, `jump_speed`, `air_control`, `step_height`, `eye_height` and `look_sensitivity`. Only `walk_speed`, `height`, `radius` and `visible` can be passed to `create_shooter`; set the rest on the component.

```python
ctrl.set_look(yaw, pitch)        # radians; yaw 0 faces -Z, positive turns left
ctrl.set_move_input(x, z)        # manual control when not using actions
ctrl.jump()
ctrl.is_grounded, ctrl.eye_position(), ctrl.look_forward
```

## Weapons

| Preset | Mode | Trigger | Damage | Shots/s | Mag/reserve | Reload (s) | Spread (deg) |
|--------|------|---------|--------|---------|-------------|------------|--------------|
| `pistol` | hitscan | semi | 22 | 4.5 | 12/48 | 1.55 | 0.9 |
| `rifle` | hitscan | auto | 18 | 9 | 30/90 | 1.55 | 0.55 |
| `shotgun` | hitscan | semi | 12 x 8 | 1.15 | 6/24 | 2.1 | 4.5 |
| `sniper` | hitscan | semi | 95 | 1 | 5/15 | 1.6 | 0 |
| `rocket` | projectile | semi | 90 | 0.85 | 4/8 | 2.4 | 0.15 |

Make a custom gun from the closest preset and add it to the player:

```python
from engine.d3 import FireMode, Weapon, create_shooter

player = create_shooter((0, 1, 0), weapons=(), use_actions=True)
player.add_component(Weapon.rifle(display_name="SMG", damage=11, fire_rate=14,
                                  magazine_size=40, ammo=40, spread=1.5))
player.add_component(Weapon.rocket(display_name="Launcher", fire_mode=FireMode.PROJECTILE,
                                   projectile_gravity=True, projectile_speed=18, explosion_radius=4))
```

`Weapon("Name")` takes only a name. When you change `magazine_size`, set `ammo` too. Other fields: `automatic`, `reserve`, `reload_time`, `range`, `impulse`, `recoil_pitch`, `recoil_yaw`, `pellets`, `projectile_life`, `projectile_radius`, `muzzle`. A misspelled option logs a warning.

`Shooter` manages the weapons on its object: `weapons`, `current`, `fire(held=False)`, `release()`, `reload()`, `select(i)`, `cycle()`, `muzzle()`, `aim_health()`. `fire` returns a `FireResult` with `fired`, `hits`, `damage` and `projectile`. Firing an empty gun reloads it. `shooter.enable_actions(mapping={"fire": "primary"})` remaps actions.

## Health

```python
from engine.d3 import Health

hp = enemy.add_component(Health(max_health=80, team=2, destroy_on_death=True))
hp.apply_damage(25, source=player)   # returns the damage actually dealt
hp.heal(10)
hp.kill(source=player)
hp.revive()
hp.current, hp.normalized, hp.is_alive
```

- Same nonzero `team` means no damage, unless the target has `friendly_fire = True`. Team 0 hurts and is hurt by everyone.
- Hits in the top `head_frac` of the collider are multiplied by `head_multiplier`. Set it to 1 to turn headshots off.
- `invuln_time` gives brief immunity after a hit. It only counts down if something calls `hp.tick(dt)`; `Shooter` does this for its owner.
- `Health` must be on the same object as the collider that gets hit.

## Events

```python
self.events.on("hit", lambda e: print(e.target.name, e.point, e.damage))
self.events.on("damage", lambda e: print(e.amount, e.headshot, e.killed))
self.events.on("death", lambda e: print(e.killer, "killed", e.target))
self.events.intercept("damage", lambda e: setattr(e, "amount", e.amount * 0.5))
self.player.events.intercept("reload", lambda e: setattr(e, "duration", 0.5))
```

Also available: `fire`, `reload`, `reload_complete`, `weapon_switch`, `explosion`, `heal`, `revive`. `e.source` is usually the `Shooter` component; `e.killer` is its object. In an interceptor, change fields or call `e.cancel()`. See [gameplay events](gameplay-events.md).

## Enemies

`create_target(position, health=40, size=0.7, color=None, name="Target", dynamic=False, team=2)` makes a shootable cube tagged `"Enemy"` that disappears on death. Add a `Script` to make it act. For your own enemy, combine a mesh, a collider, a `Rigidbody3D` and `Health`.

To shoot back, fire a `Weapon` directly and tick it yourself:

```python
import numpy as np
from engine.d3 import Script, Time, Weapon


class Turret(Script):
    def start(self):
        self.gun = Weapon.rocket(damage=15, fire_rate=1, projectile_speed=12,
                                 explosion_radius=0, reserve=999)

    def update(self):
        self.gun.tick(Time.delta_time)
        origin = np.array(tuple(self.transform.position))
        target = np.array(tuple(self.scene.require_object("Player").transform.position))
        self.gun.fire(origin, target - origin, self.scene,
                      source=self.game_object, ignore=[self.game_object])
```

If you move a static body by setting its transform, call `collider.update_bounds()` so shots still find it. For melee or custom guns use `hitscan`, `apply_hit` and `apply_explosion`:

```python
from engine.d3 import apply_explosion, apply_hit, hitscan

hit = hitscan(origin, direction, scene, max_distance=2.5, ignore=[player])
apply_hit(hit, 30, impulse=5, direction=direction, source=player)
apply_explosion(center, 4.0, 80, scene, source=player, ignore=[player])
```

## Crosshair and HUD

```python
gun.set_crosshair(base_angle=1.0, style="dot", bloom_per_shot=0.8, color=(1, 0.9, 0.4))
self.shooter.crosshair.draw(self.window)    # in on_draw, when you use your own HUD
```

Styles include `cross`, `dot`, `plus`, `ring`, `brackets`, `sniper` and `target`; `list_crosshair_styles()` returns them all. `drive_spread=True` makes bullet spread follow the crosshair. For an HTML HUD see [HTML UI](html-ui.md).

## Interaction

`obj.add_component(Interactable(prompt="Heal", max_distance=3))` on an object with a collider lets the player press E. Listen with `obj.events.on("interact", fn)` and show `ctrl.prompt_text`. `create_crate(position)` makes a box that can be carried.

## Testing combat

```json
{"frames": 120,
 "steps": [{"frame": 20, "action": "fire", "hold": 40}, {"frame": 70, "action": "reload"}],
 "expect": {"events.fire": {">": 0}, "events.damage": {">": 0}, "events.reload": 1}}
```

`player.health`, `player.ammo`, `player.weapon` and `objects.<name>.health` are in every report. Put a target straight ahead of the spawn so a fixed script can hit it.
