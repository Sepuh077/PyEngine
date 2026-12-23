# {project_name}

A first-person shooter starter built with PyEngine.

## Getting Started

    pip install -r requirements.txt
    pyengine run
    pyengine editor

## Scene

The arena is stored in scenes/main.scene. main.py loads that file.
Open the project with pyengine editor to see the floor, walls, cover,
lights, camera, player, weapon viewmodels and targets, together with the
colliders and scripts attached to them.

## Scripts

| Script | Attached to | Purpose |
| --- | --- | --- |
| scripts/fps_player.py | Player | Movement, mouse look, shooting and HUD |
| scripts/fps_viewmodel.py | Weapon viewmodels | Keeps each weapon fixed to the camera |
| scripts/fps_target.py | Targets and enemies | Patrol, hostile behaviour and respawn |
| scripts/fps_bullet.py | Bullet streaks | Flies a visual bullet from the barrel |

## Controls

- **WASD** - Move
- **Mouse** - Look
- **LMB** - Fire
- **R** - Reload
- **1-5 / Mouse Wheel** - Switch weapon
- **Shift / C** - Sprint / Crouch
- **Space** - Jump
- **E** - Use
- **T** - Respawn targets
- **ESC** - Release mouse / exit

## Weapons

The weapon models in assets/weapons/ are from Kenney's Blaster Kit (CC0).
See assets/weapons/CREDITS.md.
