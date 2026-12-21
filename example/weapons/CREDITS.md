# Weapon 3D Models — Credits & Licenses

All weapon models in this folder are free to use for personal, educational, and commercial projects under **Creative Commons Zero (CC0 1.0 Universal / Public Domain)**.

## Kenney — Blaster Kit (v2.1)

- **Author:** Kenney (https://kenney.nl)
- **Source URL:** https://kenney.nl/assets/blaster-kit
- **License:** CC0 1.0 Universal (Public Domain Dedication) — https://creativecommons.org/publicdomain/zero/1.0/
- **License file:** `LICENSE-kenney-blaster-kit.txt` (original license included in this folder)
- **Attribution:** Not required by CC0, credited here out of appreciation.

### Included Models

| File | Role in `example_weapon_shooter.py` | Vertices | Bounding Box (X × Y × Z, meters) | Barrel Direction |
| --- | --- | ---: | --- | --- |
| `blaster-b.glb` | Pistol (Slot 1) | 632 | 0.155 × 0.310 × 0.420 | `-Z` |
| `blaster-d.glb` | Rifle (Slot 2) | 818 | 0.165 × 0.372 × 0.908 | `-Z` |
| `blaster-g.glb` | Shotgun (Slot 3) | 1,056 | 0.200 × 0.358 × 0.786 | `-Z` |
| `blaster-h.glb` | Rocket Launcher (Slot 4) | 516 | 0.165 × 0.275 × 0.648 | `-Z` |

### Notes
- Format: Binary glTF (`.glb`), loaded natively by PyEngine via `Scene3D.load_object()` / `Object3D` (`trimesh.load`).
- Orientation: Models are authored upright (+Y up) with barrels pointing along `-Z`, matching PyEngine's camera forward axis.
