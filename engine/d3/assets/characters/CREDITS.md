# Skinned character models — credits and licenses

These models are bundled with PyEngine so the skeletal animation example and
tests can run offline. They are stored directly in git (not Git LFS).

| File | Model | Author | License | Clips |
| --- | --- | --- | --- | --- |
| `kenney_medium.glb` | Animated Characters Retro | Kenney | CC0 1.0 | Idle, Walk, Run, Jump, Shoot, Attack, Punch, Kick, Crouch, Death |
| `kaykit_knight.glb` | KayKit Adventurers Knight | Kay Lousberg | CC0 1.0 | Idle, Walking_A, Running_A, Jump_Full_Short, 2H_Ranged_Shoot, 2H_Ranged_Aiming, Hit_A, Death_A, Cheer, 1H_Melee_Attack_Chop, Unarmed_Idle, T-Pose |
| `Fox.glb` | Fox | PixelMannen (model); tomkranis (rig and animation); AsoboStudio and scurest (glTF conversion) | Model CC0 1.0; rigging, animation and glTF conversion CC BY 4.0 | Survey, Walk, Run |
| `CesiumMan.glb` | CesiumMan | Cesium | CC BY 4.0 | unnamed walk cycle (`clip_0`) |

## Kenney — Animated Characters Retro

- **Author:** Kenney (https://kenney.nl)
- **Source:** https://kenney.nl/assets/animated-characters-retro
- **License:** CC0 1.0 Universal (Public Domain Dedication) — https://creativecommons.org/publicdomain/zero/1.0/
- **License file:** `LICENSE-kenney-animated-characters-retro.txt`
- **Changes:** The medium character and its separate animation clips were combined into one GLB, with the skin texture embedded.
- **Attribution:** Not required by CC0.

## KayKit — Adventurers Knight

- **Author:** Kay Lousberg (www.kaylousberg.com)
- **Source:** https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0
- **License:** CC0 1.0 Universal (Public Domain Dedication) — https://creativecommons.org/publicdomain/zero/1.0/
- **License file:** `LICENSE-kaykit-adventurers.txt`
- **Changes:** Unused weapons, shields, cape and extra clips were removed from the original Knight model.
- **Attribution:** Not required by CC0. Credit Kay Lousberg, www.kaylousberg.com, if you like.

## Khronos — Fox

- **Authors:** PixelMannen (model); tomkranis (rigging and animation); AsoboStudio and scurest (glTF conversion)
- **Source:** https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox
- **License:** The model is CC0 1.0. The rigging, animation and glTF conversion are Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/
- **License file:** `LICENSE-fox.txt`
- **Changes:** None. `Fox.glb` is the original Khronos sample file.
- **Attribution required:** Credit tomkranis for the rigging and animation, and AsoboStudio and scurest for the glTF conversion.

## Khronos — CesiumMan

- **Author:** Cesium
- **Source:** https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan
- **License:** Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/
- **License file:** `LICENSE-cesium-man.txt`
- **Changes:** None. `CesiumMan.glb` is the original Khronos sample file.
- **Attribution required:** © 2017 Cesium. The Cesium logo on the model is a Cesium trademark and is not covered by the model license.

Load these with `engine.d3.skinned.character_asset("kenney_medium.glb")`.
