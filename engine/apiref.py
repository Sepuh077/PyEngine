"""Generate the compact PyEngine API reference from the engine source.

    python -m engine.apiref            # rewrite the reference files
    python -m engine.apiref --check    # exit 1 when they are out of date

The source is read with ``ast`` and never imported, so the output is the same
with or without Cython and on every supported Python version.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ENGINE_DIR = Path(__file__).resolve().parent
PACKAGED = ENGINE_DIR / "templates" / "agents" / "API.md"

# (section, [(module path, import path shown, [names])])
SECTIONS: List[Tuple[str, List[Tuple[str, str, List[str]]]]] = [
    ("Window and scenes", [
        ("window_base", "engine.window_base", ["WindowBase"]),
        ("d3/window", "engine.d3", ["Window3D"]),
        ("splash", "engine.splash", ["SplashScreen"]),
        ("scene", "engine.d3", ["Scene", "SceneManager"]),
        ("d3/scene", "engine.d3", ["Scene3D"]),
    ]),
    ("Objects and components", [
        ("gameobject", "engine.d3", ["GameObject", "Prefab"]),
        ("component", "engine.d3", ["Component", "Script", "Time", "InspectorField",
                                    "WaitForSeconds", "WaitEndOfFrame"]),
        ("transform", "engine.d3", ["Transform"]),
    ]),
    ("Rendering", [
        ("d3/object3d", "engine.d3", ["create_cube", "create_sphere", "create_plane", "Object3D"]),
        ("d3/camera", "engine.d3", ["Camera3D"]),
        ("d3/light", "engine.d3", ["Light3D", "DirectionalLight3D", "PointLight3D"]),
        ("graphics/material", "engine.d3", ["Material", "UnlitMaterial", "LitMaterial",
                                            "EmissiveMaterial", "TransparentMaterial", "PBRMaterial"]),
        ("d3/particle", "engine.d3", ["ParticleSystem"]),
    ]),
    ("Physics", [
        ("d3/physics/rigidbody", "engine.d3.physics", ["Rigidbody3D"]),
        ("d3/physics/collider", "engine.d3.physics", ["Collider3D", "BoxCollider3D",
                                                      "SphereCollider3D", "CapsuleCollider3D"]),
        ("d3/physics/types", "engine.d3.physics", ["CollisionMode"]),
        ("d3/physics/raycast", "engine.d3.physics.raycast", ["RaycastHit"]),
    ]),
    ("Character and combat", [
        ("d3/physics/character", "engine.d3", ["create_character", "create_crate",
                                               "CharacterController3D"]),
        ("d3/weapon", "engine.d3", ["create_shooter", "create_target", "Shooter", "Weapon",
                                    "FireMode", "FireResult", "Projectile", "spawn_projectile",
                                    "hitscan", "apply_hit", "apply_explosion", "apply_spread"]),
        ("d3/health", "engine.d3", ["Health"]),
        ("d3/interactable", "engine.d3", ["Interactable"]),
        ("d3/crosshair", "engine.d3", ["Crosshair", "CrosshairSettings", "list_crosshair_styles",
                                       "crosshair_preset"]),
    ]),
    ("Input", [
        ("input/input", "engine.input", ["Input"]),
        ("input/actions", "engine.input", ["InputMap", "Action", "InputContext"]),
        ("input/presets", "engine.input.presets", ["register_preset"]),
    ]),
    ("Gameplay events", [
        ("events", "engine.events", ["GameEvent", "EventBus", "Event", "Subscription"]),
    ]),
    ("HTML UI", [
        ("ui/manager", "engine.ui", ["UIManager"]),
        ("ui/html/document", "engine.ui.html", ["HtmlDocument"]),
        ("ui/html/dom", "engine.ui.html", ["Element", "Event"]),
        ("ui/html/binding", "engine.ui.html", ["Stats", "register_format"]),
        ("ui/html/stats", "engine.ui.html", ["track_shooter", "ShooterStats"]),
    ]),
    ("Animation", [
        ("d3/skinned", "engine.d3", ["SkinnedMesh3D", "character_asset"]),
        ("animation/animator", "engine.animation", ["Animator", "AnimatorState", "SkeletalAnimator"]),
    ]),
    ("Assets and audio", [
        ("resources", "engine", ["Resources"]),
        ("audio", "engine.d3", ["AudioClip", "AudioSource", "AudioListener"]),
    ]),
    ("Testing", [
        ("testing", "engine.testing", ["run_game", "expose", "is_testing", "GameHarness"]),
    ]),
    ("Math", [
        ("types/vector3", "engine.types", ["Vector3"]),
        ("types/color", "engine.types", ["Color"]),
    ]),
]

# Members left out to keep the reference short.
SKIP = {
    "on_attach", "on_detach", "on_cursor_recapture", "on_cursor_release", "get_mesh_key",
    "get_normal_matrix", "bind_context", "gc_controller", "invalidate_component_caches",
    "invalidate_light_cache", "rebuild_updatables", "get_collider_bvh", "get_audio_listeners",
    "get_interactable_colliders_3d", "get_inspector_fields", "get_inspector_field_value",
    "set_inspector_field_value", "component_type", "scriptable_object_type",
    "serializable_type", "enum_type", "get_info", "is_done", "update_end_of_frame",
    "awake_components", "start_components", "set_bounds_data", "get_mesh_data",
    "get_world_sphere", "get_world_obb", "get_world_cylinder", "OnCollisionEnter",
    "OnCollisionExit", "OnCollisionStay", "get_inertia_inv_array",
    "get_world_inertia_inv_matrix", "extract_frustum_planes", "update_frustum_cache",
    "bind_animator_driver", "skinned_positions", "skinned_normals", "set_animator",
    "process_pygame_event", "html_event", "image_size", "add_updater", "remove_updater",
    "register_instance", "unregister_instance", "apply_field_to_instances",
    "get_prefab_for_path", "clear_registry", "SOLVER_ITERATIONS", "show_editor_overlays",
    "active_camera_override", "auto_load_scriptable_assets", "profiler_interval",
    "post_process_enabled", "bloom_enabled", "ssao_enabled", "fxaa_enabled", "exposure",
    "instancing_min", "instancing_auto", "instancing_auto_min_objects", "culling_auto",
    "culling_auto_min_objects", "clear_static_batches", "build_static_batches",
    "set_rotation_quaternion", "get_world_bounding_sphere", "base_max_angle",
    "draw_default", "zero", "path", "binding_label", "to_dict", "rotation_matrix",
    "get_shadow_casting_lights", "get_cameras_sorted", "get_all_directional_lights",
    "get_all_point_lights", "create_mirror_camera", "set_mirror", "set_full_screen",
    "get_view_matrix", "get_projection_matrix", "sphere_in_frustum", "update_from_gameobject",
    "get_loading_progress", "viewport_x", "viewport_y", "viewport_width", "viewport_height", "get_loaded_scene", "get_loading_error", "is_loading", "poll",
}
SKIP_IN = {
    "GameObject": {"update", "fixed_update", "late_update"},
    "Scene": {"draw_text", "draw_rectangle", "draw_circle", "draw_ellipse", "draw_polygon",
              "draw_line", "draw_image"},
    "Stats": {"version", "values", "items"},
    "HtmlDocument": {"flush", "image", "advance"},
    "Element": {"iter", "input_type"},
    "InputMap": {"from_file"},
    "WindowBase": {"project_root"},
    "Time": {"set"},
    "EventBus": {"parent", "owner", "name", "raise_errors", "history"},
    "Component": {"update"},
    "GameHarness": {"init_window", "run_window", "namespace", "raise_errors", "max_objects",
                    "max_events", "output_dir", "show", "ran", "target_name", "render_reason",
                    "frame_times", "closed", "dt", "size", "seed", "fps"},
}
# For these classes only the listed members are shown.
ONLY = {
    "ParticleSystem": {"play", "stop", "pause", "emit", "burst", "clear", "emission_rate",
                       "max_particles", "lifetime", "start_speed", "start_size", "start_color",
                       "shape", "is_playing", "destroy", "active_count", "position"},
    "Vector3": {"x", "y", "z", "length", "magnitude", "normalized", "normalize", "dot", "cross",
                "distance", "lerp", "to_tuple"},
    "Material": {"color", "save", "load"},
    "UIManager": {"load_html", "add_html", "remove_html", "add", "remove", "clear",
                  "html_captures_input"},
    "Animator": {"register_parameter", "register_state", "set_parameter", "get_parameter_value",
                 "current_state"},
    "AnimatorState": {"add_transition"},
    "Subscription": {"unsubscribe", "active"},
    "Event": {"name", "data", "cancelled", "get", "cancel", "stop", "type", "target", "element",
              "value", "x", "y", "button", "stop_propagation"},
    "Crosshair": {"configure", "show", "hide", "on_fire", "reset", "set_motion", "draw",
                  "set_hostile", "base_angle", "style", "angle", "visible", "enabled"},
}
# Classes whose __init__ attributes are mostly internal; EXTRA lists the useful ones.
NO_ATTRS = {"Crosshair", "SkinnedMesh3D", "Projectile", "Rigidbody3D", "Collider3D",
            "BoxCollider3D", "SphereCollider3D", "CapsuleCollider3D", "Object3D",
            "CharacterController3D", "Shooter", "HtmlDocument", "Element", "Stats",
            "ShooterStats", "InputMap", "InputContext", "Action", "AudioSource",
            "AudioListener", "AudioClip", "Camera3D", "Transform", "Prefab", "SceneManager",
            "SkeletalAnimator", "DirectionalLight3D", "PointLight3D", "Light3D", "WaitForSeconds",
            "InspectorField", "Scene3D", "Health", "Weapon", "Interactable"}
EXTRA = {
    "Rigidbody3D": ["mass", "drag", "angular_drag", "use_gravity", "is_static", "is_kinematic"],
        "Object3D": ["material"],
    "Camera3D": ["fov", "near", "far", "skybox"],
    "DirectionalLight3D": ["ambient", "cast_shadows"],
    "Light3D": ["color", "intensity"],
    "PointLight3D": ["range", "cast_shadows"],
    "HtmlDocument": ["stats", "modal", "layer"],
    "Element": ["id", "tag"],
    "Action": ["name", "type", "bindings", "enabled", "sensitivity", "deadzone", "invert_y", "label"],
    "InputMap": ["last_device", "revision"],
    "ShooterStats": ["stats", "kills"],
    "Crosshair": ["visible", "enabled"],
    "Weapon": ["ammo", "rng"],
    "Health": ["on_damaged", "on_died"],
    "Interactable": ["on_use"],
    "AudioSource": ["clip", "volume", "pitch", "loop", "mute"],
    "Event": ["name", "data", "cancelled"],
}
NOTES = {
    "splash": "Reach it as `window.splash`. `Window3D(splash=False)` turns it off and `splash=4` sets seconds. Projects set the same fields in `[tool.pyengine.splash]`.",
    "input/actions": "`actions` is the global `InputMap`.",
    "events": "`events` is the global `EventBus`. `scene.events` and `obj.events` are scoped buses.",
    "ui/manager": "`scene.canvas` is a `UIManager`.",
    "input/input": "Key constants are in `Keys` (`Keys.W`, `Keys.SPACE`, `Keys.KEY_1`) and `MouseButtons` (`LEFT`, `MIDDLE`, `RIGHT`).",
    "scene": "`Scene` also has the `draw_*` helpers of `WindowBase`.",
}
HOOKS = {"update", "fixed_update", "late_update", "start", "awake", "update_bounds"}
HOOK_OWNERS = {"Component", "Script", "WindowBase", "Collider3D"}


def _read(path: Path) -> str:
    """Text with LF line endings and no BOM, whatever the checkout uses."""
    return path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


class _Src:
    def __init__(self, path: Path):
        self.text = _read(path)
        self.lines = [ln.encode("utf-8") for ln in self.text.split("\n")]
        self.tree = ast.parse(self.text)
        self.defs: Dict[str, ast.AST] = {}
        for node in self.tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                self.defs.setdefault(node.name, node)

    def seg(self, node) -> str:
        """Source text of a node. Avoids ast.unparse, which varies by Python version."""
        a, b = node.lineno - 1, node.end_lineno - 1
        if a == b:
            raw = self.lines[a][node.col_offset:node.end_col_offset]
        else:
            parts = [self.lines[a][node.col_offset:]] + self.lines[a + 1:b] + [self.lines[b][:node.end_col_offset]]
            raw = b" ".join(p.strip() for p in parts)
        return re.sub(r"\s+", " ", raw.decode("utf-8")).strip()


def _summary(node) -> str:
    # Normalize by hand: docstring indentation differs between Python versions.
    doc = ast.get_docstring(node, clean=False) or ""
    lines = [ln.strip() for ln in doc.strip().splitlines()]
    first = lines[:lines.index("")] if "" in lines else lines
    text = " ".join(" ".join(first).split())
    text = re.sub(r":\w+:`~?([^`]+)`", r"`\1`", text).replace("``", "`")
    m = re.search(r"(?<=[a-z0-9)`*])\.( |$)", text)
    if m:
        text = text[:m.start() + 1]
    if len(text) > 140:
        text = text[:137].rsplit(" ", 1)[0] + "..."
    return text


def _short(v: str, n: int = 32) -> str:
    return v if len(v) <= n else "..."


def _sig(src: _Src, fn: ast.FunctionDef, drop_first: bool) -> str:
    a = fn.args
    pos = list(a.posonlyargs) + list(a.args)
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    out = []
    for i, (arg, d) in enumerate(zip(pos, defaults)):
        if not (i == 0 and drop_first) and not (fn.name == "__init__" and arg.arg.startswith("_")):
            out.append(arg.arg if d is None else f"{arg.arg}={_short(src.seg(d))}")
        if a.posonlyargs and i == len(a.posonlyargs) - 1:
            out.append("/")
    if a.vararg:
        out.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        out.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append(arg.arg if d is None else f"{arg.arg}={_short(src.seg(d))}")
    if a.kwarg:
        out.append("**" + a.kwarg.arg)
    if len(out) > 18:
        out = out[:14] + ["..."]
    return ", ".join(out)


def _deco(fn) -> List[str]:
    names = []
    for d in fn.decorator_list:
        if isinstance(d, ast.Name):
            names.append(d.id)
        elif isinstance(d, ast.Attribute):
            names.append(d.attr)
    return names


def _keep(cls: str, name: str) -> bool:
    if name.startswith("_"):
        return False
    if cls in ONLY:
        return name in ONLY[cls]
    return name not in SKIP and name not in SKIP_IN.get(cls, ()) and not name.startswith("editor_")


def _line(sig: str, doc: str) -> str:
    return f"- `{sig}`" + (f": {doc}" if doc else "")


def _self_attrs(fn) -> List[str]:
    found = []
    nodes = [n for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.AnnAssign))]
    for node in sorted(nodes, key=lambda n: (n.lineno, n.col_offset)):
        for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
            for e in (t.elts if isinstance(t, ast.Tuple) else [t]):
                if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "self":
                    if e.attr not in found:
                        found.append(e.attr)
    return found


def _class(src: _Src, cls: ast.ClassDef, module: str, path: str) -> List[str]:
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    bases = [src.seg(b) for b in cls.bases if not src.seg(b).startswith(("Generic", "_"))]
    out = [f"### {cls.name}" + (f"({_sig(src, init, True)})" if init is not None else ""), ""]
    meta = f"`from {module} import {cls.name}`" + (f", extends `{', '.join(bases)}`." if bases else ".")
    doc = _summary(cls)
    out += [meta + (" " + doc if doc else ""), ""]
    method_names = {m.name for m in cls.body if isinstance(m, ast.FunctionDef)}
    fields, props, consts, methods, aliases = [], [], [], [], []
    for n in cls.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            t = n.targets[0] if isinstance(n, ast.Assign) else n.target
            if not isinstance(t, ast.Name) or not _keep(cls.name, t.id):
                continue
            v = n.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "InspectorField":
                d = next((k.value for k in v.keywords if k.arg == "default"), None)
                if d is None and len(v.args) > 1:
                    d = v.args[1]
                fields.append(t.id + (f"={_short(src.seg(d), 20)}" if d is not None else ""))
            elif isinstance(v, ast.Name) and isinstance(n, ast.Assign) and v.id in method_names:
                aliases.append(f"{t.id} = {v.id}")
            elif t.id.isupper():
                if "SHADER" in t.id:
                    continue
                show = v is not None and cls.name in ("GameEvent", "FireMode")
                consts.append(t.id + (f"={_short(src.seg(v), 24)}" if show else ""))
            elif isinstance(n, ast.AnnAssign):
                simple = v is not None and not isinstance(v, (ast.Call, ast.Dict, ast.List))
                fields.append(t.id + (f"={_short(src.seg(v), 20)}" if simple else ""))
        elif isinstance(n, ast.FunctionDef) and _keep(cls.name, n.name):
            decos = _deco(n)
            if "setter" in decos or "overload" in decos or "deleter" in decos:
                continue
            if "property" in decos or "cached_property" in decos:
                props.append(n.name)
                continue
            if n.name in HOOKS and cls.name not in HOOK_OWNERS:
                continue
            prefix = next((d + " " for d in decos if d in ("classmethod", "staticmethod")), "")
            methods.append(_line(f"{prefix}{n.name}({_sig(src, n, 'staticmethod' not in decos)})", _summary(n)))
    known = {f.split("=")[0] for f in fields} | set(props)
    attrs = [] if init is None or cls.name in NO_ATTRS else _self_attrs(init)
    extra = [] if (cls.name == "Event" and path != "events") else EXTRA.get(cls.name, [])
    for a in attrs + extra:
        if _keep(cls.name, a) and a not in known:
            props.append(a)
            known.add(a)

    def row(label, items):
        if items:
            out.extend([f"{label}: " + ", ".join(f"`{i}`" for i in items), ""])

    row("Constants", consts)
    row("Fields", fields)
    row("Attributes", props)
    row("Aliases", aliases)
    if methods:
        out += methods + [""]
    return out


def generate() -> str:
    """Return the API reference as Markdown."""
    out = [
        "# PyEngine API reference", "",
        "Generated from the engine source by `python -m engine.apiref`. Do not edit by hand.", "",
        "Signatures omit type hints. Internal and rarely used members are left out; read the "
        "engine source for those. `Fields` are tunable values you can assign after construction.", "",
        "Sections: " + " | ".join(s for s, _ in SECTIONS), "",
    ]
    for section, mods in SECTIONS:
        out += [f"## {section}", ""]
        for path, module, names in mods:
            src = _Src(ENGINE_DIR / f"{path}.py")
            if path in NOTES:
                out += [NOTES[path], ""]
            funcs: List[str] = []
            for name in names + [None]:
                node = src.defs.get(name) if name else None
                if name and node is None:
                    raise LookupError(f"{name} not found in engine/{path}.py; update engine/apiref.py")
                if isinstance(node, ast.FunctionDef):
                    funcs.append(_line(f"{name}({_sig(src, node, False)})", _summary(node)))
                    continue
                if funcs:
                    out += [f"Functions in `{module}`:", ""] + funcs + [""]
                    funcs = []
                if node is not None:
                    out += _class(src, node, module, path)
    return "\n".join(out).rstrip() + "\n"


def targets() -> List[Path]:
    """Files the reference is written to."""
    files = [PACKAGED]
    docs = ENGINE_DIR.parent / "docs"
    if docs.is_dir() and (ENGINE_DIR.parent / "pyproject.toml").is_file():
        files.insert(0, docs / "api-reference.md")
    return files


def stale(text: Optional[str] = None) -> List[Path]:
    """Reference files that are missing or differ from the generated text."""
    text = generate() if text is None else text
    text = text.replace("\r\n", "\n").rstrip()
    return [p for p in targets() if not p.is_file() or _read(p).rstrip() != text]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m engine.apiref", description="Generate the PyEngine API reference")
    ap.add_argument("--check", action="store_true", help="fail if the reference is out of date")
    ap.add_argument("--stdout", action="store_true", help="print instead of writing files")
    args = ap.parse_args(argv)
    text = generate()
    if args.stdout:
        sys.stdout.buffer.write(text.encode("utf-8"))
        return 0
    if args.check:
        old = stale(text)
        for p in old:
            print(f"{p} is out of date. Run: python -m engine.apiref")
        return 1 if old else 0
    for p in targets():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
