"""Write AGENTS.md and an API reference into projects made by startproject."""
from __future__ import annotations

from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates" / "agents"
REPO = "https://github.com/Sepuh077/PyEngine/blob/main/docs/"

_LAYOUT = {
    "3D": """| Path | Contents |
|------|----------|
| `main.py` | Entry point and `MainScene`, built in code |
| `settings.py` | Window size, FPS, `INITIAL_SCENE`, `ASSETS_PATH` |
| `scripts/` | Put `Script` subclasses here (`from scripts.enemy import Enemy`) |
| `scenes/` | Scene classes or `.scene` files |
| `assets/` | Models, textures, sounds, HTML UI |
| `pyproject.toml` | Build settings, and the startup splash screen under `[tool.pyengine.splash]` (`enabled`, `duration`) |
| `build.py` | Builds an executable |""",
    "FPS": """| Path | Contents |
|------|----------|
| `main.py` | Loads `scenes/main.scene` and runs it |
| `settings.py` | Window size, FPS, `INITIAL_SCENE` |
| `scenes/main.scene` | The arena as JSON: objects, colliders and attached scripts. Edit it with `pyengine editor` |
| `scripts/fps_player.py` | `FpsPlayer`: movement, mouse look, shooting, HUD. It reads raw keys and mouse, not input actions |
| `scripts/fps_target.py` | `FpsTarget`: shootable targets |
| `scripts/fps_bullet.py` | `FpsBullet`: visible bullets |
| `scripts/fps_viewmodel.py` | `FpsViewmodel`: weapon model placement |
| `assets/weapons/` | Weapon models |
| `pyproject.toml` | Build settings, and the startup splash screen under `[tool.pyengine.splash]` (`enabled`, `duration`) |
| `build.py` | Builds an executable |

Add gameplay to this project as `Script` subclasses in `scripts/` and attach them in the editor or from `FpsPlayer.start()`. Components loaded from a scene file are built without constructor arguments, so keep `__init__` argument-free and use `InspectorField`. To build a level in code instead, the recipes below apply.""",
}
_LAYOUT["2D"] = _LAYOUT["3D"].replace("Models, textures, sounds, HTML UI", "Sprites, sounds, HTML UI")


def _read(name: str) -> str:
    return (TEMPLATE_DIR / name).read_text(encoding="utf-8").strip()


def render(project_name: str, kind: str = "3D") -> str:
    """AGENTS.md text for a generated project. kind is "3D", "2D" or "FPS"."""
    kind = kind if kind in _LAYOUT else "3D"
    label = {"3D": "3D", "2D": "2D", "FPS": "first-person shooter"}[kind]
    core = _read("core-2d.md" if kind == "2D" else "core-3d.md")
    api = ("The bundled reference covers mostly 3D; its core, input, events and UI sections apply here too. "
           "For 2D specifics read `engine/d2/` in the installed engine.") if kind == "2D" else ""
    parts = [
        f"# AGENTS.md for {project_name}",
        f"{project_name} is a {label} game built with PyEngine. This file tells coding agents how the project and engine work. Keep it up to date as the game grows.",
        "- API reference: [PYENGINE_API.md](PYENGINE_API.md)" + (f". {api}" if api else ""),
        f"- Guides: [core workflow]({REPO}core-workflow.md), [weapons and combat]({REPO}weapons-combat.md), "
        f"[HTML UI]({REPO}html-ui.md), [input actions]({REPO}input-actions.md), [gameplay events]({REPO}gameplay-events.md)",
        "- Engine source: `python -c \"import engine, os; print(os.path.dirname(engine.__file__))\"`",
        "",
        "Use the project's virtual environment when it exists: `.venv/bin/python` or `.venv\\Scripts\\python.exe` on Windows. "
        "`pyengine run` plays the game, `pyengine editor` opens the editor, `pyengine build` packages it.",
        "",
        "## Project layout",
        "",
        _LAYOUT[kind],
        "",
        core,
        "",
        _read("verify.md"),
    ]
    head = "\n\n".join(parts[:3]) + "\n" + "\n".join(parts[3:])
    return head + "\n"


def write(project_path: Path, project_name: str, kind: str = "3D") -> list:
    """Write the agent docs into a project. Returns the file names written."""
    project_path = Path(project_path)
    if not (TEMPLATE_DIR / "verify.md").is_file():
        return []
    (project_path / "AGENTS.md").write_text(render(project_name, kind), encoding="utf-8")
    written = ["AGENTS.md"]
    api = TEMPLATE_DIR / "API.md"
    if api.is_file():
        (project_path / "PYENGINE_API.md").write_bytes(api.read_bytes())
        written.append("PYENGINE_API.md")
    return written
