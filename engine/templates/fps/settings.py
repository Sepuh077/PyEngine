"""
{project_name} Settings

Configure your game settings here.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

GAME_TITLE = "{project_name}"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
FPS = 60

ASSETS_PATH = BASE_DIR / "assets"

# The built first-person arena is stored in this scene file.
INITIAL_SCENE = "scenes/main.scene"
