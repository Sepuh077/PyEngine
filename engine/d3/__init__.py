"""
PyEngine - A simple, GPU-accelerated 3D engine for Python.

Similar to arcade's API, but for 3D graphics.

Example:
    from engine.d3 import Window3D, Object3D
    
    class MyGame(Window3D):
        def setup(self):
            self.player = self.load_object("player.obj")
            self.player.position = (0, 0, 0)
        
        def on_update(self):
            self.player.rotation_y += Time.delta_time
        
        def on_key_press(self, key, modifiers):
            if key == Keys.ESCAPE:
                self.close()
    
    MyGame(800, 600, "My Game").run()
"""

from engine.version import __version__
from engine.d3.window import Window3D
from engine.d3.scene import Scene3D
from engine.scene import Scene, SceneManager
from engine.gameobject import GameObject, Prefab
from engine.component import Component, Script, WaitForSeconds, WaitEndOfFrame, Time, InspectorField, InspectorFieldType, Tag, serializable
from engine.transform import Transform
from engine.d3.object3d import Object3D, create_cube, create_sphere, create_plane
from engine.d3.skinned import SkinnedMesh3D, character_asset, load_shared_model
from engine.d3.camera import Camera3D, Viewport, ClearFlags, RenderLayer
from engine.d3.light import Light3D, DirectionalLight3D, PointLight3D
from engine.graphics.material import (
    Material,
    UnlitMaterial,
    LitMaterial,
    SpecularMaterial,
    EmissiveMaterial,
    TransparentMaterial,
    SkyboxMaterial,
    PBRMaterial,
    MATERIAL_FILE_EXT,
)
from engine.d3.particle import (  # particle system (3D)
    ParticleSystem,
    ParticleBurst,
    Particle3DLight,
    linear_size_over_lifetime,
    linear_color_over_lifetime,
    linear_velocity_over_lifetime,
    SphereShape,
    ConeShape,
    BoxShape,
)

# UI System
from engine.ui import (
    UILayer,
    UIElement,
    UIContainer,
    UIEvent,
    Label,
    Button,
    CheckBox,
    Slider,
    ProgressBar,
    Panel,
    UIManager,
)

# Arcade-style global 2D drawing (separate module)
from engine.drawing import (
    get_window,
    draw_text,
    draw_rectangle,
    draw_circle,
    draw_ellipse,
    draw_polygon,
    draw_line,
    draw_image,
)

# Resources
from engine.resources import Resources

# Audio
from engine.audio import AudioClip, AudioListener, AudioSource


def run_editor(path: str = "."):
    """Launch the PyEngine editor."""
    try:
        from engine.editor.window import EditorWindow
        import sys
        from PySide6.QtWidgets import QApplication

        app = QApplication(sys.argv)
        editor = EditorWindow(path)
        editor.show()
        sys.exit(app.exec())
    except ImportError:
        print("Editor requires PySide6. Install with: pip install PySide6")
        raise


# Lazy import Rigidbody3D to avoid circular dependency
def __getattr__(name):
    if name == "Rigidbody3D":
        from engine.d3.physics.rigidbody import Rigidbody3D
        return Rigidbody3D
    # Backward compat alias
    if name == "Rigidbody":
        from engine.d3.physics.rigidbody import Rigidbody3D
        return Rigidbody3D
    if name == "CharacterController3D":
        from engine.d3.physics.character import CharacterController3D
        return CharacterController3D
    if name == "create_character":
        from engine.d3.physics.character import create_character
        return create_character
    if name == "create_crate":
        from engine.d3.physics.character import create_crate
        return create_crate
    if name == "Interactable":
        from engine.d3.interactable import Interactable
        return Interactable
    if name == "Health":
        from engine.d3.health import Health
        return Health
    if name in ("Weapon", "Shooter", "Projectile", "FireMode", "FireResult",
                "hitscan", "apply_hit", "apply_explosion", "apply_spread",
                "create_shooter", "create_target", "spawn_projectile"):
        from engine.d3 import weapon as _w
        return getattr(_w, name)
    if name in ("Crosshair", "CrosshairStyle", "CrosshairSettings",
                "register_crosshair_style", "get_crosshair_style",
                "list_crosshair_styles", "crosshair_preset",
                "WEAPON_CROSSHAIR_PRESETS", "load_crosshair_sprite",
                "clear_crosshair_sprite_cache", "angle_to_pixels"):
        from engine.d3 import crosshair as _c
        return getattr(_c, name)
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import sys
    from engine.errors import attr_hint, missing_attr
    elsewhere = {n: "engine.d3.physics" for n in ("BoxCollider3D", "SphereCollider3D", "CapsuleCollider3D",
                                                   "Collider3D", "CollisionMode", "ColliderGroup")}
    elsewhere.update({n: "engine.input" for n in ("Input", "Keys", "MouseButtons", "actions", "InputMap")})
    elsewhere.update({n: "engine.types" for n in ("Vector3", "Vector2", "Color", "Quaternion")})
    elsewhere.update({n: "engine.ui.html" for n in ("Stats", "track_shooter", "HtmlDocument")})
    elsewhere.update({"events": "engine.events", "GameEvent": "engine.events", "Animator": "engine.animation",
                      "WaitForFrames": "engine.component"})
    aliases = {"Window": "Window3D", "Camera": "Camera3D", "CharacterController": "CharacterController3D",
               "DirectionalLight": "DirectionalLight3D", "PointLight": "PointLight3D", "Light": "Light3D",
               "Cube": "create_cube", "create_box": "create_cube", "Mesh": "Object3D", "MeshRenderer": "Object3D"}
    missing_attr(__name__, name, attr_hint(name, __all__, elsewhere, aliases), sys._getframe(1))


__all__ = [
    'Window3D',
    'Scene',
    'Scene3D',
    'SceneManager',
    'GameObject',
    'Prefab',
    'run_editor',
    'Component',
    'Script',
    'WaitForSeconds',
    'WaitEndOfFrame',
    'Time',
    'InspectorField',
    'InspectorFieldType',
    'Tag',
    'serializable',
    'Transform',
    'Rigidbody3D',
    'CharacterController3D',
    'create_character',
    'create_crate',
    'Interactable',
    'Health',
    'Weapon',
    'Shooter',
    'Crosshair',
    'CrosshairStyle',
    'CrosshairSettings',
    'register_crosshair_style',
    'get_crosshair_style',
    'list_crosshair_styles',
    'crosshair_preset',
    'WEAPON_CROSSHAIR_PRESETS',
    'load_crosshair_sprite',
    'clear_crosshair_sprite_cache',
    'angle_to_pixels',
    'Projectile',
    'FireMode',
    'FireResult',
    'hitscan',
    'apply_hit',
    'apply_explosion',
    'apply_spread',
    'create_shooter',
    'create_target',
    'spawn_projectile',
    'Object3D',
    'SkinnedMesh3D',
    'character_asset',
    'load_shared_model',
    'create_cube',
    'create_sphere',
    'create_plane',
    'Camera3D',
    'Viewport',
    'ClearFlags',
    'RenderLayer',
    'Light3D',
    'DirectionalLight3D',
    'PointLight3D',
    # Materials
    'Material',
    'UnlitMaterial',
    'LitMaterial',
    'SpecularMaterial',
    'EmissiveMaterial',
    'TransparentMaterial',
    'SkyboxMaterial',
    'PBRMaterial',
    'MATERIAL_FILE_EXT',
    'ParticleSystem',
    'ParticleBurst',
    'Particle3DLight',
    'linear_size_over_lifetime',
    'linear_color_over_lifetime',
    'linear_velocity_over_lifetime',
    'SphereShape',
    'ConeShape',
    'BoxShape',
    # UI System
    'UILayer',
    'UIElement',
    'UIContainer',
    'UIEvent',
    'Label',
    'Button',
    'CheckBox',
    'Slider',
    'ProgressBar',
    'Panel',
    'UIManager',
    # Global 2D drawing (Arcade-style)
    'get_window',
    'draw_text',
    'draw_rectangle',
    'draw_circle',
    'draw_ellipse',
    'draw_polygon',
    'draw_line',
    'draw_image',
    # Resources
    'Resources',
    # Audio
    'AudioClip',
    'AudioListener',
    'AudioSource',
]
