"""Rigidbody first-person character — walk, crouch, push, pick up.

    python examples/example_character.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.d3 import Scene3D, Window3D
from engine.d3.interactable import Interactable
from engine.d3.object3d import create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.physics.character import create_character, create_crate
from engine.input import Keys
from engine.types import Color


class CharacterScene(Scene3D):
    def setup(self):
        super().setup()

        floor = self.add_object(create_plane(40, 40, color=Color.DARK_GRAY))
        floor.transform.position = (0, 0, 0)
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D())

        ramp = self.add_object(create_cube(1.0, color=Color.GRAY))
        ramp.transform.position = (6, 0.6, 0)
        ramp.transform.scale_xyz = (6, 0.3, 3)
        ramp.transform.rotation = (0, 0, -18)
        ramp.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        ramp.add_component(BoxCollider3D())

        for i in range(6):
            step = self.add_object(create_cube(1.0, color=Color.ORANGE))
            step.transform.position = (-4 + i * 0.55, 0.12 + i * 0.22, 5)
            step.transform.scale_xyz = (0.7, 0.22, 2.2)
            step.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            step.add_component(BoxCollider3D())

        # Low tunnel — must crouch to pass
        roof = self.add_object(create_cube(1.0, color=Color.BROWN))
        roof.transform.position = (0, 1.25, -7)
        roof.transform.scale_xyz = (3.2, 0.2, 5.0)
        roof.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        roof.add_component(BoxCollider3D())

        self.add_object(create_crate(position=(-1.5, 0.4, 3), mass=8, size=0.55, color=Color.YELLOW, name="Light crate"))
        self.add_object(create_crate(position=(0.0, 0.45, 3), mass=25, size=0.7, color=Color.GOLD, name="Crate"))
        self.add_object(create_crate(position=(1.8, 0.55, 3), mass=160, size=0.95, color=Color.BROWN, name="Heavy crate"))
        self.add_object(create_crate(
            position=(3.4, 0.4, 1.2), mass=18, size=0.65, color=(0.25, 0.45, 0.2),
            name="Sticky crate", friction=1.0, contact_slow=0.12,
        ))

        # Tar patch — walking on it crawls
        tar = self.add_object(create_cube(1.0, color=(0.12, 0.18, 0.08)))
        tar.name = "Tar"
        tar.transform.position = (-2.5, 0.06, 4.2)
        tar.transform.scale_xyz = (3.2, 0.08, 3.2)
        tar.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        tar_col = BoxCollider3D()
        tar_col.static_friction = 1.0
        tar_col.dynamic_friction = 1.0
        tar_col.contact_slow = 0.12
        tar.add_component(tar_col)

        lamp = self.add_object(create_cube(1.0, color=Color.DARK_GRAY))
        lamp.name = "Lamp"
        lamp.transform.position = (-3, 0.6, 1)
        lamp.transform.scale_xyz = (0.4, 1.2, 0.4)
        lamp.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        lamp.add_component(BoxCollider3D())
        self._lamp_on = False

        def _toggle_lamp(interactable, _user):
            self._lamp_on = not self._lamp_on
            from engine.d3.object3d import Object3D
            mesh = lamp.get_component(Object3D)
            if mesh is not None:
                mesh.color = Color.GOLD if self._lamp_on else Color.DARK_GRAY
            interactable.prompt = "Turn off" if self._lamp_on else "Turn on"

        lamp.add_component(Interactable(prompt="Turn on", holdable=False, on_use=_toggle_lamp))

        if self.light is not None:
            self.light.cast_shadows = False

        self.player = self.add_object(create_character(position=(0, 1.2, 6), color=Color.CYAN))
        self.controller = self.player.get_component(CharacterController3D)
        self.controller.attach_camera(self.camera)
        # Face the crates / lamp in the middle of the floor
        self.controller.set_look(0.0, -0.12)

        import pygame
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        self._look_sens = 0.0035

    def on_update(self):
        c = self.controller
        x = (1.0 if self.window.is_key_pressed(Keys.D) else 0.0) - (
            1.0 if self.window.is_key_pressed(Keys.A) else 0.0
        )
        z = (1.0 if self.window.is_key_pressed(Keys.W) else 0.0) - (
            1.0 if self.window.is_key_pressed(Keys.S) else 0.0
        )
        sprint = self.window.is_key_pressed(Keys.LSHIFT)
        c.set_move_input(x, z, sprint=sprint)
        c.set_crouch(self.window.is_key_pressed(Keys.C))

        pos = self.player.transform.position
        grounded = "ground" if c.is_grounded else "air"
        crouch = " crouch" if c.is_crouching else ""
        prompt = ""
        if c.held is not None:
            prompt = "  [E] drop"
        elif c.focused is not None:
            prompt = f"  [E] {c.focused.prompt}"
        slow = "  SLOW" if c.speed_scale < 0.85 else ""
        self.window.set_caption(
            f"Character  {grounded}{crouch}{slow}  "
            f"({float(pos.x):.1f}, {float(pos.y):.1f}, {float(pos.z):.1f})"
            f"{prompt}  {self.window.fps:.0f} FPS"
        )

    def on_draw(self):
        super().on_draw()
        self.controller.draw_prompt(self.window)

    def on_mouse_motion(self, x, y, dx, dy):
        self.controller.add_look(-dx * self._look_sens, -dy * self._look_sens)

    def on_key_press(self, key, modifiers):
        if key == Keys.SPACE:
            self.controller.jump()
        elif key == Keys.E:
            self.controller.use()
        elif key == Keys.ESCAPE:
            import pygame
            pygame.mouse.set_visible(True)
            pygame.event.set_grab(False)
            self.window.close()


if __name__ == "__main__":
    print("WASD walk | Shift sprint | C crouch | Space jump | E use/pick up | Mouse look | Esc")
    window = Window3D(960, 600, "PyEngine - Rigidbody Character", vsync=False)
    window.shadows_enabled = False
    window.show_scene(CharacterScene())
    window.run(0)
