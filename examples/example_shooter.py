"""First-person shooter — hitscan, shotgun, rockets, health, recoil.

    python examples/example_shooter.py

WASD walk | Shift sprint | C crouch | Space jump | Mouse look
LMB fire | R reload | 1-5 or scroll switch | E use | Esc
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.d3 import Scene3D, Window3D
from engine.d3.health import Health
from engine.d3.object3d import create_cube, create_plane
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.physics.character import create_crate
from engine.d3.weapon import Shooter, create_shooter, create_target
from engine.input import Keys, MouseButtons
from engine.types import Color


class ShooterScene(Scene3D):
    def setup(self):
        super().setup()

        floor = self.add_object(create_plane(50, 50, color=Color.DARK_GRAY))
        floor.transform.position = (0, 0, 0)
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D())

        # Backstop wall so shots have something to hit past the targets
        wall = self.add_object(create_cube(1.0, color=(0.22, 0.22, 0.24)))
        wall.transform.position = (0, 2.0, -18)
        wall.transform.scale_xyz = (22, 4.0, 0.4)
        wall.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        wall.add_component(BoxCollider3D())

        # Cover blocks
        for i, x in enumerate((-5.5, 5.5)):
            block = self.add_object(create_cube(1.0, color=Color.GRAY))
            block.transform.position = (x, 0.7, -4.0 - i * 0.4)
            block.transform.scale_xyz = (1.6, 1.4, 0.7)
            block.add_component(Rigidbody3D(is_static=True, use_gravity=False))
            block.add_component(BoxCollider3D())

        # Range dummies
        for i, x in enumerate((-4.0, -1.3, 1.3, 4.0)):
            self.add_object(create_target(
                position=(x, 0.9, -10.0), health=50, size=0.75,
                name=f"Dummy {i + 1}",
            ))
        self.add_object(create_target(
            position=(0.0, 1.15, -14.5), health=80, size=0.95,
            color=(0.7, 0.12, 0.12), name="Heavy dummy",
        ))

        # Pushable barrels — hitscan kicks them, rockets blow them up
        for i, x in enumerate((-2.2, 0.0, 2.2)):
            barrel = create_target(
                position=(x, 0.55, -6.5), health=35, size=0.55,
                color=Color.ORANGE, name="Barrel", dynamic=True,
            )
            self.add_object(barrel)

        self.add_object(create_crate(position=(-6.5, 0.4, -2.0), mass=18, size=0.6))

        if self.light is not None:
            self.light.cast_shadows = False

        self.player = self.add_object(create_shooter(
            position=(0, 1.2, 4),
            weapons=("sniper", "pistol", "rifle", "shotgun", "rocket"),
        ))
        self.controller = self.player.get_component(CharacterController3D)
        self.shooter = self.player.get_component(Shooter)
        # Per-weapon crosshairs: sniper 0, pistol small, rifle moderate,
        # shotgun large, rocket moderate. Each weapon preset already has
        # its own base angle and style; this keeps that behavior explicit.
        self.shooter.crosshair.enabled = True
        self.controller.attach_camera(self.camera)
        self.controller.set_look(0.0, -0.08)
        if self.camera is not None and getattr(self.camera, "fov", 90) < 85.0:
            self.camera.fov = 85.0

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
        c.set_move_input(x, z, sprint=self.window.is_key_pressed(Keys.LSHIFT))
        c.set_crouch(self.window.is_key_pressed(Keys.C))

        if self.window.is_mouse_button_pressed(MouseButtons.LEFT):
            self.shooter.fire(held=True)
        else:
            self.shooter.release()

        gun = self.shooter.current
        ammo = f"{gun.ammo}/{gun.reserve}" if gun else "-"
        hp = self.player.get_component(Health)
        hp_txt = f"{int(hp.current)}" if hp else "-"
        self.window.set_caption(
            f"Shooter  HP {hp_txt}  {gun.display_name if gun else ''} {ammo}  "
            f"{self.window.fps:.0f} FPS"
        )

    def on_draw(self):
        super().on_draw()
        self.controller.draw_prompt(self.window)
        self.shooter.draw_hud(self.window)

    def on_mouse_motion(self, x, y, dx, dy):
        self.controller.add_look(-dx * self._look_sens, -dy * self._look_sens)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if scroll_y > 0:
            self.shooter.cycle(-1)
        elif scroll_y < 0:
            self.shooter.cycle(1)

    def on_key_press(self, key, modifiers):
        if key == Keys.SPACE:
            self.controller.jump()
        elif key == Keys.E:
            self.controller.use()
        elif key == Keys.R:
            self.shooter.reload()
        elif key == Keys.KEY_1:
            self.shooter.select(0)
        elif key == Keys.KEY_2:
            self.shooter.select(1)
        elif key == Keys.KEY_3:
            self.shooter.select(2)
        elif key == Keys.KEY_4:
            self.shooter.select(3)
        elif key == Keys.KEY_5:
            self.shooter.select(4)
        elif key == Keys.ESCAPE:
            import pygame
            pygame.mouse.set_visible(True)
            pygame.event.set_grab(False)
            self.window.close()


if __name__ == "__main__":
    print("LMB fire | R reload | 1-5 or scroll switch | WASD | Mouse look | Esc")
    window = Window3D(960, 600, "PyEngine - Shooter", vsync=False)
    window.shadows_enabled = False
    window.show_scene(ShooterScene())
    window.run(0)
