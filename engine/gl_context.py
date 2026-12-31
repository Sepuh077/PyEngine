"""OpenGL context attributes requested before a pygame window is created.

macOS hands out a legacy OpenGL 2.1 context unless a core profile is asked
for, and every engine shader needs GLSL 3.30. Windows and Linux drivers
already return a suitable context, so their defaults are left alone (a
forward-compatible core context there would also drop wide debug lines).

This module has no engine imports: the display probes run it in a child
process.
"""
import sys


def needs_core_profile(platform=None):
    """True when the platform only offers OpenGL 3.3+ as a core profile."""
    return (platform or sys.platform) == "darwin"


def request_gl_context(pygame, platform=None):
    """Ask SDL for an OpenGL 3.3 core context where needed. Call before set_mode()."""
    if not needs_core_profile(platform):
        return False
    set_attr = pygame.display.gl_set_attribute
    set_attr(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    set_attr(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    set_attr(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    set_attr(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, 1)
    return True
