from typing import Tuple, Set, Optional

from engine.log import log_ignored

class _InputMeta(type):
    """Expose the cursor request as class-level properties on Input."""

    @property
    def cursor_visible(cls) -> bool:
        """Whether the game wants the mouse cursor shown. Default True."""
        return cls._cursor_visible

    @cursor_visible.setter
    def cursor_visible(cls, value: bool) -> None:
        cls.set_cursor_visible(value)

    @property
    def cursor_locked(cls) -> bool:
        """Whether the game wants the mouse locked to the game view. Default False."""
        return cls._cursor_locked

    @cursor_locked.setter
    def cursor_locked(cls, value: bool) -> None:
        cls.set_cursor_locked(value)

    @property
    def cursor_host_released(cls) -> bool:
        """True while a host such as the editor has temporarily released the cursor."""
        return cls._cursor_host_released


class Input(metaclass=_InputMeta):
    """
    Global input state, similar to Unity's Input class.
    Provides easy access to keyboard and mouse state from anywhere in the engine.
    """
    
    # Internal state managed by Window3D
    _keys_pressed: Set[int] = set()
    _keys_down_this_frame: Set[int] = set()
    _keys_up_this_frame: Set[int] = set()
    
    _mouse_buttons: Set[int] = set()
    _mouse_down_this_frame: Set[int] = set()
    _mouse_up_this_frame: Set[int] = set()
    
    _mouse_position: Tuple[int, int] = (0, 0)
    _mouse_delta: Tuple[int, int] = (0, 0)
    _mouse_scroll: Tuple[int, int] = (0, 0)
    # Sum of every motion event this frame (input actions use it for mouse look).
    _mouse_delta_total: Optional[Tuple[int, int]] = None

    # Cursor request made by game code. The standalone pygame window applies it
    # directly; the editor reads it and mirrors it onto the play viewport.
    _cursor_visible: bool = True
    _cursor_locked: bool = False
    _cursor_host_released: bool = False
    _cursor_revision: int = 0

    @classmethod
    def _update_frame_start(cls):
        """Called at the beginning of each frame to clear transient state."""
        cls._keys_down_this_frame.clear()
        cls._keys_up_this_frame.clear()
        cls._mouse_down_this_frame.clear()
        cls._mouse_up_this_frame.clear()
        cls._mouse_delta = (0, 0)
        cls._mouse_scroll = (0, 0)
        cls._mouse_delta_total = None

    @classmethod
    def get_action(cls, name: str):
        """The named input action from the global action map."""
        from .actions import actions
        return actions.get(name)

    # =========================================================================
    # Keyboard
    # =========================================================================
    
    @classmethod
    def get_key(cls, key: int) -> bool:
        """Returns True while the user holds down the key identified by name."""
        return key in cls._keys_pressed

    @classmethod
    def get_key_down(cls, key: int) -> bool:
        """Returns True during the frame the user starts pressing down the key."""
        return key in cls._keys_down_this_frame

    @classmethod
    def get_key_up(cls, key: int) -> bool:
        """Returns True during the frame the user releases the key."""
        return key in cls._keys_up_this_frame

    # =========================================================================
    # Mouse
    # =========================================================================

    @classmethod
    def get_mouse_button(cls, button: int) -> bool:
        """Returns True whether the given mouse button is held down."""
        return button in cls._mouse_buttons

    @classmethod
    def get_mouse_button_down(cls, button: int) -> bool:
        """Returns True during the frame the user pressed the given mouse button."""
        return button in cls._mouse_down_this_frame

    @classmethod
    def get_mouse_button_up(cls, button: int) -> bool:
        """Returns True during the frame the user releases the given mouse button."""
        return button in cls._mouse_up_this_frame

    @classmethod
    def get_mouse_position(cls) -> Tuple[int, int]:
        """The current mouse position in pixel coordinates."""
        return cls._mouse_position

    @classmethod
    def get_mouse_delta(cls) -> Tuple[int, int]:
        """The mouse movement delta since last frame."""
        return cls._mouse_delta

    @classmethod
    def get_mouse_scroll_delta(cls) -> Tuple[int, int]:
        """The current mouse scroll delta."""
        return cls._mouse_scroll

    # =========================================================================
    # Cursor
    # =========================================================================

    @classmethod
    def _record_cursor_visible(cls, visible: bool) -> None:
        cls._cursor_visible = bool(visible)
        cls._cursor_revision += 1

    @classmethod
    def _record_cursor_locked(cls, locked: bool) -> None:
        cls._cursor_locked = bool(locked)
        cls._cursor_revision += 1

    @classmethod
    def set_cursor_visible(cls, visible: bool) -> None:
        """Show or hide the mouse cursor.

        The request is recorded even when there is no pygame display, so the
        editor can mirror it in play mode. In a standalone game it is also
        applied to the pygame window.
        """
        cls._record_cursor_visible(visible)
        _apply_pygame_cursor_visible(cls._cursor_visible)

    @classmethod
    def set_cursor_locked(cls, locked: bool) -> None:
        """Lock or release the mouse inside the game view.

        Locking keeps the cursor inside the game view so mouse-look can
        continue. The request is recorded even without a pygame display.
        """
        cls._record_cursor_locked(locked)
        _apply_pygame_cursor_locked(cls._cursor_locked)

    @classmethod
    def set_cursor(cls, visible: Optional[bool] = None, locked: Optional[bool] = None) -> None:
        """Set the game's cursor request.

        Input.set_cursor(visible=False, locked=True) hides and captures the
        mouse. Input.set_cursor(visible=True, locked=False) releases it.
        """
        if visible is not None:
            cls.set_cursor_visible(visible)
        if locked is not None:
            cls.set_cursor_locked(locked)

    @classmethod
    def get_cursor_visible(cls) -> bool:
        return cls._cursor_visible

    @classmethod
    def get_cursor_locked(cls) -> bool:
        return cls._cursor_locked

    @classmethod
    def reset_cursor(cls) -> None:
        """Restore the default cursor request: visible and unlocked."""
        cls._cursor_host_released = False
        cls.set_cursor(visible=True, locked=False)

    @classmethod
    def _set_cursor_host_released(cls, released: bool) -> None:
        cls._cursor_host_released = bool(released)
        cls._cursor_revision += 1


# ---------------------------------------------------------------------------
# pygame interception
# ---------------------------------------------------------------------------

_pygame_orig_set_visible = None
_pygame_orig_set_grab = None


def _pygame_display_ready() -> bool:
    try:
        import pygame
        return bool(pygame.display.get_init() and pygame.display.get_surface() is not None)
    except Exception:
        return False


def _apply_pygame_cursor_visible(visible: bool) -> None:
    if _pygame_orig_set_visible is None or not _pygame_display_ready():
        return
    try:
        _pygame_orig_set_visible(bool(visible))
    except Exception:
        log_ignored("input: set cursor visible")


def _apply_pygame_cursor_locked(locked: bool) -> None:
    if _pygame_orig_set_grab is None or not _pygame_display_ready():
        return
    try:
        _pygame_orig_set_grab(bool(locked))
    except Exception:
        log_ignored("input: set cursor grab")


def install_pygame_cursor_hooks() -> None:
    """Record pygame.mouse.set_visible and pygame.event.set_grab on Input.

    Existing game code that calls these pygame functions keeps working in a
    standalone pygame window. When there is no pygame display, as in the
    editor, the call is still recorded instead of being dropped.
    """
    global _pygame_orig_set_visible, _pygame_orig_set_grab
    try:
        import pygame
    except Exception:
        return

    current_visible = getattr(pygame.mouse, "set_visible", None)
    current_grab = getattr(pygame.event, "set_grab", None)
    if current_visible is None or current_grab is None:
        return
    if getattr(current_visible, "_pyengine_cursor_hook", False) and getattr(current_grab, "_pyengine_cursor_hook", False):
        return

    if not getattr(current_visible, "_pyengine_cursor_hook", False):
        _pygame_orig_set_visible = current_visible

        def set_visible(*args, **kwargs):
            visible = args[0] if args else kwargs.get("visible", True)
            previous = Input._cursor_visible
            Input._record_cursor_visible(bool(visible))
            try:
                return _pygame_orig_set_visible(*args, **kwargs)
            except Exception:
                if _pygame_display_ready():
                    raise
                return previous

        set_visible._pyengine_cursor_hook = True  # type: ignore[attr-defined]
        set_visible.__doc__ = getattr(current_visible, "__doc__", None)
        try:
            pygame.mouse.set_visible = set_visible
        except Exception:
            _pygame_orig_set_visible = None

    if not getattr(current_grab, "_pyengine_cursor_hook", False):
        _pygame_orig_set_grab = current_grab

        def set_grab(*args, **kwargs):
            state = args[0] if args else kwargs.get("state", kwargs.get("grab", False))
            Input._record_cursor_locked(bool(state))
            try:
                return _pygame_orig_set_grab(*args, **kwargs)
            except Exception:
                if _pygame_display_ready():
                    raise
                return None

        set_grab._pyengine_cursor_hook = True  # type: ignore[attr-defined]
        set_grab.__doc__ = getattr(current_grab, "__doc__", None)
        try:
            pygame.event.set_grab = set_grab
        except Exception:
            _pygame_orig_set_grab = None


def apply_cursor_to_pygame() -> None:
    """Apply the recorded cursor request to an existing pygame display."""
    _apply_pygame_cursor_visible(Input._cursor_visible)
    _apply_pygame_cursor_locked(Input._cursor_locked)


install_pygame_cursor_hooks()
