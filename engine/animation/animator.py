"""
Animator state-machine that drives animation clips.

The module provides a Unity-style animator controller built from four
parts:

* ``AnimatorParameter`` -- named values (bool triggers, floats, etc.)
  that feed transition conditions.
* ``AnimationStateTransition`` -- a conditional edge between two states.
* ``AnimatorState`` -- wraps an ``AnimationClip`` and holds outgoing
  transitions.
* ``Animator`` -- the ``Component`` that owns states/parameters and
  ticks the active state each frame.

Typical usage::

    idle_clip  = AnimationClip(...)
    walk_clip  = AnimationClip(...)

    idle_state = AnimatorState("idle", idle_clip)
    walk_state = AnimatorState("walk", walk_clip)

    animator = Animator()
    animator.register_state(idle_state, is_initial=True)
    animator.register_state(walk_state)
    animator.register_parameter("is_walking", is_trigger=False, value=False)

    idle_state.add_transition(
        walk_state,
        "is_walking",
        lambda p: p.value is True,
    )

    # at runtime:
    animator.set_parameter("is_walking", True)   # triggers transition
"""

from engine import errors as _err
from enum import IntEnum
from typing import Any, Callable, overload, List, Dict, Union
from dataclasses import dataclass

from engine import Component, Time
from .clip import AnimationClip


class AnimatorUpdateMode(IntEnum):
    """Controls which time value the animator uses each tick.

    Attributes:
        SCALED: Use ``Time.delta_time`` (affected by ``Time.scale``).
        UNSCALED: Use ``Time.unscaled_delta_time`` (real wall-clock delta).
    """
    SCALED = 0
    UNSCALED = 1


class AnimationStateTransition:
    """A conditional edge from one animator state to another.

    The transition fires when *condition* returns ``True``.  Parameter
    values are resolved through the source state's ``Animator`` and
    passed positionally to *condition*.

    Args:
        from_s: The source ``AnimatorState`` this transition originates from.
        to: Target ``AnimatorState`` to transition into.
        parameters: Names of animator parameters whose values are passed
            to *condition*.
        condition: Callable receiving one ``AnimatorParameter`` per entry
            in *parameters* and returning ``bool``.
    """

    def __init__(self, from_s: "AnimatorState", to: "AnimatorState", parameters: List[str], condition: Callable[..., bool]):
        self.from_s = from_s
        self.to = to
        self.parameters = parameters
        self.condition = condition

    def check(self):
        """Return ``True`` if the transition condition is met."""
        return self.condition(*[self.from_s.animator.get_parameter_value(p) for p in self.parameters])


class AnimatorState:
    """A named node in the animator state-machine graph.

    Each state owns an ``AnimationClip`` and a list of outgoing
    ``AnimationStateTransition`` objects.

    Args:
        name: Unique identifier for this state inside its ``Animator``.
        clip: The animation clip to play while this state is active.
    """

    def __init__(self, name: str, clip: AnimationClip):
        self.name = name
        self.clip = clip
        self._transitions: List[AnimationStateTransition] = []
        self._animator: Animator = None

    @property
    def animator(self):
        return self._animator

    def set_animator(self, animator: "Animator"):
        self._animator = animator

    @overload
    def add_transition(self, to: "AnimatorState", parameters: str, condition: Callable[[str], bool]) -> None: ...

    @overload
    def add_transition(self, to: "AnimatorState", parameters: List[str], condition: Callable[..., bool]) -> None: ...

    def add_transition(self, to: "AnimatorState", parameters: Union[str, List[str]], condition: Callable[..., bool]) -> None:
        """Register a conditional transition to another state.

        Non-callable *condition* values are silently ignored.  A single
        string *parameters* value is automatically wrapped in a list.

        Args:
            to: The destination state.
            parameters: Parameter name(s) to resolve and pass to *condition*.
            condition: Callable receiving ``AnimatorParameter`` objects
                and returning ``bool``.
        """
        if not callable(condition):
            return
        if isinstance(parameters, str):
            parameters = [parameters]
        self._transitions.append(
            AnimationStateTransition(self, to, parameters, condition)
        )

    def check(self) -> Union["AnimatorState", None]:
        """Evaluate all outgoing transitions and return the first matching target.

        Returns:
            The target ``AnimatorState`` of the first transition whose
            condition is ``True``, or ``None`` if no transition fires.
        """
        for transition in self._transitions:
            if transition.check():
                return transition.to

    def update(self, dt):
        """Tick the underlying clip by *dt* seconds."""
        self.clip.update(dt)


@dataclass
class AnimatorParameter:
    """A named value stored in the ``Animator`` for transition conditions.

    Attributes:
        name: Parameter identifier used in ``set_parameter`` /
            ``register_parameter``.
        is_trigger: If ``True`` the parameter is a one-shot trigger
            (not yet auto-reset -- callers must clear it manually).
        value: Current value of the parameter.
    """
    name: str
    is_trigger: bool
    value: Any


class Animator(Component):
    """Component that runs a finite state-machine of animation clips.

    Register states and parameters, wire up transitions via
    ``AnimatorState.add_transition``, then call ``start()`` to begin
    playback from the initial state.  Each ``update()`` tick advances
    the active clip and re-evaluates transitions when a parameter
    changes.

    Args:
        update_mode: Whether to use scaled or unscaled delta time.
    """

    def __init__(self, update_mode: AnimatorUpdateMode = AnimatorUpdateMode.UNSCALED):
        super().__init__()
        self.update_mode: AnimatorUpdateMode = update_mode
        self._states: Dict[str, AnimatorState] = {}
        self._parameters: Dict[str, AnimatorParameter] = {}
        self._initial_state: AnimatorState = None
        self._current_state: AnimatorState = None

    @property
    def current_state(self):
        """The currently active ``AnimatorState``, or ``None``."""
        return self._current_state

    def start(self):
        """Begin playback from the registered initial state.

        Raises:
            ValueError: If no initial state has been registered.
        """
        super().start()
        if self._initial_state is None:
            raise ValueError(f"Initial state should not be empty in the Animator.")
        self._set_state(self._initial_state)

    @overload
    def register_parameter(self, name: str, is_trigger: bool = True, value: Any = None) -> None: ...

    @overload
    def register_parameter(self, parameter: AnimatorParameter) -> None: ...

    def register_parameter(self, name_or_param: str | AnimatorParameter, is_trigger: bool = True, value: Any = None):
        """Register a parameter by name or from an ``AnimatorParameter`` instance.

        Args:
            name_or_param: Either the parameter name (str) or a
                pre-built ``AnimatorParameter``.
            is_trigger: Only used when *name_or_param* is a string.
            value: Initial value; only used when *name_or_param* is a
                string.
        """
        if isinstance(name_or_param, AnimatorParameter):
            parameter = name_or_param
        else:
            parameter = AnimatorParameter(name_or_param, is_trigger, value)

        self._parameters[parameter.name] = parameter

    def register_state(self, state: AnimatorState, is_initial: bool = False):
        """Add a state to the animator.

        Args:
            state: The ``AnimatorState`` to register.
            is_initial: If ``True`` this state becomes the entry point
                when ``start()`` is called.
        """
        self._states[state.name] = state
        if is_initial:
            self._initial_state = state
        state.set_animator(self)

    def _set_state(self, state: AnimatorState):
        """Switch to *state* and restart its clip."""
        self._current_state = state
        state.clip.start()

    def set_parameter(self, name: str, value: Any = None):
        """Update a parameter and potentially trigger a state transition.

        If the parameter change causes the current state's transition
        condition to fire, the animator immediately switches to the
        target state.

        Args:
            name: Name of a previously registered parameter.
            value: New value to assign.

        Raises:
            AttributeError: If the transition targets a state that was
                never registered.
        """
        if name not in self._parameters or self._parameters[name].value == value:
            return
        self._parameters[name].value = value
        new_state = self._current_state
        while new_state:
            state = new_state.check()
            if not state:
                break
            new_state = state

        if new_state and new_state is not self._current_state:
            if new_state.name not in self._states:
                raise AttributeError(f"The state {new_state.name} is not registered in the Animator. Call register_state() first."
                                     + _err.hint(new_state.name, self._states, "States"))
            self._set_state(new_state)

    def get_parameter_value(self, name: str):
        try:
            return self._parameters[name]
        except KeyError:
            raise _err.LookupMessage(f"Parameter with name {name} is not registered." + _err.hint(name, self._parameters, "Parameters"))

    def update(self):
        """Advance the current state's clip by the appropriate delta time."""
        self._current_state.update(Time.delta_time if self.update_mode == AnimatorUpdateMode.SCALED else Time.unscaled_delta_time)


class SkeletalAnimatorClip:
    """Adapter that lets an AnimatorState drive a skeletal clip.

    Animator calls clip.start() when a state becomes active and
    clip.update(dt) on every tick. This adapter forwards those calls to
    a SkinnedMesh3D so the existing Animator state machine can play and
    crossfade skeletal clips.

    Args:
        target: The SkinnedMesh3D to drive.
        clip: Name of a skeletal clip on that mesh.
        fade: Crossfade time in seconds when this state becomes active.
        loop: Whether the clip loops. None keeps the clip's own setting.
        speed: Playback speed.
    """

    def __init__(self, target, clip: str, fade: float = 0.2, loop=None, speed: float = 1.0):
        self.target = target
        self.clip_name = clip
        self.fade = float(fade)
        self.loop = loop
        self.speed = float(speed)
        self._owner_state = None
        target.bind_animator_driver(self)

    def start(self):
        self.target._animator_enter(self)

    def update(self, dt):
        self.target._animator_advance(self, dt)

    def finish(self):
        pass


class SkeletalAnimatorState(AnimatorState):
    """AnimatorState whose clip is a skeletal clip on a SkinnedMesh3D."""

    def __init__(self, name: str, target, clip: str, fade: float = 0.2, loop=None, speed: float = 1.0):
        adapter = SkeletalAnimatorClip(target, clip, fade=fade, loop=loop, speed=speed)
        super().__init__(name, adapter)
        adapter._owner_state = self
        self.skeletal = adapter


def skeletal_state(name: str, target, clip: str, fade: float = 0.2, loop=None, speed: float = 1.0) -> SkeletalAnimatorState:
    """Create an AnimatorState that plays a skeletal clip on target."""
    return SkeletalAnimatorState(name, target, clip, fade=fade, loop=loop, speed=speed)

class SkeletalAnimator(Animator):
    """Animator that drives a SkinnedMesh3D.

    Behaves like Animator. States should be SkeletalAnimatorState instances
    bound to the same mesh. Existing Animator states keep working.
    """

    _skeletal_animator = True

    def __init__(self, target=None, update_mode: AnimatorUpdateMode = AnimatorUpdateMode.SCALED):
        super().__init__(update_mode=update_mode)
        self.target = target

    def add_clip_state(self, name: str, clip: str, *, is_initial: bool = False, fade: float = 0.2,
                       loop=None, speed: float = 1.0) -> SkeletalAnimatorState:
        if self.target is None:
            raise ValueError("SkeletalAnimator has no target SkinnedMesh3D")
        state = SkeletalAnimatorState(name, self.target, clip, fade=fade, loop=loop, speed=speed)
        self.register_state(state, is_initial=is_initial)
        return state

    def start(self):
        """Enter the initial state once. A later start keeps the current state."""
        if self._current_state is not None and getattr(self, "_skeletal_started", False):
            return
        super().start()
        self._skeletal_started = True

    def play_state(self, name: str) -> None:
        state = self._states.get(name)
        if state is None:
            raise _err.LookupMessage(f"No animator state named {name!r}." + _err.hint(name, self._states, "States"))
        if state is not self._current_state:
            self._set_state(state)
