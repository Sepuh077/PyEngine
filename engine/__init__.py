# PyEngine - 2D/3D game engine
from . import log as _log  # noqa: F401  (applies PYENGINE_LOG_LEVEL before other modules)
from .component import (
    Component,
    InspectorField,
    Script,
    Tag,
    Time,
    WaitEndOfFrame,
    WaitForFrames,
    WaitForSeconds,
    serializable,
)
from .gameobject import GameObject
from .gc_control import (
    GCController,
    collect_now,
    freeze_scene,
    get_gc_stats,
)
from .network import (
    DEFAULT_DISCOVERY_PORT,
    DEFAULT_PORT,
    ConnectionState,
    DespawnMessage,
    DiscoveredHost,
    EntityState,
    InputButtons,
    InputCommand,
    LanDiscoveryBroadcaster,
    LanDiscoveryClient,
    NetworkClient,
    NetworkEvent,
    NetworkHost,
    NetworkIdentity,
    NetworkManager,
    NetworkTransform,
    PeerInfo,
    PredictionBuffer,
    Snapshot,
    SnapshotInterpolator,
    SpawnMessage,
)
from .resources import Resources
from .scriptable_object import (
    SCRIPTABLE_OBJECT_EXT,
    ScriptableObject,
    ScriptableObjectMeta,
    ScriptableObjectTypeInfo,
)
from .transform import Transform
from .version import __version__

__all__ = [
    "__version__",
    "Time",
    "Tag",
    "Script",
    "Component",
    "WaitEndOfFrame",
    "WaitForFrames",
    "WaitForSeconds",
    "serializable",
    "InspectorField",
    "GameObject",
    "Transform",
    "Resources",
    "ScriptableObject",
    "ScriptableObjectTypeInfo",
    "ScriptableObjectMeta",
    "SCRIPTABLE_OBJECT_EXT",
    "GCController",
    "collect_now",
    "freeze_scene",
    "get_gc_stats",
    "DEFAULT_PORT",
    "DEFAULT_DISCOVERY_PORT",
    "ConnectionState",
    "InputButtons",
    "InputCommand",
    "EntityState",
    "Snapshot",
    "SpawnMessage",
    "DespawnMessage",
    "NetworkEvent",
    "PeerInfo",
    "NetworkHost",
    "NetworkClient",
    "NetworkIdentity",
    "NetworkTransform",
    "NetworkManager",
    "SnapshotInterpolator",
    "PredictionBuffer",
    "DiscoveredHost",
    "LanDiscoveryBroadcaster",
    "LanDiscoveryClient",
]

from .input.input import install_pygame_cursor_hooks as _install_pygame_cursor_hooks
_install_pygame_cursor_hooks()
