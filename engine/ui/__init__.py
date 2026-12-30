"""
UI System for PyEngine.
Provides interactive UI elements like buttons, checkboxes, sliders, and more.
"""
from .core import UIElement, UIContainer, UIEvent, UILayer
from .widgets import (
    Label, Button, CheckBox, Slider, ProgressBar, Panel
)
from .manager import UIManager
from .html import HtmlDocument, Stats, track_shooter

__all__ = [
    # Core
    'UIElement',
    'UIContainer', 
    'UIEvent',
    'UILayer',
    # Widgets
    'Label',
    'Button',
    'CheckBox',
    'Slider',
    'ProgressBar',
    'Panel',
    # Manager
    'UIManager',
    # HTML UI
    'HtmlDocument',
    'Stats',
    'track_shooter',
]
