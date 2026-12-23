"""Shared Qt widgets used by the PyEngine editor (no mouse-wheel value changes)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


def _forward_wheel_to_scroll_area(widget, event) -> None:
    """Hand a wheel event to the nearest enclosing scroll area so the panel scrolls."""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QtWidgets.QScrollArea):
            QtWidgets.QApplication.sendEvent(parent.viewport(), event)
            return
        parent = parent.parentWidget()
    event.ignore()


class NoWheelSpinBox(QtWidgets.QDoubleSpinBox):
    """A spinbox that ignores mouse wheel events to prevent accidental value changes."""

    def wheelEvent(self, event):
        # Ignore wheel events - don't change value on scroll
        _forward_wheel_to_scroll_area(self, event)


class NoWheelIntSpinBox(QtWidgets.QSpinBox):
    """A spinbox that ignores mouse wheel events to prevent accidental value changes."""

    def wheelEvent(self, event):
        # Ignore wheel events - don't change value on scroll
        _forward_wheel_to_scroll_area(self, event)


class NoWheelSlider(QtWidgets.QSlider):
    """A slider that ignores mouse wheel events to prevent accidental value changes."""

    def wheelEvent(self, event):
        # Ignore wheel events - don't change value on scroll
        _forward_wheel_to_scroll_area(self, event)


class NoWheelComboBox(QtWidgets.QComboBox):
    """A combo box whose value is not changed by the mouse wheel.

    The wheel scrolls the surrounding panel instead.  Opening the popup and
    choosing an item still works, and the open popup list still scrolls.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # WheelFocus would give the combo focus on hover-scroll.
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        view = self.view()
        if view is not None and view.isVisible():
            super().wheelEvent(event)
            return
        _forward_wheel_to_scroll_area(self, event)


_VALUE_WIDGETS = (
    QtWidgets.QComboBox,
    QtWidgets.QAbstractSpinBox,
    QtWidgets.QSlider,
    QtWidgets.QDial,
)


class InspectorWheelGuard(QtCore.QObject):
    """Keep hover-scrolling over inspector value widgets from changing them.

    Installed on the application so widgets created later, including raw
    combo boxes built for dynamic component fields, are covered too.
    """

    def __init__(self, scroll_area: QtWidgets.QScrollArea):
        super().__init__(scroll_area)
        self._scroll_area = scroll_area

    def _value_widget(self, obj):
        widget = obj if isinstance(obj, QtWidgets.QWidget) else None
        while widget is not None and widget is not self._scroll_area:
            if isinstance(widget, _VALUE_WIDGETS):
                return widget
            widget = widget.parentWidget()
        return None

    def eventFilter(self, obj, event):
        if event.type() != QtCore.QEvent.Type.Wheel:
            return False
        if not isinstance(obj, QtWidgets.QWidget):
            return False
        if obj is self._scroll_area or obj is self._scroll_area.viewport():
            return False
        if not self._scroll_area.isAncestorOf(obj):
            return False
        widget = self._value_widget(obj)
        if widget is None:
            return False
        if isinstance(widget, QtWidgets.QComboBox):
            view = widget.view()
            if view is not None and view.isVisible():
                return False
        QtWidgets.QApplication.sendEvent(self._scroll_area.viewport(), event)
        return True


def install_inspector_wheel_guard(scroll_area: QtWidgets.QScrollArea) -> InspectorWheelGuard:
    guard = InspectorWheelGuard(scroll_area)
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.installEventFilter(guard)
    return guard
