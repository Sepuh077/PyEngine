"""Auto-extracted EditorWindow mixin — keeps window.py smaller.

Methods are mixed into ``EditorWindow``; they expect the same attributes
and helpers as the original monolithic class.
"""
from __future__ import annotations

from engine.log import log_ignored

# Qt / engine imports are resolved via the host EditorWindow module namespace
# when methods run; keep light imports here for type names used at definition time.
try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:  # editor optional
    QtCore = QtGui = QtWidgets = None  # type: ignore

from engine.editor.scene import EditorScene, EditorScene2D


class PlayModeMixin:
    def _on_play_clicked(self) -> None:
        """Run the current scene as a game in the viewport."""
        if self._playing:
            return

        try:
            # Store original scene state
            self._original_scene_data = self._scene._to_scene_dict()
            
            # Store selected object IDs to restore after play mode
            self._pre_play_selection_ids = [obj._id for obj in self._selection.game_objects if obj]
            
            # Save any open ScriptableObject changes before play
            if hasattr(self, '_current_scriptable_object') and self._current_scriptable_object is not None:
                if hasattr(self, '_current_scriptable_object_path') and self._current_scriptable_object_path:
                    try:
                        self._current_scriptable_object.save(self._current_scriptable_object_path)
                    except Exception:
                        log_ignored("editor.play: save scriptable object")
            
            # Reload ScriptableObject assets to ensure fresh state
            from engine.scriptable_object import ScriptableObject
            ScriptableObject.load_all_assets(str(self.project_root))
            
            # Switch to game camera
            if self._window:
                self._window.active_camera_override = None
                if self._mode == "3d":
                    self._window.editor_show_axis = False
                    self._window.show_editor_overlays = False
                else:
                    self._window.show_editor_overlays = False
                    # Leave editor_show_colliders (and editor_show_gizmo) as-is so debug collider edges
                    # and gizmos can remain visible in Play mode if they were enabled (for debugging).
                    # The translate gizmo itself won't draw because we clear selected objects below.
            
            # Start from a clean cursor request before the game scripts run.
            self._prepare_play_cursor()

            # Initialize all scripts
            for obj in self._scene.objects:
                obj.start_components()
            
            # Restart all particle systems from scratch for play mode (3D only)
            if self._mode == "3d":
                from engine.d3.particle import ParticleSystem
                for obj in self._scene.objects:
                    for comp in obj.components:
                        if isinstance(comp, ParticleSystem):
                            comp.stop(clear_particles=True)
                            comp.play()
            
            self._playing = True
            self._paused = False
            self._begin_play_cursor()
            
            self._play_btn.setEnabled(False)
            self._pause_btn.setEnabled(True)
            self._stop_btn.setEnabled(True)
            self._pause_btn.setText("⏸ Pause")
            
            # Make Play button more noticeable during play mode
            self._play_btn.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            traceback_text = traceback.format_exc()
            
            # Print to terminal for debugging
            print(f"Play mode error: {error_msg}")
            print(traceback_text)
            
            # Show error in console
            if hasattr(self, '_console_widget') and self._console_widget:
                self._console_widget.log(f"Play Mode Error: {error_msg}", 'ERROR')
                self._console_widget.log(f"Traceback:\n{traceback_text}", 'ERROR')
                # Switch to console tab
                if hasattr(self, '_bottom_tab_widget'):
                    self._bottom_tab_widget.setCurrentIndex(1)


    def _on_pause_clicked(self) -> None:
        """Toggle pause state."""
        if not self._playing:
            return
            
        self._paused = not self._paused
        self._pause_btn.setText("▶ Resume" if self._paused else "⏸ Pause")
        self._sync_play_cursor()


    def _on_stop_clicked(self) -> None:
        """Stop play mode and restore scene state."""
        if not self._playing:
            return

        try:
            self._playing = False
            self._paused = False
            self._end_play_cursor()
            
            # Restore editor camera
            if self._window:
                self._window.active_camera_override = self._editor_camera
                if self._mode == "3d":
                    self._window.editor_show_axis = True
                    self._window.show_editor_overlays = True
                else:
                    self._window.show_editor_overlays = True
                    self._window.editor_show_colliders = True
            
            # Restore scene state
            if self._original_scene_data:
                self._viewport.makeCurrent()
                self._window.clear_objects()
                
                if self._window:
                    self._window.editor_selected_object = None
                    self._window.editor_selected_objects = []
                
                # Re-create scene from data (2D or 3D)
                if self._mode == "2d":
                    new_scene = EditorScene2D._from_scene_dict(self._original_scene_data)
                else:
                    new_scene = EditorScene._from_scene_dict(self._original_scene_data)
                self._scene = new_scene
                
                # Restore prefab connections
                self._restore_prefab_connections()
                
                self._window.show_scene(self._scene, start_components=False)
                if self._mode == "3d":
                    self._stop_all_particle_systems()
                
                self._refresh_hierarchy()
                
                # Restore previous selection (particle system will auto-play on selected GO)
                restored_selection = []
                if hasattr(self, '_pre_play_selection_ids'):
                    for obj_id in self._pre_play_selection_ids:
                        for obj in self._scene.objects:
                            if obj._id == obj_id:
                                restored_selection.append(obj)
                                break
                    if restored_selection:
                        # Use _select_objects to properly update both _selection and editor_selected_objects
                        self._select_objects(restored_selection)
                    else:
                        self._select_object(None)
                    delattr(self, '_pre_play_selection_ids')
                else:
                    self._select_object(None)
                
                self._viewport.update()
                self._viewport.doneCurrent()
            
            self._play_btn.setEnabled(True)
            self._pause_btn.setEnabled(False)
            self._stop_btn.setEnabled(False)
            self._pause_btn.setText("⏸ Pause")
            
            # Reset Play button style when stopped
            self._play_btn.setStyleSheet("")
            
        except Exception as e:
            # Log error to console instead of popup
            error_msg = f"Failed to stop play mode: {e}"
            if hasattr(self, '_console_widget') and self._console_widget:
                self._console_widget.log(error_msg, 'ERROR')
                self._bottom_tab_widget.setCurrentIndex(1)
            else:
                print(error_msg)


    def _on_play_mode_error(self, error_msg: str, traceback_text: str) -> None:
        """
        Handle an error that occurred during play mode.
        Stops play mode and logs error to console.
        """
        # Stop play mode first
        self._on_stop_clicked()
        
        # Log error to console
        if hasattr(self, '_console_widget') and self._console_widget:
            self._console_widget.log(f"Play Mode Error: {error_msg}", 'ERROR')
            self._console_widget.log(f"Traceback:\n{traceback_text}", 'ERROR')
        else:
            # Fallback to print if console not available
            print(f"Play Mode Error: {error_msg}")
            print(f"Traceback:\n{traceback_text}")
        
        # Switch to console tab to show the error
        if hasattr(self, '_bottom_tab_widget'):
            self._bottom_tab_widget.setCurrentIndex(1)  # Console tab index

    # ------------------------------------------------------------------
    # Play-mode cursor
    # ------------------------------------------------------------------

    def _ensure_play_cursor_state(self) -> None:
        if getattr(self, "_play_cursor_state_ready", False):
            return
        self._play_cursor_state_ready = True
        self._play_cursor_active = False
        self._play_cursor_released = False
        self._play_cursor_locked = False
        self._play_cursor_resume = None
        self._play_editor_cursor = None
        self._play_swallowed_buttons = set()
        self._play_warp_target = None
        self._play_captured_scripts = []
        self._play_escape_at = -1.0

    def _prepare_play_cursor(self) -> None:
        """Clear any cursor request left over from an earlier play session."""
        from engine.input import Input
        self._ensure_play_cursor_state()
        Input.reset_cursor()
        from engine.input.actions import reset as _reset_actions
        _reset_actions()
        Input._update_frame_start()
        Input._mouse_buttons.clear()
        Input._mouse_down_this_frame.clear()
        Input._mouse_up_this_frame.clear()
        Input._mouse_delta = (0, 0)
        self._play_cursor_released = False
        self._play_cursor_resume = None
        self._play_swallowed_buttons = set()
        self._play_captured_scripts = []
        self._play_warp_target = None
        self._play_escape_at = -1.0

    def _begin_play_cursor(self) -> None:
        """Start mirroring the game's cursor request onto the play viewport."""
        self._ensure_play_cursor_state()
        viewport = self._viewport
        try:
            current = QtGui.QCursor(viewport.cursor())
        except Exception:
            current = QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor)
        if current.shape() == QtCore.Qt.CursorShape.BlankCursor:
            current = QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor)
        self._play_editor_cursor = current
        self._play_cursor_active = True
        self._play_cursor_released = False
        try:
            viewport.setFocus()
        except Exception:
            log_ignored("editor.play: focus viewport")
        self._sync_play_cursor()

    def _end_play_cursor(self) -> None:
        """Stop mirroring the game cursor and restore the editor cursor."""
        from engine.input import Input
        self._ensure_play_cursor_state()
        self._unlock_play_mouse()
        self._play_cursor_active = False
        self._play_cursor_released = False
        self._play_cursor_resume = None
        self._play_swallowed_buttons = set()
        self._play_captured_scripts = []
        self._play_warp_target = None
        self._restore_editor_cursor()
        Input.reset_cursor()
        from engine import events as _events
        from engine.input.actions import reset as _reset_actions
        _events.reset()
        _reset_actions()

    def _restore_editor_cursor(self) -> None:
        viewport = getattr(self, "_viewport", None)
        if viewport is None:
            return
        self._unlock_play_mouse()
        saved = getattr(self, "_play_editor_cursor", None)
        if saved is None or saved.shape() == QtCore.Qt.CursorShape.BlankCursor:
            saved = QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor)
        viewport.setCursor(saved)

    def _play_cursor_center(self):
        return self._viewport.rect().center()

    def _warp_play_mouse_to_center(self) -> None:
        viewport = self._viewport
        center = self._play_cursor_center()
        target = (int(center.x()), int(center.y()))
        self._play_warp_target = target
        try:
            self._camera_control["last_mouse_pos"] = target
        except (AttributeError, TypeError):
            pass
        try:
            QtGui.QCursor.setPos(viewport.mapToGlobal(center))
        except Exception:
            log_ignored("editor.play: warp mouse")

    def _lock_play_mouse(self) -> None:
        if self._play_cursor_locked:
            return
        self._play_cursor_locked = True
        try:
            self._viewport.grabMouse()
        except Exception:
            log_ignored("editor.play: grab mouse")
        self._warp_play_mouse_to_center()

    def _unlock_play_mouse(self) -> None:
        if not getattr(self, "_play_cursor_locked", False):
            self._play_cursor_locked = False
            self._play_warp_target = None
            return
        self._play_cursor_locked = False
        self._play_warp_target = None
        try:
            self._viewport.releaseMouse()
        except Exception:
            log_ignored("editor.play: release mouse")

    def _sync_play_cursor(self) -> None:
        """Mirror the game's cursor request onto the Qt play viewport."""
        self._ensure_play_cursor_state()
        if not getattr(self, "_playing", False) or not self._play_cursor_active:
            return
        viewport = getattr(self, "_viewport", None)
        if viewport is None:
            return
        from engine.input import Input

        if self._play_cursor_released or getattr(self, "_paused", False):
            self._restore_editor_cursor()
            return

        hide = not Input.cursor_visible
        lock = bool(Input.cursor_locked) or hide
        if hide:
            if viewport.cursor().shape() != QtCore.Qt.CursorShape.BlankCursor:
                viewport.setCursor(QtCore.Qt.CursorShape.BlankCursor)
        else:
            if viewport.cursor().shape() != QtCore.Qt.CursorShape.ArrowCursor:
                viewport.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        if lock:
            self._lock_play_mouse()
        else:
            self._unlock_play_mouse()

    def _play_cursor_wants_lock(self) -> bool:
        """True while play mode is holding the mouse for the game."""
        return bool(getattr(self, "_playing", False)
                    and getattr(self, "_play_cursor_active", False)
                    and getattr(self, "_play_cursor_locked", False)
                    and not getattr(self, "_play_cursor_released", False)
                    and not getattr(self, "_paused", False))

    def _snapshot_captured_scripts(self):
        found = []
        scene = getattr(self, "_scene", None)
        if scene is None:
            return found
        for obj in list(getattr(scene, "objects", ()) or ()):
            for comp in list(getattr(obj, "components", ()) or ()):
                if getattr(comp, "_captured", False) and callable(getattr(comp, "set_mouse_captured", None)):
                    found.append(comp)
        return found

    def _forward_play_escape(self) -> None:
        """Deliver Esc to the running game so it can stop mouse look."""
        from engine.input import Input
        import pygame
        key = pygame.K_ESCAPE
        Input._keys_pressed.add(key)
        Input._keys_down_this_frame.add(key)
        scene = getattr(self, "_scene", None)
        if scene is not None:
            scene.on_key_press(key, 0)
            Input._keys_pressed.discard(key)
            Input._keys_up_this_frame.add(key)
            scene.on_key_release(key, 0)
        else:
            Input._keys_pressed.discard(key)

    def _release_play_cursor(self, forward_escape: bool = True) -> None:
        """Release the game cursor and give the viewport back the editor cursor."""
        from engine.input import Input
        self._ensure_play_cursor_state()
        if not getattr(self, "_playing", False):
            return
        if not self._play_cursor_released:
            # Remember what the game wanted before Esc so a later click can restore it.
            self._play_cursor_resume = (bool(Input.cursor_visible), bool(Input.cursor_locked))
            self._play_captured_scripts = self._snapshot_captured_scripts()
            self._play_cursor_released = True
            Input._set_cursor_host_released(True)
            self._camera_control["last_mouse_pos"] = None
            if forward_escape:
                self._forward_play_escape()
            scene = getattr(self, "_scene", None)
            if scene is not None and hasattr(scene, "on_cursor_release"):
                scene.on_cursor_release()
            for comp in self._play_captured_scripts:
                try:
                    if getattr(comp, "_captured", False):
                        comp.set_mouse_captured(False)
                except Exception:
                    log_ignored("editor.play: release script cursor")
            Input._mouse_delta = (0, 0)
        self._restore_editor_cursor()

    def _on_play_escape(self) -> bool:
        """Handle Esc during play mode. Returns True when play mode consumed it."""
        if not getattr(self, "_playing", False):
            return False
        import time
        now = time.monotonic()
        self._ensure_play_cursor_state()
        if now - self._play_escape_at < 0.05:
            # The same Esc press arrived through more than one path.
            self._restore_editor_cursor()
            return True
        self._play_escape_at = now
        self._release_play_cursor(forward_escape=True)
        return True

    def _recapture_play_cursor(self, button: int) -> None:
        """Give the play viewport back to the game after Esc released the cursor."""
        from engine.input import Input
        self._ensure_play_cursor_state()
        if not getattr(self, "_playing", False) or not self._play_cursor_released:
            return
        resume = self._play_cursor_resume
        self._play_cursor_released = False
        self._play_cursor_resume = None
        Input._set_cursor_host_released(False)
        if resume is not None:
            Input.set_cursor(visible=resume[0], locked=resume[1])
        self._play_swallowed_buttons.add(int(button))
        scene = getattr(self, "_scene", None)
        if scene is not None and hasattr(scene, "on_cursor_recapture"):
            scene.on_cursor_recapture()
        # Older scripts may only know set_mouse_captured().
        for comp in list(self._play_captured_scripts):
            try:
                if not getattr(comp, "_captured", False):
                    comp.set_mouse_captured(True)
            except Exception:
                log_ignored("editor.play: recapture script cursor")
        self._play_captured_scripts = []
        Input._mouse_delta = (0, 0)
        try:
            self._viewport.setFocus()
        except Exception:
            log_ignored("editor.play: refocus viewport")
        self._sync_play_cursor()

    def _play_cursor_is_released(self) -> bool:
        return bool(getattr(self, "_playing", False) and getattr(self, "_play_cursor_released", False))
