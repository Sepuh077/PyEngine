"""Tests for Scene3D light caching and invalidation."""
from engine.d3 import Scene3D, DirectionalLight3D, PointLight3D
from engine.gameobject import GameObject


def test_light_cache_add_remove_and_clear():
    scene = Scene3D()
    assert scene.light is None
    assert scene.get_all_directional_lights() == []
    assert scene.get_all_point_lights() == []
    assert scene._lights_dirty is False

    dl_go = GameObject("Sun")
    dl = DirectionalLight3D(cast_shadows=True)
    dl_go.add_component(dl)
    scene.add_object(dl_go)
    assert scene._lights_dirty is True
    assert scene.light is dl
    assert scene.get_all_directional_lights() == [dl]
    assert scene.get_shadow_casting_lights() == [dl]
    assert scene._lights_dirty is False

    pl_go = GameObject("Lamp")
    pl = PointLight3D(cast_shadows=True)
    pl_go.add_component(pl)
    scene.add_object(pl_go)
    assert scene.get_all_point_lights() == [pl]
    assert scene.get_shadow_casting_lights() == [dl, pl]

    scene.remove_object(pl_go)
    assert scene.get_all_point_lights() == []
    assert scene.get_shadow_casting_lights() == [dl]

    scene.clear_objects()
    assert scene.light is None
    assert scene.get_all_directional_lights() == []
    assert scene.get_all_point_lights() == []


def test_light_cache_invalidates_on_component_add_remove():
    scene = Scene3D()
    go = GameObject("DynamicHolder")
    scene.add_object(go)
    assert scene.get_all_point_lights() == []
    assert scene._lights_dirty is False

    pl = PointLight3D(cast_shadows=False)
    go.add_component(pl)
    assert scene._lights_dirty is True
    assert scene.get_all_point_lights() == [pl]
    assert scene.get_shadow_casting_lights() == []

    # Dynamic cast_shadows toggle works without rebuilding object list
    pl.cast_shadows = True
    assert scene.get_shadow_casting_lights() == [pl]

    go.remove_component(pl)
    assert scene._lights_dirty is True
    assert scene.get_all_point_lights() == []
    assert scene.get_shadow_casting_lights() == []


def test_light_cache_handles_direct_objects_list_append():
    scene = Scene3D()
    assert scene.get_all_point_lights() == []
    go = GameObject("DirectAppend")
    pl = PointLight3D()
    go.add_component(pl)
    scene.objects.append(go)
    assert scene.get_all_point_lights() == [pl]
