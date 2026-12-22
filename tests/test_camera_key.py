# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which Hyperion camera a CARLA camera on the ego stands for."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

# The renderer reads the cameras' default lenses from the cookbook's cosmos_auto.
pytest.importorskip("cosmos_auto")

from cosmos_canvas.sim_auto.renderer import Cosmos3Renderer  # noqa: E402
from cosmos_canvas.trajectory import Track  # noqa: E402


def _rollout() -> SimpleNamespace:
    ego = Track()
    ego.add(0.0, np.eye(4))
    return SimpleNamespace(ego=ego, sensors={}, camera_keys={}, last_time=0.0)


def _forward_camera(rollout: SimpleNamespace, actor_id: int, fov: str) -> SimpleNamespace:
    mount = Track()
    mount.add(0.0, np.eye(4))  # straight ahead
    rollout.sensors[actor_id] = mount
    return SimpleNamespace(attributes={"role_name": "", "fov": fov})


def test_two_forward_cameras_are_told_apart_by_their_fov() -> None:
    renderer = Cosmos3Renderer({"cameras": ["camera_front_wide_120fov", "camera_front_tele_30fov"]})
    rollout = _rollout()
    tele = _forward_camera(rollout, 1, "30.0")  # the first one seen is the tele
    wide = _forward_camera(rollout, 2, "120.0")
    rollout.camera_keys[1] = renderer._camera_key(tele, rollout, 1)
    rollout.camera_keys[2] = renderer._camera_key(wide, rollout, 2)
    assert rollout.camera_keys == {1: "camera_front_tele_30fov", 2: "camera_front_wide_120fov"}


def test_a_camera_without_a_known_fov_goes_by_its_yaw() -> None:
    renderer = Cosmos3Renderer({"cameras": ["camera_rear_tele_30fov", "camera_front_wide_120fov"]})
    rollout = _rollout()
    camera = _forward_camera(rollout, 1, "")
    assert renderer._camera_key(camera, rollout, 1) == "camera_front_wide_120fov"


def test_a_camera_that_is_no_generated_camera_is_left_out() -> None:
    renderer = Cosmos3Renderer({"cameras": ["camera_front_wide_120fov"]})
    rollout = _rollout()
    # e.g. Autoware's traffic-light camera, which carla_canvas does not render here
    traffic_light = _forward_camera(rollout, 1, "90.0")
    traffic_light.attributes.update(role_name="front", image_size_x="1920", image_size_y="1080")
    assert renderer._camera_key(traffic_light, rollout, 1) is None
    wide = _forward_camera(rollout, 2, "120.0")
    wide.attributes.update(image_size_x="832", image_size_y="480")
    assert renderer._camera_key(wide, rollout, 2) == "camera_front_wide_120fov"


def test_tracking_the_ego_skips_another_programs_camera() -> None:
    """Two cameras on the ego, the first not a generated camera: the second still gets
    the only generated camera, and asking for the first is a configuration error."""
    from carla_canvas.geometry import Transform
    from carla_canvas.scene import ActorInfo, ActorState, Scene

    from cosmos_canvas.sim_auto.renderer import _Rollout

    renderer = Cosmos3Renderer({"cameras": ["camera_front_wide_120fov"]})
    scene = Scene()
    scene.actors[10] = ActorInfo(10, "vehicle.lincoln.mkz")
    scene.actors[11] = ActorInfo(11, "sensor.camera.rgb", 10, {
        "role_name": "front", "image_size_x": "1920", "image_size_y": "1080", "fov": "90"})
    scene.actors[12] = ActorInfo(12, "sensor.camera.rgb", 10, {
        "role_name": "camera0", "image_size_x": "832", "image_size_y": "480", "fov": "120"})
    for actor_id in (10, 11, 12):
        scene.states[actor_id] = ActorState(Transform((0.0, 0.0, 1.5 if actor_id != 10 else 0.0)))
    rollout = _Rollout(t0=0.0, last_time=0.0, ego_id=10)
    renderer._track(rollout, scene, 0.0)
    assert rollout.camera_keys == {12: "camera_front_wide_120fov"}
    assert rollout.foreign == {11}
    # asked to render it anyway: refused, naming the cameras it could be
    renderer._advance = lambda scene, sensor_id: rollout
    view = SimpleNamespace(scene=scene, sensor_id=11, camera=SimpleNamespace(width=1920, height=1080, fov=90.0),
                           attributes=scene.actors[11].attributes)
    with pytest.raises(ValueError, match="none of the generated cameras: camera_front_wide_120fov"):
        renderer.render_camera(view)


OWN_LENS = {"width": 1280, "height": 704, "cx": 631.3, "cy": 358.0, "polynomial": [0.0, 563.9, -126.3, 687.8],
           "polynomial_type": "angle-to-pixeldistance", "linear_cde": [0.83, 0.0, 0.0]}


def test_a_lens_of_its_own_makes_the_camera_that_lens() -> None:
    renderer = Cosmos3Renderer({"resolution": "720", "engine": "flashdreams",
                                "lenses": {"camera_front_wide_120fov": OWN_LENS}})
    lens = renderer.lenses["camera_front_wide_120fov"]
    lens.check_camera(1280, 720, 120.0)
    assert lens.reference_poly == "angle_to_pixeldist"
    assert lens.principal_point[0] == pytest.approx(631.3 * 1310 / 1280 - 15 - 0.5, abs=1e-4)


def test_a_lens_is_for_a_generated_camera() -> None:
    with pytest.raises(ValueError, match="not among the cameras"):
        Cosmos3Renderer({"lenses": {"camera_cross_left_120fov": OWN_LENS}})
