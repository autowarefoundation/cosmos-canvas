# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traffic-light states from Autoware's traffic-signal messages, for the WSM control."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cosmos_canvas.sim_auto.lanelet2_lights import (
    light_groups,
    light_labels,
    replace_traffic_lights,
)
from cosmos_canvas.sim_auto.light_states import (
    LEGACY_STATE_MAP,
    group_state,
    head_states,
    status_dict,
)

# Two heads; regulatory element 100 refers to both, 101 to the second only.
OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="0" lon="0"><tag k="local_x" v="20.0"/><tag k="local_y" v="0.5"/><tag k="ele" v="4.0"/></node>
  <node id="2" lat="0" lon="0"><tag k="local_x" v="20.0"/><tag k="local_y" v="-0.5"/><tag k="ele" v="4.0"/></node>
  <node id="3" lat="0" lon="0"><tag k="local_x" v="20.0"/><tag k="local_y" v="-3.0"/><tag k="ele" v="5.0"/></node>
  <node id="4" lat="0" lon="0"><tag k="local_x" v="20.0"/><tag k="local_y" v="-4.0"/><tag k="ele" v="5.0"/></node>
  <node id="5" lat="0" lon="0"><tag k="local_x" v="15.0"/><tag k="local_y" v="2.0"/><tag k="ele" v="0.0"/></node>
  <node id="6" lat="0" lon="0"><tag k="local_x" v="15.0"/><tag k="local_y" v="-5.0"/><tag k="ele" v="0.0"/></node>
  <way id="10"><nd ref="1"/><nd ref="2"/><tag k="type" v="traffic_light"/><tag k="height" v="1.2"/></way>
  <way id="11"><nd ref="3"/><nd ref="4"/><tag k="type" v="traffic_light"/><tag k="height" v="1.2"/></way>
  <way id="12"><nd ref="5"/><nd ref="6"/><tag k="type" v="stop_line"/></way>
  <relation id="100"><member type="way" role="refers" ref="10"/><member type="way" role="refers" ref="11"/>
    <member type="way" role="ref_line" ref="12"/>
    <tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/></relation>
  <relation id="101"><member type="way" role="refers" ref="11"/><member type="way" role="ref_line" ref="12"/>
    <tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/></relation>
</osm>
"""


def _osm(tmp_path: Path) -> Path:
    path = tmp_path / "lanelet2_map.osm"
    path.write_text(OSM)
    return path


def _element(color: int, shape: int = 1, status: int = 2) -> SimpleNamespace:
    return SimpleNamespace(color=color, shape=shape, status=status)


def test_a_group_names_the_heads_its_regulatory_element_refers_to(tmp_path: Path) -> None:
    assert light_groups(_osm(tmp_path)) == {100: ["lanelet2/10", "lanelet2/11"], 101: ["lanelet2/11"]}


def test_elements_become_lightnet_states() -> None:
    assert group_state([_element(1)]) == "red_solid"
    assert group_state([_element(2)]) == "yellow_solid"
    assert group_state([_element(3)]) == "green_solid"
    assert group_state([_element(3, shape=3)]) == "green_right_arrow"
    assert group_state([_element(1), _element(3, shape=2)]) == "red_solid"  # the circle first
    assert group_state([_element(1, status=1)]) == "stateless"
    assert group_state([_element(2, status=3)]) == "yellow_solid"  # flashing: drawn lit
    assert group_state([_element(3, status=0)]) == "unknown"  # status unknown: not lit
    assert group_state([]) == "unknown"
    assert group_state([_element(0)]) == "unknown"
    assert set(LEGACY_STATE_MAP.values()) == {"red", "yellow", "green", "unknown"}


def test_a_shared_head_takes_the_more_restrictive_state(tmp_path: Path) -> None:
    groups = light_groups(_osm(tmp_path))
    assert head_states({100: "green_solid", 101: "red_solid"}, groups) == {
        "lanelet2/10": "green_solid", "lanelet2/11": "red_solid"}
    assert head_states({101: "unknown", 100: "green_solid"}, groups)["lanelet2/11"] == "green_solid"
    assert head_states({7: "red_solid"}, groups) == {}  # a group the map does not have


def test_the_status_record_follows_the_labels_order(tmp_path: Path) -> None:
    labels = light_labels(_osm(tmp_path))
    record = status_dict(labels, {"lanelet2/11": "red_solid"})
    assert record == {"0": {"feature_id": "lanelet2/10", "state": ["unknown"]},
                      "1": {"feature_id": "lanelet2/11", "state": ["red_solid"]}}


def test_the_cookbook_paints_the_states(tmp_path: Path) -> None:
    cli = pytest.importorskip("cosmos_auto.wm.cli")
    from cosmos_auto.wm import minimap_utils

    root, clip = tmp_path / "rds_hq", "clip"
    replace_traffic_lights(root, clip, _osm(tmp_path))
    _, _, to_rgb, _ = cli.prepare_traffic_light_status_data(
        str(root / "3d_traffic_lights" / f"{clip}.tar"), str(root / "none.tar"), "v4")
    housing = np.array(to_rgb.get("front_housing", to_rgb["back"])) / 255.0
    for state, colour in (("red_solid", "red"), ("green_solid", "green"), ("unknown", "unknown")):
        face, _, _ = minimap_utils._wmv4_tl_render_spec(state, LEGACY_STATE_MAP, to_rgb, housing)
        np.testing.assert_allclose(face, np.array(to_rgb[colour]) / 255.0)


def test_a_schedule_sets_every_head_and_repeats() -> None:
    from cosmos_canvas.sim_auto.light_states import ScheduledLightStates

    lights = ScheduledLightStates([[0, "red_solid"], [3, "green_solid"], [6, "yellow_solid"]], ["a", "b"],
                                  repeat_after=9)
    assert lights.heads(0.0) == {"a": "red_solid", "b": "red_solid"}
    assert lights.state_at(2.99) == "red_solid"
    assert lights.state_at(3.0) == "green_solid"
    assert lights.state_at(8.0) == "yellow_solid"
    assert lights.state_at(9.5) == "red_solid"  # repeated
    assert ScheduledLightStates([[0, "unknown"]], ["a"]).heads(100.0) == {"a": "unknown"}


def test_a_schedule_sets_every_head_the_map_draws(tmp_path: Path) -> None:
    from cosmos_canvas.sim_auto.light_states import open_light_states

    # a third head that no regulatory element refers to
    osm = tmp_path / "lanelet2_map.osm"
    osm.write_text(OSM.replace("</osm>", """  <node id="7" lat="0" lon="0"><tag k="local_x" v="30.0"/><tag k="local_y" v="0.5"/><tag k="ele" v="4.0"/></node>
  <node id="8" lat="0" lon="0"><tag k="local_x" v="30.0"/><tag k="local_y" v="-0.5"/><tag k="ele" v="4.0"/></node>
  <way id="13"><nd ref="7"/><nd ref="8"/><tag k="type" v="traffic_light"/><tag k="height" v="1.2"/></way>
</osm>"""))
    lights = open_light_states({"schedule": [[0, "red_solid"]]}, osm)
    assert lights.heads(0.0) == dict.fromkeys(["lanelet2/10", "lanelet2/11", "lanelet2/13"], "red_solid")


def test_a_schedule_with_an_unknown_state_is_refused() -> None:
    from cosmos_canvas.sim_auto.light_states import ScheduledLightStates

    with pytest.raises(ValueError, match="unknown state"):
        ScheduledLightStates([[0, "purple"]], ["a"])
    with pytest.raises(ValueError, match="repeat_after"):
        ScheduledLightStates([[0, "red_solid"], [5, "green_solid"]], ["a"], repeat_after=4)


def test_ros_topics_get_the_dds_prefix() -> None:
    from cosmos_canvas.sim_auto.light_states import dds_topic_name

    assert dds_topic_name("/perception/traffic_signals") == "rt/perception/traffic_signals"
    assert dds_topic_name("traffic_signals") == "rt/traffic_signals"


def _group_array(types, groups: dict[int, int]):
    """A TrafficLightGroupArray: group id -> the colour of its one lit circle."""
    return types.TrafficLightGroupArray(
        stamp=types.Time(sec=1, nanosec=0),
        traffic_light_groups=[types.TrafficLightGroup(
            traffic_light_group_id=group_id,
            elements=[types.TrafficLightElement(color=color, shape=1, status=2, confidence=1.0)],
            predictions=[]) for group_id, color in groups.items()])


def _heads_until(lights, expected: dict, seconds: float = 10.0) -> dict:
    deadline = time.monotonic() + seconds
    heads = lights.heads()
    while heads != expected and time.monotonic() < deadline:
        time.sleep(0.05)
        heads = lights.heads()
    return heads


def test_a_topic_message_colours_the_heads_over_dds(tmp_path: Path) -> None:
    pytest.importorskip("cyclonedds")
    from cyclonedds.core import Policy, Qos
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.pub import DataWriter
    from cyclonedds.topic import Topic
    from cyclonedds.util import duration

    from cosmos_canvas.sim_auto import light_dds_types as types
    from cosmos_canvas.sim_auto.light_states import TopicLightStates, dds_topic_name

    domain = 100 + os.getpid() % 100  # away from other tests' and ROS 2's default domains
    lights = TopicLightStates("/test/traffic_signals", light_groups(_osm(tmp_path)), domain_id=domain)
    try:
        assert lights.heads() == {}  # nothing yet
        # as Autoware's publisher: reliable, keep last 1
        qos = Qos(Policy.Reliability.Reliable(duration(seconds=1)), Policy.History.KeepLast(1))
        participant = DomainParticipant(domain)
        topic = Topic(participant, dds_topic_name("/test/traffic_signals"), types.TrafficLightGroupArray, qos=qos)
        writer = DataWriter(participant, topic, qos=qos)
        writer.write(_group_array(types, {100: 3, 101: 1}))  # 100 green, 101 red: the shared head is red
        expected = {"lanelet2/10": "green_solid", "lanelet2/11": "red_solid"}
        assert _heads_until(lights, expected) == expected
        writer.write(_group_array(types, {100: 3}))
        expected = {"lanelet2/10": "green_solid", "lanelet2/11": "green_solid"}
        assert _heads_until(lights, expected) == expected
        assert lights.heads() == expected  # nothing new: the last states
    finally:
        lights.close()
    assert lights.heads() == expected  # closed: the last states, nothing read


def test_a_message_that_does_not_read_keeps_the_last_states(caplog: pytest.LogCaptureFixture) -> None:
    from cosmos_canvas.sim_auto.light_states import TopicLightStates

    class Unreadable:
        def take(self, N: int = 1) -> list:
            raise ValueError("buffer too short")

    lights = TopicLightStates.__new__(TopicLightStates)  # no DDS: the reader is the fake
    lights.topic, lights.groups, lights._type = "/t", {100: ["a"]}, object
    lights._lock, lights._summary, lights._unreadable = threading.Lock(), "", False
    lights._heads, lights._reader = {"a": "red_solid"}, Unreadable()
    with caplog.at_level(logging.WARNING, logger="cosmos_canvas.sim_auto"):
        assert lights.heads() == {"a": "red_solid"}
        assert lights.heads() == {"a": "red_solid"}
    assert len(caplog.records) == 1  # warned once
    assert "autoware_msgs 1.8.0" in caplog.messages[0]


def test_the_renderer_takes_the_heads_of_a_new_map(tmp_path: Path) -> None:
    pytest.importorskip("cosmos_auto")  # the renderer's lenses
    from carla_canvas import WorldInfo

    from cosmos_canvas.sim_auto.renderer import GENERATED_SIZE, Cosmos3Renderer

    renderer = Cosmos3Renderer({"engine": "flashdreams", "lanelet2_map": "lanelet2_map.osm",
                                "traffic_light_states": {"schedule": [[0, "red_solid"]]}})
    renderer._export_rdshq = lambda xodr: (tmp_path / "rds_hq" / str(len(xodr)), "clip")
    renderer._load_stream = lambda world: SimpleNamespace(size=GENERATED_SIZE[renderer.resolution],
                                                          reset=lambda: None)
    renderer._lidar_grid = object()  # no LiDAR here
    town_a, town_b = tmp_path / "a", tmp_path / "b"
    town_a.mkdir()
    town_b.mkdir()
    _osm(town_a)
    (town_b / "lanelet2_map.osm").write_text(OSM.replace('way id="10"', 'way id="20"'))
    renderer.load_world(WorldInfo("Carla/Maps/A", 1, {}, base_dir=town_a, opendrive="<OpenDRIVE/>"))
    assert set(renderer._light_states.heads(0.0)) == {"lanelet2/10", "lanelet2/11"}
    renderer.load_world(WorldInfo("Carla/Maps/B", 1, {}, base_dir=town_b, opendrive="<OpenDRIVE />"))
    assert set(renderer._light_states.heads(0.0)) == {"lanelet2/20", "lanelet2/11"}
    renderer.close()
    assert renderer._light_states is None
