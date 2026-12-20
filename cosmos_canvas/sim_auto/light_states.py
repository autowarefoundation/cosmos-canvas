# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traffic-light states for the WSM control, from Autoware's traffic-signal topic.

carla_canvas does not send the lights' states. autoware_carla_interface_v2 publishes
CARLA's states to Autoware as ``autoware_perception_msgs/TrafficLightGroupArray``,
one group per lanelet2 traffic-light regulatory element. With the heads drawn from
the lanelet2 map (lanelet2_lights.py), each group's state colours the heads its
regulatory element refers to: WSM v4 paints a head's front face in its state's
colour (NVIDIA's LightNet state names, collapsed to red / yellow / green / unknown).

The states are read over DDS with the cyclonedds package (light_dds_types.py), as
carla_canvas publishes the cameras with ``ros.backend: cyclonedds``: no ROS
installation. A chunk's control frames take the latest message at the moment they
are drawn. A head that no message has named is ``unknown``.

For offline replays and tests, a schedule sets every head to one state at a time
instead (``ScheduledLightStates``).
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path

log = logging.getLogger("cosmos_canvas.sim_auto")

# autoware_perception_msgs/TrafficLightElement
_COLOURS = {1: "red", 2: "yellow", 3: "green"}
_ARROWS = {2: "left_arrow", 3: "right_arrow", 4: "up_arrow"}
_CIRCLE, _SOLID_OFF = 1, 1
_LIT = {2, 3}  # SOLID_ON, FLASHING
#: the more restrictive state wins where two groups share a head
_RANK = {"red": 3, "yellow": 2, "green": 1}

#: WSM state -> the colour family the cookbook paints it in (and ``stateless``, painted dark)
LEGACY_STATE_MAP = {"unknown": "unknown", **{f"{c}_solid": c for c in _COLOURS.values()},
                    **{f"{c}_{a}": c for c in _COLOURS.values() for a in _ARROWS.values()}}


def group_state(elements: Iterable) -> str:
    """One group's WSM state from its elements (``color``, ``shape``, ``status``).

    A lit circle (on or flashing) gives ``<colour>_solid``; otherwise the first lit arrow gives
    ``<colour>_<direction>_arrow``. Lights all off: ``stateless``. Nothing known, or no lit light
    whose status is known: ``unknown``.
    """
    elements = list(elements)
    lit = [e for e in elements if int(e.status) in _LIT and int(e.color) in _COLOURS]
    for e in lit:
        if int(e.shape) == _CIRCLE:
            return f"{_COLOURS[int(e.color)]}_solid"
    for e in lit:
        if int(e.shape) in _ARROWS:
            return f"{_COLOURS[int(e.color)]}_{_ARROWS[int(e.shape)]}"
    if elements and all(int(e.status) == _SOLID_OFF for e in elements):
        return "stateless"
    return "unknown"


def head_states(group_states: Mapping[int, str], groups: Mapping[int, list[str]]) -> dict[str, str]:
    """Head feature id -> state. Where groups that share a head disagree, the more restrictive state wins."""
    heads: dict[str, str] = {}
    for group_id, state in group_states.items():
        for head in groups.get(int(group_id), []):
            old = heads.get(head)
            if old is None or _RANK.get(state.split("_")[0], 0) > _RANK.get(old.split("_")[0], 0):
                heads[head] = state
    return heads


def _feature_id(label: dict) -> str:
    attributes = label["labelData"]["shape3d"]["attributes"]
    return next(a["text"] for a in attributes if a.get("name") == "feature_id")


def status_dict(labels: list[dict], states: Mapping[str, str]) -> dict[str, dict]:
    """The cookbook's per-frame status record (one frame) for the clip's ``3d_traffic_lights`` labels."""
    out = {}
    for index, label in enumerate(labels):
        feature_id = _feature_id(label)
        out[str(index)] = {"feature_id": feature_id, "state": [states.get(feature_id, "unknown")]}
    return out


class ScheduledLightStates:
    """Every head in one state at a time, from ``schedule``: ``[[start_seconds, state], ...]`` in the rollout's
    time, optionally repeated every ``repeat_after`` seconds. For offline replays and tests."""

    def __init__(self, schedule: list, heads: Iterable[str], repeat_after: float | None = None) -> None:
        steps = sorted((float(t), str(state)) for t, state in schedule)
        if not steps:
            raise ValueError("traffic_light_states.schedule is empty")
        for _, state in steps:
            if state not in LEGACY_STATE_MAP and state != "stateless":
                raise ValueError(f"traffic_light_states.schedule: unknown state {state!r}")
        if repeat_after is not None and float(repeat_after) <= steps[-1][0]:
            raise ValueError("traffic_light_states.repeat_after must come after the schedule's last step")
        self.steps, self.repeat = steps, (float(repeat_after) if repeat_after else None)
        self.head_ids = sorted(set(heads))
        self._last: str | None = None

    def state_at(self, t: float) -> str:
        if self.repeat:
            t = t % self.repeat
        state = self.steps[0][1]  # before the first step: its state
        for start, step_state in self.steps:
            if t + 1e-9 >= start:
                state = step_state
        return state

    def heads(self, t: float = 0.0) -> dict[str, str]:
        state = self.state_at(t)
        if state != self._last:
            log.info("traffic-light heads: all %d %s from %.2f s (schedule)", len(self.head_ids), state, t)
            self._last = state
        return dict.fromkeys(self.head_ids, state)

    def close(self) -> None:
        pass


def dds_topic_name(topic: str) -> str:
    """ROS 2's DDS topic name: "rt" + the ROS name."""
    return "rt" + (topic if topic.startswith("/") else "/" + topic)


class TopicLightStates:
    """Reads a ``TrafficLightGroupArray`` ROS 2 topic over DDS with the cyclonedds package,
    as carla_canvas's ``ros.backend: cyclonedds`` publishes: no ROS installation.

    Autoware's nodes must be on a DDS middleware (rmw_cyclonedds_cpp) in the same
    ``ROS_DOMAIN_ID``; ``CYCLONEDDS_URI`` configures the transport, as for them. The
    reader is best effort, volatile and keeps the last message, so any publisher's QoS
    matches. ``heads`` takes what has arrived since the last call.
    """

    def __init__(self, topic: str, groups: Mapping[int, list[str]], domain_id: int | None = None) -> None:
        try:
            from cyclonedds.core import Policy, Qos
            from cyclonedds.domain import DomainParticipant
            from cyclonedds.sub import DataReader
            from cyclonedds.topic import Topic
        except ImportError as error:
            raise ImportError("traffic_light_states from a topic needs the cyclonedds package "
                              "(pip install 'cosmos-canvas[ros]')") from error
        from .light_dds_types import TrafficLightGroupArray

        if domain_id is None:
            domain_id = int(os.environ.get("ROS_DOMAIN_ID", "0") or 0)
        self.topic, self.groups, self.domain_id = topic, dict(groups), domain_id
        self._type = TrafficLightGroupArray
        self._lock = threading.Lock()
        self._heads: dict[str, str] = {}
        self._summary = ""
        self._unreadable = False
        qos = Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile, Policy.History.KeepLast(1))
        self._participant = DomainParticipant(domain_id)
        self._topic = Topic(self._participant, dds_topic_name(topic), TrafficLightGroupArray, qos=qos)
        self._reader = DataReader(self._participant, self._topic, qos=qos)
        log.info("traffic-light states from %s (DDS domain %d, %d groups)", topic, domain_id, len(self.groups))

    def _take(self) -> None:
        try:
            samples = self._reader.take(N=16)
        except Exception as error:  # noqa: BLE001 -- a message of another layout must not stop the rendering
            if not self._unreadable:
                log.warning("traffic-light states: cannot read %s (%s); it needs autoware_msgs 1.8.0 or later. "
                            "Keeping the last states", self.topic, error)
                self._unreadable = True
            return
        latest = next((s for s in reversed(samples) if isinstance(s, self._type)), None)
        if latest is not None:
            self._on_message(latest)

    def _on_message(self, msg) -> None:
        states = {int(g.traffic_light_group_id): group_state(g.elements) for g in msg.traffic_light_groups}
        heads = head_states(states, self.groups)
        counts: dict[str, int] = {}
        for state in heads.values():
            counts[state] = counts.get(state, 0) + 1
        summary = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
        self._heads = heads
        if summary != self._summary:
            log.info("traffic-light heads: %s", summary or "none named")
            self._summary = summary

    def heads(self, t: float = 0.0) -> dict[str, str]:  # the latest message, whatever the time
        with self._lock:
            if self._reader is not None:
                self._take()
            return dict(self._heads)

    def close(self) -> None:
        with self._lock:
            entities = (self._reader, self._topic, self._participant)
            self._reader = self._topic = self._participant = None
        # cyclonedds keeps its entities in a registry until they are deleted
        for entity in entities:
            if entity is not None:
                entity.__del__()


def open_light_states(option: str | Mapping, osm_path: str | Path) -> ScheduledLightStates | TopicLightStates:
    """The renderer's ``traffic_light_states`` for the heads drawn from a lanelet2 map: a ROS 2 topic
    (``TopicLightStates``; the map's regulatory elements name the heads), or ``{schedule, repeat_after}``
    (``ScheduledLightStates`` over every head the map draws, whether a regulatory element refers to it or not).
    """
    from .lanelet2_lights import light_groups, light_labels

    if isinstance(option, Mapping):
        heads = [_feature_id(label) for label in light_labels(osm_path)]
        return ScheduledLightStates(option.get("schedule", []), heads, option.get("repeat_after"))
    return TopicLightStates(str(option), light_groups(osm_path))
