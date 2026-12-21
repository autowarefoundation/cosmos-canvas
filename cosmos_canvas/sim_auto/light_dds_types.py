# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``autoware_perception_msgs/TrafficLightGroupArray`` as CycloneDDS IDL types, with
ROS 2's DDS type names (``<package>::msg::dds_::<Name>_``), so the renderer reads the
topic Autoware's nodes publish without a ROS installation. Imported only by
light_states.TopicLightStates (it needs the cyclonedds package).

The layout is the one of autoware_msgs 1.8.0 and later (``TrafficLightGroup`` with
``predictions``). ROS 2 sends no type description that a reader could check: a
message of another layout does not read (light_states.py logs it and keeps the last
states).

No ``from __future__ import annotations`` here: cyclonedds resolves the field types
from this module's globals.
"""

from dataclasses import dataclass

from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import float32, int32, int64, sequence, uint8, uint32


@dataclass
class Time(IdlStruct, typename="builtin_interfaces::msg::dds_::Time_"):
    sec: int32
    nanosec: uint32


@dataclass
class TrafficLightElement(IdlStruct, typename="autoware_perception_msgs::msg::dds_::TrafficLightElement_"):
    color: uint8
    shape: uint8
    status: uint8
    confidence: float32


@dataclass
class PredictedTrafficLightState(
        IdlStruct, typename="autoware_perception_msgs::msg::dds_::PredictedTrafficLightState_"):
    predicted_stamp: Time
    simultaneous_elements: sequence[TrafficLightElement]
    reliability: float32
    information_source: str


@dataclass
class TrafficLightGroup(IdlStruct, typename="autoware_perception_msgs::msg::dds_::TrafficLightGroup_"):
    traffic_light_group_id: int64
    elements: sequence[TrafficLightElement]
    predictions: sequence[PredictedTrafficLightState]


@dataclass
class TrafficLightGroupArray(IdlStruct, typename="autoware_perception_msgs::msg::dds_::TrafficLightGroupArray_"):
    stamp: Time
    traffic_light_groups: sequence[TrafficLightGroup]
