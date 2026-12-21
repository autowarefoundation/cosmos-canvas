# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traffic lights for the WSM control from a lanelet2 map's light heads.

CARLA's OpenDRIVE has each traffic light as one signal at the foot of its pole,
and roadgen exports it as a box standing on the ground there. The heads hang
3-5 m up, some of them on an arm over the lanes, and that is what the model saw
in training: RDS-HQ's ``3d_traffic_lights`` are the heads.

Autoware's lanelet2 map of the town has every head as a ``traffic_light`` line
string: its bottom edge, drawn left to right as seen by the traffic it faces,
with a ``height`` tag. Each becomes an upright cuboid of that width and height,
0.3 m thick, its front face (RDS-HQ's sign and signal cuboid order) towards that
traffic, and the cuboids replace roadgen's layer.

The map's ``local_x`` / ``local_y`` / ``ele`` are taken as the RDS-HQ map frame,
which is OpenDRIVE's (CARLA's x, -y, z). Autoware's lanelet2 maps of CARLA's
towns are drawn in that frame.
"""

from __future__ import annotations

import io
import json
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

LIGHT_THICKNESS_M = 0.3
LAYER = "3d_traffic_lights"


def upright_cuboid(start: np.ndarray, end: np.ndarray, height: float,
                   thickness: float = LIGHT_THICKNESS_M) -> list[list[float]] | None:
    """The 8 vertices of a head whose bottom edge runs from *start* to *end* (left to right, as seen).

    RDS-HQ order: local x is the outward normal of the front face (towards the
    traffic that sees it), y across the face, z up. None for a zero-width edge.
    """
    across = np.asarray(end, np.float64) - np.asarray(start, np.float64)
    across[2] = 0.0
    width = float(np.linalg.norm(across))
    if width < 1e-3:
        return None
    across /= width
    up = np.array([0.0, 0.0, 1.0])
    front = np.cross(across, up)  # left to right as seen: the normal points back at the viewer
    side = np.cross(up, front)
    centre = (np.asarray(start, np.float64) + np.asarray(end, np.float64)) / 2 + up * height / 2
    a, b, c = thickness / 2, width / 2, height / 2
    local = [(-a, -b, -c), (-a, b, -c), (a, b, -c), (a, -b, -c),
             (-a, -b, c), (-a, b, c), (a, b, c), (a, -b, c)]
    return [[float(v) for v in centre + x * front + y * side + z * up] for x, y, z in local]


def light_labels(osm_path: str | Path) -> list[dict[str, Any]]:
    """RDS-HQ ``3d_traffic_lights`` labels, one per ``traffic_light`` line string of a lanelet2 map."""
    root = ET.parse(osm_path).getroot()
    nodes: dict[str, tuple[float, float, float]] = {}
    for node in root.iter("node"):
        tags = {t.get("k"): t.get("v") for t in node.findall("tag")}
        if "local_x" in tags and "local_y" in tags:
            nodes[node.get("id")] = (float(tags["local_x"]), float(tags["local_y"]), float(tags.get("ele", 0.0)))
    labels = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        if tags.get("type") != "traffic_light":
            continue
        refs = [nd.get("ref") for nd in way.findall("nd")]
        missing = [ref for ref in (refs[0], refs[-1]) if ref not in nodes] if refs else ["(no nodes)"]
        if missing:
            raise ValueError(f"{osm_path}: traffic light {way.get('id')} has nodes without local_x / local_y "
                             f"({', '.join(missing)}): the map must be drawn in the town's local frame")
        height = float(tags.get("height") or 0.0)
        if height <= 0.0:
            raise ValueError(f"{osm_path}: traffic light {way.get('id')} has no height tag")
        vertices = upright_cuboid(np.array(nodes[refs[0]]), np.array(nodes[refs[-1]]), height)
        if vertices is None:
            continue
        labels.append({"labelData": {"shape3d": {
            "attributes": [{"name": "feature_id", "text": f"lanelet2/{way.get('id')}"}],
            "cuboid3d": {"vertices": vertices}}}})
    return labels


def light_groups(osm_path: str | Path) -> dict[int, list[str]]:
    """Each traffic-light regulatory element's heads (its ``refers`` members), as the labels' feature ids.

    Autoware's traffic-signal messages name a group by its regulatory element's id.
    """
    root = ET.parse(osm_path).getroot()
    lights = {way.get("id") for way in root.iter("way")
              if any(t.get("k") == "type" and t.get("v") == "traffic_light" for t in way.findall("tag"))}
    groups: dict[int, list[str]] = {}
    for relation in root.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in relation.findall("tag")}
        if tags.get("type") != "regulatory_element" or tags.get("subtype") != "traffic_light":
            continue
        heads = [f"lanelet2/{m.get('ref')}" for m in relation.findall("member")
                 if m.get("type") == "way" and m.get("role") == "refers" and m.get("ref") in lights]
        if heads:
            groups[int(relation.get("id"))] = heads
    return groups


def replace_traffic_lights(input_root: str | Path, clip: str, osm_path: str | Path) -> int:
    """Write the lanelet2 map's heads as the RDS-HQ clip's traffic-light layer; the number written."""
    labels = light_labels(osm_path)
    payload = json.dumps({"labels": labels}).encode()
    layer = Path(input_root) / LAYER
    layer.mkdir(parents=True, exist_ok=True)
    with tarfile.open(layer / f"{clip}.tar", "w") as tar:
        member = tarfile.TarInfo(f"{clip}.traffic_lights.json")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    return len(labels)
