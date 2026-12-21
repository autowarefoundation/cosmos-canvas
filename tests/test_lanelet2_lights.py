# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traffic-light heads from a lanelet2 map, as RDS-HQ cuboids."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from cosmos_canvas.sim_auto.lanelet2_lights import light_labels, replace_traffic_lights

# One head 20 m ahead of traffic driving along +x, its bottom edge 4 m up and 1 m wide:
# seen from that traffic, left is +y, so the edge runs from y = +0.5 to y = -0.5.
OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="0" lon="0"><tag k="local_x" v="20.0"/><tag k="local_y" v="0.5"/><tag k="ele" v="4.0"/></node>
  <node id="2" lat="0" lon="0"><tag k="local_x" v="20.0"/><tag k="local_y" v="-0.5"/><tag k="ele" v="4.0"/></node>
  <node id="3" lat="0" lon="0"><tag k="local_x" v="0.0"/><tag k="local_y" v="0.0"/><tag k="ele" v="0.0"/></node>
  <node id="4" lat="0" lon="0"><tag k="local_x" v="1.0"/><tag k="local_y" v="0.0"/><tag k="ele" v="0.0"/></node>
  <way id="10"><nd ref="1"/><nd ref="2"/><tag k="type" v="traffic_light"/><tag k="subtype" v="red_yellow_green"/>
    <tag k="height" v="1.2"/></way>
  <way id="11"><nd ref="3"/><nd ref="4"/><tag k="type" v="line_thin"/><tag k="subtype" v="solid"/></way>
</osm>
"""


def _write(tmp_path: Path, text: str = OSM) -> Path:
    path = tmp_path / "lanelet2_map.osm"
    path.write_text(text)
    return path


def test_a_head_hangs_where_the_map_has_it_and_faces_its_traffic(tmp_path: Path) -> None:
    (label,) = light_labels(_write(tmp_path))
    shape = label["labelData"]["shape3d"]
    assert shape["attributes"] == [{"name": "feature_id", "text": "lanelet2/10"}]
    v = np.array(shape["cuboid3d"]["vertices"])
    assert v.shape == (8, 3)
    np.testing.assert_allclose(v[:, 2].min(), 4.0)  # the line string is the bottom edge
    np.testing.assert_allclose(v[:, 2].max(), 5.2)  # plus its height
    np.testing.assert_allclose(sorted(set(np.round(v[:, 1], 6))), [-0.5, 0.5])  # as wide as the edge
    # RDS-HQ's front face [2, 3, 7, 6] is the one towards the traffic (-x), the back [0, 1, 5, 4] away from it
    np.testing.assert_allclose(v[[2, 3, 7, 6], 0], 19.85)
    np.testing.assert_allclose(v[[0, 1, 5, 4], 0], 20.15)


def test_the_layer_is_replaced_in_the_clip(tmp_path: Path) -> None:
    root, clip = tmp_path / "rds_hq", "clip"
    (root / "3d_traffic_lights").mkdir(parents=True)
    (root / "3d_traffic_lights" / f"{clip}.tar").write_bytes(b"roadgen's")
    assert replace_traffic_lights(root, clip, _write(tmp_path)) == 1
    with tarfile.open(root / "3d_traffic_lights" / f"{clip}.tar") as tar:
        assert tar.getnames() == [f"{clip}.traffic_lights.json"]
        labels = json.load(tar.extractfile(f"{clip}.traffic_lights.json"))["labels"]
    assert [label["labelData"]["shape3d"]["attributes"][0]["text"] for label in labels] == ["lanelet2/10"]


def test_the_cookbook_reads_the_layer(tmp_path: Path) -> None:
    cli = pytest.importorskip("cosmos_auto.wm.cli")
    root, clip = tmp_path / "rds_hq", "clip"
    replace_traffic_lights(root, clip, _write(tmp_path))
    positions, states, _, _ = cli.prepare_traffic_light_status_data(
        str(root / "3d_traffic_lights" / f"{clip}.tar"), str(root / "none.tar"), "v4")
    assert states is None
    assert [p["labelData"]["shape3d"]["attributes"][0]["text"] for p in positions] == ["lanelet2/10"]


def test_a_map_without_local_coordinates_is_refused(tmp_path: Path) -> None:
    text = OSM.replace('<tag k="local_x" v="20.0"/><tag k="local_y" v="0.5"/>', "")
    with pytest.raises(ValueError, match="local_x / local_y"):
        light_labels(_write(tmp_path, text))


def test_a_head_without_a_height_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no height"):
        light_labels(_write(tmp_path, OSM.replace('<tag k="height" v="1.2"/>', "")))
