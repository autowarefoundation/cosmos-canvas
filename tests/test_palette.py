# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""options.wsm_palette: a fine-tune's WSM colours (palette.py)."""

import json
import subprocess
import sys
import textwrap

import pytest

from cosmos_canvas.sim_auto.palette import TABLES, load_palette


def test_a_palette_needs_every_table(tmp_path) -> None:
    path = tmp_path / "palette.json"
    path.write_text(json.dumps({"_about": "x", **{t: {} for t in TABLES if t != "sign"}}))
    with pytest.raises(ValueError, match="no sign table"):
        load_palette(path)
    path.write_text(json.dumps({t: {} for t in TABLES}))
    assert set(load_palette(path)) == set(TABLES)


def test_applying_a_palette_repaints_every_loader() -> None:
    """In a process of its own: the palette changes cosmos_auto's colours for the whole process."""
    pytest.importorskip("cosmos_auto.wm.cli")
    code = textwrap.dedent("""
        import cosmos_auto.wm.bbox_utils as bu
        import cosmos_auto.wm.laneline_utils as lu
        import cosmos_auto.wm.minimap_utils as mu
        import cosmos_auto.wm.road_boundary_utils as rbu
        from cosmos_canvas.sim_auto.palette import apply_palette

        C = [7, 8, 9]
        loaders = {"hdmap": (mu.load_hdmap_colors, "v3"), "traffic_light": (mu.load_traffic_light_colors, "v4"),
                   "sign": (mu.load_sign_colors, "v4"), "road_marking": (mu.load_road_marking_colors, "v4")}
        pal = {t: {k: C for k in fn(v)} for t, (fn, v) in loaders.items()}
        pal["laneline"] = {k: C for k in lu.LANELINE_CONFIG}
        pal["road_boundary"] = {k: C for k in rbu._load_color_config()[0]}
        pal["bbox"] = {k: C for k in bu.load_bbox_colors("v3")}
        pal["bbox_edge"] = C
        assert apply_palette(pal) == []
        for t, (_, v) in loaders.items():
            fn = getattr(mu, {"hdmap": "load_hdmap_colors", "traffic_light": "load_traffic_light_colors",
                              "sign": "load_sign_colors", "road_marking": "load_road_marking_colors"}[t])
            assert all(c == C for c in fn(v).values()), t
        assert all(cfg["color"] == C for cfg in lu.LANELINE_CONFIG.values())
        assert all(s["rgb"] == C for s in rbu._load_color_config()[0].values())
        assert all(c in (C, [C, C]) for c in bu.load_bbox_colors("v3").values())
        assert apply_palette(pal) == []  # applying twice is harmless
        print("ok")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")
