# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""WSM colours other than cosmos_auto's defaults (``options.wsm_palette``).

NVIDIA's Sim-Auto checkpoints were trained on WSM controls drawn in cosmos_auto's default
colours. A fine-tune may have been trained on controls drawn with the same code but other
colours (for example blue lane lines and one flat colour per road-user class); its controls
must then be drawn in those colours, or the model reads them as something else.

A palette is a JSON object of colour tables, each value ``[r, g, b]``::

    {"hdmap": {...}, "laneline": {...}, "road_boundary": {...}, "road_marking": {...},
     "traffic_light": {...}, "sign": {...}, "bbox": {...}, "bbox_edge": [r, g, b]}

with the keys of cosmos_auto's own colour files (``cosmos_auto/wm/color_scheme/*.json``);
keys the palette leaves out keep cosmos_auto's colour. Keys starting with ``_`` are ignored.
"""

from __future__ import annotations

import copy
import functools
import json
import sys
from pathlib import Path

TABLES = ("hdmap", "laneline", "road_boundary", "road_marking", "traffic_light", "sign", "bbox")


def load_palette(path: str | Path) -> dict:
    """Read a palette file; every table must be there (``bbox_edge`` is optional)."""
    pal = json.loads(Path(path).read_text())
    missing = [t for t in TABLES if not isinstance(pal.get(t), dict)]
    if missing:
        raise ValueError(f"wsm_palette {path}: no {', '.join(missing)} table")
    return pal


def apply_palette(pal: dict) -> list[str]:
    """Point every colour loader of the imported cosmos_auto at ``pal``; return the keys kept upstream.

    The loaders read ``cosmos_auto/wm/color_scheme/*.json``: some at import (module-level dicts,
    updated in place here), the rest per call (functions, replaced in every cosmos_auto module
    that imported them). Box outlines are passed as a fixed ``edge_color=[200, 200, 200]`` and are
    switched to the palette's ``bbox_edge``. Applying twice is harmless.
    """
    import cosmos_auto.wm.bbox_utils as bu
    import cosmos_auto.wm.cli as cli
    import cosmos_auto.wm.laneline_utils as lu
    import cosmos_auto.wm.minimap_utils as mu
    import cosmos_auto.wm.road_boundary_utils as rbu

    missing: set[str] = set()

    def override(orig: dict, table: dict, label: str) -> dict:
        out = copy.deepcopy(orig)
        for key in out:
            if key in table:
                out[key] = list(table[key])
            else:
                missing.add(f"{label}.{key}")
        return out

    def wrap(fn, table, label):
        @functools.wraps(fn)
        def patched(*args, **kwargs):
            return override(fn(*args, **kwargs), table, label)

        patched.__wsm_palette__ = True
        return patched

    def bbox(fn):
        @functools.wraps(fn)
        def patched(*args, **kwargs):
            out = copy.deepcopy(fn(*args, **kwargs))
            for key, value in out.items():
                colour = pal["bbox"].get(key)
                if colour is None:
                    missing.add(f"bbox.{key}")
                elif isinstance(value[0], list):  # gradient: [back half, front half]
                    out[key] = [list(colour), list(colour)]
                else:
                    out[key] = list(colour)
            return out

        patched.__wsm_palette__ = True
        return patched

    funcs = {}
    for name, table, label in [
        ("load_hdmap_colors", pal["hdmap"], "hdmap"),
        ("load_traffic_light_colors", pal["traffic_light"], "traffic_light"),
        ("load_sign_colors", pal["sign"], "sign"),
        ("load_road_marking_colors", pal["road_marking"], "road_marking"),
    ]:
        fn = getattr(mu, name)
        funcs[name] = (fn, fn if getattr(fn, "__wsm_palette__", False) else wrap(fn, table, label))
    fn = bu.load_bbox_colors
    funcs["load_bbox_colors"] = (fn, fn if getattr(fn, "__wsm_palette__", False) else bbox(fn))
    for module in [m for n, m in list(sys.modules.items()) if n.startswith("cosmos_auto") and m is not None]:
        for name, (orig, new) in funcs.items():
            if getattr(module, name, None) is orig:
                setattr(module, name, new)

    for key, cfg in lu.LANELINE_CONFIG.items():
        if key in pal["laneline"]:
            cfg["color"] = list(pal["laneline"][key])
        else:
            missing.add(f"laneline.{key}")
    for table in (lu.LANELINE_TYPE_TO_RGB, mu.LANELINE_TYPE_TO_RGB):
        for key in table:
            if key in pal["laneline"]:
                table[key] = list(pal["laneline"][key])

    orig_rb = rbu._load_color_config
    if not getattr(orig_rb, "__wsm_palette__", False):

        def rb_config():
            config, by_subtype = orig_rb()
            config = copy.deepcopy(config)
            for group, settings in config.items():
                if group in pal["road_boundary"]:
                    settings["rgb"] = list(pal["road_boundary"][group])
                else:
                    missing.add(f"road_boundary.{group}")
            return config, by_subtype

        rb_config.__wsm_palette__ = True
        rbu._load_color_config = rb_config

    edge = pal.get("bbox_edge")
    if edge is not None and not getattr(cli.create_bbox_geometry_objects_for_frame, "__wsm_palette__", False):
        orig_boxes = cli.create_bbox_geometry_objects_for_frame

        @functools.wraps(orig_boxes)
        def boxes(*args, **kwargs):
            if list(kwargs.get("edge_color") or []) == [200, 200, 200]:
                kwargs["edge_color"] = list(edge)
            return orig_boxes(*args, **kwargs)

        boxes.__wsm_palette__ = True
        cli.create_bbox_geometry_objects_for_frame = boxes

    # run the loaders once so the keys that stay upstream are known now, not mid-rollout
    for name, (_, new) in funcs.items():
        if name != "load_bbox_colors":
            new("v4" if "traffic_light" in name or "sign" in name or "marking" in name else "v3")
    bu.load_bbox_colors("v3")
    rbu._load_color_config()
    return sorted(missing)
