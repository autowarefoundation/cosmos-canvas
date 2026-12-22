# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GeneratedLens: the F-theta lens of the generated frames, the cameras it refuses, and how a
control is fitted to the generated size (resized_crop)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from cosmos_canvas.sim_auto.controls import WSM_SIZE
from cosmos_canvas.sim_auto.sensors import GeneratedLens, cover_crop, resized_crop

#: An equidistant lens (radius = 400 px * angle) at 1277x720, as the cookbook's are rescaled.
FTHETA = SimpleNamespace(
    width=1277, height=720, _center=np.array([640.0, 362.0]), linear_cde=np.array([1.0, 0.0, 0.0]),
    _fw_poly=Polynomial([0.0, 400.0]), _bw_poly=Polynomial([0.0, 1 / 400.0]), _max_ray_angle=1.2)
SIZE = (480, 832)


def lens() -> GeneratedLens:
    return GeneratedLens.of(FTHETA, "camera_front_wide_120fov", SIZE)


def test_the_lens_is_the_control_lens_resized_and_cropped() -> None:
    rays = np.array([[math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)]
                     for t in (0.0, 0.3, 1.1) for p in (0.0, 1.0, -2.5)])
    # The lens' pixels, through the 1280x720 control, to the 832x480 crop (pixel centres).
    theta = np.arccos(rays[:, 2])
    unit = rays[:, :2] / np.maximum(np.linalg.norm(rays[:, :2], axis=1), 1e-12)[:, None]
    lens_px = FTHETA._center + 400.0 * theta[:, None] * unit
    s = max(SIZE[0] / WSM_SIZE[1], SIZE[1] / WSM_SIZE[0])
    x = lens_px[:, 0] * WSM_SIZE[0] / FTHETA.width * s - (WSM_SIZE[0] * s - SIZE[1]) / 2 - 0.5
    y = lens_px[:, 1] * WSM_SIZE[1] / FTHETA.height * s - (WSM_SIZE[1] * s - SIZE[0]) / 2 - 0.5
    np.testing.assert_allclose(lens().ray_to_pixel(rays), np.stack([x, y], 1), atol=1e-9)


def test_a_control_is_resized_to_cover_and_cropped_at_the_centre() -> None:
    assert resized_crop((720, 1280), (480, 832)) == ((480, 854), 0, 11)
    assert resized_crop((720, 1280), (720, 1280)) == ((720, 1280), 0, 0)
    assert resized_crop((720, 1280), (704, 1280)) == ((720, 1280), 8, 0)  # rows cropped instead


def test_the_two_polynomials_invert_each_other() -> None:
    lens_ = lens()
    angles = np.linspace(0, 1.2, 50)
    radii = np.polynomial.polynomial.polyval(angles, lens_.angle_to_pixeldist_poly)
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(radii, lens_.pixeldist_to_angle_poly), angles,
                               atol=1e-12)


def test_only_the_generated_image_is_a_camera() -> None:
    lens().check_camera(832, 480, 120.0)
    for width, height, fov in [(960, 540, 95.0), (832, 480, 90.0), (960, 604, 120.0)]:
        with pytest.raises(ValueError, match="image_size_x=832, image_size_y=480, fov=120"):
            lens().check_camera(width, height, fov)


def test_the_driver_camera_entry_carries_the_lens() -> None:
    entry = lens().as_driver_camera()
    assert (entry["image_width"], entry["image_height"], entry["fov"]) == (832, 480, 120.0)
    assert entry["lens"]["model"] == "ftheta"
    assert entry["lens"]["max_angle"] == pytest.approx(1.2)
    assert entry["lens"]["linear_cde"][0] == pytest.approx(1280 / 1277)


#: A vehicle's own equidistant lens at 1280x704 (``options.lenses``), x pixels 2% wider than y.
NATIVE = SimpleNamespace(
    width=1280, height=704, _center=np.array([631.3, 358.0]), linear_cde=np.array([0.98, 0.0, 0.0]),
    _fw_poly=Polynomial([0.0, 560.0]), _bw_poly=Polynomial([0.0, 1 / 560.0]), _max_ray_angle=1.3,
    reference_poly="fw")


def test_cover_crop_is_the_frameworks_resize_and_center_crop() -> None:
    assert cover_crop((1280, 704)) == (1310, 720, 15, 0)   # 720/704 to cover, 30 columns cropped
    assert cover_crop((1280, 720)) == (1280, 720, 0, 0)
    assert cover_crop((1920, 1280)) == (1280, 854, 0, 67)


@pytest.mark.parametrize("size", [(720, 1280), (480, 832)])
def test_a_native_lens_is_resized_to_cover_and_cropped(size: tuple[int, int]) -> None:
    rays = np.array([[math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)]
                     for t in (0.0, 0.3, 1.1) for p in (0.0, 1.0, -2.5)])
    theta = np.arccos(rays[:, 2])
    unit = rays[:, :2] / np.maximum(np.linalg.norm(rays[:, :2], axis=1), 1e-12)[:, None]
    offset = 560.0 * theta[:, None] * unit
    lens_px = NATIVE._center + np.stack([0.98 * offset[:, 0], offset[:, 1]], 1)
    # native 1280x704 -> covering 1310x720 -> its centre 1280x720 -> the generation size (pixel centres)
    s = max(size[0] / WSM_SIZE[1], size[1] / WSM_SIZE[0])
    x = (lens_px[:, 0] * 1310 / 1280 - 15) * s - (WSM_SIZE[0] * s - size[1]) / 2 - 0.5
    y = (lens_px[:, 1] * 720 / 704) * s - (WSM_SIZE[1] * s - size[0]) / 2 - 0.5
    native = GeneratedLens.of_native(NATIVE, "camera_front_wide_120fov", size)
    np.testing.assert_allclose(native.ray_to_pixel(rays), np.stack([x, y], 1), atol=1e-9)
    assert (native.width, native.height) == (size[1], size[0])
    assert native.reference_poly == "angle_to_pixeldist"
    native.check_camera(size[1], size[0], 120.0)
