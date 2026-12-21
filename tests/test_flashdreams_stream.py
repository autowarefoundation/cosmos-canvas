# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The FlashDreams engine's controls: shrunk the way the generated frames' lens says."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cosmos_canvas.sim_auto.flashdreams_stream import shrink_controls  # noqa: E402
from cosmos_canvas.sim_auto.sensors import WSM_SIZE  # noqa: E402


def _column_centre(image: torch.Tensor) -> float:
    """The brightness-weighted column of an ``[H, W, 3]`` uint8 image's middle row (pixel centres)."""
    row = image[image.shape[0] // 2, :, 0].to(torch.float64)
    return float((row * torch.arange(row.numel(), dtype=torch.float64)).sum() / row.sum())


def test_controls_keep_their_aspect_ratio_and_lose_their_sides() -> None:
    # GeneratedLens (and the framework engine) take the generated frame for the 1280x720 control
    # resized by max(480/720, 832/1280) and center-cropped to 832x480, not stretched to it.
    w, h = WSM_SIZE
    frames = torch.zeros((1, h, w, 3), dtype=torch.uint8)
    frames[0, :, 1000:1004] = 255  # pixel centres 1000..1003: continuous x 1002
    out = shrink_controls(frames, (480, 832))
    assert out.shape == (1, 480, 832, 3)
    scale = max(480 / h, 832 / w)
    expected = 1002 * scale - (w * scale - 832) / 2 - 0.5  # GeneratedLens.of's mapping, in pixel centres
    assert _column_centre(out[0]) == pytest.approx(expected, abs=0.5)  # stretched, it would be at 650.8


def test_rows_are_scaled_and_kept_whole() -> None:
    w, h = WSM_SIZE
    frames = torch.zeros((1, h, w, 3), dtype=torch.uint8)
    frames[0, 600:606] = 255  # continuous y 603
    out = shrink_controls(frames, (480, 832))
    rows = out[0, :, 416, 0].to(torch.float64)
    centre = float((rows * torch.arange(480, dtype=torch.float64)).sum() / rows.sum())
    assert centre == pytest.approx(603 * 480 / h - 0.5, abs=0.5)


def test_controls_at_the_generated_size_pass_through() -> None:
    frames = torch.randint(0, 256, (2, 480, 832, 4), dtype=torch.uint8)
    out = shrink_controls(frames, (480, 832))
    assert torch.equal(out, frames[..., :3])


def test_chunk_one_takes_no_controls_of_its_own() -> None:
    """Chunk 1's controls come with chunk 0's (lookahead); any other chunk needs its own."""
    from cosmos_canvas.sim_auto.flashdreams_stream import FlashDreamsStream

    stream = FlashDreamsStream.__new__(FlashDreamsStream)  # no model: the checks come first
    stream._reset_state()
    frames = torch.zeros((1, 12, 480, 832, 3), dtype=torch.uint8)
    stream.next_chunk = 1
    with pytest.raises(ValueError, match="chunk 1"):
        stream.step(frames)
    stream.next_chunk = 2
    with pytest.raises(ValueError, match="chunk 1"):
        stream.step(None)


def test_a_new_rollout_keeps_the_codec_weights_and_gets_new_caches(monkeypatch) -> None:
    """Restarting a rollout loads neither the Wan 2.2 encoder nor the TAEHV-super decoder again,
    and gives every camera's encode stream and the decoder a cache of their own."""
    import sys
    import types

    from cosmos_canvas.sim_auto.flashdreams_stream import FlashDreamsStream

    loads = {"encoder": 0, "decoder": 0}
    used = {"encoder": [], "decoder": []}  # the cache each call was given

    class Cache:
        pass

    class Encoder:
        def initialize_autoregressive_cache(self):
            return Cache()

        def __call__(self, clip, *, cache):
            used["encoder"].append(cache)
            return torch.zeros(1, 4, 1, 2, 2)

    class Decoder(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            loads["decoder"] += 1
            self.w = torch.nn.Parameter(torch.zeros(1))

        def prepare_cache(self):
            return Cache()

        def decode(self, z, *, cache):
            used["decoder"].append(cache)
            return torch.zeros(1)

    def load_encoder(**kwargs):
        loads["encoder"] += 1
        return Encoder(), torch.device("cpu")

    def chunk_decoder(step, *, len_t, num_views):
        return step

    fakes = {
        "cosmos3_nano_sim_auto": types.ModuleType("cosmos3_nano_sim_auto"),
        "cosmos3_nano_sim_auto.impl": types.ModuleType("cosmos3_nano_sim_auto.impl"),
        "cosmos3_nano_sim_auto.impl.decode": types.SimpleNamespace(multiview_chunk_decoder=chunk_decoder),
        "cosmos3_nano_sim_auto.inputs": types.SimpleNamespace(_load_control_encoder=load_encoder),
        "cosmos_interactive": types.ModuleType("cosmos_interactive"),
        "cosmos_interactive._taehv_super": types.SimpleNamespace(SuperTAEHV=Decoder),
        "cosmos_interactive._vae": types.SimpleNamespace(TAEW2_2_SUPER_CHECKPOINT="taehv.safetensors"),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    stream = FlashDreamsStream.__new__(FlashDreamsStream)
    stream.num_views, stream.device, stream._codec_weights = 2, "cpu", None

    def rollout():
        """Two chunks of a rollout: the caches each camera's stream and the decoder used."""
        streams, decode = stream._codecs(torch.float32)
        for _ in range(2):
            for encode in streams:
                encode(torch.zeros(1, 3, 2, 2))
            decode(torch.zeros(1))
        enc, dec = used["encoder"][-4:], used["decoder"][-2:]
        assert enc[0] is enc[2] and enc[1] is enc[3], "a camera keeps its cache from chunk to chunk"
        assert enc[0] is not enc[1], "each camera has a cache of its own"
        assert dec[0] is dec[1], "the decoder keeps its cache from chunk to chunk"
        return enc[:2], dec[0]

    first_enc, first_dec = rollout()
    second_enc, second_dec = rollout()
    assert loads == {"encoder": 1, "decoder": 1}
    assert all(a is not b for a in first_enc for b in second_enc) and first_dec is not second_dec
