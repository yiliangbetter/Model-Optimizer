# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from modelopt.onnx.quantization.autotune import workflows

_SCRIPT = Path(__file__).parents[3] / "examples/onnx_ptq/ptv3/autotune_frames.py"
_SPEC = importlib.util.spec_from_file_location("ptv3_autotune_frames", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_FRAMES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FRAMES)


class _FakeHost:
    """Stand-in for the pinned torch tensor the benchmark stages inputs in."""

    def __init__(self, size: int, dtype: np.dtype) -> None:
        self.array = np.full(size, -1, dtype=dtype)

    def numpy(self) -> np.ndarray:
        return self.array


class _FakeBenchmark:
    """Records set_shapes calls and hands out buffers like TensorRTPyBenchmark does."""

    def __init__(self, feed: dict[str, np.ndarray]) -> None:
        self.shapes: dict[str, tuple[list, list, list]] = {}
        self._feed = feed

    def set_shapes(self, name: str, min_shape: list, opt_shape: list, max_shape: list) -> None:
        self.shapes[name] = (min_shape, opt_shape, max_shape)

    def _allocate_buffers(self, engine: object, context: object) -> tuple[list[dict], list[dict]]:
        inputs = [
            {"name": name, "host": _FakeHost(array.size, array.dtype)}
            for name, array in self._feed.items()
        ]
        return inputs, []


def _write_frame(directory: Path, name: str, points: int) -> None:
    np.savez(
        directory / name,
        grid_coord=np.zeros((points, 3), dtype=np.int32),
        feat=np.zeros((points, 4), dtype=np.float32),
    )


def test_median_frame_picks_the_middle_batch_by_size(tmp_path):
    _write_frame(tmp_path, "frame_00000.npz", 10)
    _write_frame(tmp_path, "frame_00001.npz", 30)
    _write_frame(tmp_path, "frame_00002.npz", 20)

    assert _FRAMES.median_frame(tmp_path).name == "frame_00002.npz"


def test_median_frame_rejects_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"No \.npz calibration batches"):
        _FRAMES.median_frame(tmp_path)


def test_frame_replay_pins_shapes_and_feeds_real_values():
    feed = {
        "grid_coord": np.arange(6, dtype=np.int32).reshape(2, 3),
        "feat": np.arange(8, dtype=np.float32).reshape(2, 4),
    }
    benchmark = _FakeBenchmark(feed)

    _FRAMES._replay_frame(benchmark, feed)

    assert benchmark.shapes["grid_coord"] == ([2, 3], [2, 3], [2, 3])
    assert benchmark.shapes["feat"] == ([2, 4], [2, 4], [2, 4])

    inputs, _ = benchmark._allocate_buffers(None, None)
    staged = {buffer["name"]: buffer["host"].numpy() for buffer in inputs}
    np.testing.assert_array_equal(staged["grid_coord"], feed["grid_coord"].reshape(-1))
    np.testing.assert_array_equal(staged["feat"], feed["feat"].reshape(-1))


def test_frame_shaped_autotune_restores_the_original_initializer():
    original = workflows.init_benchmark_instance

    with _FRAMES.frame_shaped_autotune({"feat": np.zeros((1, 4), dtype=np.float32)}):
        assert workflows.init_benchmark_instance is not original

    assert workflows.init_benchmark_instance is original


def test_frame_shaped_autotune_installs_replay_on_the_new_instance():
    feed = {"feat": np.arange(4, dtype=np.float32).reshape(1, 4)}
    original = workflows.init_benchmark_instance
    workflows.init_benchmark_instance = lambda *args, **kwargs: _FakeBenchmark(feed)
    try:
        with _FRAMES.frame_shaped_autotune(feed):
            benchmark = workflows.init_benchmark_instance()
    finally:
        workflows.init_benchmark_instance = original

    assert benchmark.shapes["feat"] == ([1, 4], [1, 4], [1, 4])
    inputs, _ = benchmark._allocate_buffers(None, None)
    np.testing.assert_array_equal(inputs[0]["host"].numpy(), feed["feat"].reshape(-1))
