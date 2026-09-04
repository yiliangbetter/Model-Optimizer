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

"""Replay a preprocessed PTv3 frame while the Q/DQ autotuner benchmarks candidates.

The autotuner scores every candidate Q/DQ placement by building a TensorRT engine
and timing it. Its default input policy is to pin every dynamic dimension to 1 and
fill every input with ``np.random.randn``, which PTv3 cannot survive: the encoder's
windowed attention gathers along a serialization axis, so a one-voxel network fails
to build at all, every candidate scores ``inf``, and the search degenerates. Feeding
one real frame gives the benchmark the voxel counts, serialization codes and pooling
indices the deployed engine actually sees.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

from modelopt.onnx.quantization.autotune import workflows

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = ["frame_shaped_autotune", "median_frame"]


def median_frame(calibration_dir: Path) -> Path:
    """Return the calibration batch of median size, by total element count.

    Autotune measures a single static shape, so a typical frame represents the
    deployed workload better than the first or the largest one.
    """
    frames = sorted(calibration_dir.glob("*.npz"))
    if not frames:
        raise FileNotFoundError(f"No .npz calibration batches found in {calibration_dir}")

    def total_elements(path: Path) -> int:
        with np.load(path) as batch:
            return sum(int(batch[name].size) for name in batch.files)

    return sorted(frames, key=total_elements)[len(frames) // 2]


def _replay_frame(benchmark: Any, feed: dict[str, np.ndarray]) -> None:
    """Pin the benchmark to the frame's shapes and feed it the frame's values."""
    for name, array in feed.items():
        shape = list(array.shape)
        benchmark.set_shapes(name, shape, shape, shape)

    # TensorRTPyBenchmark exposes no hook for input values, so the buffer filling
    # is wrapped to overwrite the random contents it stages for every input.
    allocate_buffers = benchmark._allocate_buffers

    def allocate_from_frame(engine: Any, context: Any) -> tuple[list[dict], list[dict]]:
        inputs, outputs = allocate_buffers(engine, context)
        for buffer in inputs:
            host = buffer["host"].numpy()
            values = np.ascontiguousarray(feed[buffer["name"]]).reshape(-1)
            host[:] = values.astype(host.dtype, copy=False)
        return inputs, outputs

    benchmark._allocate_buffers = allocate_from_frame


@contextmanager
def frame_shaped_autotune(feed: dict[str, np.ndarray]) -> Iterator[None]:
    """Make autotune benchmark one preprocessed frame instead of one-voxel noise.

    Args:
        feed: One frame's inputs, keyed by graph input name.
    """
    init_benchmark_instance = workflows.init_benchmark_instance

    def init_replaying_frame(*args: Any, **kwargs: Any) -> Any:
        benchmark = init_benchmark_instance(*args, **kwargs)
        if benchmark is not None:
            _replay_frame(benchmark, feed)
        return benchmark

    workflows.init_benchmark_instance = init_replaying_frame
    try:
        yield
    finally:
        workflows.init_benchmark_instance = init_benchmark_instance
