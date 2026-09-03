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

_SCRIPT = Path(__file__).parents[3] / "examples/onnx_ptq/ptv3/benchmark.py"
_SPEC = importlib.util.spec_from_file_location("ptv3_benchmark", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_BENCHMARK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BENCHMARK)


def test_profile_shapes_covers_all_replay_batches():
    batches = [
        {"grid_coord": np.zeros((10, 3), dtype=np.int32), "feat": np.zeros((10, 4))},
        {"grid_coord": np.zeros((20, 3), dtype=np.int32), "feat": np.zeros((20, 4))},
        {"grid_coord": np.zeros((15, 3), dtype=np.int32), "feat": np.zeros((15, 4))},
    ]

    shapes = _BENCHMARK._profile_shapes(batches)

    assert shapes["grid_coord"] == ([10, 3], [15, 3], [20, 3])
    assert shapes["feat"] == ([10, 4], [15, 4], [20, 4])


def test_compare_outputs_reports_tensor_drift():
    result = _BENCHMARK._compare_outputs(
        {"feature": np.array([[1.0, 2.0]], dtype=np.float32)},
        {"feature": np.array([[1.5, 2.0]], dtype=np.float32)},
    )

    assert result["comparable"]
    assert result["tensors"]["feature"]["shape"] == [1, 2]
    assert result["tensors"]["feature"]["max_abs"] == 0.5
    assert result["tensors"]["feature"]["max_relative"] == 0.5
    assert result["tensors"]["feature"]["zero_baseline_elements"] == 0


def test_compare_outputs_excludes_zero_baseline_from_relative_error():
    """A zero baseline element must not blow up max_relative."""
    result = _BENCHMARK._compare_outputs(
        {"feature": np.array([[0.0, 4.0]], dtype=np.float32)},
        {"feature": np.array([[0.5, 5.0]], dtype=np.float32)},
    )

    tensor = result["tensors"]["feature"]
    # max_abs spans every element, so the 4.0 -> 5.0 drift dominates.
    assert tensor["max_abs"] == 1.0
    # Only the 4.0 -> 5.0 element contributes to the ratio: 1.0 / 4.0.
    assert tensor["max_relative"] == 0.25
    assert tensor["relative_elements"] == 1
    assert tensor["zero_baseline_elements"] == 1


def test_compare_outputs_reports_no_relative_error_for_all_zero_baseline():
    result = _BENCHMARK._compare_outputs(
        {"feature": np.zeros((1, 2), dtype=np.float32)},
        {"feature": np.array([[0.5, 0.5]], dtype=np.float32)},
    )

    tensor = result["tensors"]["feature"]
    assert tensor["max_relative"] is None
    assert tensor["relative_elements"] == 0
    assert tensor["zero_baseline_elements"] == 2


def test_compare_outputs_flags_mismatched_output_names():
    result = _BENCHMARK._compare_outputs(
        {"feature": np.zeros((1, 2), dtype=np.float32)},
        {"other": np.zeros((1, 2), dtype=np.float32)},
    )

    assert not result["comparable"]
    assert result["reason"] == "output_names_differ"
