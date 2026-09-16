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
import sys
from pathlib import Path

import pytest

_EXAMPLE_DIR = Path(__file__).parents[3] / "examples/onnx_ptq/ptv3"
_SCRIPT = _EXAMPLE_DIR / "prepare_calibration.py"
# prepare_calibration imports its sibling ptv3_preprocess by module name.
sys.path.insert(0, str(_EXAMPLE_DIR))
_SPEC = importlib.util.spec_from_file_location("ptv3_prepare_calibration", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_PREPARE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PREPARE)


def _scenes(count: int, sweeps_per_scene: int) -> list[list[Path]]:
    """Build a synthetic scene layout matching the T4dataset path depth."""
    return [
        [
            Path(f"/root/db_x/scene_{scene:03d}/0/data/LIDAR_CONCAT/{sweep:05d}.pcd.bin")
            for sweep in range(sweeps_per_scene)
        ]
        for scene in range(count)
    ]


def test_default_draw_takes_one_frame_per_scene():
    """Round robin visits every scene before returning to the first."""
    selected = _PREPARE.select_frames(_scenes(8, 40), num_frames=8, stride=20)

    assert len(selected) == 8
    assert len({path.parents[3].name for path in selected}) == 8


def test_scene_offset_yields_a_scene_disjoint_draw():
    """The held-out draw an accuracy comparison needs shares no scene."""
    scenes = _scenes(128, 40)
    calibration = _PREPARE.select_frames(scenes, num_frames=64, stride=20)
    holdout = _PREPARE.select_frames(scenes, num_frames=64, stride=20, scene_offset=64)

    assert len(holdout) == 64
    assert not set(calibration) & set(holdout)
    assert not {path.parents[3].name for path in calibration} & {
        path.parents[3].name for path in holdout
    }


def test_frame_offset_keeps_the_scenes_but_changes_the_frames():
    """Frame-disjoint draws stay inside the same scenes, by construction."""
    scenes = _scenes(8, 60)
    calibration = _PREPARE.select_frames(scenes, num_frames=8, stride=20)
    holdout = _PREPARE.select_frames(scenes, num_frames=8, stride=20, frame_offset=1)

    assert not set(calibration) & set(holdout)
    assert {path.parents[3].name for path in calibration} == {
        path.parents[3].name for path in holdout
    }


def test_scene_offset_wraps_rather_than_shrinking_the_pool():
    """An offset past the end rotates; it must not silently return fewer frames."""
    scenes = _scenes(16, 40)

    assert len(_PREPARE.select_frames(scenes, 16, 20, scene_offset=16)) == 16
    assert _PREPARE.select_frames(scenes, 16, 20, scene_offset=16) == _PREPARE.select_frames(
        scenes, 16, 20
    )


@pytest.mark.parametrize(("scene_offset", "frame_offset"), [(-1, 0), (0, -1)])
def test_negative_offsets_are_rejected(scene_offset, frame_offset):
    """A negative offset would index from the end and quietly overlap."""
    with pytest.raises(ValueError, match="non-negative"):
        _PREPARE.select_frames(
            _scenes(4, 40), 4, 20, scene_offset=scene_offset, frame_offset=frame_offset
        )
