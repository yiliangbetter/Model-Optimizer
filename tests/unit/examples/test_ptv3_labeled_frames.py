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
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_EXAMPLE_DIR = Path(__file__).parents[3] / "examples/onnx_ptq/ptv3"
sys.path.insert(0, str(_EXAMPLE_DIR))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _EXAMPLE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves field types through sys.modules[cls.__module__], so
    # the module has to be registered before its body runs.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_PREPROCESS = _load("ptv3_preprocess_under_test", "ptv3_preprocess.py")
_SPLITS = _load("ptv3_t4_splits", "t4_splits.py")


def _write_sweep(path: Path, points: np.ndarray) -> Path:
    path.write_bytes(points.astype(np.float32).tobytes())
    return path


def test_load_t4_frame_reads_the_width_it_is_given(tmp_path):
    """The labeled pool stores 7 floats per point where db_* stores 5."""
    points = np.tile(np.array([10.0, 0.0, 1.0, 128.0, 1.0, 2.0, 3.0], np.float32), (4, 1))
    sweep = _write_sweep(tmp_path / "wide.pcd.bin", points)

    loaded = _PREPROCESS.load_t4_frame(sweep, load_dim=7)

    assert loaded.shape == (4, 4)
    np.testing.assert_allclose(loaded[0], [10.0, 0.0, 1.0, 128.0])


def test_load_t4_frame_rejects_a_width_the_file_cannot_hold(tmp_path):
    """The silent-corruption case: a 7-wide file reshaped as 5."""
    points = np.tile(np.array([10.0, 0.0, 1.0, 128.0, 1.0, 2.0, 3.0], np.float32), (4, 1))
    sweep = _write_sweep(tmp_path / "wide.pcd.bin", points)

    with pytest.raises(ValueError, match="num_pts_feats"):
        _PREPROCESS.load_t4_frame(sweep, load_dim=5)


def test_close_radius_mask_is_available_for_aligning_labels(tmp_path):
    """Ground truth is stored per raw point, so the drop mask has to be visible."""
    points = np.array(
        [[0.1, 0.0, 0.0, 1.0], [10.0, 0.0, 0.0, 2.0], [0.2, 0.2, 0.0, 3.0]], np.float32
    )
    sweep = _write_sweep(tmp_path / "near.pcd.bin", points)

    kept, mask = _PREPROCESS.load_t4_frame(sweep, load_dim=4, return_keep_mask=True)

    assert mask.tolist() == [False, True, False]
    assert kept.shape[0] == 1
    labels = np.array([7, 8, 9])
    assert labels[mask].tolist() == [8]


def test_scatter_to_points_expands_a_per_voxel_prediction():
    """Segmentation is scored per original point, not per voxel."""
    frame = _PREPROCESS.PTv3Frame(
        grid_coord=torch.zeros((3, 3), dtype=torch.int32),
        feat=torch.zeros((3, 4)),
        serialized_code=torch.zeros((2, 3), dtype=torch.long),
        pooling_metadata=(),
        inverse=torch.tensor([0, 0, 1, 2, 2, 2]),
    )

    scattered = frame.scatter_to_points(np.array([10, 20, 30]))

    assert scattered.tolist() == [10, 10, 20, 30, 30, 30]


def test_scatter_to_points_refuses_a_frame_without_the_mapping():
    """Silently scoring on voxels instead of points would change the metric."""
    frame = _PREPROCESS.PTv3Frame(
        grid_coord=torch.zeros((2, 3), dtype=torch.int32),
        feat=torch.zeros((2, 4)),
        serialized_code=torch.zeros((2, 2), dtype=torch.long),
        pooling_metadata=(),
    )

    with pytest.raises(ValueError, match="no inverse mapping"):
        frame.scatter_to_points(np.array([1, 2]))


def test_semantic_labels_map_through_the_per_sample_category_table():
    """T4 masks store per-sample raw labels, not training labels."""
    mask_path = Path.cwd() / "unused"
    frame = _SPLITS.LabeledFrame(
        index=0,
        token="t",
        scene_token="s",
        lidar_path=mask_path,
        num_pts_feats=7,
        semantic_mask_path=mask_path,
        semantic_mask_categories={"car": 1, "vegetation": 2, "animal": 3},
    )
    classes = _SPLITS.SegmentationClasses(
        class_mapping={"car": 0, "vegetation": 10},
        num_classes=15,
        ignore_index=-1,
        class_names=tuple(str(index) for index in range(15)),
    )
    raw = np.array([1, 2, 3, 0], dtype=np.uint8)
    mask_path.write_bytes(raw.tobytes())
    try:
        labels = _SPLITS.load_semantic_labels(frame, classes)
    finally:
        mask_path.unlink()

    # car -> 0, vegetation -> 10, animal is untrained -> ignore, 0 is unlisted -> ignore.
    assert labels.tolist() == [0, 10, -1, -1]


def test_split_loading_keeps_the_scene_grouping(tmp_path):
    """Frames within a scene are correlated; a bootstrap must resample scenes."""
    info = {
        "metainfo": {},
        "data_list": [
            {
                "token": f"token_{index}",
                "scene_token": f"scene_{index // 2}",
                "lidar_points": {"lidar_path": f"pool/{index}.pcd.bin", "num_pts_feats": 7},
                "pts_semantic_mask_path": f"pool/{index}.bin",
                "pts_semantic_mask_categories": {"car": 1},
                "instances": [
                    {"bbox_3d": [0.0] * 7, "bbox_label_3d": 2, "bbox_3d_isvalid": True},
                    {"bbox_3d": [1.0] * 7, "bbox_label_3d": 3, "bbox_3d_isvalid": False},
                ],
            }
            for index in range(4)
        ],
    }
    info_path = tmp_path / "infos_val.pkl"
    info_path.write_bytes(pickle.dumps(info))

    frames = _SPLITS.load_split(info_path, tmp_path)

    assert len(frames) == 4
    assert _SPLITS.scene_counts(frames) == {"scene_0": 2, "scene_1": 2}
    assert frames[0].lidar_path == tmp_path / "pool/0.pcd.bin"
    assert frames[0].num_pts_feats == 7
    # Boxes flagged invalid are annotations, not ground truth.
    assert frames[0].gt_boxes.shape == (1, 7)
    assert frames[0].gt_labels.tolist() == [2]
