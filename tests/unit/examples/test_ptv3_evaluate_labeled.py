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
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_EXAMPLE_DIR = Path(__file__).parents[3] / "examples/onnx_ptq/ptv3"
sys.path.insert(0, str(_EXAMPLE_DIR))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _EXAMPLE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_EVAL = _load("ptv3_evaluate_labeled", "evaluate_labeled.py")


def _naive_confusion(pred, target, num_classes, ignore_index):
    matrix = np.zeros((num_classes, num_classes), np.int64)
    for p, t in zip(pred, target):
        if t == ignore_index or not (0 <= t < num_classes) or not (0 <= p < num_classes):
            continue
        matrix[t, p] += 1
    return matrix


def test_confusion_stack_matches_a_naive_count_and_buckets_by_range():
    rng = np.random.default_rng(0)
    pred = rng.integers(-1, 4, size=500)
    target = rng.integers(-1, 4, size=500)
    coord = rng.uniform(-100, 100, size=(500, 3)).astype(np.float32)
    ranges = [
        {"name": "near", "min_distance": 0.0, "max_distance": 50.0},
        {"name": "far", "min_distance": 50.0, "max_distance": None},
    ]
    stack = _EVAL._confusion_stack(pred, target, coord, ranges, num_classes=3, ignore_index=-1)
    assert stack.shape == (3, 3, 3)
    np.testing.assert_array_equal(stack[0], _naive_confusion(pred, target, 3, -1))
    # Every valid point lands in exactly one of the two range buckets.
    np.testing.assert_array_equal(stack[1] + stack[2], stack[0])
    distance = np.linalg.norm(coord[:, :2], axis=1)
    near = distance < 50.0
    np.testing.assert_array_equal(stack[1], _naive_confusion(pred[near], target[near], 3, -1))


def test_miou_ignores_classes_without_ground_truth():
    # Rows are ground truth, columns predictions. Class 2 never occurs in GT
    # but is predicted twice; it must not enter the macro mean.
    matrix = np.array([[8, 2, 0], [1, 5, 2], [0, 0, 0]])
    miou, acc = _EVAL._miou_acc(matrix)
    iou0 = 8 / (10 + 9 - 8)
    iou1 = 5 / (8 + 7 - 5)
    assert miou == pytest.approx((iou0 + iou1) / 2)
    assert acc == pytest.approx(13 / 18)


def test_miou_is_nan_on_an_empty_matrix():
    miou, acc = _EVAL._miou_acc(np.zeros((2, 2), np.int64))
    assert np.isnan(miou) and np.isnan(acc)


def test_resolve_follows_dataset_and_model_scopes():
    model = {"point_cloud_range": [-1.0, 1.0], "num_proposals": "${dataset.detection3d.n}"}
    dataset = {"n": 7, "names": ["a", "b"]}
    value = {
        "pc": "${point_cloud_range}",
        "n": "${num_proposals}",
        "names": "${t4dataset.detection3d.names}",
        "literal": [1, "x"],
    }
    resolved = _EVAL._resolve(value, model, dataset)
    assert resolved == {"pc": [-1.0, 1.0], "n": 7, "names": ["a", "b"], "literal": [1, "x"]}
    with pytest.raises(KeyError):
        _EVAL._resolve("${missing}", model, dataset)


def test_model_files_prefer_the_quantized_name(tmp_path):
    for name in ("ptv3_encoder.onnx", "ptv3_seg3d_head.onnx", "ptv3_det3d_head.onnx"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "ptv3_encoder.int8.onnx").write_bytes(b"")
    resolved = _EVAL.resolve_model_files(tmp_path)
    assert resolved["encoder"].name == "ptv3_encoder.int8.onnx"
    assert resolved["seg3d_head"].name == "ptv3_seg3d_head.onnx"
    (tmp_path / "ptv3_det3d_head.onnx").unlink()
    with pytest.raises(FileNotFoundError):
        _EVAL.resolve_model_files(tmp_path)


def test_profile_batches_take_feature_rows_from_the_stage_counts():
    manifest = {
        "frames": [
            {"stage_counts": [100, 40, 10], "shapes": {"seg3d_head": {"pooling_cluster_0": [100]}}},
            {"stage_counts": [200, 80, 20], "shapes": {"seg3d_head": {"pooling_cluster_0": [200]}}},
        ]
    }
    onnx_inputs = {"point_feat_1": ["n", 64], "pooling_cluster_0": ["m"]}
    batches = _EVAL._profile_batches(manifest, "seg3d_head", onnx_inputs)
    assert [batch["point_feat_1"].shape for batch in batches] == [(40, 64), (80, 64)]
    assert [batch["pooling_cluster_0"].shape for batch in batches] == [(100,), (200,)]


def test_calibration_scenes_collects_dataset_scene_pairs(tmp_path):
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(
        json.dumps(
            {
                "frames": [
                    {"dataset": "db_j6gen2_v1", "scene": "s1", "sweep": "00000.pcd.bin"},
                    {"dataset": "db_j6gen2_v1", "scene": "s1", "sweep": "00020.pcd.bin"},
                ]
            }
        )
    )
    second.write_text(json.dumps({"frames": [{"dataset": "db_j6gen2_v2", "scene": "s9"}]}))
    assert _EVAL._calibration_scenes([first, second]) == {"db_j6gen2_v1/s1", "db_j6gen2_v2/s9"}
    assert _EVAL._calibration_scenes([]) == set()


def test_model_files_can_be_restricted_to_one_stage(tmp_path):
    (tmp_path / "ptv3_det3d_head.int8.onnx").write_bytes(b"")
    resolved = _EVAL.resolve_model_files(tmp_path, ["det3d_head"])
    assert list(resolved) == ["det3d_head"]
    assert resolved["det3d_head"].name == "ptv3_det3d_head.int8.onnx"
    with pytest.raises(FileNotFoundError):
        _EVAL.resolve_model_files(tmp_path)
