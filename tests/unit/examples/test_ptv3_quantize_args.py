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
from contextlib import nullcontext
from pathlib import Path

import numpy as np

_EXAMPLE_DIR = Path(__file__).parents[3] / "examples/onnx_ptq/ptv3"
sys.path.insert(0, str(_EXAMPLE_DIR))
_SPEC = importlib.util.spec_from_file_location("ptv3_quantize", _EXAMPLE_DIR / "quantize.py")
assert _SPEC is not None and _SPEC.loader is not None
_QUANTIZE = importlib.util.module_from_spec(_SPEC)
# Dataclasses resolve the module's postponed annotations through sys.modules while the
# class body executes, so the module has to be registered before it runs.
sys.modules[_SPEC.name] = _QUANTIZE
_SPEC.loader.exec_module(_QUANTIZE)


def _parse(argv: list[str]) -> object:
    base = ["--model-dir", "/models", "--calibration-dir", "/calib"]
    sys.argv = ["quantize.py", *base, *argv]
    return _QUANTIZE.parse_args()


def test_node_filter_defaults_to_empty():
    assert _parse([]).autotune_node_filter == []


def test_node_filter_accepts_several_patterns():
    args = _parse(["--autotune", "--autotune-node-filter", "*/Gemm*", "*/MatMul*"])
    assert args.autotune_mode == "default"
    assert args.autotune_node_filter == ["*/Gemm*", "*/MatMul*"]


class _FakeReader:
    def __init__(self, calibration_dir: Path, onnx_path: Path) -> None:
        pass

    def load(self, frame: Path) -> dict[str, np.ndarray]:
        return {}


def _settings(tmp_path: Path, monkeypatch, **overrides) -> dict:
    calibration_dir = tmp_path / "encoder"
    calibration_dir.mkdir()
    np.savez(calibration_dir / "frame_00000.npz", feat=np.zeros((4, 4), dtype=np.float32))
    monkeypatch.setattr(_QUANTIZE, "FrameCalibrationReader", _FakeReader)
    monkeypatch.setattr(_QUANTIZE, "frame_shaped_autotune", lambda feed: nullcontext())
    args = _QUANTIZE.Args(
        model_dir=tmp_path,
        calibration_dir=tmp_path,
        output_dir=tmp_path,
        models=["encoder"],
        quantize_mode="int8",
        calibration_method="max",
        autotune_mode="quick",
        **overrides,
    )
    with _QUANTIZE.autotune_settings("encoder", calibration_dir, args) as kwargs:
        return kwargs


def test_autotune_settings_forward_the_node_filter(tmp_path, monkeypatch):
    kwargs = _settings(tmp_path, monkeypatch, autotune_node_filter=["*/Gemm*"])
    assert kwargs["autotune"] is True
    assert kwargs["autotune_node_filter_list"] == ["*/Gemm*"]


def test_autotune_settings_pass_no_filter_when_none_given(tmp_path, monkeypatch):
    kwargs = _settings(tmp_path, monkeypatch)
    assert kwargs["autotune_node_filter_list"] is None


def test_autotune_settings_are_empty_without_autotune(tmp_path):
    args = _QUANTIZE.Args(
        model_dir=tmp_path,
        calibration_dir=tmp_path,
        output_dir=tmp_path,
        models=["encoder"],
        quantize_mode="int8",
        calibration_method="max",
    )
    with _QUANTIZE.autotune_settings("encoder", tmp_path, args) as kwargs:
        assert kwargs == {}


def test_nodes_to_exclude_defaults_to_empty():
    assert _parse([]).nodes_to_exclude == []


def test_nodes_to_exclude_accepts_several_patterns():
    patterns = ["^/embedding/", r"^/bbox_head/(?!shared_conv/)"]
    assert _parse(["--nodes-to-exclude", *patterns]).nodes_to_exclude == patterns


def test_quantize_model_forwards_the_exclusions(tmp_path, monkeypatch):
    (tmp_path / "ptv3_det3d_head.onnx").write_bytes(b"")
    calls: list[dict] = []
    monkeypatch.setattr(_QUANTIZE, "FrameCalibrationReader", _FakeReader)
    monkeypatch.setattr(_QUANTIZE, "quantize", lambda **kwargs: calls.append(kwargs))
    args = _QUANTIZE.Args(
        model_dir=tmp_path,
        calibration_dir=tmp_path,
        output_dir=tmp_path,
        models=["det3d_head"],
        quantize_mode="int8",
        calibration_method="entropy",
        nodes_to_exclude=["^/bbox_head/"],
    )
    _QUANTIZE.quantize_model("det3d_head", args)
    assert calls[-1]["nodes_to_exclude"] == ["^/bbox_head/"]
    assert calls[-1]["calibration_method"] == "entropy"
    # No patterns means the library default, not an empty list.
    args.nodes_to_exclude = []
    _QUANTIZE.quantize_model("det3d_head", args)
    assert calls[-1]["nodes_to_exclude"] is None
