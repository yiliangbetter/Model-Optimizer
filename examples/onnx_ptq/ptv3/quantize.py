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

"""Quantize the Autoware PTv3 ONNX models with Model Optimizer.

The deployment splits PTv3 into three graphs, and they do not calibrate the
same way. ``ptv3_encoder.onnx`` and ``ptv3_seg3d_head.onnx`` contain
``autoware`` domain sparse-convolution custom ops, so calibration has to run on
the TensorRT execution provider with the Autoware plugins loaded.
``ptv3_det3d_head.onnx`` is plain ONNX and calibrates on CUDA or CPU.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from autotune_frames import frame_shaped_autotune, median_frame
from onnxruntime.quantization.calibrate import CalibrationDataReader

from modelopt.onnx.quantization import quantize
from modelopt.onnx.quantization.autotune.utils import MODE_PRESETS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


@dataclass(frozen=True)
class ModelSpec:
    """How one PTv3 sub-graph is calibrated."""

    filename: str
    calibration_eps: list[str]
    needs_plugins: bool


# Point clouds are sparse and unbatched, so every graph keeps its own dynamic
# voxel counts; calibration feeds one frame at a time rather than a fixed batch.
MODEL_SPECS: dict[str, ModelSpec] = {
    "encoder": ModelSpec("ptv3_encoder.onnx", ["trt"], True),
    "seg3d_head": ModelSpec("ptv3_seg3d_head.onnx", ["trt"], True),
    "det3d_head": ModelSpec("ptv3_det3d_head.onnx", ["trt", "cuda:0", "cpu"], False),
}


class FrameCalibrationReader(CalibrationDataReader):
    """Feed one preprocessed LiDAR frame per calibration step.

    ``CalibrationDataProvider`` in Model Optimizer slices a single stacked array
    along the batch axis, which assumes every sample shares a shape. PTv3 frames
    have a different voxel count each, so the batches are kept as separate files
    and replayed one at a time.
    """

    def __init__(self, calibration_dir: Path, onnx_path: Path) -> None:
        """Initialize the reader.

        Args:
            calibration_dir: Directory of per-frame ``.npz`` batches.
            onnx_path: Graph whose inputs the batches must cover.
        """
        self.batch_paths = sorted(Path(calibration_dir).glob("*.npz"))
        if not self.batch_paths:
            raise FileNotFoundError(f"No .npz calibration batches found in {calibration_dir}")
        graph = onnx.load(str(onnx_path), load_external_data=False).graph
        self.input_dtypes = {
            value.name: onnx.helper.tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type)
            for value in graph.input
        }
        self.rewind()

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next frame feed, or ``None`` once the batches run out."""
        batch_path = next(self._iterator, None)
        return None if batch_path is None else self.load(batch_path)

    def get_first(self) -> dict[str, np.ndarray]:
        """Return the first frame feed without consuming the iterator."""
        return self.load(self.batch_paths[0])

    def rewind(self) -> None:
        """Restart iteration from the first batch."""
        self._iterator = iter(self.batch_paths)

    def load(self, batch_path: Path) -> dict[str, np.ndarray]:
        """Load one batch and align it with the graph's declared input types."""
        with np.load(batch_path) as batch:
            missing = self.input_dtypes.keys() - set(batch.files)
            if missing:
                raise ValueError(f"{batch_path} is missing inputs: {sorted(missing)}")
            return {
                name: batch[name].astype(dtype, copy=False)
                for name, dtype in self.input_dtypes.items()
            }


@dataclass
class Args:
    """Resolved command line arguments."""

    model_dir: Path
    calibration_dir: Path
    output_dir: Path
    models: Sequence[str]
    quantize_mode: str
    calibration_method: str
    trt_plugins: list[Path] = field(default_factory=list)
    trt_plugins_precision: list[str] = field(default_factory=list)
    high_precision_dtype: str = "fp16"
    disable_mha_qdq: bool = False
    nodes_to_exclude: list[str] = field(default_factory=list)
    autotune_mode: str | None = None
    autotune_output_dir: Path | None = None
    autotune_frame: Path | None = None
    autotune_node_filter: list[str] = field(default_factory=list)


@contextmanager
def autotune_settings(name: str, calibration_dir: Path, args: Args) -> Iterator[dict[str, Any]]:
    """Yield the autotune keyword arguments for one sub-graph, frame replay installed.

    Args:
        name: Key into :data:`MODEL_SPECS`.
        calibration_dir: Per-frame batches for this sub-graph.
        args: Resolved command line arguments.
    """
    if args.autotune_mode is None:
        yield {}
        return

    preset = MODE_PRESETS[args.autotune_mode]
    frame = args.autotune_frame or median_frame(calibration_dir)
    output_dir = args.autotune_output_dir
    print(f"Autotune: {args.autotune_mode} preset {preset}, replaying {frame.name}")

    reader = FrameCalibrationReader(calibration_dir, args.model_dir / MODEL_SPECS[name].filename)
    with frame_shaped_autotune(reader.load(frame)):
        yield {
            "autotune": True,
            "autotune_num_schemes_per_region": preset["schemes_per_region"],
            "autotune_warmup_runs": preset["warmup_runs"],
            "autotune_timing_runs": preset["timing_runs"],
            "autotune_output_dir": str(output_dir / name) if output_dir else None,
            "autotune_node_filter_list": args.autotune_node_filter or None,
        }


def quantize_model(name: str, args: Args) -> Path:
    """Quantize one PTv3 sub-graph.

    Args:
        name: Key into :data:`MODEL_SPECS`.
        args: Resolved command line arguments.

    Returns:
        Path of the quantized ONNX model.
    """
    spec = MODEL_SPECS[name]
    onnx_path = args.model_dir / spec.filename
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Model not found: {onnx_path}")
    calibration_dir = args.calibration_dir / name
    output_path = args.output_dir / f"{onnx_path.stem}.{args.quantize_mode}.onnx"

    if spec.needs_plugins and not args.trt_plugins:
        raise ValueError(
            f"{spec.filename} contains 'autoware' domain custom ops and cannot be calibrated "
            "without --trt-plugins pointing at libautoware_tensorrt_plugins.so"
        )

    print(f"\n=== Quantizing {spec.filename} -> {output_path.name} ===")
    # Quantization runs shape inference through onnx.shape_inference.infer_shapes_path,
    # which rewrites the model it is given in place. Stage a copy so the deployed
    # artifacts under the model directory are never touched.
    with (
        tempfile.TemporaryDirectory(prefix="ptv3_ptq_") as staging,
        autotune_settings(name, calibration_dir, args) as autotune_kwargs,
    ):
        staged_path = Path(staging) / spec.filename
        shutil.copy2(onnx_path, staged_path)
        quantize(
            onnx_path=str(staged_path),
            quantize_mode=args.quantize_mode,
            calibration_data_reader=FrameCalibrationReader(calibration_dir, onnx_path),
            calibration_method=args.calibration_method,
            calibration_eps=list(spec.calibration_eps),
            trt_plugins=[str(path) for path in args.trt_plugins] or None,
            trt_plugins_precision=args.trt_plugins_precision or None,
            high_precision_dtype=args.high_precision_dtype,
            disable_mha_qdq=args.disable_mha_qdq,
            nodes_to_exclude=list(args.nodes_to_exclude) or None,
            output_path=str(output_path),
            **autotune_kwargs,
        )
    return output_path


def parse_args() -> Args:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path.home() / "autoware_data/ml_models/ptv3",
        help="Directory holding the exported ptv3_*.onnx files",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        required=True,
        help="Directory created by prepare_calibration.py",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Where to write quantized models (default: --model-dir)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[*MODEL_SPECS, "all"],
        default=["all"],
        help="Which sub-graphs to quantize",
    )
    parser.add_argument("--quantize-mode", choices=("int8", "fp8"), default="int8")
    parser.add_argument(
        "--calibration-method",
        choices=("max", "entropy"),
        default="max",
        help="Activation range estimator",
    )
    parser.add_argument(
        "--trt-plugins",
        nargs="+",
        type=Path,
        default=[],
        help="TensorRT plugin .so files implementing the 'autoware' custom ops",
    )
    parser.add_argument(
        "--trt-plugins-precision",
        nargs="+",
        default=[],
        metavar="OP:PRECISION",
        help=(
            "Precision to calibrate a custom op at, as <op_type>:<precision>, e.g. "
            "ImplicitGemm:fp16. Calibration runs the graph at its exported FP32 "
            "precision, so a plugin that only implements fp16/bf16/fp8 kernels -- "
            "librulebook_trt_plugins.so, unlike the spconv-backed Autoware plugin -- "
            "cannot be fed by TensorRT and the calibration engine fails to build. "
            "Model Optimizer then casts that op's float inputs to fp16 and its outputs "
            "back, which is also the precision the deployed FP16 engine runs it at"
        ),
    )
    parser.add_argument(
        "--high-precision-dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Precision kept for non-quantized regions; Autoware deploys PTv3 in FP16",
    )
    parser.add_argument(
        "--disable-mha-qdq",
        action="store_true",
        help=(
            "Leave the two attention batched matmuls in FP16. Softmax cannot run in INT8, "
            "so quantizing them forces a dequantize/requantize round trip inside TensorRT's "
            "fused MHA kernel that costs more than the INT8 matmuls save at PTv3's window "
            "sizes; see report.md section 6"
        ),
    )
    parser.add_argument(
        "--autotune",
        nargs="?",
        const="default",
        choices=tuple(MODE_PRESETS),
        dest="autotune_mode",
        help=(
            "Let Autotune choose Q/DQ placements from TensorRT runtimes instead of "
            "quantizing every supported op. Presets set schemes per region and "
            "benchmark runs; 'extensive' searches hardest and takes longest"
        ),
    )
    parser.add_argument(
        "--nodes-to-exclude",
        nargs="+",
        default=[],
        metavar="REGEX",
        help=(
            "Leave nodes whose names match any of these regular expressions in "
            "high precision, e.g. '^/bbox_head/heatmap_head/' to keep the detection "
            "head's classification path out of INT8. Stage attribution on labelled "
            "frames is what motivates a pattern; see validation_plan.md section 11"
        ),
    )
    parser.add_argument(
        "--autotune-output-dir",
        type=Path,
        help="Where Autotune writes its state, pattern cache and per-region logs",
    )
    parser.add_argument(
        "--autotune-frame",
        type=Path,
        help=(
            "Calibration batch whose shapes and values Autotune benchmarks "
            "(default: the batch of median size)"
        ),
    )
    parser.add_argument(
        "--autotune-node-filter",
        nargs="+",
        default=[],
        metavar="GLOB",
        help=(
            "Only search regions containing a node whose name matches one of these "
            "wildcard patterns, e.g. '*/Gemm*' '*/MatMul*'. Regions made only of "
            "elementwise, normalization or plugin ops gain nothing from INT8, and "
            "letting the search rank Q/DQ placements inside them fits measurement "
            "noise; confining it to the matmul-bearing regions removes that failure "
            "mode and shrinks the search"
        ),
    )
    parsed = parser.parse_args()
    models = list(MODEL_SPECS) if "all" in parsed.models else parsed.models
    return Args(
        model_dir=parsed.model_dir.expanduser(),
        calibration_dir=parsed.calibration_dir.expanduser(),
        output_dir=(parsed.output_dir or parsed.model_dir).expanduser(),
        models=models,
        quantize_mode=parsed.quantize_mode,
        calibration_method=parsed.calibration_method,
        trt_plugins=[path.expanduser() for path in parsed.trt_plugins],
        trt_plugins_precision=parsed.trt_plugins_precision,
        high_precision_dtype=parsed.high_precision_dtype,
        disable_mha_qdq=parsed.disable_mha_qdq,
        nodes_to_exclude=parsed.nodes_to_exclude,
        autotune_mode=parsed.autotune_mode,
        autotune_output_dir=(
            parsed.autotune_output_dir.expanduser() if parsed.autotune_output_dir else None
        ),
        autotune_frame=parsed.autotune_frame.expanduser() if parsed.autotune_frame else None,
        autotune_node_filter=parsed.autotune_node_filter,
    )


def main() -> None:
    """Quantize the requested PTv3 sub-graphs."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [quantize_model(name, args) for name in args.models]
    print("\nQuantized models:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
