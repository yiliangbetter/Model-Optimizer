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

"""Build and benchmark matched TensorRT engines for PTv3 ONNX graphs."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["main"]

MODEL_FILES = {
    "encoder": ("ptv3_encoder.onnx", "ptv3_encoder.int8.onnx"),
    "seg3d_head": ("ptv3_seg3d_head.onnx", "ptv3_seg3d_head.int8.onnx"),
    "det3d_head": ("ptv3_det3d_head.onnx", "ptv3_det3d_head.int8.onnx"),
}
_PLUGIN_HANDLES: dict[str, Any] = {}


def _percentile(values: list[float], percentile: float) -> float:
    """Return a linear-interpolated percentile."""
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _load_batches(path: Path, limit: int | None) -> list[dict[str, np.ndarray]]:
    paths = sorted(path.glob("*.npz"))
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No .npz batches found in {path}")
    batches = []
    for batch_path in paths:
        with np.load(batch_path) as batch:
            batches.append({name: batch[name] for name in batch.files})
    return batches


def _profile_shapes(
    batches: list[dict[str, np.ndarray]],
) -> dict[str, tuple[list[int], list[int], list[int]]]:
    """Derive min/median/max TensorRT optimization-profile shapes."""
    names = set(batches[0])
    if any(set(batch) != names for batch in batches[1:]):
        raise ValueError("All PTv3 benchmark batches must contain the same input names")
    result = {}
    for name in sorted(names):
        shapes = np.asarray([batch[name].shape for batch in batches], dtype=np.int64)
        minimum = shapes.min(axis=0).tolist()
        optimum = np.median(shapes, axis=0).astype(np.int64).tolist()
        maximum = shapes.max(axis=0).tolist()
        result[name] = (minimum, optimum, maximum)
    return result


def _memory_snapshot(cp: Any) -> dict[str, int]:
    """Return process-visible CUDA memory usage and CuPy pool usage."""
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    return {
        "used_bytes": int(total - free),
        "free_bytes": int(free),
        "total_bytes": int(total),
        "cupy_pool_used_bytes": int(pool.used_bytes()),
        "cupy_pool_reserved_bytes": int(pool.total_bytes()),
    }


def _release_cached_memory(cp: Any) -> None:
    """Return CuPy's cached device blocks to the driver.

    CuPy's default pools keep freed blocks instead of releasing them, so
    without this the candidate's snapshots would still carry everything the
    baseline run reserved and the two variants' memory numbers would not be
    comparable.
    """
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


_STAGE_PATTERNS = (
    ("embedding", re.compile(r"embedding")),
    ("enc0", re.compile(r"enc[./]enc0")),
    ("enc1", re.compile(r"enc[./]enc1")),
    ("enc2", re.compile(r"enc[./]enc2")),
    ("enc3", re.compile(r"enc[./]enc3")),
    ("enc4", re.compile(r"enc[./]enc4")),
)


_ONNX_NODE_RE = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
_TRAILING_INDEX_RE = re.compile(r"_\d+$")


def _onnx_nodes(metadata: str) -> list[str]:
    """Return the ONNX node names TensorRT fused into one engine layer.

    ``ProfilingVerbosity.DETAILED`` records them in the layer's ``Metadata``
    field as ``[ONNX Layer: /path/to/node]`` runs.  Myelin rewrites layer
    *names* into opaque ``__myl_*`` mangles, so this metadata is the only
    reliable link from engine time back to the original graph.
    """
    return _ONNX_NODE_RE.findall(metadata or "")


def _layer_stage(text: str) -> str:
    """Attribute one engine layer to the PTv3 stage its ONNX nodes came from.

    A fused layer can mention several stages, so attribute it to the stage
    mentioned most often and fall back to ``unattributed`` when nothing in the
    text carries a stage marker at all.
    """
    counts = {stage: len(pattern.findall(text)) for stage, pattern in _STAGE_PATTERNS}
    best = max(counts, key=lambda stage: counts[stage])
    return best if counts[best] else "unattributed"


def _submodule(nodes: list[str]) -> str:
    """Return the dominant PTv3 submodule for a layer's ONNX nodes.

    PTv3 node paths are ``/enc/<stage>/<block>/<submodule>/<op>``, so the
    submodule sits at index 3.  Shorter paths belong to the stem/embedding or
    to top-level serialization ops, which have no submodule of their own.
    """
    counts: dict[str, int] = {}
    for node in nodes:
        parts = [part for part in node.split("/") if part]
        name = parts[3] if len(parts) >= 5 else (parts[0] if parts else "unknown")
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "unattributed"
    return max(counts, key=lambda name: counts[name])


def _op_type(node: str) -> str:
    """Return the ONNX op kind for a node path, dropping its instance index."""
    return _TRAILING_INDEX_RE.sub("", node.rsplit("/", 1)[-1])


def _inspect_layers(runner: Any) -> dict[str, dict[str, Any]]:
    """Return per-layer build metadata keyed by engine layer name.

    Requires an execution context whose input shapes are already bound: the
    Myelin runner cannot report layer information for an unspecified profile
    and raises instead.  Callers therefore inspect only after a warm-up run.
    """
    inspector = runner.engine.create_engine_inspector()
    inspector.execution_context = runner.context
    information = json.loads(
        inspector.get_engine_information(runner.trt.LayerInformationFormat.JSON)
    )
    layers = information["Layers"] if isinstance(information, dict) else information
    result = {}
    for layer in layers:
        outputs = layer.get("Outputs") or []
        result[layer["Name"]] = {
            "layer_type": layer.get("LayerType", "unknown"),
            "onnx_nodes": _onnx_nodes(layer.get("Metadata", "")),
            "output_precision": (outputs[0].get("Format/Datatype") if outputs else None),
            "tactic": layer.get("TacticName"),
        }
    return result


def _make_layer_profiler(trt: Any) -> Any:
    """Return an ``IProfiler`` that accumulates per-layer GPU time.

    TensorRT only exposes ``IProfiler`` as a base class on the imported module,
    so the subclass has to be created after the lazy ``tensorrt`` import.
    """

    class _LayerProfiler(trt.IProfiler):
        def __init__(self) -> None:
            super().__init__()
            self.total_ms: dict[str, float] = {}
            self.calls: dict[str, int] = {}

        def report_layer_time(self, layer_name: str, ms: float) -> None:
            self.total_ms[layer_name] = self.total_ms.get(layer_name, 0.0) + ms
            self.calls[layer_name] = self.calls.get(layer_name, 0) + 1

    return _LayerProfiler()


def _load_plugins(plugins: list[Path], trt: Any) -> None:
    """Load custom TensorRT plugins before parsing or deserializing engines."""
    for plugin in plugins:
        path = str(plugin.resolve())
        if path not in _PLUGIN_HANDLES:
            _PLUGIN_HANDLES[path] = ctypes.CDLL(path)
    trt.init_libnvinfer_plugins(None, "")


def _build_engine(
    onnx_path: Path,
    engine_path: Path,
    batches: list[dict[str, np.ndarray]],
    plugins: list[Path],
    workspace_gib: int,
) -> None:
    """Build a TensorRT engine with profiles covering the replay batches."""
    import tensorrt as trt

    _load_plugins(plugins, trt)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT failed to parse {onnx_path}: {'; '.join(errors)}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib * (1 << 30))
    # DETAILED keeps the constituent ONNX node names on every engine layer, which
    # is what lets --profile-iterations attribute layer time back to a PTv3 stage.
    # It only enlarges engine metadata; it does not change tactic selection.
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # The INT8 export keeps numerically sensitive layers in FP16.  Enable
    # mixed precision explicitly; TensorRT will still honor INT8 layer
    # annotations from the quantized ONNX graph.
    # PTV3_TRT_PRECISION=fp32 builds pure FP32 engines instead, for models whose activations
    # overflow FP16 (the retrained large-head-dim PTv3 does) and for precision-drift attribution.
    if os.environ.get("PTV3_TRT_PRECISION", "fp16").lower() != "fp32" and hasattr(
        trt.BuilderFlag, "FP16"
    ):
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    shapes = _profile_shapes(batches)
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        if tensor.name not in shapes:
            raise ValueError(f"No replay batch contains TensorRT input {tensor.name!r}")
        minimum, optimum, maximum = shapes[tensor.name]
        profile.set_shape(tensor.name, minimum, optimum, maximum)
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build an engine for {onnx_path}")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))


class _EngineRunner:
    """Execute one TensorRT engine with device-resident inputs and outputs."""

    def __init__(
        self, engine_path: Path, batches: list[dict[str, np.ndarray]], plugins: list[Path]
    ) -> None:
        import cupy as cp
        import tensorrt as trt

        self.cp = cp
        self.trt = trt
        _load_plugins(plugins, trt)
        with engine_path.open("rb") as stream:
            runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
            self.engine = runtime.deserialize_cuda_engine(stream.read())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cp.cuda.Stream(non_blocking=True)

    def memory_snapshot(self) -> dict[str, int]:
        """Return a CUDA memory snapshot for the runner's device."""
        return _memory_snapshot(self.cp)

    def run(self, batch: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        cp = self.cp
        device_inputs = {}
        with self.stream:
            for name in batch:
                if self.engine.get_tensor_mode(name) != self.trt.TensorIOMode.INPUT:
                    continue
                value = cp.asarray(batch[name])
                device_inputs[name] = value
                self.context.set_input_shape(name, value.shape)
            outputs = {}
            for index in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(index)
                if self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.INPUT:
                    if name not in device_inputs:
                        raise ValueError(
                            f"Replay batch is missing TensorRT input {name!r}; the batch "
                            f"provides {sorted(batch)}. A stale engine reused with "
                            "--reuse-engines is the usual cause."
                        )
                    self.context.set_tensor_address(name, device_inputs[name].data.ptr)
                else:
                    value = cp.empty(
                        tuple(self.context.get_tensor_shape(name)),
                        dtype=self.trt.nptype(self.engine.get_tensor_dtype(name)),
                    )
                    outputs[name] = value
                    self.context.set_tensor_address(name, value.data.ptr)
            start = cp.cuda.Event()
            end = cp.cuda.Event()
            start.record(self.stream)
            if not self.context.execute_async_v3(self.stream.ptr):
                raise RuntimeError("TensorRT execute_async_v3 failed")
            end.record(self.stream)
        end.synchronize()
        return float(cp.cuda.get_elapsed_time(start, end)), {
            name: cp.asnumpy(value) for name, value in outputs.items()
        }


def _profile_engine(
    engine_path: Path,
    batches: list[dict[str, np.ndarray]],
    warmup: int,
    iterations: int,
    plugins: list[Path],
) -> dict[str, Any]:
    """Collect per-layer GPU time in a pass separate from the timed run.

    Attaching an ``IProfiler`` makes TensorRT synchronize around every layer, so
    the per-layer total overstates the unprofiled end-to-end latency.  Use these
    numbers for attribution only, never as the reported latency.
    """
    runner = _EngineRunner(engine_path, batches, plugins)
    for index in range(warmup):
        runner.run(batches[index % len(batches)])
    # Inspect only after a run has bound input shapes, so Myelin can report.
    build_info = _inspect_layers(runner)
    profiler = _make_layer_profiler(runner.trt)
    runner.context.profiler = profiler
    for index in range(iterations):
        runner.run(batches[index % len(batches)])
    runner.context.profiler = None
    return summarize_layer_profile(profiler, build_info, iterations)


def summarize_layer_profile(
    profiler: Any,
    build_info: dict[str, dict[str, Any]],
    iterations: int,
    stage_fn: Callable[[str], str] = _layer_stage,
    submodule_fn: Callable[[list[str]], str] = _submodule,
) -> dict[str, Any]:
    """Group one profiled pass by stage, submodule, layer type and ONNX op.

    Split out from :func:`_profile_engine` so that ``pipeline.py`` can summarize
    the two chained engines it profiles with its own runner.  The task heads do
    not share the encoder's ``/enc/<stage>/<block>/<submodule>`` node naming, so
    both attribution functions are injectable rather than fixed.
    """
    layers = []
    for name in profiler.total_ms:
        info = build_info.get(name, {})
        nodes = info.get("onnx_nodes", [])
        mean_ms = profiler.total_ms[name] / profiler.calls[name]
        layers.append(
            {
                "layer": name,
                # Node metadata names the real graph position; the layer name is
                # only a fallback for reformat and constant layers that carry none.
                "stage": stage_fn(" ".join(nodes) if nodes else name),
                "submodule": submodule_fn(nodes),
                "layer_type": info.get("layer_type", "unknown"),
                "output_precision": info.get("output_precision"),
                "onnx_nodes": nodes,
                "onnx_op_types": sorted({_op_type(node) for node in nodes}),
                "fused_node_count": len(nodes),
                "mean_ms": mean_ms,
                "total_ms": profiler.total_ms[name],
                "calls": profiler.calls[name],
            }
        )

    def _group(key: str) -> dict[str, dict[str, float]]:
        buckets: dict[str, dict[str, float]] = {}
        for layer in layers:
            bucket = buckets.setdefault(str(layer[key]), {"mean_ms": 0.0, "layers": 0})
            bucket["mean_ms"] += layer["mean_ms"]
            bucket["layers"] += 1
        return dict(sorted(buckets.items(), key=lambda item: -item[1]["mean_ms"]))

    # Op-level attribution is necessarily an estimate: TensorRT fuses many ONNX
    # nodes into one kernel and times only the kernel, so a fused layer's time is
    # split evenly across its nodes rather than measured per node.
    ops: dict[str, dict[str, float]] = {}
    for layer in layers:
        if not layer["onnx_nodes"]:
            continue
        share = layer["mean_ms"] / len(layer["onnx_nodes"])
        for node in layer["onnx_nodes"]:
            bucket = ops.setdefault(_op_type(node), {"shared_ms": 0.0, "nodes": 0})
            bucket["shared_ms"] += share
            bucket["nodes"] += 1
    unfused_ms = sum(layer["mean_ms"] for layer in layers if not layer["onnx_nodes"])

    return {
        "profile_iterations": iterations,
        "layer_count": len(layers),
        "sum_mean_ms": sum(layer["mean_ms"] for layer in layers),
        "by_stage": _group("stage"),
        "by_submodule": _group("submodule"),
        "by_layer_type": _group("layer_type"),
        "by_output_precision": _group("output_precision"),
        "by_onnx_op_shared": dict(sorted(ops.items(), key=lambda item: -item[1]["shared_ms"])),
        "op_attribution_unmapped_ms": unfused_ms,
        "layers": sorted(layers, key=lambda layer: layer["mean_ms"], reverse=True),
        "measurement_note": (
            "Per-layer times come from a separate profiled pass; IProfiler "
            "synchronization inflates them relative to the timed run."
        ),
        "op_attribution_note": (
            "by_onnx_op_shared splits each fused layer's measured time evenly "
            "across the ONNX nodes it fused. It is an attribution estimate, not "
            "a per-op measurement; op_attribution_unmapped_ms is the time in "
            "layers carrying no ONNX metadata (reformats, constants, shape ops)."
        ),
    }


_GROUP_KEYS = ("by_stage", "by_submodule", "by_layer_type", "by_output_precision")


def _diff_profiles(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Contrast two layer profiles group by group.

    Individual engine layers are not matched across variants: Myelin renumbers
    its mangled layer names between builds and quantization changes fusion
    boundaries, so only the aggregates are comparable.
    """
    diff: dict[str, Any] = {}
    for key in _GROUP_KEYS:
        left, right = baseline[key], candidate[key]
        rows = {}
        for name in sorted(set(left) | set(right)):
            before = left.get(name, {}).get("mean_ms", 0.0)
            after = right.get(name, {}).get("mean_ms", 0.0)
            rows[name] = {
                "baseline_ms": before,
                "candidate_ms": after,
                "delta_ms": after - before,
                "ratio": (after / before) if before else None,
                "baseline_layers": left.get(name, {}).get("layers", 0),
                "candidate_layers": right.get(name, {}).get("layers", 0),
            }
        diff[key] = dict(sorted(rows.items(), key=lambda item: -item[1]["delta_ms"]))

    ops = {}
    left_ops, right_ops = baseline["by_onnx_op_shared"], candidate["by_onnx_op_shared"]
    for name in sorted(set(left_ops) | set(right_ops)):
        before = left_ops.get(name, {}).get("shared_ms", 0.0)
        after = right_ops.get(name, {}).get("shared_ms", 0.0)
        ops[name] = {
            "baseline_shared_ms": before,
            "candidate_shared_ms": after,
            "delta_ms": after - before,
            "baseline_nodes": left_ops.get(name, {}).get("nodes", 0),
            "candidate_nodes": right_ops.get(name, {}).get("nodes", 0),
        }
    diff["by_onnx_op_shared"] = dict(sorted(ops.items(), key=lambda item: -item[1]["delta_ms"]))
    diff["totals"] = {
        "baseline_sum_mean_ms": baseline["sum_mean_ms"],
        "candidate_sum_mean_ms": candidate["sum_mean_ms"],
        "delta_ms": candidate["sum_mean_ms"] - baseline["sum_mean_ms"],
        "baseline_layer_count": baseline["layer_count"],
        "candidate_layer_count": candidate["layer_count"],
    }
    return diff


def _benchmark_engine(
    engine_path: Path,
    batches: list[dict[str, np.ndarray]],
    warmup: int,
    iterations: int,
    plugins: list[Path],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    runner = _EngineRunner(engine_path, batches, plugins)
    # Drop blocks a previous variant's run left pooled so that this variant's
    # snapshots start from a comparable device state.
    _release_cached_memory(runner.cp)
    memory_before = runner.memory_snapshot()
    for index in range(warmup):
        runner.run(batches[index % len(batches)])
    memory_after_warmup = runner.memory_snapshot()
    timings = []
    last_outputs = {}
    for index in range(iterations):
        timing, last_outputs = runner.run(batches[index % len(batches)])
        timings.append(timing)
    memory_after_timing = runner.memory_snapshot()
    memory_samples = [memory_before, memory_after_warmup, memory_after_timing]
    memory_peak = max(sample["used_bytes"] for sample in memory_samples)
    if hasattr(runner.engine, "device_memory_size_v2"):
        device_memory_size = runner.engine.device_memory_size_v2
    else:
        device_memory_size = runner.engine.device_memory_size
    return {
        "iterations": len(timings),
        "warmup_iterations": warmup,
        "engine_serialized_bytes": engine_path.stat().st_size,
        "tensorrt_device_memory_bytes": int(device_memory_size),
        "gpu_memory": {
            "before_engine_execution": memory_before,
            "after_warmup": memory_after_warmup,
            "after_timed_iterations": memory_after_timing,
            "peak_observed_used_bytes": memory_peak,
            "peak_observed_delta_bytes": memory_peak - memory_before["used_bytes"],
            "measurement_note": (
                "Process-visible CUDA usage sampled at phase boundaries; it includes the CUDA context "
                "and other allocations, not only this TensorRT engine."
            ),
        },
        "gpu_ms": {
            "min": min(timings),
            "mean": statistics.fmean(timings),
            "p50": _percentile(timings, 50),
            "p90": _percentile(timings, 90),
            "p99": _percentile(timings, 99),
            "max": max(timings),
        },
        "gpu_frames_per_second": 1000.0 / statistics.fmean(timings),
    }, last_outputs


def _compare_outputs(
    baseline: dict[str, np.ndarray], candidate: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Compare one matched output batch after both GPU executions complete."""
    if set(baseline) != set(candidate):
        return {"comparable": False, "reason": "output_names_differ"}
    result: dict[str, Any] = {"comparable": True, "tensors": {}}
    for name in sorted(baseline):
        left = baseline[name].astype(np.float64)
        right = candidate[name].astype(np.float64)
        difference = np.abs(left - right)
        # Relative error is only meaningful where the baseline is nonzero.
        # PTv3 head outputs are sparse, and dividing by a small floor turns
        # every exact zero into a ~1e12 outlier that masks real drift, so
        # restrict the ratio to nonzero elements and report the coverage.
        nonzero = np.abs(left) > 0.0
        result["tensors"][name] = {
            "shape": list(left.shape),
            "max_abs": float(difference.max(initial=0.0)),
            "mean_abs": float(difference.mean()) if left.size else 0.0,
            "max_relative": (
                float((difference[nonzero] / np.abs(left[nonzero])).max())
                if nonzero.any()
                else None
            ),
            "relative_elements": int(nonzero.sum()),
            "zero_baseline_elements": int(left.size - nonzero.sum()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--quantized-dir", type=Path, required=True)
    parser.add_argument(
        "--calibration-dir", type=Path, required=True, help="Replay .npz directory root"
    )
    parser.add_argument("--models", nargs="+", choices=MODEL_FILES, default=["encoder"])
    parser.add_argument("--trt-plugins", nargs="+", type=Path, default=[])
    parser.add_argument(
        "--candidate-suffix",
        default="int8",
        help=(
            "Suffix of the candidate graphs under --quantized-dir, as in "
            "ptv3_encoder.<suffix>.onnx (default: int8; e.g. fp8 for quantize.py "
            "--quantize-mode fp8 output, or any other variant of the same graph)"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--workspace-gib", type=int, default=4)
    parser.add_argument("--reuse-engines", action="store_true")
    parser.add_argument(
        "--profile-iterations",
        type=int,
        default=0,
        help="Per-layer profiling iterations in a separate pass (0 disables profiling)",
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be >= 0 and --iterations must be >= 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "models": {},
        "settings": vars(args) | {"output_dir": str(args.output_dir)},
    }
    for model in args.models:
        baseline_name, candidate_name = MODEL_FILES[model]
        if args.candidate_suffix != "int8":
            candidate_name = candidate_name.replace(".int8.", f".{args.candidate_suffix}.")
        batches = _load_batches(args.calibration_dir / model, args.max_frames)
        paths = {
            "baseline": args.baseline_dir / baseline_name,
            "candidate": args.quantized_dir / candidate_name,
        }
        engines = {
            variant: args.output_dir / "engines" / variant / f"{model}.engine" for variant in paths
        }
        for variant, onnx_path in paths.items():
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Missing {variant} ONNX model: {onnx_path}")
            if not args.reuse_engines or not engines[variant].is_file():
                _build_engine(
                    onnx_path, engines[variant], batches, args.trt_plugins, args.workspace_gib
                )
        baseline_timing, baseline_outputs = _benchmark_engine(
            engines["baseline"], batches, args.warmup, args.iterations, args.trt_plugins
        )
        candidate_timing, candidate_outputs = _benchmark_engine(
            engines["candidate"], batches, args.warmup, args.iterations, args.trt_plugins
        )
        report["models"][model] = {
            "baseline_onnx": str(paths["baseline"]),
            "candidate_onnx": str(paths["candidate"]),
            "baseline_engine": str(engines["baseline"]),
            "candidate_engine": str(engines["candidate"]),
            "baseline": baseline_timing,
            "candidate": candidate_timing,
            "speedup": baseline_timing["gpu_ms"]["mean"] / candidate_timing["gpu_ms"]["mean"],
            "output_comparison": _compare_outputs(baseline_outputs, candidate_outputs),
        }
        if args.profile_iterations:
            profiles = {
                variant: _profile_engine(
                    engines[variant],
                    batches,
                    args.warmup,
                    args.profile_iterations,
                    args.trt_plugins,
                )
                for variant in ("baseline", "candidate")
            }
            report["models"][model]["layer_profile"] = profiles
            report["models"][model]["layer_profile_diff"] = _diff_profiles(
                profiles["baseline"], profiles["candidate"]
            )
    report["created_unix"] = time.time()
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
