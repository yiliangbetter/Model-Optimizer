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

"""Benchmark a full PTv3 pipeline: the encoder chained into one task head.

``benchmark.py`` times each ONNX graph on its own and replays head inputs that
were captured from the *FP16* encoder, so its head numbers describe head-only
drift.  Deployment runs the quantized encoder into the quantized head, so this
script chains both engines on one CUDA stream, hands the encoder's
device-resident ``point_feat_*`` outputs straight to the head without a host
round trip, and reports the compounded end-to-end latency and accuracy.

Every stage is bound before the timed region, so the CUDA events measure only
the two ``execute_async_v3`` launches and never the host work between them.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

# benchmark.py is the sibling module that owns engine building, plugin loading
# and layer-profile summarizing; reuse it rather than forking those routines.
from benchmark import (
    MODEL_FILES,
    _build_engine,
    _inspect_layers,
    _load_batches,
    _load_plugins,
    _make_layer_profiler,
    _percentile,
    _release_cached_memory,
    summarize_layer_profile,
)

__all__ = ["main"]

# The encoder's five per-stage feature outputs, and the only tensors the head
# reads from it.  Everything else a head consumes is preprocessing metadata that
# comes from the replay batch.
FEATURE_PREFIX = "point_feat_"

PIPELINES = {"det3d": "det3d_head", "seg3d": "seg3d_head"}


def _head_module(nodes: list[str]) -> str:
    """Return the dominant head submodule for a layer's ONNX nodes.

    Head node paths are irregular — ``/bbox_head/decoder.0/...``,
    ``/bev_neck/bev_projector/...``, ``/seg3d_head/dec/dec2/...`` — and do not
    follow the encoder's fixed ``/enc/<stage>/<block>/<submodule>`` depth, so
    group on the first two components instead of a fixed index.
    """
    counts: dict[str, int] = {}
    for node in nodes:
        parts = [part for part in node.split("/") if part]
        name = "/".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else "unknown")
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "unattributed"
    return max(counts, key=lambda name: counts[name])


class _PipelineRunner:
    """Run the encoder and one head back to back on a single CUDA stream."""

    def __init__(self, engine_paths: dict[str, Path], plugins: list[Path]) -> None:
        import cupy as cp
        import tensorrt as trt

        self.cp = cp
        self.trt = trt
        _load_plugins(plugins, trt)
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.engines: dict[str, Any] = {}
        self.contexts: dict[str, Any] = {}
        self.inputs: dict[str, set[str]] = {}
        for stage, path in engine_paths.items():
            engine = runtime.deserialize_cuda_engine(path.read_bytes())
            if engine is None:
                raise RuntimeError(f"TensorRT could not deserialize {path}")
            self.engines[stage] = engine
            self.contexts[stage] = engine.create_execution_context()
            self.inputs[stage] = {
                engine.get_tensor_name(index)
                for index in range(engine.num_io_tensors)
                if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.INPUT
            }
        self.stream = cp.cuda.Stream(non_blocking=True)
        self._bound: tuple[dict[str, Any], ...] = ()

    def _bind(self, stage: str, feed: dict[str, Any]) -> dict[str, Any]:
        """Bind one stage's inputs, allocate its outputs, and return them.

        Output shapes are queried only after every input shape is set, which is
        what lets the head be bound before the encoder has actually run: PTv3
        shapes are derived from the input shapes, not from tensor values.
        """
        engine, context = self.engines[stage], self.contexts[stage]
        for name, value in feed.items():
            context.set_input_shape(name, value.shape)
            context.set_tensor_address(name, value.data.ptr)
        missing = self.inputs[stage] - feed.keys()
        if missing:
            raise ValueError(f"{stage} engine is missing inputs {sorted(missing)}")
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == self.trt.TensorIOMode.INPUT:
                continue
            shape = tuple(context.get_tensor_shape(name))
            if any(dimension < 0 for dimension in shape):
                raise RuntimeError(
                    f"{stage} output {name!r} has data-dependent shape {shape}; "
                    "this script pre-allocates outputs and cannot bind it"
                )
            value = self.cp.empty(shape, dtype=self.trt.nptype(engine.get_tensor_dtype(name)))
            outputs[name] = value
            context.set_tensor_address(name, value.data.ptr)
        return outputs

    def prepare(
        self, encoder_batch: dict[str, np.ndarray], head_batch: dict[str, np.ndarray]
    ) -> dict[str, Any]:
        """Upload one frame and bind both stages. Deliberately outside timing."""
        cp = self.cp
        with self.stream:
            encoder_feed = {
                name: cp.asarray(value)
                for name, value in encoder_batch.items()
                if name in self.inputs["encoder"]
            }
            encoder_outputs = self._bind("encoder", encoder_feed)
            head_feed = {
                name: cp.asarray(value)
                for name, value in head_batch.items()
                if name in self.inputs["head"] and not name.startswith(FEATURE_PREFIX)
            }
            for name in self.inputs["head"]:
                if not name.startswith(FEATURE_PREFIX):
                    continue
                if name not in encoder_outputs:
                    raise ValueError(f"Encoder does not produce head input {name!r}")
                recorded = head_batch.get(name)
                if recorded is not None and tuple(recorded.shape) != encoder_outputs[name].shape:
                    raise ValueError(
                        f"{name} is {encoder_outputs[name].shape} out of the encoder but "
                        f"{recorded.shape} in the head replay batch; the two calibration "
                        "sets are not from the same frames"
                    )
                # Hand the head the encoder's own device buffer: no copy, and no
                # host round trip that would let FP16 features leak in.
                head_feed[name] = encoder_outputs[name]
            head_outputs = self._bind("head", head_feed)
        self.stream.synchronize()
        # TensorRT holds raw device pointers, not references. Every bound buffer
        # has to outlive execute(), including encoder outputs the head does not
        # read, or CuPy returns its block to the pool and the engine writes into
        # memory the next allocation can hand out.
        self._bound = (encoder_feed, encoder_outputs, head_feed, head_outputs)
        return head_outputs

    def execute(self) -> tuple[float, float, float]:
        """Launch both bound stages and return encoder / head / total GPU ms."""
        if not self._bound:
            raise RuntimeError("execute() needs a prepare() call to bind a frame first")
        cp = self.cp
        start, middle, end = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
        with self.stream:
            start.record(self.stream)
            if not self.contexts["encoder"].execute_async_v3(self.stream.ptr):
                raise RuntimeError("TensorRT execute_async_v3 failed for the encoder")
            middle.record(self.stream)
            if not self.contexts["head"].execute_async_v3(self.stream.ptr):
                raise RuntimeError("TensorRT execute_async_v3 failed for the head")
            end.record(self.stream)
        end.synchronize()
        return (
            float(cp.cuda.get_elapsed_time(start, middle)),
            float(cp.cuda.get_elapsed_time(middle, end)),
            float(cp.cuda.get_elapsed_time(start, end)),
        )

    def run(
        self, encoder_batch: dict[str, np.ndarray], head_batch: dict[str, np.ndarray]
    ) -> tuple[tuple[float, float, float], dict[str, np.ndarray]]:
        """Prepare, execute and fetch one frame."""
        outputs = self.prepare(encoder_batch, head_batch)
        timings = self.execute()
        return timings, {name: self.cp.asnumpy(value) for name, value in outputs.items()}

    def device_memory_bytes(self) -> dict[str, int]:
        """Return each engine's TensorRT device-memory requirement."""
        sizes = {}
        for stage, engine in self.engines.items():
            if hasattr(engine, "device_memory_size_v2"):
                sizes[stage] = int(engine.device_memory_size_v2)
            else:
                sizes[stage] = int(engine.device_memory_size)
        sizes["total"] = sum(sizes.values())
        return sizes

    def memory_snapshot(self) -> dict[str, int]:
        """Return process-visible CUDA usage and CuPy pool usage."""
        free, total = self.cp.cuda.runtime.memGetInfo()
        pool = self.cp.get_default_memory_pool()
        return {
            "used_bytes": int(total - free),
            "free_bytes": int(free),
            "total_bytes": int(total),
            "cupy_pool_used_bytes": int(pool.used_bytes()),
            "cupy_pool_reserved_bytes": int(pool.total_bytes()),
        }


def _benchmark_pipeline(
    engine_paths: dict[str, Path],
    encoder_batches: list[dict[str, np.ndarray]],
    head_batches: list[dict[str, np.ndarray]],
    warmup: int,
    iterations: int,
    plugins: list[Path],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Time one chained variant and return its report plus the last head outputs."""
    runner = _PipelineRunner(engine_paths, plugins)
    # Drop blocks the previous variant left pooled so both variants' memory
    # snapshots start from a comparable device state.
    _release_cached_memory(runner.cp)
    memory_before = runner.memory_snapshot()
    frames = len(encoder_batches)
    for index in range(warmup):
        runner.run(encoder_batches[index % frames], head_batches[index % frames])
    memory_after_warmup = runner.memory_snapshot()

    encoder_ms: list[float] = []
    head_ms: list[float] = []
    total_ms: list[float] = []
    last_outputs: dict[str, np.ndarray] = {}
    for index in range(iterations):
        timings, last_outputs = runner.run(
            encoder_batches[index % frames], head_batches[index % frames]
        )
        encoder_ms.append(timings[0])
        head_ms.append(timings[1])
        total_ms.append(timings[2])
    memory_after_timing = runner.memory_snapshot()

    samples = [memory_before, memory_after_warmup, memory_after_timing]
    peak = max(sample["used_bytes"] for sample in samples)

    def _statistics(values: list[float]) -> dict[str, float]:
        return {
            "min": min(values),
            "mean": statistics.fmean(values),
            "p50": _percentile(values, 50),
            "p90": _percentile(values, 90),
            "p99": _percentile(values, 99),
            "max": max(values),
        }

    return {
        "iterations": len(total_ms),
        "warmup_iterations": warmup,
        "engine_serialized_bytes": {
            stage: path.stat().st_size for stage, path in engine_paths.items()
        }
        | {"total": sum(path.stat().st_size for path in engine_paths.values())},
        "tensorrt_device_memory_bytes": runner.device_memory_bytes(),
        "gpu_memory": {
            "before_engine_execution": memory_before,
            "after_warmup": memory_after_warmup,
            "after_timed_iterations": memory_after_timing,
            "peak_observed_used_bytes": peak,
            "peak_observed_delta_bytes": peak - memory_before["used_bytes"],
            "measurement_note": (
                "Process-visible CUDA usage sampled at phase boundaries; it includes the "
                "CUDA context and other allocations, not only these TensorRT engines."
            ),
        },
        "gpu_ms": _statistics(total_ms),
        "encoder_gpu_ms": _statistics(encoder_ms),
        "head_gpu_ms": _statistics(head_ms),
        "gpu_frames_per_second": 1000.0 / statistics.fmean(total_ms),
    }, last_outputs


def _tensor_metrics(baseline: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Compare one output tensor, choosing metrics by kind.

    Label outputs are integer class indices where an L2 norm is meaningless, so
    they report an agreement rate instead.  Float outputs report relative L2,
    SNR and cosine similarity together with the baseline's own scale, because
    normalizations disagree by several fold on PTv3's heavy-tailed activations
    and a single ratio cannot be interpreted without knowing which one it is.
    """
    common: dict[str, Any] = {"shape": list(baseline.shape), "dtype": str(baseline.dtype)}
    if not np.issubdtype(baseline.dtype, np.floating):
        matches = int((baseline == candidate).sum())
        return common | {
            "kind": "label",
            "elements": int(baseline.size),
            "matching_elements": matches,
            "match_rate": (matches / baseline.size) if baseline.size else None,
        }

    left = baseline.astype(np.float64)
    right = candidate.astype(np.float64)
    # The FP16 detection head emits NaN on a few object queries for some frames.
    # One such element makes every norm below NaN, so score the finite overlap
    # and report the exclusion rather than propagating it into the summary.
    finite = np.isfinite(left) & np.isfinite(right)
    common |= {
        "non_finite_baseline": int((~np.isfinite(left)).sum()),
        "non_finite_candidate": int((~np.isfinite(right)).sum()),
        "compared_elements": int(finite.sum()),
    }
    if not finite.all():
        left, right = left[finite], right[finite]
    difference = left - right
    baseline_l2 = float(np.linalg.norm(left))
    error_l2 = float(np.linalg.norm(difference))
    baseline_mean_abs = float(np.abs(left).mean()) if left.size else 0.0
    return common | {
        "kind": "float",
        "max_abs": float(np.abs(difference).max(initial=0.0)),
        "mean_abs": float(np.abs(difference).mean()) if left.size else 0.0,
        "relative_l2": (error_l2 / baseline_l2) if baseline_l2 else None,
        "mean_magnitude_ratio": (
            (float(np.abs(difference).mean()) / baseline_mean_abs) if baseline_mean_abs else None
        ),
        "snr_db": (
            20.0 * float(np.log10(baseline_l2 / error_l2)) if baseline_l2 and error_l2 else None
        ),
        "cosine": (
            float((left * right).sum() / (baseline_l2 * float(np.linalg.norm(right))))
            if baseline_l2 and np.linalg.norm(right)
            else None
        ),
        "mean_bias": float(difference.mean()) if left.size else 0.0,
        # Recorded so the ratios above are interpretable without re-running:
        # PTv3 activations are heavy-tailed and rms/mean_abs runs 2-5x.
        "baseline_rms": (baseline_l2 / np.sqrt(left.size)) if left.size else 0.0,
        "baseline_mean_abs": baseline_mean_abs,
        "baseline_max_abs": float(np.abs(left).max(initial=0.0)),
    }


# TransFusion's detection head emits one column per object query, and the query
# set is chosen from the heatmap at run time.  If two variants propose different
# objects, column i is a different object in each, so element-wise metrics on
# these tensors compare unrelated boxes.  `dense_heatmap` is the only detection
# output indexed by BEV cell rather than by query.
_QUERY_INDEXED = frozenset(
    {"center", "dim", "height", "heatmap", "query_heatmap_score", "query_labels", "rot", "vel"}
)


def _proposal_agreement(
    baseline: np.ndarray, candidate: np.ndarray, counts: tuple[int, ...] = (100, 500)
) -> dict[str, Any]:
    """Return top-K BEV-cell overlap between two dense heatmaps.

    TransFusion initializes its object queries from the top responses of the
    dense heatmap, so how much of that top-K set survives quantization is a
    decode-free proxy for whether the same objects get proposed at all — which
    the per-query tensors cannot answer once the query sets diverge.
    """
    # Collapse the class axis the way query initialization does: a cell competes
    # on its strongest class.
    left = baseline.reshape(baseline.shape[-3], -1).max(axis=0)
    right = candidate.reshape(candidate.shape[-3], -1).max(axis=0)
    result = {}
    for count in counts:
        top = min(count, left.size)
        overlap = np.intersect1d(
            np.argpartition(-left, top - 1)[:top], np.argpartition(-right, top - 1)[:top]
        ).size
        result[f"top{count}_overlap"] = overlap / top
    return result


def _compare_outputs(
    baseline: dict[str, np.ndarray], candidate: dict[str, np.ndarray], pipeline: str
) -> dict[str, Any]:
    """Compare the pipeline's final head outputs between two variants."""
    if set(baseline) != set(candidate):
        return {"comparable": False, "reason": "output_names_differ"}
    tensors = {}
    for name in sorted(baseline):
        metrics = _tensor_metrics(baseline[name], candidate[name])
        if pipeline == "det3d" and name in _QUERY_INDEXED:
            metrics["alignment"] = "query_indexed"
            metrics["alignment_note"] = (
                "Column i is whichever object each variant's query initialization "
                "picked, so these element-wise figures only describe the same box "
                "where query_labels agrees. Read dense_heatmap and "
                "proposal_agreement instead."
            )
        tensors[name] = metrics
    result: dict[str, Any] = {"comparable": True, "tensors": tensors}
    if pipeline == "det3d" and "dense_heatmap" in baseline:
        result["proposal_agreement"] = _proposal_agreement(
            baseline["dense_heatmap"], candidate["dense_heatmap"]
        )
    return result


def _aggregate(per_frame: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce a metric dict measured on many frames to mean / min / max.

    The per-frame values are kept alongside the summary: a mean on its own
    cannot say whether the gap between two runs is larger than the frame-to-
    frame spread, and comparing draws is the whole point of sweeping more than
    one. Sixty-four floats per metric is a rounding error in the report JSON.
    """
    summary: dict[str, Any] = {}
    for key in per_frame[0]:
        values = [frame[key] for frame in per_frame]
        numeric = [
            value
            for value in values
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        # Shapes, dtypes and notes are per-frame constants, not measurements; a
        # metric that is None on some frames (an all-zero baseline) is not one
        # either, so only aggregate when every frame produced a number.
        if numeric and len(numeric) == len(values):
            summary[key] = {
                "mean": float(np.mean(numeric)),
                "min": float(np.min(numeric)),
                "max": float(np.max(numeric)),
                "per_frame": [float(value) for value in numeric],
            }
        else:
            summary[key] = values[0]
    return summary


def _accuracy_sweep(
    engine_paths: dict[str, dict[str, Path]],
    encoder_batches: list[dict[str, np.ndarray]],
    head_batches: list[dict[str, np.ndarray]],
    plugins: list[Path],
    pipeline: str,
) -> dict[str, Any]:
    """Compare both variants' head outputs on every replay frame.

    Timing replays frames round-robin and can only keep the last one's outputs,
    which makes a single-frame accuracy claim.  Drift varies with voxel count and
    scene content, so run both pipelines over the whole replay set and report the
    spread rather than one frame.
    """
    runners = {
        variant: _PipelineRunner(engine_paths[variant], plugins)
        for variant in ("baseline", "candidate")
    }
    per_tensor: dict[str, list[dict[str, Any]]] = {}
    extras: list[dict[str, Any]] = []
    for encoder_batch, head_batch in zip(encoder_batches, head_batches):
        outputs = {}
        for variant, runner in runners.items():
            bound = runner.prepare(encoder_batch, head_batch)
            runner.execute()
            outputs[variant] = {name: runner.cp.asnumpy(value) for name, value in bound.items()}
        comparison = _compare_outputs(outputs["baseline"], outputs["candidate"], pipeline)
        if not comparison["comparable"]:
            return comparison
        for name, metrics in comparison["tensors"].items():
            per_tensor.setdefault(name, []).append(metrics)
        if "proposal_agreement" in comparison:
            extras.append(comparison["proposal_agreement"])
    result: dict[str, Any] = {
        "frames": len(encoder_batches),
        "tensors": {name: _aggregate(frames) for name, frames in per_tensor.items()},
    }
    if extras:
        result["proposal_agreement"] = _aggregate(extras)
    return result


class _StageView:
    """Expose one pipeline stage with the attribute names ``_inspect_layers`` wants.

    ``benchmark._inspect_layers`` was written against the single-engine runner,
    which carries ``engine``/``context``/``trt`` directly; this adapts one stage
    of the two-engine runner to that shape.
    """

    def __init__(self, runner: _PipelineRunner, stage: str) -> None:
        self.engine = runner.engines[stage]
        self.context = runner.contexts[stage]
        self.trt = runner.trt


def _profile_pipeline(
    engine_paths: dict[str, Path],
    encoder_batches: list[dict[str, np.ndarray]],
    head_batches: list[dict[str, np.ndarray]],
    warmup: int,
    iterations: int,
    plugins: list[Path],
) -> dict[str, Any]:
    """Collect per-layer GPU time for both stages in a separate chained pass.

    ``IProfiler`` synchronizes around every layer, so these totals overstate the
    unprofiled latency.  Use them for attribution only.
    """
    runner = _PipelineRunner(engine_paths, plugins)
    frames = len(encoder_batches)
    for index in range(warmup):
        runner.run(encoder_batches[index % frames], head_batches[index % frames])
    # Inspect only after a run has bound input shapes, so Myelin can report.
    build_info = {stage: _inspect_layers(_StageView(runner, stage)) for stage in runner.engines}
    profilers = {stage: _make_layer_profiler(runner.trt) for stage in runner.engines}
    for stage, profiler in profilers.items():
        runner.contexts[stage].profiler = profiler
    for index in range(iterations):
        runner.run(encoder_batches[index % frames], head_batches[index % frames])
    for stage in runner.engines:
        runner.contexts[stage].profiler = None

    return {
        "encoder": summarize_layer_profile(profilers["encoder"], build_info["encoder"], iterations),
        "head": summarize_layer_profile(
            profilers["head"], build_info["head"], iterations, submodule_fn=_head_module
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--quantized-dir", type=Path, required=True)
    parser.add_argument(
        "--calibration-dir", type=Path, required=True, help="Replay .npz directory root"
    )
    parser.add_argument(
        "--pipeline",
        choices=PIPELINES,
        required=True,
        help="Which task head the encoder feeds",
    )
    parser.add_argument("--trt-plugins", nargs="+", type=Path, default=[])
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
    parser.add_argument(
        "--accuracy-sweep",
        action="store_true",
        help=(
            "Compare both variants on every replay frame instead of only the last "
            "timed one, and report the spread"
        ),
    )
    parser.add_argument(
        "--stage-attribution",
        action="store_true",
        help=(
            "Also sweep the two mixed pipelines (FP16 encoder + INT8 head, INT8 "
            "encoder + FP16 head) to attribute end-to-end drift to a stage"
        ),
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be >= 0 and --iterations must be >= 1")

    head = PIPELINES[args.pipeline]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batches = {
        "encoder": _load_batches(args.calibration_dir / "encoder", args.max_frames),
        "head": _load_batches(args.calibration_dir / head, args.max_frames),
    }
    if len(batches["encoder"]) != len(batches["head"]):
        raise ValueError(
            f"encoder has {len(batches['encoder'])} replay frames but {head} has "
            f"{len(batches['head'])}; the chained pipeline needs them frame-aligned"
        )

    onnx_paths = {
        variant: {
            stage: directory / MODEL_FILES[name][index]
            for stage, name in (("encoder", "encoder"), ("head", head))
        }
        for variant, directory, index in (
            ("baseline", args.baseline_dir, 0),
            ("candidate", args.quantized_dir, 1),
        )
    }
    engine_paths = {
        variant: {
            stage: args.output_dir / "engines" / variant / f"{stage}.engine" for stage in stages
        }
        for variant, stages in onnx_paths.items()
    }
    for variant, stages in onnx_paths.items():
        for stage, onnx_path in stages.items():
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Missing {variant} {stage} ONNX model: {onnx_path}")
            engine_path = engine_paths[variant][stage]
            if not args.reuse_engines or not engine_path.is_file():
                _build_engine(
                    onnx_path,
                    engine_path,
                    batches[stage],
                    args.trt_plugins,
                    args.workspace_gib,
                )

    results = {}
    outputs = {}
    for variant in ("baseline", "candidate"):
        results[variant], outputs[variant] = _benchmark_pipeline(
            engine_paths[variant],
            batches["encoder"],
            batches["head"],
            args.warmup,
            args.iterations,
            args.trt_plugins,
        )

    report: dict[str, Any] = {
        "pipeline": f"encoder+{head}",
        "onnx": {variant: {s: str(p) for s, p in v.items()} for variant, v in onnx_paths.items()},
        "engines": {
            variant: {s: str(p) for s, p in v.items()} for variant, v in engine_paths.items()
        },
        "baseline": results["baseline"],
        "candidate": results["candidate"],
        "speedup": results["baseline"]["gpu_ms"]["mean"] / results["candidate"]["gpu_ms"]["mean"],
        "output_comparison": _compare_outputs(
            outputs["baseline"], outputs["candidate"], args.pipeline
        ),
        "settings": vars(args) | {"output_dir": str(args.output_dir)},
    }
    if args.accuracy_sweep:
        report["accuracy_sweep"] = _accuracy_sweep(
            engine_paths, batches["encoder"], batches["head"], args.trt_plugins, args.pipeline
        )
    if args.stage_attribution:
        # Swap one stage at a time against the same FP16 reference. Quantizing
        # both at once cannot say which stage spent the accuracy budget.
        report["stage_attribution"] = {
            name: _accuracy_sweep(
                {"baseline": engine_paths["baseline"], "candidate": mixed},
                batches["encoder"],
                batches["head"],
                args.trt_plugins,
                args.pipeline,
            )
            for name, mixed in (
                (
                    "int8_encoder_fp16_head",
                    {
                        "encoder": engine_paths["candidate"]["encoder"],
                        "head": engine_paths["baseline"]["head"],
                    },
                ),
                (
                    "fp16_encoder_int8_head",
                    {
                        "encoder": engine_paths["baseline"]["encoder"],
                        "head": engine_paths["candidate"]["head"],
                    },
                ),
            )
        }
    if args.profile_iterations:
        report["layer_profile"] = {
            variant: _profile_pipeline(
                engine_paths[variant],
                batches["encoder"],
                batches["head"],
                args.warmup,
                args.profile_iterations,
                args.trt_plugins,
            )
            for variant in ("baseline", "candidate")
        }
    report["created_unix"] = time.time()
    (args.output_dir / "pipeline.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k != "layer_profile"}, indent=2, default=str)
    )


if __name__ == "__main__":
    main()
