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

"""Score PTv3 pipelines against labeled T4dataset ground truth.

Everything else in this example measures how far a quantized pipeline drifts
from the FP16 one. That cannot say what the drift costs: agreement stays high
when both models are wrong in the same way, which is exactly how the intensity
normalization defect went unnoticed. This script scores each pipeline against
ground truth instead, with the metric suites and the post-processing the model
was trained and evaluated with in Autoware-ML.

Three restartable stages::

    prepare  Preprocess a labeled split once (corrected intensity, per-frame
             point width) and cache, per frame, the encoder feed, the head
             metadata, the grid-sampling inverse, the aligned point labels and
             the filtered detection ground truth.
    infer    Build TensorRT engines for one set of ONNX graphs, chain the
             encoder into both heads on one CUDA stream over the cached frames,
             and store the raw head outputs.
    score    Run Autoware-ML's segmentation and detection metric suites on each
             stored run, then report paired deltas against a reference run with
             a cluster bootstrap over scenes.

Frames within a scene are near-duplicates (20-frame stride), so every interval
here resamples scenes, not frames; the effective sample size is the scene count.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

_EXAMPLE_DIR = Path(__file__).resolve().parent
if str(_EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLE_DIR))

import ptv3_preprocess as pp  # noqa: E402
import t4_splits  # noqa: E402
from benchmark import MODEL_FILES, _build_engine  # noqa: E402
from pipeline import FEATURE_PREFIX, _PipelineRunner  # noqa: E402

__all__ = ["main"]

HEADS = ("seg3d_head", "det3d_head")
ENCODER_KEY, SEG_KEY, DET_KEY = "enc__", "seg__", "det__"

# Relative to an Autoware-ML checkout root. The multi-task config is the one the
# deployed ptv3_{encoder,det3d_head,seg3d_head}.onnx package was trained with.
DETECTION_BASE_CONFIG = Path("autoware_ml/configs/tasks/multi/ptv3/base.yaml")
DETECTION_MODEL_CONFIG = Path(
    "autoware_ml/configs/tasks/multi/ptv3/voxel012_122m_t4dataset_j6gen2.yaml"
)
DETECTION_DATASET_CONFIG = Path("autoware_ml/configs/datasets/t4dataset/detection3d.yaml")
SEGMENTATION_DATASET_CONFIG = Path("autoware_ml/configs/datasets/t4dataset/segmentation3d.yaml")
_BOX_TRANSFORM_PREFIX = "autoware_ml.transforms.boxes3d."
_INTERPOLATION = re.compile(r"\$\{([\w.]+)\}")


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class DetectionConfig:
    """Everything the detection head's post-processing and metric need.

    Read from the Autoware-ML configs rather than retyped, so that a change to a
    threshold or an NMS group upstream shows up here as a different number
    instead of a silent disagreement.
    """

    class_names: tuple[str, ...]
    point_cloud_range: list[float]
    head_voxel_size: list[float]
    out_size_factor: int
    code_size: int
    num_proposals: int
    post_center_range: list[float]
    score_threshold: list[float]
    nms_type: str | None
    nms_min_radius: float
    post_max_size: int
    nms_groups: list[dict[str, Any]]
    eval_class_range: dict[str, float]
    metric_ranges: list[dict[str, Any]]
    metric_thresholds: tuple[float, ...]
    metric_min_num_points: int
    gt_transforms: list[dict[str, Any]]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve(value: Any, model_cfg: dict[str, Any], dataset_cfg: dict[str, Any]) -> Any:
    """Resolve the handful of Hydra interpolations these configs use.

    Only two scopes occur in the entries this script reads: the dataset group
    (``${dataset.detection3d.x}`` / ``${t4dataset.detection3d.x}``) and the
    model config's own top level (``${point_cloud_range}``).
    """
    if isinstance(value, str):
        match = _INTERPOLATION.fullmatch(value)
        if match is None:
            return value
        key = match.group(1)
        for prefix in ("dataset.detection3d.", "t4dataset.detection3d."):
            if key.startswith(prefix):
                return _resolve(dataset_cfg[key[len(prefix) :]], model_cfg, dataset_cfg)
        if key in model_cfg:
            return _resolve(model_cfg[key], model_cfg, dataset_cfg)
        raise KeyError(f"Cannot resolve {value!r} from the detection configs")
    if isinstance(value, list):
        return [_resolve(item, model_cfg, dataset_cfg) for item in value]
    if isinstance(value, dict):
        return {key: _resolve(item, model_cfg, dataset_cfg) for key, item in value.items()}
    return value


def load_detection_config(autoware_ml_root: str | Path) -> DetectionConfig:
    """Read decode, NMS, ground-truth filtering and metric settings from Autoware-ML."""
    from omegaconf import OmegaConf

    root = Path(autoware_ml_root)

    def _load(path: Path) -> dict[str, Any]:
        return OmegaConf.to_container(OmegaConf.load(root / path), resolve=False)

    base, model, dataset = (
        _load(DETECTION_BASE_CONFIG),
        _load(DETECTION_MODEL_CONFIG),
        _load(DETECTION_DATASET_CONFIG),
    )
    # The task config overlays the base one; top-level keys such as
    # ``num_classes`` or ``num_proposals`` may be defined in either.
    scope = _deep_merge(base, model)
    head = _resolve(scope["model"]["bbox_head"], scope, dataset)
    coder = head["bbox_coder"]
    suite = dataset["metrics"][0]
    gt_transforms = [
        {k: _resolve(v, scope, dataset) for k, v in entry.items()}
        for entry in model["datamodule"]["val_transforms"]["pipeline"]
        if str(entry.get("_target_", "")).startswith(_BOX_TRANSFORM_PREFIX)
    ]
    ranges = [
        {"name": r["name"], "min_distance": r["min_distance"], "max_distance": r["max_distance"]}
        for r in _resolve(suite["ranges"], scope, dataset)
    ]
    return DetectionConfig(
        class_names=tuple(dataset["class_names"]),
        point_cloud_range=list(model["point_cloud_range"]),
        head_voxel_size=list(model["head_voxel_size"]),
        out_size_factor=int(coder["out_size_factor"]),
        code_size=int(coder["code_size"]),
        num_proposals=int(model["num_proposals"]),
        post_center_range=list(coder["post_center_range"]),
        score_threshold=list(coder["score_threshold"]),
        nms_type=head.get("nms_type"),
        nms_min_radius=float(head["nms_min_radius"]),
        post_max_size=int(head["post_max_size"]),
        nms_groups=list(head.get("nms_groups") or []),
        eval_class_range=dict(_resolve(suite["eval_class_range"], scope, dataset)),
        metric_ranges=ranges,
        metric_thresholds=tuple(float(t) for t in suite["thresholds"]),
        metric_min_num_points=int(suite["min_num_points"]),
        gt_transforms=gt_transforms,
    )


def load_segmentation_ranges(autoware_ml_root: str | Path) -> list[dict[str, Any]]:
    """Read the segmentation metric's range bands from the dataset config."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(
        OmegaConf.load(Path(autoware_ml_root) / SEGMENTATION_DATASET_CONFIG), resolve=False
    )
    return [
        {"name": r["name"], "min_distance": r["min_distance"], "max_distance": r["max_distance"]}
        for r in cfg["metrics"][0]["ranges"]
    ]


def build_gt_transforms(config: DetectionConfig) -> list[Any]:
    """Instantiate the box transforms of the val pipeline, in pipeline order.

    These are the transforms that decide which annotations count as ground
    truth at evaluation time: class merging and name mapping, attribute and
    validity filtering, the range crop, and the minimum-point filters. Running
    the real ones is what keeps this evaluation comparable to Autoware-ML's.
    """
    transforms = []
    for entry in config.gt_transforms:
        module_name, _, class_name = entry["_target_"].rpartition(".")
        kwargs = {key: value for key, value in entry.items() if key != "_target_"}
        transforms.append(getattr(importlib.import_module(module_name), class_name)(**kwargs))
    return transforms


def _git_sha(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_name(index: int) -> str:
    return f"frame_{index:05d}.npz"


# -------------------------------------------------------------------------- prepare


def _strip(batch: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    return {key[len(prefix) :]: value for key, value in batch.items() if key.startswith(prefix)}


def _calibration_scenes(manifests: Sequence[Path]) -> set[str]:
    """``dataset/scene`` directories the calibration batches were drawn from."""
    scenes: set[str] = set()
    for path in manifests:
        for entry in json.loads(path.read_text())["frames"]:
            scenes.add(f"{entry['dataset']}/{entry['scene']}")
    return scenes


def cmd_prepare(args: argparse.Namespace) -> None:
    pp.add_autoware_ml_to_path(args.autoware_ml_root)
    frames = t4_splits.load_split(args.split_info, args.dataset_root)
    classes = t4_splits.load_segmentation_classes(args.autoware_ml_root)
    detection = load_detection_config(args.autoware_ml_root)
    gt_transforms = build_gt_transforms(detection)
    # A split labels what its dataset was annotated for: the lidarseg databases
    # carry point labels and no boxes, the detection databases the reverse. Record
    # which tasks this cache can score so ``score`` does not treat an unlabeled
    # task as a run of empty ground truth.
    label_tasks = [
        task
        for task, present in (
            ("segmentation", any(frame.semantic_mask_path for frame in frames)),
            ("detection", any(frame.instances for frame in frames)),
        )
        if present
    ]
    if not label_tasks:
        raise ValueError(f"{args.split_info} has neither point labels nor boxes")
    # Frames whose scene supplied calibration batches would make INT8 ranges
    # in-sample for the evaluation; drop them before any subsampling.
    excluded_scenes = _calibration_scenes(args.exclude_calibration_manifest)
    excluded = [
        frame.index
        for frame in frames
        if any(scene in str(frame.lidar_path) for scene in excluded_scenes)
    ]
    frames = [frame for frame in frames if frame.index not in set(excluded)]
    selected = frames[:: args.frame_stride]
    if args.max_frames:
        selected = selected[: args.max_frames]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest: dict[str, Any] = {
        "split_info": str(args.split_info),
        "dataset_root": str(args.dataset_root),
        "autoware_ml_root": str(args.autoware_ml_root),
        "autoware_ml_commit": _git_sha(Path(args.autoware_ml_root)),
        "modelopt_commit": _git_sha(_EXAMPLE_DIR),
        "label_tasks": label_tasks,
        "excluded_calibration_scenes": sorted(excluded_scenes),
        "excluded_frames": excluded,
        "frame_stride": args.frame_stride,
        "intensity_scale": pp.INTENSITY_SCALE,
        "close_radius": pp.CLOSE_RADIUS,
        "point_cloud_range": list(pp.POINT_CLOUD_RANGE),
        "grid_size": pp.GRID_SIZE,
        "segmentation": asdict(classes),
        "detection": asdict(detection),
        "created_unix": time.time(),
        "frames": [],
    }
    if args.resume and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text())
        done = {entry["index"] for entry in previous["frames"]}
        manifest["frames"] = previous["frames"]
    else:
        done = set()

    # The heads' non-feature inputs depend only on the frame, so they are built
    # here with shape-only stand-ins for the encoder features and the feature
    # entries dropped; infer() wires the real device-resident features in.
    started = time.perf_counter()
    for position, frame in enumerate(selected):
        if frame.index in done:
            continue
        tick = time.perf_counter()
        points, keep = pp.load_t4_frame(
            frame.lidar_path, load_dim=frame.num_pts_feats, return_keep_mask=True
        )
        if frame.semantic_mask_path is not None:
            labels = t4_splits.load_semantic_labels(frame, classes)[keep]
        else:
            labels = np.full(int(keep.sum()), classes.ignore_index, dtype=np.int64)
        processed = pp.preprocess_frame(points, segment=labels, return_mapping=True)
        encoder_feed = pp.encoder_inputs(processed)
        stage_counts = [processed.num_voxels] + [
            int(meta.grid_coord.shape[0]) for meta in processed.pooling_metadata
        ]
        stand_ins = [np.empty((count, 0), np.float32) for count in stage_counts]
        seg_feed = {
            k: v
            for k, v in pp.seg3d_head_inputs(processed, stand_ins).items()
            if not k.startswith(FEATURE_PREFIX)
        }
        det_feed = {
            k: v
            for k, v in pp.det3d_head_inputs(processed, stand_ins).items()
            if not k.startswith(FEATURE_PREFIX)
        }
        sample: dict[str, Any] = {
            "instances": [dict(instance) for instance in frame.instances],
            "class_names": list(detection.class_names),
            # ObjectRangeMinPointsFilter counts points inside each box; in the
            # val pipeline it runs on the range-filtered original points.
            "coord": processed.origin_coord,
        }
        for transform in gt_transforms:
            sample = transform(sample)
        gt_boxes = np.asarray(sample.get("gt_boxes", np.zeros((0, 9))), np.float32).reshape(-1, 9)
        gt_labels = np.asarray(sample.get("gt_labels", np.zeros((0,))), np.int64).reshape(-1)
        gt_num_points = np.asarray(sample.get("gt_num_points", np.zeros((0,))), np.int64).reshape(
            -1
        )
        payload: dict[str, np.ndarray] = {
            **{ENCODER_KEY + k: v for k, v in encoder_feed.items()},
            **{SEG_KEY + k: v for k, v in seg_feed.items()},
            **{DET_KEY + k: v for k, v in det_feed.items()},
            "inverse": processed.inverse.numpy().astype(np.int64),
            "origin_segment": processed.origin_segment.astype(np.int16),
            "origin_coord": processed.origin_coord.astype(np.float32),
            "gt_boxes": gt_boxes,
            "gt_labels": gt_labels,
            "gt_num_points": gt_num_points,
            "stage_counts": np.asarray(stage_counts, np.int64),
        }
        np.savez(args.output_dir / _frame_name(frame.index), **payload)
        manifest["frames"].append(
            {
                "index": frame.index,
                "token": frame.token,
                "scene_token": frame.scene_token,
                "lidar_path": str(frame.lidar_path),
                "num_pts_feats": frame.num_pts_feats,
                "raw_points": int(keep.shape[0]),
                "kept_points": int(points.shape[0]),
                "in_range_points": int(processed.origin_coord.shape[0]),
                "num_voxels": processed.num_voxels,
                "stage_counts": stage_counts,
                "labeled_points": int((processed.origin_segment != classes.ignore_index).sum()),
                "instances": len(frame.instances),
                "gt_boxes": int(gt_boxes.shape[0]),
                "shapes": {
                    "encoder": {k: list(v.shape) for k, v in encoder_feed.items()},
                    "seg3d_head": {k: list(v.shape) for k, v in seg_feed.items()},
                    "det3d_head": {k: list(v.shape) for k, v in det_feed.items()},
                },
                "seconds": time.perf_counter() - tick,
            }
        )
        manifest["frames"].sort(key=lambda entry: entry["index"])
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
        elapsed = time.perf_counter() - started
        print(
            f"[{position + 1}/{len(selected)}] frame {frame.index} scene {frame.scene_token[:8]} "
            f"voxels {processed.num_voxels} gt {gt_boxes.shape[0]}/{len(frame.instances)} "
            f"({elapsed:.0f}s elapsed)",
            flush=True,
        )
    print(f"cached {len(manifest['frames'])} frames in {args.output_dir}")


# ---------------------------------------------------------------------------- infer


def resolve_model_files(model_dir: Path, models: Sequence[str] | None = None) -> dict[str, Path]:
    """Pick the quantized file name where one exists, else the FP16 one.

    ``models`` restricts the lookup, for directories that hold a single
    re-quantized stage (``quantize.py --models det3d_head``).
    """
    resolved = {}
    for model in models or MODEL_FILES:
        names = MODEL_FILES[model]
        candidates = [model_dir / name for name in reversed(names)]
        found = next((path for path in candidates if path.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"{model_dir} holds none of {[p.name for p in candidates]}")
        resolved[model] = found
    return resolved


def _onnx_input_dims(path: Path) -> dict[str, list[int | str]]:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return {
        tensor.name: [d.dim_param or d.dim_value for d in tensor.type.tensor_type.shape.dim]
        for tensor in model.graph.input
    }


class _ShapeOnly:
    """Stand-in carrying just a shape, for TensorRT profile derivation."""

    def __init__(self, shape: Sequence[int | str]) -> None:
        # ONNX dims may be symbolic, but every dim reaching here is concrete:
        # the row dim is substituted from the cached frame and the trailing
        # feature dims are fixed in these graphs.
        self.shape = tuple(int(d) for d in shape)


def _profile_batches(
    manifest: dict[str, Any], stage: str, onnx_inputs: dict[str, list[int | str]]
) -> list[dict[str, Any]]:
    """One shape-only batch per cached frame, for ``_build_engine``'s profile."""
    batches = []
    for entry in manifest["frames"]:
        batch: dict[str, Any] = {}
        for name, dims in onnx_inputs.items():
            if name.startswith(FEATURE_PREFIX):
                stage_index = int(name[len(FEATURE_PREFIX) :])
                rows = entry["stage_counts"][stage_index]
                batch[name] = _ShapeOnly([rows, *dims[1:]])
            else:
                batch[name] = _ShapeOnly(entry["shapes"][stage][name])
        batches.append(batch)
    return batches


class _MultiHeadRunner(_PipelineRunner):
    """Encoder into every head, one stream, features handed over on device."""

    def prepare_all(
        self, encoder_batch: dict[str, np.ndarray], head_batches: dict[str, dict[str, np.ndarray]]
    ) -> dict[str, dict[str, Any]]:
        cp = self.cp
        with self.stream:
            encoder_feed = {
                name: cp.asarray(value)
                for name, value in encoder_batch.items()
                if name in self.inputs["encoder"]
            }
            encoder_outputs = self._bind("encoder", encoder_feed)
            head_feeds, head_outputs = {}, {}
            for stage, batch in head_batches.items():
                feed = {
                    name: cp.asarray(value)
                    for name, value in batch.items()
                    if name in self.inputs[stage] and not name.startswith(FEATURE_PREFIX)
                }
                for name in self.inputs[stage]:
                    if not name.startswith(FEATURE_PREFIX):
                        continue
                    if name not in encoder_outputs:
                        raise ValueError(f"Encoder does not produce {stage} input {name!r}")
                    feed[name] = encoder_outputs[name]
                head_outputs[stage] = self._bind(stage, feed)
                head_feeds[stage] = feed
        self.stream.synchronize()
        # Same lifetime rule as the parent: every bound buffer must outlive execute().
        self._bound = (encoder_feed, encoder_outputs, head_feeds, head_outputs)
        return head_outputs

    def execute_all(self) -> dict[str, float]:
        if not self._bound:
            raise RuntimeError("execute_all() needs prepare_all() to bind a frame first")
        cp = self.cp
        order = ["encoder", *(stage for stage in self.contexts if stage != "encoder")]
        events = [cp.cuda.Event() for _ in range(len(order) + 1)]
        with self.stream:
            events[0].record(self.stream)
            for index, stage in enumerate(order, start=1):
                if not self.contexts[stage].execute_async_v3(self.stream.ptr):
                    raise RuntimeError(f"TensorRT execute_async_v3 failed for {stage}")
                events[index].record(self.stream)
        events[-1].synchronize()
        return {
            stage: float(cp.cuda.get_elapsed_time(events[index], events[index + 1]))
            for index, stage in enumerate(order)
        }

    def run_frame(
        self, encoder_batch: dict[str, np.ndarray], head_batches: dict[str, dict[str, np.ndarray]]
    ) -> tuple[dict[str, float], dict[str, dict[str, np.ndarray]]]:
        bound = self.prepare_all(encoder_batch, head_batches)
        timings = self.execute_all()
        return timings, {
            stage: {name: self.cp.asnumpy(value) for name, value in outputs.items()}
            for stage, outputs in bound.items()
        }


# Detection outputs worth keeping per frame. dense_heatmap is 1.8 MB per frame
# and the head has already turned it into the query set; the decode path below
# needs only the per-query tensors.
_DET_OUTPUTS = (
    "heatmap",
    "query_heatmap_score",
    "query_labels",
    "center",
    "height",
    "dim",
    "rot",
    "vel",
)


def cmd_infer(args: argparse.Namespace) -> None:
    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    frames = manifest["frames"]
    # The Autoware spconv plugin sizes its index-pair buffer statically and
    # aborts the process on frames that overflow it; the deployed node never
    # sees those because its encoder profile stops at ``voxels_num`` max.
    skipped = [
        entry["index"]
        for entry in frames
        if args.max_voxels and entry["num_voxels"] > args.max_voxels
    ]
    frames = [entry for entry in frames if entry["index"] not in set(skipped)]
    if args.max_frames:
        frames = frames[: args.max_frames]
    if skipped:
        print(f"skipping {len(skipped)} frames above {args.max_voxels} voxels", flush=True)
    onnx_paths = resolve_model_files(args.model_dir)
    # Stage attribution: swap one stage's graph for another directory's, so a
    # loss can be assigned to the encoder or to a head rather than to "INT8".
    for spec in args.stage_model_dir:
        stage, _, directory = spec.partition("=")
        if stage not in onnx_paths or not directory:
            raise ValueError(
                f"--stage-model-dir wants STAGE=DIR with STAGE in {sorted(onnx_paths)}, got {spec!r}"
            )
        onnx_paths[stage] = resolve_model_files(Path(directory), [stage])[stage]
    stages = {"encoder": onnx_paths["encoder"], **{head: onnx_paths[head] for head in HEADS}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    engine_paths = {stage: args.output_dir / "engines" / f"{stage}.engine" for stage in stages}
    build_seconds = {}
    for stage, onnx_path in stages.items():
        if args.reuse_engines and engine_paths[stage].is_file():
            continue
        tick = time.perf_counter()
        _build_engine(
            onnx_path,
            engine_paths[stage],
            _profile_batches({"frames": frames}, stage, _onnx_input_dims(onnx_path)),
            args.trt_plugins,
            args.workspace_gib,
        )
        build_seconds[stage] = time.perf_counter() - tick
        print(f"built {stage} engine in {build_seconds[stage]:.0f}s", flush=True)

    runner = _MultiHeadRunner(engine_paths, args.trt_plugins)
    import tensorrt as trt

    device = runner.cp.cuda.runtime.getDeviceProperties(runner.cp.cuda.Device().id)
    timings: list[dict[str, float]] = []
    non_finite = dict.fromkeys(HEADS, 0)
    started = time.perf_counter()
    for position, entry in enumerate(frames):
        cached = np.load(args.cache_dir / _frame_name(entry["index"]))
        batch = {key: cached[key] for key in cached.files}
        per_stage, outputs = runner.run_frame(
            _strip(batch, ENCODER_KEY),
            {"seg3d_head": _strip(batch, SEG_KEY), "det3d_head": _strip(batch, DET_KEY)},
        )
        timings.append(per_stage)
        seg_labels = outputs["seg3d_head"]["pred_labels"]
        if seg_labels.min() < 0 or seg_labels.max() > 255:
            raise ValueError(f"seg3d pred_labels out of uint8 range on frame {entry['index']}")
        det = {name: outputs["det3d_head"][name] for name in _DET_OUTPUTS}
        non_finite["det3d_head"] += int(
            sum(
                (~np.isfinite(v)).sum() for v in det.values() if np.issubdtype(v.dtype, np.floating)
            )
        )
        non_finite["seg3d_head"] += int((~np.isfinite(outputs["seg3d_head"]["pred_probs"])).sum())
        np.savez(
            args.output_dir / _frame_name(entry["index"]),
            seg_pred_labels=seg_labels.astype(np.uint8),
            **{f"det_{name}": value for name, value in det.items()},
        )
        if (position + 1) % 20 == 0 or position + 1 == len(frames):
            print(
                f"[{position + 1}/{len(frames)}] {time.perf_counter() - started:.0f}s "
                f"| last frame gpu ms {sum(per_stage.values()):.1f}",
                flush=True,
            )

    def _mean(stage: str) -> float:
        return float(np.mean([t[stage] for t in timings])) if timings else float("nan")

    run = {
        "name": args.name or args.model_dir.name,
        "model_dir": str(args.model_dir),
        "onnx": {
            stage: {"path": str(path), "sha256": _sha256(path)} for stage, path in stages.items()
        },
        "engines": {
            stage: {
                "path": str(path),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                "build_seconds": build_seconds.get(stage),
            }
            for stage, path in engine_paths.items()
        },
        "tensorrt": trt.__version__,
        "gpu": device["name"].decode() if isinstance(device["name"], bytes) else device["name"],
        "cache_dir": str(args.cache_dir),
        "frames": [entry["index"] for entry in frames],
        "max_voxels": args.max_voxels,
        "skipped_frames_above_max_voxels": skipped,
        "gpu_ms_mean": {stage: _mean(stage) for stage in ("encoder", *HEADS)},
        "gpu_ms_note": (
            "Per-frame CUDA-event timings on a shared workstation GPU with host round trips "
            "between frames; for attribution only, not a latency measurement."
        ),
        "non_finite_output_elements": non_finite,
        "workspace_gib": args.workspace_gib,
        "created_unix": time.time(),
    }
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: v for k, v in run.items() if k != "frames"}, indent=1))


# ---------------------------------------------------------------------------- score


def _confusion_stack(
    pred: np.ndarray,
    target: np.ndarray,
    coord: np.ndarray,
    ranges: list[dict[str, Any]],
    num_classes: int,
    ignore_index: int,
) -> np.ndarray:
    """Per-frame confusion matrices: slice 0 overall, slices 1..R per range.

    Same validity rule and the same ``target * C + pred`` indexing as
    ``Segmentation3DMetricSuite.update``; the suite itself is run once as a
    cross-check in :func:`cmd_score`.
    """
    valid = (
        (target != ignore_index)
        & (target >= 0)
        & (target < num_classes)
        & (pred >= 0)
        & (pred < num_classes)
    )
    index = target[valid] * num_classes + pred[valid]
    distance = np.linalg.norm(coord[valid][:, :2], axis=1)
    stack = np.zeros((len(ranges) + 1, num_classes, num_classes), np.int64)
    stack[0] = np.bincount(index, minlength=num_classes**2).reshape(num_classes, num_classes)
    for slot, metric_range in enumerate(ranges, start=1):
        mask = distance >= metric_range["min_distance"]
        if metric_range["max_distance"] is not None:
            mask &= distance < metric_range["max_distance"]
        stack[slot] = np.bincount(index[mask], minlength=num_classes**2).reshape(
            num_classes, num_classes
        )
    return stack


def _miou_acc(matrix: np.ndarray) -> tuple[float, float]:
    """Macro IoU over classes with support, and micro accuracy — closed forms of
    the confusion matrix, matching ``IoU`` and ``Accuracy`` in Autoware-ML."""
    matrix = matrix.astype(np.float64)
    true_positive = np.diag(matrix)
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    union = actual + predicted - true_positive
    support = actual > 0
    iou = np.divide(true_positive, union, out=np.zeros_like(union), where=union > 0)
    miou = float(iou[support].mean()) if support.any() else float("nan")
    total = matrix.sum()
    return miou, float(true_positive.sum() / total) if total > 0 else float("nan")


def _circle_nms_keep(boxes: Any, scores: Any, labels: Any, config: DetectionConfig) -> Any:
    """Grouped circle NMS, as ``TransFusionHead._apply_circle_nms`` runs it."""
    import torch
    from autoware_ml.models.detection3d.task_modules.heatmap import circle_nms

    groups = config.nms_groups or [
        {
            "class_ids": [class_id],
            "nms_radius": config.nms_min_radius,
            "post_max_size": config.post_max_size,
        }
        for class_id in range(len(config.class_names))
    ]
    keep_mask = torch.zeros(scores.shape[0], dtype=torch.bool)
    covered = torch.zeros(scores.shape[0], dtype=torch.bool)
    for group in groups:
        class_ids = group.get("class_ids") or [
            config.class_names.index(name) for name in group["class_names"]
        ]
        group_mask = torch.zeros(scores.shape[0], dtype=torch.bool)
        for class_id in class_ids:
            group_mask |= labels == class_id
        if not group_mask.any():
            continue
        covered |= group_mask
        group_indices = group_mask.nonzero(as_tuple=False).squeeze(1)
        post_max_size = int(group.get("post_max_size", config.post_max_size))
        radius = float(group.get("nms_radius", config.nms_min_radius))
        if radius <= 0:
            keep = scores[group_mask].argsort(descending=True)[:post_max_size]
        else:
            keep = circle_nms(boxes[group_mask], scores[group_mask], radius, post_max_size)
        keep_mask[group_indices[keep]] = True
    keep_mask |= ~covered
    return keep_mask.nonzero(as_tuple=False).squeeze(1)


def _decode_detections(outputs: dict[str, np.ndarray], coder: Any, config: DetectionConfig) -> dict:
    """Head tensors to metric-space boxes, following ``TransFusionHead.predict``."""
    import torch
    import torch.nn.functional as F

    proposals = config.num_proposals
    tensors = {name: torch.from_numpy(np.asarray(outputs[name])) for name in _DET_OUTPUTS}
    score = tensors["heatmap"][..., -proposals:].float().sigmoid()
    one_hot = (
        F.one_hot(tensors["query_labels"].long(), num_classes=len(config.class_names))
        .permute(0, 2, 1)
        .to(score.dtype)
    )
    score = score * tensors["query_heatmap_score"].float() * one_hot
    decoded = coder.decode(
        score,
        tensors["rot"][..., -proposals:].float(),
        tensors["dim"][..., -proposals:].float(),
        tensors["center"][..., -proposals:].float(),
        tensors["height"][..., -proposals:].float(),
        tensors["vel"][..., -proposals:].float(),
        filter_predictions=True,
    )[0]
    boxes, scores, labels = decoded["bboxes"], decoded["scores"], decoded["labels"]
    if boxes.numel() and config.nms_type == "circle":
        kept = _circle_nms_keep(boxes, scores, labels, config)
        boxes, scores, labels = boxes[kept], scores[kept], labels[kept]
    elif config.nms_type not in (None, "circle"):
        raise ValueError(f"Unsupported nms_type {config.nms_type!r}")
    return {"bboxes_3d": boxes, "scores_3d": scores, "labels_3d": labels}


def _make_detection_suite(config: DetectionConfig, full: bool) -> Any:
    from autoware_ml.metrics.base import MetricRange
    from autoware_ml.metrics.detection3d.heading_ap import HeadingAP
    from autoware_ml.metrics.detection3d.mean_ap import MeanAP
    from autoware_ml.metrics.detection3d.nds import Nds
    from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
    from autoware_ml.metrics.detection3d.tp_errors import TpErrors

    components = [MeanAP(), HeadingAP(), Nds(), TpErrors()] if full else [MeanAP()]
    return Detection3DMetricSuite(
        components=components,
        class_names=config.class_names,
        thresholds=config.metric_thresholds,
        ranges=tuple(
            MetricRange(r["name"], r["min_distance"], r["max_distance"])
            for r in config.metric_ranges
        ),
        eval_class_range=config.eval_class_range,
        min_num_points=config.metric_min_num_points,
    )


def _detection_report(
    config: DetectionConfig, samples: list[tuple[dict, dict]], full: bool
) -> dict:
    """Score (prediction, ground truth) pairs with the Autoware-ML suite.

    Always reported at the test stage: there ``mAP`` averages over every
    configured class (absent classes drop out as NaN), whereas the validation
    stage averages only over classes with ground truth in the batch. Mixing the
    two would make a bootstrap replicate incomparable with the point estimate.
    ``full`` only selects the heavier components (heading AP, NDS, TP errors).
    """
    from autoware_ml.metrics.base import EvalStage

    suite = _make_detection_suite(config, full)
    for prediction, truth in samples:
        suite.update(
            {
                "predictions": [prediction],
                "gt_boxes": [truth["boxes"]],
                "gt_labels": [truth["labels"]],
                "gt_num_points": [truth["num_points"]],
            }
        )
    return {k: float(v) for k, v in suite.result(EvalStage.TEST).items()}


def _percentile_interval(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def cmd_score(args: argparse.Namespace) -> None:
    pp.add_autoware_ml_to_path(args.autoware_ml_root)
    import torch
    from autoware_ml.metrics.base import EvalStage, MetricRange, range_suffix
    from autoware_ml.metrics.segmentation3d.accuracy import Accuracy
    from autoware_ml.metrics.segmentation3d.confusion import ConfusionState
    from autoware_ml.metrics.segmentation3d.iou import IoU
    from autoware_ml.metrics.segmentation3d.suite import Segmentation3DMetricSuite
    from autoware_ml.models.detection3d.task_modules.bbox_coders import TransFusionBBoxCoder

    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    # Score only the tasks this cache has ground truth for; a detection-only
    # database would otherwise be scored as if every point were unlabeled and a
    # lidarseg database as if every frame held no objects.
    labeled = set(manifest.get("label_tasks", ["segmentation", "detection"]))
    tasks = labeled if args.tasks == "auto" else {args.tasks}
    if not tasks <= labeled:
        raise ValueError(f"{args.cache_dir} carries labels for {sorted(labeled)}, not {args.tasks}")
    do_seg, do_det = "segmentation" in tasks, "detection" in tasks
    classes = t4_splits.SegmentationClasses(
        class_mapping=manifest["segmentation"]["class_mapping"],
        num_classes=manifest["segmentation"]["num_classes"],
        ignore_index=manifest["segmentation"]["ignore_index"],
        class_names=tuple(manifest["segmentation"]["class_names"]),
    )
    detection = DetectionConfig(**manifest["detection"])
    seg_ranges = load_segmentation_ranges(args.autoware_ml_root)
    coder = TransFusionBBoxCoder(
        pc_range=detection.point_cloud_range,
        out_size_factor=detection.out_size_factor,
        voxel_size=detection.head_voxel_size,
        post_center_range=detection.post_center_range,
        score_threshold=detection.score_threshold,
        code_size=detection.code_size,
    )

    runs: dict[str, Path] = {}
    for spec in args.runs:
        name, _, path = spec.partition("=")
        runs[name] = Path(path)
    if args.reference not in runs:
        raise ValueError(f"--reference {args.reference!r} is not one of {sorted(runs)}")
    run_meta = {name: json.loads((path / "run.json").read_text()) for name, path in runs.items()}
    common = set.intersection(*(set(meta["frames"]) for meta in run_meta.values()))
    frames = [entry for entry in manifest["frames"] if entry["index"] in common]
    if args.max_frames:
        frames = frames[: args.max_frames]
    if not frames:
        raise ValueError("No frame is present in every run")
    scenes = sorted({entry["scene_token"] for entry in frames})
    scene_of = {entry["index"]: scenes.index(entry["scene_token"]) for entry in frames}
    num_classes, ignore = classes.num_classes, classes.ignore_index

    # Pass 1: per-frame confusion stacks and decoded detections for every run.
    confusion = {
        name: np.zeros((len(frames), len(seg_ranges) + 1, num_classes, num_classes), np.int64)
        for name in runs
    }
    detections: dict[str, list[tuple[dict, dict]]] = {name: [] for name in runs}
    seg_suite = Segmentation3DMetricSuite(
        components=[IoU(), Accuracy()],
        num_classes=num_classes,
        ignore_index=ignore,
        class_names=classes.class_names,
        ranges=tuple(
            MetricRange(r["name"], r["min_distance"], r["max_distance"]) for r in seg_ranges
        ),
    )
    started = time.perf_counter()
    for position, entry in enumerate(frames):
        cached = np.load(args.cache_dir / _frame_name(entry["index"]))
        if do_seg:
            inverse = cached["inverse"]
            target = cached["origin_segment"].astype(np.int64)
            coord = cached["origin_coord"]
        if do_det:
            truth = {
                "boxes": torch.from_numpy(cached["gt_boxes"]),
                "labels": torch.from_numpy(cached["gt_labels"]),
                "num_points": torch.from_numpy(cached["gt_num_points"]),
            }
        for name, path in runs.items():
            out = np.load(path / _frame_name(entry["index"]))
            if do_seg:
                pred = out["seg_pred_labels"].astype(np.int64)[inverse]
                confusion[name][position] = _confusion_stack(
                    pred, target, coord, seg_ranges, num_classes, ignore
                )
                if name == args.reference:
                    seg_suite.update(
                        {
                            "seg_pred_labels": torch.from_numpy(pred),
                            "seg_target_labels": torch.from_numpy(target),
                            "seg_coord": torch.from_numpy(coord),
                        }
                    )
            if do_det:
                det_out = {key: out[f"det_{key}"] for key in _DET_OUTPUTS}
                detections[name].append((_decode_detections(det_out, coder, detection), truth))
        if (position + 1) % 25 == 0 or position + 1 == len(frames):
            print(
                f"scored {position + 1}/{len(frames)} frames ({time.perf_counter() - started:.0f}s)",
                flush=True,
            )

    # Cross-check: the reference run's overall matrix must reproduce the suite exactly.
    if do_seg:
        suite_report = seg_suite.result(EvalStage.TEST)
        own_miou, own_acc = _miou_acc(confusion[args.reference][:, 0].sum(axis=0))
        if abs(suite_report["mIoU"] - own_miou) > 1e-9 or abs(suite_report["acc"] - own_acc) > 1e-9:
            raise AssertionError(
                f"Confusion bookkeeping disagrees with Segmentation3DMetricSuite: "
                f"{own_miou:.6f}/{own_acc:.6f} vs {suite_report['mIoU']:.6f}/{suite_report['acc']:.6f}"
            )

    def seg_metrics(matrix: np.ndarray) -> dict[str, float]:
        state = ConfusionState(
            confusion=torch.from_numpy(matrix),
            class_names=classes.class_names,
            num_classes=num_classes,
        )
        return {
            **{k: float(v) for k, v in IoU().evaluate(state, EvalStage.TEST).items()},
            **{k: float(v) for k, v in Accuracy().evaluate(state, EvalStage.TEST).items()},
        }

    results: dict[str, Any] = {}
    for name in runs:
        seg: dict[str, Any] | None = None
        if do_seg:
            total = confusion[name].sum(axis=0)
            seg = {"overall": seg_metrics(total[0]), "ranges": {}}
            for slot, metric_range in enumerate(seg_ranges, start=1):
                suffix = range_suffix(
                    MetricRange(
                        metric_range["name"],
                        metric_range["min_distance"],
                        metric_range["max_distance"],
                    )
                )
                seg["ranges"][suffix] = seg_metrics(total[slot])
            seg["labeled_points"] = int(total[0].sum())
        det: dict[str, Any] = {}
        det_seconds = 0.0
        if do_det:
            tick = time.perf_counter()
            det = _detection_report(detection, detections[name], full=True)
            det_seconds = time.perf_counter() - tick
            det["predictions_total"] = int(
                sum(int(p["scores_3d"].numel()) for p, _ in detections[name])
            )
            det["gt_total"] = int(sum(int(t["boxes"].shape[0]) for _, t in detections[name]))
        results[name] = {"segmentation": seg, "detection": det, "run": run_meta[name]}
        seg_text = (
            f"mIoU {seg['overall']['mIoU']:.4f}  acc {seg['overall']['acc']:.4f}" if seg else ""
        )
        det_text = (
            f"mAP {det.get('mAP', float('nan')):.4f}  (det scoring {det_seconds:.0f}s)"
            if do_det
            else ""
        )
        print(f"{name:>14s}  {seg_text}  {det_text}", flush=True)

    # Cluster bootstrap over scenes: paired deltas against the reference.
    rng = np.random.default_rng(args.seed)
    scene_index = np.asarray([scene_of[entry["index"]] for entry in frames])
    draws = rng.integers(0, len(scenes), size=(args.bootstrap, len(scenes)))
    seg_boot = {name: np.zeros((args.bootstrap, 2)) for name in runs}
    if do_seg:
        per_scene = {
            name: np.stack(
                [confusion[name][scene_index == s].sum(axis=0) for s in range(len(scenes))]
            )
            for name in runs
        }
        for b in range(args.bootstrap):
            counts = np.bincount(draws[b], minlength=len(scenes))
            for name in runs:
                matrix = np.tensordot(counts, per_scene[name][:, 0], axes=(0, 0))
                seg_boot[name][b] = _miou_acc(matrix)
    det_boot = {name: np.full(args.det_bootstrap, np.nan) for name in runs}
    frames_by_scene = [
        [i for i, s in enumerate(scene_index) if s == scene] for scene in range(len(scenes))
    ]
    tick = time.perf_counter()
    for b in range(args.det_bootstrap if do_det else 0):
        chosen = [i for scene in draws[b % args.bootstrap] for i in frames_by_scene[scene]]
        for name in runs:
            det_boot[name][b] = _detection_report(
                detection, [detections[name][i] for i in chosen], full=False
            ).get("mAP", float("nan"))
        if b == 0:
            print(
                f"detection bootstrap: {time.perf_counter() - tick:.1f}s per replicate x {args.det_bootstrap}",
                flush=True,
            )

    deltas: dict[str, Any] = {}
    for name in runs:
        if name == args.reference:
            continue
        deltas[name] = {}
        if do_seg:
            d_seg = seg_boot[name] - seg_boot[args.reference]
            for column, key in enumerate(("mIoU", "acc")):
                deltas[name][key] = {
                    "delta": results[name]["segmentation"]["overall"][key]
                    - results[args.reference]["segmentation"]["overall"][key],
                    "ci95": _percentile_interval(d_seg[:, column]),
                }
        if do_det:
            deltas[name]["mAP"] = {
                "delta": results[name]["detection"].get("mAP", float("nan"))
                - results[args.reference]["detection"].get("mAP", float("nan")),
                "ci95": _percentile_interval(det_boot[name] - det_boot[args.reference]),
            }

    report = {
        "reference": args.reference,
        "tasks": sorted(tasks),
        "frames": len(frames),
        "scenes": len(scenes),
        "frame_indices": [entry["index"] for entry in frames],
        "bootstrap": {
            "seg_replicates": args.bootstrap,
            "det_replicates": args.det_bootstrap,
            "seed": args.seed,
            "unit": "scene",
        },
        "segmentation_ranges": seg_ranges,
        "detection_config": asdict(detection),
        "cache": {
            "dir": str(args.cache_dir),
            "split_info": manifest["split_info"],
            "autoware_ml_commit": manifest.get("autoware_ml_commit"),
            "modelopt_commit": manifest.get("modelopt_commit"),
        },
        "results": results,
        "deltas_vs_reference": deltas,
        "created_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(
        f"\nreference {args.reference} · {len(frames)} frames · {len(scenes)} scenes · "
        f"{', '.join(sorted(tasks))}"
    )
    for name, delta in deltas.items():
        parts = []
        for key, label in (("mIoU", "ΔmIoU"), ("mAP", "ΔmAP")):
            if key in delta:
                value = delta[key]
                parts.append(
                    f"{label} {value['delta']:+.4f} [{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}]"
                )
            if key == "mIoU" and "acc" in delta:
                parts.append(f"Δacc {delta['acc']['delta']:+.4f}")
        print(f"{name:>14s}  " + "  ".join(parts))
    print(f"wrote {args.output}")


# ----------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Preprocess and cache a labeled split")
    prepare.add_argument(
        "--split-info", type=Path, required=True, help="t4dataset_*_infos_{val,test}.pkl"
    )
    prepare.add_argument("--dataset-root", type=Path, required=True)
    prepare.add_argument("--autoware-ml-root", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--max-frames", type=int)
    prepare.add_argument("--frame-stride", type=int, default=1)
    prepare.add_argument("--resume", action="store_true", help="Skip frames already in the cache")
    prepare.add_argument(
        "--exclude-calibration-manifest",
        type=Path,
        action="append",
        default=[],
        metavar="MANIFEST",
        help=(
            "prepare_calibration.py manifest.json; frames from scenes that supplied "
            "calibration batches are left out of the cache. Repeatable"
        ),
    )
    prepare.set_defaults(func=cmd_prepare)

    infer = sub.add_parser("infer", help="Run one set of ONNX graphs over the cache")
    infer.add_argument("--cache-dir", type=Path, required=True)
    infer.add_argument(
        "--model-dir", type=Path, required=True, help="Directory with the three PTv3 ONNX graphs"
    )
    infer.add_argument("--output-dir", type=Path, required=True)
    infer.add_argument("--name", help="Run label recorded in run.json (default: model dir name)")
    infer.add_argument("--trt-plugins", nargs="+", type=Path, default=[])
    infer.add_argument("--workspace-gib", type=int, default=8)
    infer.add_argument("--reuse-engines", action="store_true")
    infer.add_argument("--max-frames", type=int)
    infer.add_argument(
        "--stage-model-dir",
        action="append",
        default=[],
        metavar="STAGE=DIR",
        help=(
            "Take one stage's graph (encoder, seg3d_head or det3d_head) from another "
            "directory; repeatable. Mixed pipelines attribute a loss to a stage."
        ),
    )
    infer.add_argument(
        "--max-voxels",
        type=int,
        help=(
            "Skip frames with more encoder voxels than this. The deployed node's "
            "encoder profile ends at 256000; denser frames overflow the spconv "
            "plugin's static index-pair buffer and abort the process."
        ),
    )
    infer.set_defaults(func=cmd_infer)

    score = sub.add_parser("score", help="Metric suites, paired deltas and bootstrap intervals")
    score.add_argument("--cache-dir", type=Path, required=True)
    score.add_argument("--autoware-ml-root", type=Path, required=True)
    score.add_argument(
        "--runs", nargs="+", required=True, help="name=infer-output-dir, one per arm"
    )
    score.add_argument("--reference", required=True, help="Run name every delta is taken against")
    score.add_argument("--output", type=Path, required=True)
    score.add_argument(
        "--bootstrap", type=int, default=2000, help="Scene resamples for segmentation"
    )
    score.add_argument(
        "--det-bootstrap", type=int, default=200, help="Scene resamples for detection mAP"
    )
    score.add_argument("--seed", type=int, default=20260916)
    score.add_argument("--max-frames", type=int)
    score.add_argument(
        "--tasks",
        choices=("auto", "segmentation", "detection"),
        default="auto",
        help=(
            "Which task to score; 'auto' scores every task the cache's manifest lists "
            "under label_tasks (a lidarseg database has point labels only, a detection "
            "database boxes only)"
        ),
    )
    score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
