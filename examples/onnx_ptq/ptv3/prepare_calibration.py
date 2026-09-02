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

"""Build PTv3 calibration batches from T4dataset LiDAR frames.

Writes one ``.npz`` per frame per model. Encoder batches come straight from the
preprocessing pipeline. Head batches additionally need the encoder's per-stage
point features, so they are produced by running ``ptv3_encoder.onnx`` under the
TensorRT execution provider with the Autoware sparse-convolution plugins.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ptv3_preprocess import (
    STAGE_COUNT,
    add_autoware_ml_to_path,
    det3d_head_inputs,
    encoder_inputs,
    load_t4_frame,
    preprocess_frame,
    seg3d_head_inputs,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

LIDAR_DIR = "data/LIDAR_CONCAT"
CUSTOM_OP_DOMAIN = "autoware"
MODEL_DIRS = ("encoder", "seg3d_head", "det3d_head")


def find_scene_frames(dataset_root: Path, datasets: Sequence[str] | None) -> list[list[Path]]:
    """Collect LiDAR sweep paths grouped by scene.

    T4dataset lays scenes out as ``<db>/<scene-uuid>/<version>/data/LIDAR_CONCAT``.

    Args:
        dataset_root: Directory holding the ``db_*`` dataset folders.
        datasets: Dataset folder names to scan. All ``db_*`` folders when ``None``.

    Returns:
        One sorted list of sweep paths per scene that contains sweeps.
    """
    if datasets:
        db_dirs = [dataset_root / name for name in datasets]
        for db_dir in db_dirs:
            if not db_dir.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {db_dir}")
    else:
        db_dirs = sorted(path for path in dataset_root.glob("db_*") if path.is_dir())

    scenes: list[list[Path]] = []
    for db_dir in db_dirs:
        for scene_dir in sorted(path for path in db_dir.iterdir() if path.is_dir()):
            for version_dir in sorted(path for path in scene_dir.iterdir() if path.is_dir()):
                sweeps = sorted((version_dir / LIDAR_DIR).glob("*.pcd.bin"))
                if sweeps:
                    scenes.append(sweeps)
    return scenes


def select_frames(scenes: Sequence[Sequence[Path]], num_frames: int, stride: int) -> list[Path]:
    """Pick calibration frames round-robin across scenes.

    Cycling scenes rather than draining them in order keeps the calibration set
    spread over different locations and traffic conditions instead of
    concentrating it in the first few recordings.

    Args:
        scenes: Sweep paths grouped by scene.
        num_frames: Number of frames to select.
        stride: Sweep stride applied inside each scene, to avoid near-duplicate
            consecutive frames.

    Returns:
        Selected sweep paths.
    """
    per_scene = [list(sweeps[::stride]) for sweeps in scenes]
    selected: list[Path] = []
    for index in range(max((len(sweeps) for sweeps in per_scene), default=0)):
        for sweeps in per_scene:
            if index < len(sweeps):
                selected.append(sweeps[index])
                if len(selected) == num_frames:
                    return selected
    return selected


def make_encoder_session(encoder_onnx: Path, trt_plugins: Sequence[Path]):
    """Create an ORT session able to run the encoder's Autoware custom ops.

    Args:
        encoder_onnx: Path to ``ptv3_encoder.onnx``.
        trt_plugins: Plugin shared objects implementing the ``autoware`` ops.

    Returns:
        An ``onnxruntime.InferenceSession`` bound to the TensorRT EP.
    """
    import onnx
    import onnxruntime as ort

    from modelopt.onnx.trt_utils import set_trt_plugin_domain

    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "The TensorRT execution provider is required to run ptv3_encoder.onnx, which "
            "contains 'autoware' domain custom ops. Install onnxruntime-gpu built with "
            "TensorRT support and make TensorRT's lib/ visible via LD_LIBRARY_PATH."
        )

    # ONNX Runtime resolves every op against its registered domains before any
    # execution provider gets to claim a node, so the 'autoware' ops are
    # rejected at load time. Moving them to the 'trt.plugins' domain is what
    # tells ORT to hand them straight to TensorRT, which resolves them through
    # the plugin libraries below.
    model = onnx.load(str(encoder_onnx))
    custom_ops = sorted(
        {node.op_type for node in model.graph.node if node.domain == CUSTOM_OP_DOMAIN}
    )
    if custom_ops:
        model = set_trt_plugin_domain(model, custom_ops)
        del model.opset_import[
            next(
                index
                for index, opset in enumerate(model.opset_import)
                if opset.domain == CUSTOM_OP_DOMAIN
            )
        ]

    provider_options = {
        "trt_extra_plugin_lib_paths": ",".join(str(path) for path in trt_plugins),
    }
    return ort.InferenceSession(
        model.SerializeToString(),
        providers=[
            ("TensorrtExecutionProvider", provider_options),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )


def iter_batches(
    frames: Sequence[Path], session, with_heads: bool
) -> Iterator[tuple[Path, dict[str, dict[str, np.ndarray]]]]:
    """Yield per-model calibration feeds for each frame.

    Args:
        frames: Sweep paths to preprocess.
        session: Encoder ORT session, or ``None`` to emit encoder batches only.
        with_heads: Whether to also emit segmentation and detection head batches.

    Yields:
        Tuple of the source sweep path and a mapping of model name to input feed.
    """
    for path in frames:
        frame = preprocess_frame(load_t4_frame(path))
        feeds = {"encoder": encoder_inputs(frame)}
        if with_heads:
            stage_feats = session.run(
                [f"point_feat_{stage}" for stage in range(STAGE_COUNT)], feeds["encoder"]
            )
            feeds["seg3d_head"] = seg3d_head_inputs(frame, stage_feats)
            feeds["det3d_head"] = det3d_head_inputs(frame, stage_feats)
        yield path, feeds


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/mnt/qnapdata/t4dataset"),
        help="Directory containing the T4dataset db_* folders",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Calibration output root")
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Dataset folder names to sample from (default: every db_* folder)",
    )
    parser.add_argument("--num-frames", type=int, default=64, help="Number of calibration frames")
    parser.add_argument(
        "--frame-stride", type=int, default=20, help="Sweep stride applied within each scene"
    )
    parser.add_argument(
        "--autoware-ml-root",
        type=Path,
        help="Autoware-ML checkout providing the preprocessing transforms",
    )
    parser.add_argument(
        "--encoder-onnx",
        type=Path,
        help="Run this encoder graph to also emit segmentation and detection head batches",
    )
    parser.add_argument(
        "--trt-plugins",
        nargs="+",
        type=Path,
        default=[],
        help="TensorRT plugin .so files implementing the 'autoware' custom ops",
    )
    return parser.parse_args()


def main() -> None:
    """Generate the calibration batches."""
    args = parse_args()
    add_autoware_ml_to_path(args.autoware_ml_root)

    scenes = find_scene_frames(args.dataset_root, args.datasets)
    if not scenes:
        raise FileNotFoundError(f"No T4dataset LiDAR sweeps found under {args.dataset_root}")
    frames = select_frames(scenes, args.num_frames, args.frame_stride)
    if len(frames) < args.num_frames:
        print(
            f"Warning: only {len(frames)} frames available across {len(scenes)} scenes, "
            f"requested {args.num_frames}"
        )
    print(f"Selected {len(frames)} calibration frames from {len(scenes)} scenes")

    with_heads = args.encoder_onnx is not None
    session = make_encoder_session(args.encoder_onnx, args.trt_plugins) if with_heads else None
    if not with_heads:
        print("No --encoder-onnx given: writing encoder batches only")

    written = dict.fromkeys(MODEL_DIRS, 0)
    for index, (path, feeds) in enumerate(iter_batches(frames, session, with_heads)):
        for model_name, feed in feeds.items():
            batch_dir = args.output_dir / model_name
            batch_dir.mkdir(parents=True, exist_ok=True)
            np.savez(batch_dir / f"frame_{index:05d}.npz", **feed)
            written[model_name] += 1
        print(f"[{index + 1}/{len(frames)}] {path.parents[3].name} {path.name}")

    for model_name, count in written.items():
        if count:
            print(f"Wrote {count} {model_name} batches to {args.output_dir / model_name}")


if __name__ == "__main__":
    main()
