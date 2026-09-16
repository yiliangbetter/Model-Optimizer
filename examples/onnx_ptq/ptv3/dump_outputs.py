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

"""Run one PTv3 ONNX graph through TensorRT and dump its outputs per frame.

``benchmark.py`` compares two ONNX graphs bound to the *same* plugin library.
Comparing two plugin libraries bound to the same graph needs the opposite: one
process per library, because both register creators under the same
``GetIndicePairsImplicitGemm`` / ``ImplicitGemm`` names and TensorRT's registry
keeps whichever loaded first. This script is one such process: it builds (or
reuses) an engine with the plugins it was given, replays the calibration frames,
and writes each frame's outputs to ``<output-dir>/frame_XXXXX.npz``.
``compare_dumps.py`` then scores two dump directories against each other.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from benchmark import _build_engine, _EngineRunner, _load_batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True, help="Per-model .npz dir")
    parser.add_argument("--trt-plugins", nargs="+", type=Path, default=[])
    parser.add_argument("--engine", type=Path, required=True, help="Engine path to build or reuse")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--workspace-gib", type=int, default=4)
    parser.add_argument("--reuse-engine", action="store_true")
    args = parser.parse_args()

    batches = _load_batches(args.calibration_dir, args.max_frames)
    if not args.reuse_engine or not args.engine.is_file():
        started = time.time()
        _build_engine(args.onnx, args.engine, batches, args.trt_plugins, args.workspace_gib)
        print(f"engine build: {time.time() - started:.1f} s -> {args.engine}")
    runner = _EngineRunner(args.engine, batches, args.trt_plugins)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timings = []
    for index, batch in enumerate(batches):
        ms, outputs = runner.run(batch)
        timings.append(ms)
        np.savez(args.output_dir / f"frame_{index:05d}.npz", **outputs)
    summary = {
        "onnx": str(args.onnx),
        "engine": str(args.engine),
        "plugins": [str(p) for p in args.trt_plugins],
        "frames": len(batches),
        "first_pass_gpu_ms_mean": float(np.mean(timings)),
        "engine_serialized_bytes": args.engine.stat().st_size,
        "tensorrt_device_memory_bytes": int(runner.engine.device_memory_size_v2),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
