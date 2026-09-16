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

"""Score two ``dump_outputs.py`` directories against each other, frame by frame.

Reports, per output tensor, the relative L2 error, cosine similarity, mean
absolute error and the reference's own RMS, aggregated over all frames, plus
label agreement for integer outputs. The reference is the first directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _score(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    if ref.shape != cand.shape:
        return {
            "shape_mismatch": True,
            "ref_shape": list(ref.shape),
            "cand_shape": list(cand.shape),
        }
    if np.issubdtype(ref.dtype, np.integer):
        return {"agreement": float(np.mean(ref == cand)), "elements": int(ref.size)}
    left = ref.astype(np.float64).ravel()
    right = cand.astype(np.float64).ravel()
    finite = np.isfinite(left) & np.isfinite(right)
    left, right = left[finite], right[finite]
    diff = right - left
    ref_norm = float(np.linalg.norm(left))
    return {
        "relative_l2": float(np.linalg.norm(diff) / ref_norm) if ref_norm else None,
        "cosine": float(np.dot(left, right) / (ref_norm * np.linalg.norm(right)))
        if ref_norm and np.linalg.norm(right)
        else None,
        "mean_abs_error": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "max_abs_error": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "ref_rms": float(np.sqrt(np.mean(left**2))) if left.size else 0.0,
        "non_finite": int((~finite).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    frames = sorted(args.reference.glob("frame_*.npz"))
    per_tensor: dict[str, list[dict[str, Any]]] = {}
    for frame in frames:
        other = args.candidate / frame.name
        if not other.is_file():
            continue
        with np.load(frame) as ref, np.load(other) as cand:
            for name in ref.files:
                if name not in cand.files:
                    continue
                per_tensor.setdefault(name, []).append(_score(ref[name], cand[name]))

    report: dict[str, dict[str, float]] = {}
    for name, scores in per_tensor.items():
        keys = [k for k in scores[0] if isinstance(scores[0][k], (int, float)) and k != "elements"]
        row: dict[str, float] = {"frames": len(scores)}
        for key in keys:
            values = [s[key] for s in scores if s.get(key) is not None]
            if not values:
                continue
            row[f"{key}_mean"] = float(np.mean(values))
            row[f"{key}_min"] = float(np.min(values))
            row[f"{key}_max"] = float(np.max(values))
        report[name] = row

    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
