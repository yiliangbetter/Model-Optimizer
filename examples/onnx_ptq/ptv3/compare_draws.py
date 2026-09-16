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

"""Compare ``pipeline.py`` drift across frame draws, with a noise floor.

``pipeline.py`` reports how far the quantized pipeline drifts from FP16 on the
frames it was given. Run on the calibration frames, that measures quantization
error exactly where calibration minimized it. This script contrasts such a run
against held-out draws and answers the only question that makes the contrast
worth anything: **is the difference between two draws larger than the noise in
the measurement itself?**

Two noise sources are handled separately:

* *Build variance* — TensorRT tactic selection differs between builds of
  identical input, so the same draw is expected twice, from two output roots
  built independently. The A/B gap is reported as the floor.
* *Frame sampling* — draws contain different frames, so the difference of means
  gets an unpaired percentile bootstrap over frames. This needs the per-frame
  values ``pipeline.py`` stores alongside each metric summary.

Usage::

    python compare_draws.py --root data/ptv3_holdout_eval \\
        --root-b data/ptv3_holdout_eval_b \\
        --reference calib --draws near cross --pipelines det3d seg3d
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["main"]

# (tensor, metric, label). A tensor of None reads the top-level proposal
# agreement block instead of a per-tensor one.
METRICS: dict[str, tuple[tuple[str | None, str, str], ...]] = {
    "seg3d": (
        ("pred_labels", "match_rate", "label agreement"),
        ("pred_probs", "relative_l2", "probs relative L2"),
        ("pred_probs", "cosine", "probs cosine"),
    ),
    "det3d": (
        (None, "top500_overlap", "top-500 proposal overlap"),
        (None, "top100_overlap", "top-100 proposal overlap"),
        ("dense_heatmap", "relative_l2", "heatmap relative L2"),
        ("dense_heatmap", "mean_bias", "heatmap mean bias"),
    ),
}


def _metric_node(run: dict[str, Any], tensor: str | None, metric: str) -> dict[str, Any]:
    """Return one metric's summary block from a ``pipeline.json`` payload."""
    sweep = run["accuracy_sweep"]
    block = sweep["tensors"][tensor] if tensor else sweep["proposal_agreement"]
    return block[metric]


def _load(root: Path, draw: str, pipeline: str) -> dict[str, Any]:
    """Load the ``pipeline.json`` written for one draw and pipeline."""
    path = root / f"{draw}_{pipeline}" / "pipeline.json"
    if not path.exists():
        raise FileNotFoundError(f"No sweep result at {path}")
    return json.loads(path.read_text())


def bootstrap_difference(
    reference: list[float], candidate: list[float], resamples: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile bootstrap 95% interval on ``mean(candidate) - mean(reference)``.

    The two draws contain different frames, so the resampling is unpaired: each
    replicate draws both samples with replacement independently.

    Args:
        reference: Per-frame metric values for the reference draw.
        candidate: Per-frame metric values for the draw being compared.
        resamples: Number of bootstrap replicates.
        rng: Seeded generator, so a reported interval can be reproduced.

    Returns:
        The 2.5th and 97.5th percentile of the resampled difference.
    """
    reference_array, candidate_array = np.asarray(reference), np.asarray(candidate)
    differences = [
        rng.choice(candidate_array, candidate_array.size, replace=True).mean()
        - rng.choice(reference_array, reference_array.size, replace=True).mean()
        for _ in range(resamples)
    ]
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def _verdict(low: float, high: float, delta: float, build_delta: float) -> str:
    """Classify one difference against both noise sources."""
    if low <= 0.0 <= high:
        return "within noise"
    if abs(delta) < build_delta:
        return "below build spread"
    return "real"


def main() -> None:
    """Print one table per pipeline comparing every draw to the reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Sweep output root, build A")
    parser.add_argument(
        "--root-b",
        type=Path,
        help="Independently built sweep output root, for the build-variance floor",
    )
    parser.add_argument(
        "--reference", default="calib", help="Draw every other draw is compared against"
    )
    parser.add_argument("--draws", nargs="+", required=True, help="Draws to compare")
    parser.add_argument("--pipelines", nargs="+", default=["det3d", "seg3d"])
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260914)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # Per-frame values come from the statistics root; when a second build is
    # given it is the newer one, so prefer it and use build A only for the gap.
    stats_root = args.root_b or args.root

    for pipeline in args.pipelines:
        print(f"\n### encoder+{pipeline}\n")
        header = (
            f"{'metric':<26} {'draw':<7} {'mean':>9} {'|A-B|':>7} "
            f"{'delta':>9} {'95% CI':>19}  verdict"
        )
        print(header)
        print("-" * len(header))
        for tensor, metric, label in METRICS[pipeline]:
            reference_node = _metric_node(
                _load(stats_root, args.reference, pipeline), tensor, metric
            )
            if "per_frame" not in reference_node:
                raise KeyError(
                    f"{metric} has no per_frame values; re-run pipeline.py with a build that "
                    "retains them, otherwise no interval can be computed"
                )
            build_gap = (
                abs(
                    _metric_node(_load(args.root, args.reference, pipeline), tensor, metric)["mean"]
                    - reference_node["mean"]
                )
                if args.root_b
                else float("nan")
            )
            print(
                f"{label:<26} {args.reference:<7} {reference_node['mean']:9.4f} "
                f"{build_gap:7.4f} {'—':>9} {'—':>19}"
            )
            for draw in args.draws:
                node = _metric_node(_load(stats_root, draw, pipeline), tensor, metric)
                gap = (
                    abs(
                        _metric_node(_load(args.root, draw, pipeline), tensor, metric)["mean"]
                        - node["mean"]
                    )
                    if args.root_b
                    else float("nan")
                )
                delta = node["mean"] - reference_node["mean"]
                low, high = bootstrap_difference(
                    reference_node["per_frame"], node["per_frame"], args.resamples, rng
                )
                print(
                    f"{label:<26} {draw:<7} {node['mean']:9.4f} {gap:7.4f} {delta:9.4f} "
                    f"[{low:8.4f},{high:8.4f}]  {_verdict(low, high, delta, gap)}"
                )


if __name__ == "__main__":
    main()
