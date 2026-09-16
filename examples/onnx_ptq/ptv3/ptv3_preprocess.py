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

"""Rebuild the PTv3 ONNX graph inputs from raw T4dataset LiDAR frames.

The deployed PTv3 models take voxelized, serialized point-cloud tensors rather
than raw points: voxelization, z-order serialization and the per-stage pooling
metadata all run in the Autoware node, ahead of the ONNX graphs. Calibration
therefore has to reproduce that preprocessing exactly, otherwise the collected
activation ranges describe tensors the deployed engine never sees.

This module reuses the Autoware-ML transforms as the source of truth, so the
tensors here follow the same code path that produced the exported ONNX files.
Point `autoware_ml` at a checkout with :func:`add_autoware_ml_to_path` or by
setting ``PYTHONPATH``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

# Deployment geometry from ml_package_ptv3_encoder.param.yaml, matching the
# autoware-ml `voxel012_122m_t4dataset_j6gen2` config the models were exported
# from. The encoder bakes the serialization depth derived from these values
# into its graph, so they cannot be varied per calibration run.
POINT_CLOUD_RANGE = (-122.88, -122.88, -3.0, 122.88, 122.88, 5.0)
GRID_SIZE = 0.12
SERIALIZATION_ORDER = ("z", "z-trans")
POOLING_STRIDES = (2, 2, 2, 2)
DEC_DEPTHS = (0, 0, 1, 1)
STAGE_COUNT = len(POOLING_STRIDES) + 1

# LoadPointsFromMultiSweeps(sweeps_num=1, load_dim=5, use_dim=[0, 1, 2, 3],
# remove_close=True) in the val/test pipeline.
#
# LOAD_DIM is only the fallback. Point dimensionality varies per frame across
# T4dataset: the unlabeled `db_*` sweeps store 5 floats per point, while the
# labeled pool stores 7 (x, y, z, intensity, channel, return_type, timestamp).
# Autoware-ML resolves it per frame from the info entry's `num_pts_feats`
# (transforms/point_cloud/sweeps.py), and so must any caller that mixes pools:
# reshaping a 7-wide file as 5 raises only when the float count happens not to
# divide by 5, and silently interleaves the fields into garbage coordinates
# when it does. The first four fields are x, y, z, intensity either way, so
# USE_DIM is unaffected.
LOAD_DIM = 5
USE_DIM = 4
CLOSE_RADIUS = 1.0
# autoware_ml.transforms.point_cloud.formatting.PreparePointCloudInput divides
# raw intensity by this before the network sees it.
INTENSITY_SCALE = 255.0

# Field order of autoware_ml SerializedPoolingMeta. The encoder graph consumes
# every field except `cluster`, which only drives head-side unpooling.
POOLING_FIELDS = (
    "indices",
    "indptr",
    "cluster",
    "head_indices",
    "grid_coord",
    "serialized_order",
    "serialized_inverse",
)
ENCODER_POOLING_FIELDS = tuple(name for name in POOLING_FIELDS if name != "cluster")
BLOCK_STAGE_META_FIELDS = ("serialized_order", "serialized_inverse", "grid_coord")


def add_autoware_ml_to_path(root: str | Path | None) -> None:
    """Prepend an Autoware-ML checkout to ``sys.path``.

    Args:
        root: Repository root containing the ``autoware_ml`` package. Ignored
            when ``None``, so callers can rely on ``PYTHONPATH`` instead.
    """
    if root is None:
        return
    root = Path(root).expanduser().resolve()
    if not (root / "autoware_ml").is_dir():
        raise FileNotFoundError(f"{root} does not contain an 'autoware_ml' package")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


@dataclass(frozen=True)
class PoolingMeta:
    """Serialized-pooling metadata for one encoder stage."""

    indices: torch.Tensor
    indptr: torch.Tensor
    cluster: torch.Tensor
    head_indices: torch.Tensor
    grid_coord: torch.Tensor
    serialized_order: torch.Tensor
    serialized_inverse: torch.Tensor


@dataclass(frozen=True)
class PTv3Frame:
    """Preprocessed tensors for one LiDAR frame."""

    grid_coord: torch.Tensor
    feat: torch.Tensor
    serialized_code: torch.Tensor
    pooling_metadata: tuple[PoolingMeta, ...]
    # Populated only when preprocess_frame is asked for them. The heads predict
    # per voxel; segmentation is scored per original point, so `inverse` is what
    # scatters a prediction back out to the points that formed each voxel, and
    # `origin_segment` is the ground truth already aligned to those points.
    inverse: torch.Tensor | None = None
    origin_segment: np.ndarray | None = None
    origin_coord: np.ndarray | None = None

    @property
    def num_voxels(self) -> int:
        """Number of voxels surviving grid sampling."""
        return int(self.grid_coord.shape[0])

    def scatter_to_points(self, voxel_values: np.ndarray) -> np.ndarray:
        """Expand a per-voxel prediction back to one value per original point.

        Args:
            voxel_values: Array whose first axis is :attr:`num_voxels`.

        Returns:
            The same values indexed per point, aligned with
            :attr:`origin_segment`.

        Raises:
            ValueError: If the frame was built without the mapping, or the
                input is not per-voxel.
        """
        if self.inverse is None:
            raise ValueError(
                "This frame carries no inverse mapping; build it with "
                "preprocess_frame(..., return_mapping=True) to score per point"
            )
        values = np.asarray(voxel_values)
        if values.shape[0] != self.num_voxels:
            raise ValueError(
                f"Expected a per-voxel array with {self.num_voxels} rows, got {values.shape}"
            )
        return values[self.inverse.numpy()]


def _pooling_depth(stride: int) -> int:
    """Return how many serialized-code bit triplets one pooling stride removes."""
    depth = (stride - 1).bit_length()
    if stride != (1 << depth):
        raise ValueError(f"Pooling stride must be a power of two, got {stride}.")
    return depth


def build_serialized_pooling_meta(
    grid_coord: torch.Tensor,
    serialized_code: torch.Tensor,
    serialized_order: torch.Tensor,
    stride: int,
) -> tuple[PoolingMeta, torch.Tensor]:
    """Build the pooling metadata one encoder stage consumes.

    Vendored from ``autoware_ml.models.segmentation3d.encoders.ptv3`` because
    that module imports ``spconv`` at module scope, which the Model Optimizer
    environment does not provide. The computation itself is plain PyTorch and
    is kept byte-for-byte equivalent to the upstream implementation.

    Args:
        grid_coord: Voxel coordinates entering the stage.
        serialized_code: Serialization codes entering the stage.
        serialized_order: Serialization order entering the stage.
        stride: Pooling stride for this stage.

    Returns:
        Tuple of the stage metadata and the serialization codes for the next stage.
    """
    depth = _pooling_depth(stride)
    pooled_code = serialized_code >> (depth * 3)

    indices = serialized_order[0]
    sorted_code = pooled_code[0].index_select(0, indices)
    run_start = torch.cat(
        [torch.ones_like(sorted_code[:1], dtype=torch.bool), sorted_code[1:] != sorted_code[:-1]],
        dim=0,
    )
    run_start_indices = torch.nonzero(run_start, as_tuple=False).flatten()
    input_count = torch.tensor([indices.shape[0]], device=indices.device, dtype=indices.dtype)
    indptr = torch.cat([run_start_indices, input_count], dim=0)

    cluster_sorted = torch.cumsum(run_start.to(dtype=indices.dtype), dim=0) - 1
    cluster = torch.zeros_like(cluster_sorted)
    cluster.scatter_(0, indices, cluster_sorted)

    head_indices = indices.index_select(0, indptr[:-1])
    next_grid_coord = grid_coord.index_select(0, head_indices) >> depth
    next_serialized_code = pooled_code.index_select(1, head_indices)
    next_serialized_order = torch.stack(
        [torch.sort(code).indices for code in next_serialized_code], dim=0
    )
    next_serialized_inverse = torch.zeros_like(next_serialized_order).scatter_(
        dim=1,
        index=next_serialized_order,
        src=torch.arange(
            0, next_serialized_code.shape[1], device=next_serialized_order.device
        ).repeat(next_serialized_code.shape[0], 1),
    )

    return (
        PoolingMeta(
            indices=indices,
            indptr=indptr,
            cluster=cluster,
            head_indices=head_indices,
            grid_coord=next_grid_coord,
            serialized_order=next_serialized_order,
            serialized_inverse=next_serialized_inverse,
        ),
        next_serialized_code,
    )


def load_t4_frame(
    path: str | Path, load_dim: int = LOAD_DIM, return_keep_mask: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Load one T4dataset LiDAR sweep.

    Args:
        path: Path to a ``.pcd.bin`` file.
        load_dim: Floats stored per point. Pass the frame's ``num_pts_feats``
            from its dataset info entry whenever one exists; the default suits
            the unlabeled ``db_*`` sweeps only.
        return_keep_mask: Also return the boolean mask of points that survived
            the close-radius filter. Point-wise ground truth is stored per raw
            point, so scoring needs the same mask applied to it.

    Returns:
        Array of shape ``(num_points, 4)`` holding ``x, y, z, intensity``, with
        points closer than ``CLOSE_RADIUS`` to the sensor removed, and the
        keep mask when ``return_keep_mask`` is set.

    Raises:
        ValueError: If the file does not hold a whole number of points at
            ``load_dim``, which means the wrong width was supplied.
    """
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size % load_dim:
        raise ValueError(
            f"{path} holds {raw.size} floats, which is not a multiple of load_dim={load_dim}; "
            "pass num_pts_feats from the dataset info entry for this frame"
        )
    points = raw.reshape(-1, load_dim)[:, :USE_DIM]
    keep = np.linalg.norm(points[:, :2], axis=1) >= CLOSE_RADIUS
    return (points[keep], keep) if return_keep_mask else points[keep]


def serialization_depth() -> torch.Tensor:
    """Return the serialization depth baked into the exported encoder graph."""
    from autoware_ml.utils.point_cloud.structures import bit_length_tensor

    point_cloud_range = torch.tensor(POINT_CLOUD_RANGE, dtype=torch.float32)
    axis_extents = (point_cloud_range[3:] - point_cloud_range[:3]) / GRID_SIZE
    return bit_length_tensor(torch.max(axis_extents))


def preprocess_frame(
    points: np.ndarray,
    segment: np.ndarray | None = None,
    return_mapping: bool = False,
) -> PTv3Frame:
    """Turn raw LiDAR points into the tensors the PTv3 ONNX graphs consume.

    Mirrors the ``val_transforms`` pipeline of the autoware-ml
    ``voxel012_122m_t4dataset_j6gen2`` config: range filtering, deterministic
    grid sampling, feature packing, then serialization and pooling metadata.

    Args:
        points: Array of shape ``(num_points, 4)`` from :func:`load_t4_frame`.
        segment: Optional per-point ground-truth labels, aligned with ``points``.
            They are carried through the range filter by the transform itself —
            it applies its mask to every aligned per-point array in the sample —
            so they end up aligned with the points that reach grid sampling,
            which is what ``val_transforms`` calls ``origin_segment``.
        return_mapping: Retain the grid-sampling ``inverse`` index, needed to
            score a per-voxel prediction against per-point labels.

    Returns:
        Preprocessed tensors for one frame.
    """
    from autoware_ml.transforms.common.packing import BuildPointFeatures
    from autoware_ml.transforms.point_cloud.crop import PointsRangeFilter
    from autoware_ml.transforms.point_cloud.sampling import GridSample
    from autoware_ml.utils.point_cloud.structures import serialize_point_cloud_batch

    sample: dict[str, np.ndarray] = {
        "coord": np.ascontiguousarray(points[:, :3], dtype=np.float32),
        # PreparePointCloudInput normalizes intensity to [0, 1]; the network was
        # trained on that scale, and raw 0-255 strength puts every point far
        # outside the distribution its first layer expects.
        "strength": np.ascontiguousarray(points[:, 3:4] / INTENSITY_SCALE, dtype=np.float32),
    }
    if segment is not None:
        if segment.shape[0] != points.shape[0]:
            raise ValueError(
                f"segment has {segment.shape[0]} labels for {points.shape[0]} points; "
                "apply the close-radius keep mask from load_t4_frame to it first"
            )
        sample["segment"] = np.ascontiguousarray(segment)
    sample = PointsRangeFilter(point_cloud_range=POINT_CLOUD_RANGE)(sample)
    if sample["coord"].shape[0] == 0:
        raise ValueError("No points remain inside the configured point cloud range")
    # Taken before grid sampling on purpose: segmentation is scored on these
    # points, not on the voxel centres the network actually sees. The coords go
    # with them, because the metric suite buckets points into range bands by
    # their true distance from the sensor.
    origin_segment = sample.get("segment")
    origin_coord = np.array(sample["coord"], copy=True)
    sample = GridSample(
        grid_size=GRID_SIZE,
        point_cloud_range=POINT_CLOUD_RANGE,
        hash_type="fnv",
        mode="test",
        keys=("coord", "strength"),
        return_inverse=True,
        return_grid_coord=True,
    )(sample)
    sample = BuildPointFeatures(keys=("coord", "strength"), output_key="feat")(sample)

    grid_coord = torch.from_numpy(sample["grid_coord"].astype(np.int32))
    batch = {
        "coord": torch.from_numpy(sample["coord"]),
        "feat": torch.from_numpy(sample["feat"]),
        "grid_coord": grid_coord,
        "offset": torch.tensor([grid_coord.shape[0]], dtype=torch.long),
    }
    point, _ = serialize_point_cloud_batch(batch, SERIALIZATION_ORDER, serialization_depth())

    metadata: list[PoolingMeta] = []
    stage_grid_coord = point["grid_coord"]
    stage_code = point["serialized_code"]
    stage_order = point["serialized_order"]
    for stride in POOLING_STRIDES:
        meta, stage_code = build_serialized_pooling_meta(
            stage_grid_coord, stage_code, stage_order, stride
        )
        metadata.append(meta)
        stage_grid_coord = meta.grid_coord
        stage_order = meta.serialized_order

    inverse = sample.get("inverse") if return_mapping else None
    return PTv3Frame(
        grid_coord=point["grid_coord"],
        feat=point["feat"],
        serialized_code=point["serialized_code"],
        pooling_metadata=tuple(metadata),
        inverse=torch.from_numpy(np.asarray(inverse)).long() if inverse is not None else None,
        origin_segment=origin_segment if return_mapping else None,
        origin_coord=origin_coord if return_mapping else None,
    )


def encoder_inputs(frame: PTv3Frame) -> dict[str, np.ndarray]:
    """Build the ``ptv3_encoder.onnx`` input feed for one frame."""
    inputs = {
        "grid_coord": frame.grid_coord,
        "feat": frame.feat,
        "serialized_code": frame.serialized_code,
    }
    for stage, meta in enumerate(frame.pooling_metadata):
        for field in ENCODER_POOLING_FIELDS:
            inputs[f"serialized_pooling_{stage}_{field}"] = getattr(meta, field)
    return {name: tensor.numpy() for name, tensor in inputs.items()}


def _block_stage_indices(dec_depths: Sequence[int]) -> list[int]:
    """Return the encoder stages whose decoder has blocks."""
    return [stage for stage, depth in enumerate(dec_depths) if depth > 0]


def seg3d_head_inputs(frame: PTv3Frame, stage_feats: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
    """Build the ``ptv3_seg3d_head.onnx`` input feed for one frame.

    Args:
        frame: Preprocessed frame tensors.
        stage_feats: Encoder outputs ``point_feat_0`` .. ``point_feat_4``.
    """
    inputs: dict[str, np.ndarray] = {
        f"point_feat_{stage}": np.asarray(feat) for stage, feat in enumerate(stage_feats)
    }
    for stage, meta in enumerate(frame.pooling_metadata):
        inputs[f"pooling_cluster_{stage}"] = meta.cluster.numpy()
    for stage in _block_stage_indices(DEC_DEPTHS):
        if stage == 0:
            inputs["serialized_code"] = frame.serialized_code.numpy()
            inputs["grid_coord"] = frame.grid_coord.numpy()
            continue
        meta = frame.pooling_metadata[stage - 1]
        for field in BLOCK_STAGE_META_FIELDS:
            inputs[f"serialized_pooling_{stage - 1}_{field}"] = getattr(meta, field).numpy()
    return inputs


def det3d_head_inputs(frame: PTv3Frame, stage_feats: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
    """Build the ``ptv3_det3d_head.onnx`` input feed for one frame.

    The detection head consumes only the two coarsest encoder stages plus the
    pooling metadata needed to scatter them onto the BEV grid.

    Args:
        frame: Preprocessed frame tensors.
        stage_feats: Encoder outputs ``point_feat_0`` .. ``point_feat_4``.
    """
    skip_stage = STAGE_COUNT - 2
    skip_grid_coord = (
        frame.grid_coord if skip_stage == 0 else frame.pooling_metadata[skip_stage - 1].grid_coord
    )
    return {
        f"point_feat_{skip_stage}": np.asarray(stage_feats[skip_stage]),
        f"point_feat_{STAGE_COUNT - 1}": np.asarray(stage_feats[STAGE_COUNT - 1]),
        f"pooling_cluster_{skip_stage}": frame.pooling_metadata[skip_stage].cluster.numpy(),
        f"point_grid_coord_{skip_stage}": skip_grid_coord.numpy(),
    }


assert tuple(field.name for field in fields(PoolingMeta)) == POOLING_FIELDS, (
    "PoolingMeta field order must match the autoware_ml SerializedPoolingMeta contract"
)
