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

"""Read the labeled T4dataset splits: frames, ground truth, and class mapping.

``prepare_calibration.py`` walks the unlabeled ``db_*`` sweep folders, which is
all calibration needs. Scoring mIoU or mAP instead of agreement-against-FP16
needs the *labeled* splits, which are described by info pickles rather than by
directory layout, and which differ from the sweep pool in ways that silently
corrupt a frame if ignored — most importantly the point width (see
:func:`ptv3_preprocess.load_t4_frame`).

Nothing here reimplements label semantics. The segmentation class mapping is
read from the Autoware-ML dataset config that trained the model, so a mapping
change upstream surfaces as a different result here rather than as a silent
disagreement.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "LabeledFrame",
    "SegmentationClasses",
    "load_segmentation_classes",
    "load_semantic_labels",
    "load_split",
]

# Relative to an Autoware-ML checkout root.
SEGMENTATION_CONFIG = Path("autoware_ml/configs/datasets/t4dataset/segmentation3d.yaml")


@dataclass(frozen=True)
class LabeledFrame:
    """One labeled sample: where its points, labels and boxes live.

    Attributes:
        index: Position in the split, which is also the replay batch index.
        token: Sample token, unique within the dataset.
        scene_token: Scene the sample belongs to. Frames within a scene are
            highly correlated, so this is the unit any confidence interval must
            resample over.
        lidar_path: Absolute path to the ``.pcd.bin`` sweep.
        num_pts_feats: Floats per point in that file. Must be passed to
            :func:`ptv3_preprocess.load_t4_frame`; the labeled pool stores 7
            where the ``db_*`` pool stores 5.
        semantic_mask_path: Absolute path to the point-wise lidarseg labels.
        semantic_mask_categories: Per-sample category name to raw label, the
            indirection T4 masks use instead of fixed integers.
        instances: Raw detection annotations, one dict per object.
    """

    index: int
    token: str
    scene_token: str
    lidar_path: Path
    num_pts_feats: int
    semantic_mask_path: Path | None
    semantic_mask_categories: dict[str, int] = field(default_factory=dict)
    instances: list[dict[str, Any]] = field(default_factory=list)

    @property
    def gt_boxes(self) -> np.ndarray:
        """Valid ground-truth boxes as ``(n, 7)`` x, y, z, w, l, h, yaw."""
        boxes = [
            instance["bbox_3d"]
            for instance in self.instances
            if instance.get("bbox_3d_isvalid", True)
        ]
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 7)

    @property
    def gt_labels(self) -> np.ndarray:
        """Detection class index per box in :attr:`gt_boxes`."""
        labels = [
            instance["bbox_label_3d"]
            for instance in self.instances
            if instance.get("bbox_3d_isvalid", True)
        ]
        return np.asarray(labels, dtype=np.int64)


@dataclass(frozen=True)
class SegmentationClasses:
    """The segmentation label space the model was trained against."""

    class_mapping: dict[str, int]
    num_classes: int
    ignore_index: int
    class_names: tuple[str, ...]


def load_split(info_path: str | Path, dataset_root: str | Path) -> list[LabeledFrame]:
    """Read one split's info pickle into frame records.

    Args:
        info_path: A ``t4dataset_*_infos_{train,val,test}.pkl`` file.
        dataset_root: Directory the info file's relative paths resolve against.

    Returns:
        One :class:`LabeledFrame` per sample, in split order.

    Raises:
        KeyError: If the pickle is not a split info file.
    """
    with Path(info_path).open("rb") as handle:
        payload = pickle.load(handle)
    if "data_list" not in payload:
        raise KeyError(f"{info_path} has no 'data_list'; this is not a split info file")

    root = Path(dataset_root)
    frames = []
    for index, entry in enumerate(payload["data_list"]):
        lidar_points = entry["lidar_points"]
        mask_path = entry.get("pts_semantic_mask_path")
        frames.append(
            LabeledFrame(
                index=index,
                token=entry["token"],
                scene_token=entry["scene_token"],
                lidar_path=root / lidar_points["lidar_path"],
                num_pts_feats=int(lidar_points["num_pts_feats"]),
                semantic_mask_path=root / mask_path if mask_path else None,
                semantic_mask_categories=dict(entry.get("pts_semantic_mask_categories", {})),
                instances=list(entry.get("instances", [])),
            )
        )
    return frames


def load_segmentation_classes(autoware_ml_root: str | Path) -> SegmentationClasses:
    """Read the segmentation label space from the Autoware-ML dataset config.

    The config is written for Hydra, so its interpolations are resolved by
    nesting it back under the package its header declares. The class-name list
    is built with Autoware-ML's own resolver, which joins the names that share
    a training label.

    Args:
        autoware_ml_root: Repository root of the Autoware-ML checkout.

    Returns:
        The mapping, class count, ignore index and per-label names.
    """
    from autoware_ml.configs.resolvers import segmentation_class_names
    from omegaconf import OmegaConf

    config_path = Path(autoware_ml_root) / SEGMENTATION_CONFIG
    raw = OmegaConf.load(config_path)
    # The file carries a '# @package t4dataset.segmentation3d' header, so its
    # own '${t4dataset.segmentation3d.*}' references only resolve once it sits
    # at that path. class_names is left unresolved: it needs a registered
    # custom resolver, and the function behind it is imported directly instead.
    scoped = OmegaConf.create({"t4dataset": {"segmentation3d": raw}})
    node = scoped.t4dataset.segmentation3d
    ignore_index = int(OmegaConf.select(node, "ignore_index"))
    num_classes = int(OmegaConf.select(node, "num_classes"))
    class_mapping = {
        str(name): int(label)
        for name, label in OmegaConf.to_container(node.class_mapping, resolve=True).items()
    }
    names = segmentation_class_names(class_mapping, num_classes)
    return SegmentationClasses(
        class_mapping=class_mapping,
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=tuple(str(name) for name in names),
    )


def load_semantic_labels(
    frame: LabeledFrame, classes: SegmentationClasses, dtype: str = "uint8"
) -> np.ndarray:
    """Load one frame's point-wise labels, mapped into the training label space.

    Mirrors ``autoware_ml.transforms.segmentation3d.loading.LoadSegAnnotations3D``
    in its ``class_mapping`` mode: raw labels index the per-sample category
    table, whose names are looked up in the dataset mapping. Names the model
    does not train on become ``ignore_index`` rather than a wrong class.

    Args:
        frame: The frame to load labels for.
        classes: Label space from :func:`load_segmentation_classes`.
        dtype: Raw label dtype stored on disk.

    Returns:
        Array of ``int64`` training labels, one per point in the *unfiltered*
        sweep, so it must be indexed the same way the points were.

    Raises:
        ValueError: If the frame carries no mask or no category table.
    """
    if frame.semantic_mask_path is None:
        raise ValueError(f"Frame {frame.token} has no pts_semantic_mask_path")
    if not frame.semantic_mask_categories:
        raise ValueError(
            f"Frame {frame.token} has no pts_semantic_mask_categories, so its raw mask "
            "labels cannot be mapped into the training label space"
        )

    raw = np.fromfile(str(frame.semantic_mask_path), dtype=np.dtype(dtype)).astype(np.int64)
    lookup_size = max(int(label) for label in frame.semantic_mask_categories.values()) + 1
    lookup = np.full(lookup_size, classes.ignore_index, dtype=np.int64)
    for name, label in frame.semantic_mask_categories.items():
        lookup[int(label)] = classes.class_mapping.get(str(name), classes.ignore_index)

    labels = np.full(raw.shape, classes.ignore_index, dtype=np.int64)
    valid = (raw >= 0) & (raw < lookup_size)
    labels[valid] = lookup[raw[valid]]
    return labels


def scene_counts(frames: Sequence[LabeledFrame]) -> dict[str, int]:
    """Frames per scene, the clustering any bootstrap over these frames needs."""
    counts: dict[str, int] = {}
    for frame in frames:
        counts[frame.scene_token] = counts.get(frame.scene_token, 0) + 1
    return counts
