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

import onnx_graphsurgeon as gs

from modelopt.onnx.quantization.autotune.common import Region, RegionType
from modelopt.onnx.quantization.autotune.workflows import _region_matches_filter


def _graph() -> gs.Graph:
    return gs.Graph(
        nodes=[
            gs.Node(op="Gemm", name="/enc/enc0/block0/attn/qkv/Gemm"),
            gs.Node(op="Add", name="/enc/enc0/block0/Add"),
            gs.Node(op="LayerNormalization", name="/enc/enc0/block0/norm1/LayerNormalization"),
        ]
    )


def _region(region_id: int, level: int, nodes: set[int], region_type=RegionType.LEAF) -> Region:
    region = Region(region_id=region_id, level=level, region_type=region_type)
    region.nodes.update(nodes)
    return region


def test_no_patterns_admits_every_region():
    assert _region_matches_filter(_region(1, 0, {1}), _graph(), [])


def test_matches_a_node_held_directly():
    assert _region_matches_filter(_region(1, 0, {0}), _graph(), ["*/Gemm*"])


def test_matches_a_node_held_by_a_child_region():
    parent = _region(1, 1, {1}, RegionType.COMPOSITE)
    parent.add_child(_region(2, 0, {0}))
    assert _region_matches_filter(parent, _graph(), ["*/Gemm*"])


def test_rejects_a_region_without_a_matching_node():
    assert not _region_matches_filter(_region(1, 0, {1, 2}), _graph(), ["*/Gemm*", "*/MatMul*"])
