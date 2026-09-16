# PTv3 INT8 PTQ — benchmark findings

Comparison of the FP16 baseline against INT8 post-training quantization of the
Autoware PTv3 models. Sections 1–6 measure the encoder alone with
[`benchmark.py`](benchmark.py); section 7 measures the two deployed pipelines —
encoder chained into the detection head, and encoder chained into the
segmentation head — with [`pipeline.py`](pipeline.py).

**Headline: the encoder alone is a bad case for INT8 and the full pipeline is a
good one on speed, but neither is shippable, because the accuracy cost only
becomes visible once the heads are included.**

**On the encoder alone, INT8 is 16% slower and needs 38% more device memory.
Per-layer profiling localizes it: ten attention kernels got 2.49× slower and are
71% of the loss, because Softmax cannot run in INT8 and forces a
dequantize/requantize round trip inside the fused MHA kernel. Passing
`--disable-mha-qdq` fixes that — 1.8% faster than FP16 instead of 14.7% slower,
at no accuracy cost (section 6).**

**Adding the heads reverses the performance verdict. They are Conv/Gemm-dense,
which is what INT8 accelerates, and they are most of the work: the detection
head is 56% of its pipeline. With `--disable-mha-qdq`, encoder+det3d runs 14.6%
faster than FP16 and uses 22% *less* device memory — 274 MiB saved, the memory
regression reversed — and encoder+seg3d runs 4.6% faster (section 7).**

**The accuracy result is what blocks it. Encoder-output drift of 5.8–9.1%
relative L2 reads as moderate in isolation, but propagated through the heads it
changes the semantic class of 22.8% of points and moves 20% of detection
proposals. A control rules out metric artifact: perturbing the features by
1e-3 flips only 0.087% of labels. Stage attribution shows both stages
contribute — and that INT8 on the detection head alone accounts for essentially
all of its heatmap damage, as a uniform +8.1 logit bias that leaves ranking
mostly intact but destroys score calibration. Do not ship either pipeline in
INT8 on these numbers.**

## Environment

| Component | Version |
| --- | --- |
| GPU | NVIDIA RTX 6000 Ada Generation (48.5 GiB) |
| Driver | 580.173.02 |
| TensorRT | 10.16.1.11 |
| CuPy | 14.1.1 |
| NumPy | 2.2.6 |
| CUDA runtime | 12.8 (system), 13 (venv, required by the Autoware plugin) |

Run configuration: 64 replay frames, 10 warm-up iterations, 100 timed
iterations, 4 GiB builder workspace, FP16 builder flag enabled for both
variants. Report: `data/ptv3_benchmark_int8_verified/benchmark.json`.

Another process held ~6.8 GiB of the GPU throughout. Absolute `used_bytes`
values are therefore dominated by that allocation; only deltas and the constant
offset between variants are meaningful.

## 1. Performance — INT8 is 16% slower

| Metric | FP16 baseline | INT8 candidate | Change |
| --- | ---: | ---: | ---: |
| min GPU ms | 2.161 | 2.458 | +13.7% |
| mean GPU ms | 3.650 | 4.241 | +16.2% |
| p50 GPU ms | 3.762 | 4.425 | +17.6% |
| p90 GPU ms | 4.558 | 5.260 | +15.4% |
| p99 GPU ms | 5.028 | 5.884 | +17.0% |
| max GPU ms | 5.053 | 5.896 | +16.7% |
| Frames per second | 274.0 | 235.8 | −13.9% |

Reported `speedup` is **0.861**. The regression is consistent across the whole
distribution, so it is systematic rather than a tail artifact.

The wide spread between min (2.161 ms) and max (5.053 ms) reflects per-frame
voxel-count variation, not run-to-run jitter — each iteration replays a
different frame. The comparison remains valid because both variants replay an
identical frame sequence.

## 2. Memory — INT8 costs 38% more device memory

### Engine-attributable

| Metric | FP16 baseline | INT8 candidate | Δ | Change |
| --- | ---: | ---: | ---: | ---: |
| Serialized engine (on disk) | 58.94 MiB | 49.19 MiB | −9.75 MiB | −16.5% |
| TensorRT device memory | 105.28 MiB | 145.45 MiB | +40.17 MiB | **+38.2%** |
| Combined | 164.22 MiB | 194.64 MiB | +30.42 MiB | +18.5% |

The engine file shrank as quantized weights should, but the runtime workspace
grew by more than the file saved.

### Process-visible CUDA usage, by phase

| Phase | FP16 baseline | INT8 candidate | Δ |
| --- | ---: | ---: | ---: |
| Before execution | 6934.31 MiB | 6974.31 MiB | +40.00 MiB |
| After warm-up | 7060.31 MiB | 7100.31 MiB | +40.00 MiB |
| After timed iterations | 7076.31 MiB | 7116.31 MiB | +40.00 MiB |
| Peak observed | 7076.31 MiB | 7116.31 MiB | +40.00 MiB |
| Peak delta (peak − before) | 142.00 MiB | 142.00 MiB | 0.00 MiB |

The +40.00 MiB offset is constant across every phase and matches the +40.17 MiB
growth in TensorRT device memory. That consistency is what makes the figure
attributable to the engine rather than to ambient noise.

### CuPy pool (I/O tensor staging)

| Phase | Baseline used / reserved | Candidate used / reserved |
| --- | ---: | ---: |
| Before execution | 0.00 / 0.00 MiB | 0.00 / 0.00 MiB |
| After warm-up | 0.00 / 114.70 MiB | 0.00 / 114.70 MiB |
| After timed iterations | 0.00 / 129.86 MiB | 0.00 / 129.86 MiB |

Identical trajectories are expected: staging buffers are shape-driven and both
variants replay the same frames. `cupy_pool_used_bytes` reads 0.00 at every
sample because snapshots land at phase boundaries, after per-iteration arrays
have returned to the pool. `cupy_pool_reserved_bytes` is the field that tracks
staging cost.

## 3. Accuracy — moderate, and metric choice changes the story

Absolute error means little without the baseline's own scale, which the JSON
report does not record. Different normalizations disagree by a factor of three
on this model, so all of them are given rather than one flattering pick:

| Output | Shape | Relative L2 | Mean-magnitude | SNR | Cosine |
| --- | --- | ---: | ---: | ---: | ---: |
| `point_feat_0` | 81350 × 32 | 5.75% | 21.58% | 24.81 dB | 0.99835 |
| `point_feat_1` | 38398 × 64 | 7.02% | 12.81% | 23.08 dB | 0.99755 |
| `point_feat_2` | 15640 × 128 | 7.31% | 14.51% | 22.72 dB | 0.99737 |
| `point_feat_3` | 6002 × 256 | 9.05% | 18.24% | 20.87 dB | 0.99603 |
| `point_feat_4` | 2302 × 512 | 8.40% | 13.88% | 21.51 dB | 0.99662 |

Definitions, because the gap between the two relative columns is large:

- **Relative L2** — `‖baseline − candidate‖₂ / ‖baseline‖₂`. Numerator and
  denominator are the same statistic, so this is the fairest single summary.
- **Mean-magnitude** — `mean|Δ| / mean|baseline|`. Compares typical error to
  typical value, which is what a reader intuitively wants.
- **SNR** — `20·log₁₀(‖baseline‖₂ / ‖Δ‖₂)`.

The three-fold spread is a property of the data, not a mistake: PTv3 encoder
outputs are heavy-tailed, with RMS running **2.4–4.9× the mean absolute value**
(`point_feat_0` has mean |x| = 10.5 but abs max = 1292). Any metric with RMS in
the denominator is dominated by a few large activations and reports a small
number; any metric normalized by mean magnitude reports a large one.

**5.8–9.1% relative L2 / 21–25 dB SNR is a moderate degradation** — plausible
for INT8 PTQ without per-channel or percentile-calibrated scales, but not
negligible, and notably worse for the deeper stages (`point_feat_3` is the
weakest at 9.05%). Cosine similarity ≥ 0.996 confirms directions are largely
preserved, i.e. the error is broadband noise rather than structural corruption.

There is also a small systematic bias: `mean(baseline − candidate)` is +0.483
for `point_feat_0` (~4.6% of its mean magnitude) and slightly negative for the
other four, so the candidate is not merely noisier but marginally offset.

An earlier version of this report quoted 4.4–6.9% using `mean|Δ| / RMS`. That
ratio mixes an L1 numerator with an L2 denominator and understates the error on
a heavy-tailed distribution; it is superseded by the table above.

These are encoder-output metrics on a single calibration frame, not task
accuracy, and on their own they cannot tell you whether the heads tolerate this
drift. **Section 7 now answers that, and the answer is no**: propagated through
the segmentation head, this "moderate" drift changes the class of 22.8% of
points. Read the numbers in this section as a description of the encoder's
output, not as an accuracy budget.

## 4. Graph composition — necessary context, but not the answer

Node counts for the two graphs:

| Graph | Total nodes | QuantizeLinear | DequantizeLinear | Gemm |
| --- | ---: | ---: | ---: | ---: |
| `ptv3_encoder.onnx` (FP16) | 877 | 0 | 0 | 55 |
| `ptv3_encoder.int8.onnx` | 1193 | 198 | 198 | 55 |

Most-common ops in the baseline graph: `Constant` (227), `Cast` (91), `Gather`
(80), `Add` (65), `Gemm` (55), `Mul` (50), `Squeeze` (32).

Quantization added **396 Q/DQ nodes** — a 36% increase in node count — while the
graph contains only **55 Gemm** ops. PTv3's encoder is dominated by gather,
cast and elementwise work, which INT8 does not accelerate.

An earlier revision of this report stopped here and concluded that the
regression was diffuse Q/DQ dilution, recommending that quantization be
restricted to the Gemm-heavy stages. **Per-layer profiling (section 5) shows
that conclusion is wrong in its actionable part.** Q/DQ cost is real but
secondary, and the Gemm-heavy MLP is one of the few blocks INT8 actually
speeds up. Node counting cannot locate a regression; it can only bound the
opportunity.

## 5. Layer attribution — attention is 71% of the loss

Measured with `--profile-iterations 50` against the same pair of engines
(`data/ptv3_benchmark_perlayer/benchmark.json`, under `layer_profile` and
`layer_profile_diff`). This is a separate run from section 1, so its
end-to-end figures differ slightly: 3.738 → 4.253 ms mean, 267.5 → 235.1 FPS,
+13.8%.

### By submodule

Every profiled engine layer, grouped by the PTv3 submodule its ONNX nodes came
from. The nine rows sum to +0.762 ms against a measured +0.758 ms total; the
remainder is embedding, `Argsort`, `Range` and `ScatterElements`, each moving
less than 0.005 ms.

| Submodule | Layers | Δ mean ms |
| --- | ---: | ---: |
| `attn` | 50 → 50 | **+0.514** |
| `enc` (top level) | 20 → 35 | +0.168 |
| head casts / DQ | 0 → 8 | +0.136 |
| `act` (GELU) | 4 → 8 | +0.029 |
| `Split` | 1 → 1 | +0.022 |
| `proj` + norm | 8 → 8 | +0.006 |
| `mlp` | 20 → 25 | −0.029 |
| `norm1` (folded) | 4 → 0 | −0.032 |
| `cpe` | 41 → 35 | −0.052 |

Attention is the only block that meaningfully regressed. The sparse-convolution
positional encoding (`cpe`) and the MLP both came out marginally ahead.

### Mechanism — Softmax forces a round trip inside the fused kernel

TensorRT fuses PTv3's windowed attention into a single `_gemm_mha_v2` kernel.
The INT8 kernel absorbed five quantization nodes the FP16 kernel never had to
run:

| Variant | Fused ops | Mean ms |
| --- | --- | ---: |
| FP16 | `MatMul`, `Softmax`, `MatMul_1`, `Mul_1` | 0.036 |
| INT8 | the same four, plus 5 Q/DQ nodes on `Mul_1`, `Transpose_1`, `Cast_7` (×2) and `Gather_6` | 0.090 |

Softmax cannot execute in INT8, so the quantized kernel dequantizes before it
and requantizes after, on top of dequantizing all three attention inputs. At
PTv3's small per-window attention sizes that conversion traffic costs more than
the INT8 matmuls save — 0.363 → 0.902 ms across 10 kernels, a **2.49×**
slowdown that is 71% of the whole regression.

### By stage

| Stage | attn FP16 | attn INT8 | of which MHA | MHA ratio | cpe FP16 | cpe INT8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| enc0 | 0.253 | 0.389 | 0.084 → 0.211 | 2.51× | 0.249 | 0.229 |
| enc1 | 0.245 | 0.393 | 0.083 → 0.226 | 2.72× | 0.233 | 0.202 |
| enc2 | 0.250 | 0.335 | 0.081 → 0.180 | 2.22× | 0.291 | 0.284 |
| enc3 | 0.213 | 0.305 | 0.063 → 0.159 | 2.52× | 0.358 | 0.364 |
| enc4 | 0.204 | 0.256 | 0.052 → 0.126 | 2.42× | 0.500 | 0.501 |
| **total** | **1.164** | **1.677** | **0.363 → 0.902** | **2.49×** | **1.632** | **1.580** |

Attention regresses at every depth, worst in the shallow stages where point
counts are highest. `cpe` is a TensorRT plugin (`PluginV3`) that quantization
cannot enter at all, which is why it stays flat and becomes the dominant cost
in the deep stages.

### By TensorRT layer type

| Layer type | FP16 | INT8 | Δ | Ratio | Layers | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `kgen` | 1.206 | 1.965 | +0.759 | 1.63× | 80 → 87 | Myelin-generated kernels (incl. MHA) |
| `gemm` | 0.504 | 0.760 | +0.257 | 1.51× | 29 → 46 | matrix multiply |
| `Reformat` | 0.058 | 0.134 | +0.076 | 2.30× | 6 → 18 | layout / precision conversion |
| `PluginV3` | 1.587 | 1.641 | +0.054 | 1.03× | 21 → 21 | spconv + argsort, not quantizable |
| `Scale` | 0.027 | 0.028 | +0.002 | 1.07× | 4 → 4 | normalization |
| `PointWiseV2` | 0.031 | 0.032 | +0.001 | 1.05× | 4 → 4 | elementwise |
| `shape_call` | 0.022 | 0.022 | +0.000 | 1.01× | 11 → 11 | dynamic shape evaluation |
| `fusion` | 0.535 | 0.143 | −0.392 | 0.27× | 26 → 9 | horizontally fused ops |
| **total** | **3.978** | **4.735** | **+0.758** | **1.19×** | **200 → 250** | |

The structural change is visible here: the `fusion` class collapsed from 26
layers to 9 while Myelin-generated `kgen` kernels absorbed the work. Reformat
layers tripled in count but remain a small absolute cost.

### By ONNX op

TensorRT times kernels, not nodes, so op-level figures are apportionment — each
fused layer's time split evenly across the nodes it absorbed. The ranking is
meaningful; the absolute values are not. On that basis the 208 Q/DQ nodes
account for **0.661 ms, 14% of profiled time** — real, but secondary to the
0.539 ms in attention alone. The most expensive single family is the
dequantization of attention's `Mul_1` output (the scaled query tensor) at
+0.157 ms across 25 nodes.

### Measurement caveats

- `IProfiler` synchronizes around every layer, so the profiled pass totals
  3.978 / 4.735 ms against 3.738 / 4.253 ms unprofiled — it overstates the
  baseline by 6% and the candidate by 11%. **Use the shares and ratios, not the
  absolute milliseconds**; section 1 is the number to quote.
- Individual layers are not matched one-to-one across engines. Myelin renumbers
  its mangled names between builds and quantization moves fusion boundaries, so
  only group aggregates are comparable.
- Attribution needs `ProfilingVerbosity.DETAILED` plus each layer's `Metadata`
  read through `EngineInspector`. Without it, Myelin's `__myl_*` mangles left
  48% of baseline time unattributed; it is now 5%, and the remainder is
  genuinely nameless — reformats and constants carrying no ONNX origin.

## 6. Verification — excluding attention recovers the loss

Section 5 predicted that leaving attention's two batched matmuls in FP16 would
recover most of the +0.539 ms. That was measured as a paired A/B on
2026-09-03, and it holds.

Both arms use identical settings (64 replay frames, 10 warm-up, 100 timed
iterations, 4 GiB workspace, `--profile-iterations 20`) and rebuild their own
engines, so each carries its own FP16 baseline:

- **control** — full-graph INT8, `data/ptv3_bench_control/benchmark.json`
- **no-MHA** — the same recipe with `disable_mha_qdq=True`,
  `data/ptv3_bench_no_mha/benchmark.json`

### What the exclusion removes

`disable_mha_qdq` drops 40 Q/DQ pairs — 80 nodes, four activation tensors per
attention block across all 10 blocks:

| Tensor | Feeds |
| --- | --- |
| `attn/Mul_1` (scaled query) | `attn/MatMul` (BMM1) |
| `attn/Transpose_1` (key) | `attn/MatMul` (BMM1) |
| `attn/Squeeze_2` (value) | `attn/MatMul_1` (BMM2) |
| `attn/Cast_7` (softmax output) | `attn/MatMul_1` (BMM2) |

Nothing else changes. `attn.qkv` and `attn.proj` stay INT8 Gemms, and the
activation scales on the 160 surviving Q/DQ pairs are bit-identical to the
control graph on all but two nodes (`enc3.block1` and `enc4.block0` GELU
outputs, differing in the fifth decimal). Graph size falls from 1197 nodes
(200 Q / 200 DQ) to 1117 (160 / 160).

### Performance — 1.8% faster than FP16, versus 14.7% slower

| Metric | control: FP16 → INT8 | no-MHA: FP16 → INT8 |
| --- | ---: | ---: |
| min GPU ms | 2.409 → 2.442 (+1.4%) | 2.314 → 2.287 (**−1.2%**) |
| mean GPU ms | 3.723 → 4.272 (+14.7%) | 3.741 → 3.674 (**−1.8%**) |
| p50 GPU ms | 3.819 → 4.479 (+17.3%) | 3.838 → 3.879 (+1.1%) |
| p90 GPU ms | 4.619 → 5.306 (+14.9%) | 4.647 → 4.487 (**−3.5%**) |
| p99 GPU ms | 5.124 → 5.936 (+15.8%) | 5.147 → 5.039 (**−2.1%**) |
| max GPU ms | 5.154 → 5.944 (+15.3%) | 5.150 → 5.045 (**−2.0%**) |
| Frames per second | 268.6 → 234.1 (−12.8%) | 267.3 → 272.2 (**+1.8%**) |
| Reported `speedup` | **0.872** | **1.018** |

A 16-point swing, and the sign flips. But read the size honestly: the two runs'
own FP16 baselines differ by 0.5% (3.723 vs 3.741 ms mean), which bounds
run-to-run noise, and p50 still moves the wrong way by 1.1%. **1.8% is a real
but marginal win** — roughly parity to a small win, which is the size section
5's attribution implied, not a speedup that justifies INT8 on its own.

### Mechanism — the MHA kernels are back at parity

The ten `_gemm_mha_v2` kernels, timed in the same profiled pass:

| Arm | FP16 | INT8 | Ratio |
| --- | ---: | ---: | ---: |
| control | 0.391 ms | 0.939 ms | **2.40×** |
| no-MHA | 0.393 ms | 0.387 ms | **0.99×** |

The +0.548 ms regression is not reduced, it is gone. Section 5's attribution
was correct and the causal claim is now tested, not inferred: remove the
in-kernel Q/DQ round trip and the fused attention kernel returns to its FP16
cost.

### Memory — improved, still a regression

| Metric | FP16 baseline | control | no-MHA |
| --- | ---: | ---: | ---: |
| Serialized engine | 58.94 MiB | 49.23 MiB (−16.5%) | 50.15 MiB (−14.9%) |
| TensorRT device memory | 105.28 MiB | 145.45 MiB (**+38.2%**) | 137.95 MiB (**+31.0%**) |

Dropping attention's Q/DQ returns 7.5 MiB of the 40 MiB workspace growth. The
remaining +32.7 MiB comes from the rest of the graph, so the memory axis of the
headline regression survives the fix largely intact. Anything memory-bound
should still not take INT8 here.

### Accuracy — unchanged

Mean absolute error against the FP16 baseline, same frame, same comparison
code:

| Output | control | no-MHA |
| --- | ---: | ---: |
| `point_feat_0` | 2.2815 | 2.2815 |
| `point_feat_1` | 1.9834 | 1.9828 |
| `point_feat_2` | 2.1101 | 2.1084 |
| `point_feat_3` | 2.3754 | 2.3729 |
| `point_feat_4` | 1.3499 | 1.3471 |

Differences are in the fourth decimal, all in the no-MHA arm's favour.
Quantizing attention was contributing essentially nothing to accuracy loss
either — it was pure cost. The 5.8–9.1% relative L2 of section 3 is unchanged
by this exclusion; it comes from the rest of the graph.

### Caveats

- **Layer attribution in this pair is coarser than section 5's.** These runs
  predate the `ProfilingVerbosity.DETAILED` + `EngineInspector` attribution, so
  48% of baseline time lands in `unattributed` and the `by_submodule` grouping
  is unavailable. Only the ten `_gemm_mha_v2` kernels, which Myelin names
  explicitly, are directly comparable. That is enough to test section 5's
  claim, not enough to re-derive its submodule table.
- **Encoder-output drift on a single frame.** Section 7 extends this to
  end-to-end drift over all 64 frames and confirms the conclusion here holds:
  `--disable-mha-qdq` changes pipeline accuracy by 0.1 points or less.
- `--profile-iterations 20` here versus 50 in section 5, so the absolute
  profiled milliseconds are not comparable across the two sections.

## 7. Full pipeline — encoder + detection head, encoder + segmentation head

Everything above measures the encoder in isolation. Autoware deploys it into
one of two task heads, and the head is where accuracy is actually defined. This
section repeats the three-arm comparison — FP16 baseline, whole-graph INT8, and
INT8 with `--disable-mha-qdq` — on both deployed pipelines.

### Method

`benchmark.py` cannot answer this. It times each graph separately and replays
head inputs recorded from the **FP16** encoder, so its head numbers describe
head-only drift while deployment compounds encoder error into head error.
[`pipeline.py`](pipeline.py) chains the two engines on one CUDA stream and hands
the encoder's device-resident `point_feat_*` outputs straight to the head, with
no host round trip. Both stages are bound before the timed region, so the CUDA
events cover only the two `execute_async_v3` launches.

Run configuration matches sections 1 and 6: 64 replay frames, 10 warm-up, 100
timed iterations, 4 GiB workspace, FP16 builder flag, `--profile-iterations 20`.
Each arm rebuilds its own FP16 baseline, so the two baselines per pipeline bound
run-to-run noise. Reports are `data/ptv3_pipeline_<pipeline>_<arm>/pipeline.json`.

Accuracy is swept over all 64 frames rather than the single last timed frame,
because drift varies with voxel count and scene content.

**Chaining validated.** The FP16 encoder engine reproduces the recorded head
features to 6.6e-4 – 1.4e-3 relative L2 — residual ORT-vs-TensorRT numerics, not
a frame misalignment. That matters twice: it confirms the chain is wired
correctly, and it calibrates the label metric below. Feeding the FP16 head those
1e-3-perturbed features instead of the recorded ones flips **0.087%** of
segmentation labels, and the baseline argmax is confident (median top-1 margin
1.000; only 2.6% of points sit below 0.1). So the label disagreements reported
below are real degradation, not argmax tie-noise.

### What `--disable-mha-qdq` changes in the heads

Not what the flag name suggests, and the two heads differ:

| Graph | FP16 nodes | INT8 nodes | Q/DQ | Effect of the flag |
| --- | ---: | ---: | ---: | --- |
| `ptv3_det3d_head` | 575 | 768 | 96 / 96 | **none** — output is byte-identical |
| `ptv3_seg3d_head` | 260 | 380 → 364 | 66 → 58 | drops 8 Q/DQ pairs |

Model Optimizer reports `No MHA partitions found` for the detection head: its
TransFusion decoder attention does not match the QK_AV pattern the flag keys
on, so the flag is a no-op there and the det3d arms differ only in the encoder.
On the segmentation head it drops 8 pairs, on `dec2.block0` and `dec3.block0` —
the same four activation tensors per block as in section 6.

### Performance — the heads are where INT8 pays

`encoder + det3d_head`:

| Metric | FP16 → INT8 (all) | FP16 → INT8 (no-MHA) |
| --- | ---: | ---: |
| mean total ms | 10.792 → 10.069 (−6.7%) | 10.813 → 9.237 (**−14.6%**) |
| — encoder | 4.714 → 5.540 (+17.5%) | 4.752 → 4.731 (−0.4%) |
| — head | 6.079 → 4.529 (**−25.5%**) | 6.061 → 4.507 (**−25.6%**) |
| p50 ms | 10.838 → 10.153 (−6.3%) | 10.867 → 9.381 (−13.7%) |
| p90 ms | 12.248 → 11.814 (−3.5%) | 12.393 → 10.857 (−12.4%) |
| Frames per second | 92.7 → 99.3 (+7.2%) | 92.5 → 108.3 (**+17.1%**) |
| Reported `speedup` | **1.072** | **1.171** |

`encoder + seg3d_head`:

| Metric | FP16 → INT8 (all) | FP16 → INT8 (no-MHA) |
| --- | ---: | ---: |
| mean total ms | 6.074 → 7.042 (+15.9%) | 6.237 → 5.948 (**−4.6%**) |
| — encoder | 4.669 → 5.595 (+19.8%) | 4.818 → 4.692 (−2.6%) |
| — head | 1.405 → 1.447 (+2.9%) | 1.419 → 1.256 (**−11.4%**) |
| p50 ms | 6.132 → 7.473 (+21.9%) | 6.428 → 5.984 (−6.9%) |
| p90 ms | 8.114 → 9.065 (+11.7%) | 7.960 → 7.710 (−3.2%) |
| Frames per second | 164.6 → 142.0 (−13.7%) | 160.3 → 168.1 (**+4.9%**) |
| Reported `speedup` | **0.863** | **1.049** |

Two things change relative to the encoder-only result.

**The detection head is the majority of its pipeline and quantizes well.** At
6.08 ms it is 56% of the 10.79 ms FP16 pipeline, and INT8 takes a quarter off it
in both arms. Per-layer attribution puts the gain in the dense BEV work —
`bev_neck/bev_encoder` 0.845 → 0.390 ms — which is exactly the Conv/Gemm-shaped
computation section 4 noted the encoder does not have. The TransFusion decoder
itself, 3.16 ms and the single largest block, is unmoved (+0.02 ms).

**The MHA finding reproduces inside the segmentation head.** Its two fused
`_gemm_mha_v2` kernels regress 0.0850 → 0.2212 ms, **2.60×**, against the
encoder's 2.29× in the same run — the same Softmax round trip, in a different
graph. `--disable-mha-qdq` returns them to 0.0851 ms, 1.00×, and that single
change is most of why the seg3d pipeline moves from +15.9% to −4.6%. The
detection head has no fused MHA kernel at all, which is consistent with the flag
being a no-op on it.

### Memory — the regression reverses on the detection pipeline

| | `encoder+det3d` | `encoder+seg3d` |
| --- | ---: | ---: |
| Serialized engines, FP16 | 96.9 MiB | 67.0 MiB |
| Serialized engines, no-MHA INT8 | 86.2 MiB (−11.0%) | 57.0 MiB (−15.0%) |
| TensorRT device memory, FP16 | 1219.6 MiB | 234.3 MiB |
| — of which head | 1114.4 MiB | 129.0 MiB |
| TensorRT device memory, no-MHA INT8 | 946.1 MiB (**−22.4%**) | 251.8 MiB (+7.5%) |
| — of which head | 808.2 MiB (**−27.5%**) | 113.9 MiB (−11.7%) |

The detection head needs 1.09 GiB of device memory in FP16 — nine times the
whole encoder — and INT8 returns 306 MiB of it. That dwarfs the encoder's
+32.7 MiB workspace growth, so the pipeline total is a 274 MiB saving. **The
memory axis of the section 1 headline does not survive contact with the
detection head; it inverts.** The segmentation head is too small to do the same
job: its 15 MiB saving does not cover the encoder's growth, and that pipeline
stays 7.5% above FP16.

### Accuracy — this is the part that fails

Swept over all 64 frames. `--disable-mha-qdq` changes nothing here, in either
pipeline, which is consistent with section 6:

| Pipeline / metric | INT8 (all) | INT8 (no-MHA) |
| --- | ---: | ---: |
| **seg3d** `pred_labels` agreement | **77.2%** (59.6–86.3) | 77.0% (59.3–86.7) |
| **seg3d** `pred_probs` relative L2 | 0.555 (cos 0.843) | 0.558 (cos 0.841) |
| **det3d** `dense_heatmap` relative L2 | 0.989 (cos 0.842) | 0.989 (cos 0.841) |
| **det3d** top-500 proposal overlap | **79.5%** (54.8–88.4) | 79.3% (56.4–88.2) |
| **det3d** top-100 proposal overlap | 80.5% (51.0–93.0) | 80.3% (57.0–92.0) |

Quoted to one decimal deliberately: repeating the sweep against the *same*
engines moves these by up to 0.05 points, so TensorRT is not bit-deterministic
here and the third digit is not reproducible.

**Segmentation changes the class of 22.8% of points on average**, and on the
worst frame 40.4%. The control above rules out tie-noise. Section 3's
"moderate" 5.8–9.1% encoder drift does not survive propagation through the head.

**Detection moves 20% of its proposals.** The `dense_heatmap` figure needs
reading carefully, because the error is not noise: mean bias is **+8.109**
against a mean absolute error of 8.640, so ~94% of the average error magnitude
is a *uniform positive offset* of the logits. A constant shift leaves top-K
ranking untouched, which is why proposal overlap is still ~80% while relative L2
is ~1.0. The practical consequence is not that detections move randomly but
that **INT8 scores are no longer calibrated** — any fixed confidence threshold
means something different than it did in FP16.

Per-query outputs (`center`, `dim`, `rot`, `vel`, `heatmap`, `height`,
`query_labels`) are reported but flagged `query_indexed` and should not be read
as accuracy. Each variant picks its own 500 object queries from its own
heatmap, and `query_labels` agrees only 45.5% of the time, so column *i* is a
different object in each — the element-wise figures there compare unrelated
boxes. `dense_heatmap` and the proposal overlap are the comparable metrics.

### Stage attribution — which stage spends the budget

Each mixed pipeline swapped one stage at a time against the same FP16 reference:

| Configuration | seg3d label agreement | det3d heatmap rel L2 | det3d top-500 |
| --- | ---: | ---: | ---: |
| INT8 encoder + FP16 head | 78.5% | **0.071** (cos 0.998) | 87.2% |
| FP16 encoder + INT8 head | 80.9% | **0.983** (cos 0.847) | 84.4% |
| INT8 encoder + INT8 head | 77.2% | 0.989 (cos 0.842) | 79.5% |

The two pipelines fail differently, and the split is decisive for detection.

**For detection, the head is essentially the entire problem.** An INT8 encoder
feeding an FP16 head leaves the heatmap almost intact — 0.071 relative L2,
cosine 0.998. Quantizing the head instead reproduces nearly the whole
degradation on its own (0.983 of the 0.989). The +8.1 logit bias is the head's,
not the encoder's.

**For segmentation, both stages contribute and they compound.** The encoder
costs 21.5 points of agreement on its own, the head 19.1, and together 22.8 —
sub-additive, but neither is negligible, so there is no single-stage exclusion
that rescues this pipeline.

### Incidental finding — the FP16 detection head emits NaN

On 5 of 64 frames the **FP16 baseline** detection head returns NaN for a handful
of object queries: 4 queries on frame 9, up to 19 on frame 44, consistently
across `center`, `dim`, `rot`, `vel`, `height` and `heatmap`. The INT8 head
produced none on any frame. This predates quantization and is unrelated to it,
but it silently poisons any norm computed over those tensors — it is why
`pipeline.py` scores the finite overlap and reports
`non_finite_baseline`/`non_finite_candidate` rather than propagating NaN. Worth
a separate look at the FP16 export.

### Caveats

- **Still not task accuracy.** Label agreement against an FP16 reference is not
  mIoU, and proposal overlap is not mAP. These say the quantized pipeline
  computes something materially different from the FP16 one; they do not say
  which is closer to ground truth. A labeled T4dataset split remains the
  outstanding work, and section 8 item 8 stays open.
- Replay frames are the calibration frames, so accuracy here is measured
  in-sample and is, if anything, optimistic.
- The two FP16 baselines per pipeline differ by 0.2% (det3d) and 2.7% (seg3d)
  in mean latency, which bounds run-to-run noise. The seg3d spread is wide
  enough that its −4.6% should be read as "roughly parity to a small win", the
  same caution section 6 applied to the encoder's 1.8%.
- `--profile-iterations 20` here, so profiled milliseconds are not comparable
  with section 5's 50-iteration figures.

## 8. Recommendation

0. **Do not ship either PTv3 pipeline in INT8 on these numbers — the blocker is
   accuracy, not speed.** ✅ *Measured in section 7.* Segmentation changes the
   class of 22.8% of points and detection moves 20% of its proposals with its
   scores knocked out of calibration by a uniform logit bias. The performance
   case is now good (−14.6% latency and −22% device memory on `encoder+det3d`
   with `--disable-mha-qdq`), which makes the accuracy work the thing standing
   between this and a shippable configuration — not a reason to ship.
1. **Do not ship whole-graph INT8 for the PTv3 encoder.** It is slower, larger
   in runtime memory, and buys no accuracy headroom worth the tradeoff.
2. **Always pass `--disable-mha-qdq` on this model.** ✅ *Verified in section 6,
   reproduced in section 7.* It turns a 14.7% encoder regression into a 1.8%
   win at zero accuracy cost, and the effect reproduces inside the segmentation
   head, whose two fused MHA kernels regress 2.60× without it and sit at 1.00×
   with it. That flag alone moves `encoder+seg3d` from +15.9% to −4.6%. There
   is no configuration in which quantizing these attention matmuls is right.
   Note it is a **no-op on the detection head** — Model Optimizer finds no
   QK_AV partition in the TransFusion decoder — so it costs nothing there but
   fixes nothing either.
3. **Quantize the heads, not just the encoder.** ✅ *Measured in section 7.*
   This is the largest correction to the encoder-only conclusion. The detection
   head is 56% of its pipeline and gives up 25% of its time and 306 MiB of
   device memory to INT8, because it is Conv/Gemm-dense in the way the encoder
   is not. Any future work that quantizes the encoder alone is optimizing the
   smaller and less tractable half.
4. **Accept that ~40% of the encoder is off-limits.** Sparse convolution and
   argsort run in `PluginV3` layers TensorRT quantization cannot enter. Even
   perfect INT8 everywhere else leaves 1.59 ms untouched, capping any
   achievable speedup well under 2×.
5. **Attack the detection head's logit bias first.** ✅ *Attributed in section
   7.* An INT8 encoder feeding an FP16 detection head leaves the heatmap at
   0.071 relative L2 and cosine 0.998; the head alone accounts for essentially
   all of the 0.989. The error is ~94% a uniform +8.1 offset, which is the
   signature of an activation scale rather than broadband noise — so
   percentile or entropy calibration on the head, or excluding the heatmap
   branch, is the cheapest thing to try. Section 7 already shows ranking
   largely survives, so recovering calibration may be most of the fix.
6. **For segmentation, expect no single-stage fix.** Encoder and head cost 21.5
   and 19.1 points of label agreement separately and 22.8 together. Both have
   to improve.
7. **Attack the remaining Q/DQ cost next.** Section 5 puts 208 Q/DQ nodes at
   14% of profiled time and section 6 shows only 40 pairs of those were
   attention's. Autotune-driven placement over the survivors is the obvious
   next candidate, and so far it has not delivered. The first search
   (`data/ptv3_quantized_int8_autotune`) ranked candidates against the FP32
   export and came out at `speedup` 0.973 against FP16. Re-running it with
   every candidate converted to FP16 before its build, so the reference is the
   precision Autoware deploys, found 78 patterns and 861 schemes with no build
   failures and still lost: the calibrated result
   (`data/ptv3_quantized_autotune_fp16_typed`) benchmarks at 0.965, 3.6%
   slower than FP16. The placement explains why. Of its 151 activation Q/DQ
   pairs only 31 feed a `Gemm`; 35 feed an `Add`, 30 a `LayerNormalization`
   and 5 a sparse-convolution plugin input, none of which INT8 accelerates.
   The per-region measurements that selected them sit at 4.33 ms against a
   4.32 ms baseline — inside the scatter of a single engine build — so the
   search was ranking noise wherever the region held no matmul. Keeping it out
   of those regions (`quantize.py --autotune-node-filter '*/Gemm*' '*/MatMul*'`)
   is the obvious repair for the encoder and is pending.

   The detection head, which has no plugins and where plain INT8 pays best,
   gives the cleaner verdict. A `quick` search over its 407 regions, every
   candidate benchmarked in FP16, composed 76 Q/DQ pairs — 23 of the 26
   convolutions, but **1 of the 34 matmul inputs** the standard placement
   quantizes — and Model Optimizer's final guard measured it at 1.012× against
   the no-Q/DQ FP16 head, under the 1.02× threshold, so it discarded the
   placement and saved FP16. Benchmarked over the 64 calibration frames minutes
   apart under the same pinned clocks, the standard `--disable-mha-qdq` INT8
   head runs 5.148 → 4.027 ms, **1.278×**, with TensorRT device memory down
   from 1115 to 809 MiB (`data/ptv3_benchmark_no_mha_det3d_head`). Autotune
   could not find a placement worth keeping on a graph where the default one
   wins 28%. The reason is structural. Each region's Q/DQ is scored alone,
   against a baseline holding no other Q/DQ, and a lone INT8 matmul in the
   TransFusion decoder measures neutral to slower — all 990 candidates of the
   first 350 regions landed between 0.990× and 1.020× — because the saving only
   appears when the neighbouring ops are INT8 too and the dequantize/requantize
   round trips between them disappear. That is a property of the whole
   placement, which a per-region search never measures. Nor does
   `Config.performance_threshold` shape the search: `best_scheme` is plain
   minimum latency, so any placement that measured faster than the empty one by
   any margin is kept, and only the final whole-graph guard applies the 1.02×.
   On this model autotune is a check, not a discovery tool; the placement to
   ship-test is the default one with `--disable-mha-qdq`. Lower priority than
   item 5 either way: the encoder is the smaller half of both pipelines.
8. **Validate task accuracy on a labeled split.** ⚠️ *Still open, and now the
   critical path.* Section 7 replaces the single-frame encoder-output figure
   with 64-frame end-to-end drift, but agreement against an FP16 reference is
   still not mIoU or mAP. Until a labeled T4dataset split says how much of the
   22.8% label change and 20% proposal movement costs real quality, INT8 PTv3
   cannot be signed off either way.
9. **Look into the FP16 detection head's NaN outputs.** Independent of
   quantization: the baseline emits NaN for a few object queries on 5 of 64
   frames (section 7).

## 9. Known gap in the report format

`max_relative` in `benchmark.json` is not usable as written. It divides by the
baseline magnitude over all elements whose baseline is nonzero, and PTv3
encoder outputs contain many *near*-zero values, so tiny denominators dominate:

| Output | Reported `max_relative` | Actual relative L2 | Exactly-zero elements |
| --- | ---: | ---: | ---: |
| `point_feat_0` | 1,334 | 5.75% | 47 of 2,603,200 |
| `point_feat_1` | 86,337 | 7.02% | 89 of 2,457,472 |
| `point_feat_2` | 54,847 | 7.31% | 62 of 2,001,920 |
| `point_feat_3` | 62,721 | 9.05% | 72 of 1,536,512 |
| `point_feat_4` | 22,911 | 8.40% | 88 of 1,178,624 |

Excluding exactly-zero baselines removed only 47–89 elements per tensor and did
not fix the metric. It needs either a magnitude floor tied to tensor scale, or
replacement with the relative L2 error, SNR and cosine similarity used in
section 3 — all of which had to be computed by hand to interpret this run.

The report also records no baseline scale at all, which is why section 3 needed
a separate script. Emitting per-tensor RMS and mean magnitude alongside the
error would make `benchmark.json` self-contained.

`pipeline.py` was written with this fixed: `pipeline.json` emits relative L2,
SNR, cosine similarity and mean bias together with the baseline's own RMS, mean
magnitude and max — so section 7 needed no hand computation, and the +8.1 logit
bias in the detection heatmap was visible directly in the report rather than
having to be dug out. It also drops `max_relative` entirely, reports label
agreement instead of norms on integer outputs, and counts non-finite elements
rather than letting one NaN turn a whole tensor's metrics into NaN. Porting
those three changes back into `benchmark.py` would close this gap.

## 10. Sparse-convolution backend: rulebook plugin vs the Autoware spconv plugin

Everything above ran the encoder's `GetIndicePairsImplicitGemm` / `ImplicitGemm`
nodes on `libautoware_tensorrt_plugins.so`, which wraps spconv 2.3.8. This
section repeats the three encoder arms — FP16 baseline, whole-graph INT8, INT8
with `--disable-mha-qdq` — and the two pipelines with the same graphs bound to
[rulebook](https://github.com/tier4/spconv-replacement)'s
`librulebook_trt_plugins.so` instead, built for sm_89 against TensorRT 10.16.1
(the pip `tensorrt-cu13` in this repo's venv) and CUDA 12.8. That library
registers the same four plugin names (its own CUTLASS implicit GEMM for the two
sparse-conv ops, the vendored Autoware `Argsort`/`SegmentCSR` for the rest), so
nothing was re-exported: the only difference between the two arms of every
comparison is the `--trt-plugins` path, one plugin library per process.

Run configuration as in sections 1–7 — 64 replay frames, 10 warm-up and 100
timed iterations, 4 GiB workspace, FP16 builder flag, `--profile-iterations 20`,
clocks pinned at 2100 MHz with persistence on — but on the corrected
`data/ptv3_calibration_v2` frames (section 7's frames carried un-normalized
intensity; shapes, and therefore latencies, are identical). An `autoware-ml
visualize` process held 3.3 GiB of the GPU throughout and showed no SM activity.
Measured 2026-09-14; reports under `data/ptv3_rulebook/`.

**Headline: swapping the sparse-convolution backend changes nothing about the
INT8 verdicts and nothing measurable about end-to-end latency on this GPU. The
two libraries agree to fp16 rounding, calibrate to the same scales, and land
within the 3% run-to-run band in every arm. Where rulebook differs is inside the
plugin layers — a faster rulebook build and stem convolution, slower wide
convolutions — and in what it can do that spconv cannot: fp8 convolutions, which
make the encoder 12% faster than FP16 at twenty times less drift than INT8.**

### Numerical equivalence of the two backends (FP16)

Same FP16 graph, same 64 frames, one engine per library, outputs compared frame
by frame (`dump_outputs.py` + `compare_dumps.py`):

| output | rel L2 mean | rel L2 max | cosine mean | cosine min | mean abs err | ref RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `point_feat_0` | 0.0019 | 0.0027 | 1.00000 | 1.00000 | 0.0019 | 1.619 |
| `point_feat_1` | 0.0027 | 0.0049 | 1.00000 | 0.99999 | 0.0030 | 1.562 |
| `point_feat_2` | 0.0038 | 0.0264 | 0.99999 | 0.99965 | 0.0033 | 1.482 |
| `point_feat_3` | 0.0055 | 0.0619 | 0.99995 | 0.99809 | 0.0042 | 1.507 |
| `point_feat_4` | 0.0103 | 0.0683 | 0.99988 | 0.99766 | 0.0079 | 1.300 |

The two implementations agree to fp16 rounding on the shallow stages and to
about 1% relative L2 on the deepest one. The per-frame maximum (6.8% on one
frame of `point_feat_4`) is the coordinate-key aliasing at the spatial-shape
boundary that rulebook reproduces deliberately for weight compatibility, as its
development notes document, not a kernel difference. This is the floor every
quantization number below has to be read against.

### Calibration through the rulebook plugin

Two things differed from the spconv arms, neither of them a Q/DQ difference:

- **Calibration precision.** Model Optimizer calibrates the exported FP32 graph
  on the TensorRT EP with no FP16 flag. The Autoware plugin has fp32 kernels;
  rulebook does not (fp16, bf16, fp8 only), so TensorRT's engine build inside
  ONNX Runtime failed on the first `ImplicitGemm` with `could not find any
  supported formats consistent with input/output data types`, ORT fell back to
  the CPU provider and the run died on `Argsort`. The fix is Model Optimizer's
  own knob, exposed here as `quantize.py --trt-plugins-precision
  ImplicitGemm:fp16`: the conv's float inputs are cast to fp16 and its output
  back before calibration — also the precision the deployed FP16 engine runs it
  at. The casts do not survive into the artifact: the fp16 conversion folds
  them, and the calibrated graph has exactly the node count (1113), Q/DQ count
  (158 pairs) and Cast count (11) of the spconv-calibrated one.
- **Scales.** All 104 per-tensor activation scales of the rulebook-calibrated
  no-MHA graph are within 0.2% of the spconv-calibrated ones (median ratio
  1.0000, range 0.998–1.001). The two INT8 arms differ only in the plugin
  binary, not in the quantization.

**Whole-graph INT8 (no `--disable-mha-qdq`) could not be re-calibrated on the
v2 frames with the current Model Optimizer.** The step after "Starting static
quantization" ran for 70 minutes at 99% SM with no further output with the
Autoware plugin, and hit a 15-minute cap the same way with the rulebook plugin,
where the no-MHA variant of the same step completes in 2.5 minutes. The
INT8-all latency arms below therefore bind both libraries to the *same* existing
graph, `data/ptv3_quantized_int8/ptv3_encoder.int8.onnx` (section 1's graph,
calibrated on the un-normalized frames). Its Q/DQ placement is what latency
depends on; its scales are off-distribution, so no accuracy figure is quoted
for it.

### Latency

| arm | FP16 mean | FP16 p50 | FP16 p90 | candidate mean | p50 | p90 | speedup | TRT device mem FP16 → cand (MiB) | engine FP16 → cand (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| spconv, INT8 all (shared graph) | 4.360 | 4.339 | 5.576 | 5.024 | 5.171 | 6.371 | 0.868 | 105.3 → 145.4 | 59.0 → 49.1 |
| rulebook, INT8 all (shared graph) | 4.432 | 4.561 | 5.493 | 5.181 | 5.356 | 6.363 | 0.855 | 105.3 → 166.5 | 59.0 → 49.0 |
| spconv, INT8 no-MHA | 4.298 | 4.343 | 5.536 | 4.250 | 4.390 | 5.202 | 1.011 | 105.3 → 137.9 | 58.9 → 50.1 |
| rulebook, INT8 no-MHA | 4.300 | 4.402 | 5.266 | 4.238 | 4.435 | 5.103 | 1.015 | 105.3 → 137.9 | 58.9 → 50.1 |
| rulebook, INT8 no-MHA, tuned tactics | 4.329 | 4.417 | 5.310 | 4.298 | 4.464 | 5.167 | 1.007 | 105.3 → 137.9 | 59.0 → 50.1 |
| rulebook, FP16 tuned tactics vs untuned | 4.297 | 4.389 | 5.305 | 4.306 | 4.406 | 5.302 | 0.998 | 105.3 → 105.3 | 58.9 → 59.0 |
| **rulebook, fp8 sparse conv** (FP16 elsewhere) | 4.345 | 4.439 | 5.332 | **3.875** | 3.934 | 4.867 | **1.121** | 105.3 → 109.1 | 58.9 → 41.2 |
| rulebook, fp8 sparse conv, tuned tactics | 4.345 | 4.421 | 5.413 | 3.869 | 3.886 | 4.791 | 1.123 | 105.3 → 109.1 | 59.0 → 41.2 |

Eight FP16 baselines were built and timed in this session; they span 4.30–4.43
ms, so anything under about 3% between arms is run-to-run drift. Within that
band **the two backends are indistinguishable end to end**: FP16 4.30 vs 4.30
ms, INT8 no-MHA 4.25 vs 4.24 ms (1.011× vs 1.015×), and 0.868× vs 0.855× on the
shared INT8-all graph. Engine size and TensorRT device memory match in every
arm but one — the INT8-all engine with rulebook took 166 MiB of device memory
against 145 with spconv, a workspace choice of TensorRT's for that graph that did
not recur in the no-MHA build (138 MiB with both).

The INT8 story of sections 1–7 is therefore backend-independent. Whole-graph
INT8 is 13–15% slower than FP16 with either library because the ten fused MHA
kernels absorb a dequantize/requantize round trip (profiled 0.44 → 1.16–1.22 ms
with both), `--disable-mha-qdq` brings INT8 back to parity with either library,
and nothing INT8 does touches the plugin layers, whose time is the same in the
FP16 and INT8 engine of each arm.

### Where the plugin time goes

Per node, FP16 engines, mean over the 64 frames (IProfiler adds a fixed
synchronization cost per layer, so read ratios, not milliseconds):

| node | points (median frame) | spconv ms | rulebook ms | rulebook / spconv |
| --- | ---: | ---: | ---: | ---: |
| GetIndicePairs, enc0…enc4 (5 nodes) | 89k → 3.8k | 0.473 | 0.431 | **0.91** |
| ImplicitGemm enc0 ×2 (c=32) | 89k | 0.094 | 0.078 | **0.83** |
| ImplicitGemm enc1 ×2 (c=64) | 46k | 0.112 | 0.111 | 0.99 |
| ImplicitGemm enc2 ×2 (c=128) | 21k | 0.182 | 0.209 | 1.15 |
| ImplicitGemm enc3 ×2 (c=256) | 9k | 0.294 | 0.316 | 1.07 |
| ImplicitGemm enc4 ×2 (c=512) | 3.8k | 0.484 | 0.536 | 1.11 |
| all sparse-conv plugin layers | | 1.638 | 1.682 | 1.03 |
| Argsort + SegmentCSR (same vendored code) | | 0.276 | 0.277 | 1.00 |

rulebook builds the rulebook 9% faster and runs the 32-channel stem convolution
17% faster, but its wide, small-M convolutions are 7–15% slower, so the plugin
total is 3% behind and the encoder is a wash. The same split appears in the
segmentation head's two convolutions (128 and 256 channels): rulebook build 10%
faster, convolutions 8% slower.

Letting TensorRT time the plugin's kernel candidates did not move this. With
tuner-calibration attributes on the graph (`tools/calibrate_tuner.py`, fed the
median frame's per-stage coordinates; `data/ptv3_rulebook/tuner_calib.rbg`) the
plugin advertises its fp16 kernels as tactics, TensorRT timed both — the 128×64
tile and the 128×32 tile — on every layer, and kept the 128×64 tile the heuristic
had already chosen everywhere (`RULEBOOK_KERNELS=1` shows the `setTactic` calls).
The fp16 table for sm_89 simply has no kernel that beats spconv's on 3.8k–21k
points at 128–512 channels, where the 128-row tile leaves 96–200 CTAs for 142
SMs; a smaller-M tile, not a different N tile, is what those layers would want.

### Accuracy

INT8 drift against each library's own FP16 baseline is the same to three
decimals with either backend — last-frame mean |Δ| on `point_feat_0` is 0.4309
(spconv) vs 0.4315 (rulebook) in the no-MHA arm and 1.3372 vs 1.3372 for
INT8-all — and so is every cell of the pipeline sweep below. The quantization
error is the Q/DQ placement's; the backend contributes only the ~1e-3 relative
L2 of the equivalence table.

The size of that error on the corrected frames is worth stating, because it is
not what section 3 measured. Over all 64 frames against the rulebook FP16
engine:

| encoder variant | `point_feat_0` | `point_feat_1` | `point_feat_2` | `point_feat_3` | `point_feat_4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 no-MHA, rel L2 mean (max) | 0.410 (0.538) | 0.565 (0.744) | 0.673 (0.853) | 0.656 (0.829) | 0.883 (1.032) |
| INT8 no-MHA, cosine mean | 0.922 | 0.852 | 0.798 | 0.801 | 0.628 |
| **fp8 sparse conv**, rel L2 mean (max) | 0.017 (0.020) | 0.023 (0.031) | 0.030 (0.036) | 0.033 (0.041) | 0.042 (0.052) |
| fp8 sparse conv, cosine mean | 0.9999 | 0.9997 | 0.9995 | 0.9995 | 0.9991 |

Section 3's 5.8–9.1% relative L2 was measured on frames whose intensity feature
was 255× too large, and the encoder outputs it normalized by were dominated by
that (mean |x| ≈ 10, RMS 2.4–4.9× the mean). On the corrected frames the
outputs have RMS ≈ 1.3–1.6 and the same max-calibrated INT8 placement is off by
41–88% relative L2, with cosine down to 0.63 on the deepest stage. That is the
number behind the 62% label agreement in the pipelines below, and it holds
identically with both sparse-conv backends; it says the INT8 recipe needs
re-examining on the corrected data (calibration method, per-channel, exclusions
— section 8 items 5–8), not that either backend is at fault.

### Pipelines

Both deployed pipelines, `--disable-mha-qdq` INT8, the segmentation head
calibrated through each library in turn (it has two sparse convolutions of its
own; `--trt-plugins-precision ImplicitGemm:fp16` again for rulebook) and the
plugin-free detection head shared:

| pipeline / backend | FP16 total | FP16 enc | FP16 head | INT8 total | INT8 enc | INT8 head | speedup | TRT device mem FP16 → INT8 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| encoder+seg3d, spconv | 5.939 | 4.566 | 1.373 | 5.633 | 4.439 | 1.194 | 1.054 | 234 → 252 |
| encoder+seg3d, rulebook | 5.565 | 4.309 | 1.256 | 5.435 | 4.296 | 1.139 | 1.024 | 234 → 252 |
| encoder+det3d, spconv | 9.603 | 4.301 | 5.302 | 8.303 | 4.244 | 4.059 | 1.157 | 1220 → 947 |
| encoder+det3d, rulebook | 9.537 | 4.315 | 5.222 | 8.279 | 4.259 | 4.021 | 1.152 | 1220 → 946 |

| pipeline / backend | metric | INT8 both | INT8 enc + FP16 head | FP16 enc + INT8 head |
| --- | --- | ---: | ---: | ---: |
| encoder+seg3d, spconv | `pred_labels` agreement | 0.616 | 0.620 | 0.983 |
| encoder+seg3d, rulebook | `pred_labels` agreement | 0.616 | 0.620 | 0.984 |
| encoder+seg3d, spconv | `pred_probs` rel L2 | 0.734 | 0.726 | 0.058 |
| encoder+seg3d, rulebook | `pred_probs` rel L2 | 0.733 | 0.727 | 0.057 |
| encoder+det3d, spconv | `dense_heatmap` rel L2 / mean bias | 0.242 / −0.81 | 0.106 / −0.04 | 0.227 / −0.76 |
| encoder+det3d, rulebook | `dense_heatmap` rel L2 / mean bias | 0.242 / −0.81 | 0.106 / −0.04 | 0.227 / −0.76 |
| encoder+det3d, spconv | top-500 / top-100 proposal overlap | 0.286 / 0.365 | | |
| encoder+det3d, rulebook | top-500 / top-100 proposal overlap | 0.287 / 0.365 | | |

Section 7's verdicts reproduce with either backend: `encoder+det3d` gains 15–16%
from INT8 and returns 273 MiB of device memory, `encoder+seg3d` gains 2–5%.
Between the libraries the det3d pipeline is identical (9.60 vs 9.54 ms FP16,
8.30 vs 8.28 INT8). The seg3d pipeline came out 6% faster with rulebook in FP16
and 3.5% in INT8, but the whole gap sits in the encoder stage of one spconv run
(4.57 ms, against 4.30–4.36 in its three other FP16 builds), so it is drift, not
a backend effect. Accuracy is identical to the third decimal in every cell,
stage attribution included.

On the corrected frames the accuracy picture itself has changed from section 7,
independently of the backend: the detection heatmap's uniform +8.1 logit bias is
gone (−0.8) and its relative L2 is 0.24 rather than 0.99, yet top-500 proposal
overlap is 29% rather than 80%; segmentation label agreement is 62% rather than
77%, and the encoder is now responsible for essentially all of it (INT8 encoder
into an FP16 head 62%, FP16 encoder into an INT8 head 98%). This is what the
intensity correction did to INT8 on this model and it needs the labeled
evaluation of `validation_plan.md`; it has nothing to do with which library runs
the convolutions.

### fp8 sparse convolution (rulebook only)

The one thing the rulebook backend can do that spconv's cannot is run the sparse
convolutions themselves in fp8: e4m3 operands, fp32 accumulation, fp16 out, the
dequantization folded into the plugin's epilogue. Its `tools/ptq_fp8.py` is a
deliberately naive PTQ — per-tensor amax scales for weights and activations, the
activation ranges recorded by the plugin during an FP16 replay of all 64 frames
(`RULEBOOK_CALIB=<json>`), one `QuantizeLinear` inserted on each conv input and
nothing else changed in the graph.

Against its own FP16 baseline the fp8-conv encoder runs **1.12× faster** (4.345
→ 3.875 ms; 1.123× with tuned tactics, which picked the 128×64×64 e4m3 kernel on
every wide layer and the 5-stage variant on enc4), with 4 MiB more device memory
and a 30% smaller engine. The profile attributes all of it to the ten
convolution layers, 1.254 → 0.756 ms (1.2× on the 32-channel stem, 1.5× at 64
channels, 1.7–1.9× at 128–512), while the rulebook build, Argsort, SegmentCSR
and the rest of the graph are unchanged and TensorRT fused the ten
`QuantizeLinear` nodes into their producers: no extra layers, no extra reformats.
Its drift against FP16 is 1.7–4.2% relative L2 (table above), twenty times
INT8's, and per frame never above 5.2%.

Combining it with the INT8 no-MHA graph — INT8 for the Gemm/LayerNorm/GELU work,
fp8 for the convolutions — is refused by TensorRT 10.16 on this GPU: `INT8 and
FP8 mixed precision is allowed only when building network with kSTRONGLY_TYPED
mode on Blackwell+ platforms`. On Ada it is one or the other, and on this
encoder fp8 convolutions alone (1.12×, 2–4% drift) beat INT8 no-MHA (1.01×,
41–88% drift) on both axes; a strongly-typed build on Thor or Blackwell could
take both.

### Reproduction

```bash
RB=/path/to/spconv-replacement/build-trt/librulebook_trt_plugins.so
# INT8 no-MHA calibrated through the rulebook plugin (fp16 cast on the conv plugin, see above)
.venv/bin/python examples/onnx_ptq/ptv3/quantize.py \
  --calibration-dir data/ptv3_calibration_v2 --models encoder seg3d_head \
  --trt-plugins "$RB" --trt-plugins-precision ImplicitGemm:fp16 --disable-mha-qdq \
  --output-dir data/ptv3_rulebook/quantized_rulebook_no_mha
# encoder benchmark; the same command with the Autoware library is the other arm
RULEBOOK_KERNELS=1 .venv/bin/python examples/onnx_ptq/ptv3/benchmark.py \
  --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_rulebook/quantized_rulebook_no_mha \
  --calibration-dir data/ptv3_calibration_v2 --models encoder --trt-plugins "$RB" \
  --max-frames 64 --warmup 10 --iterations 100 --profile-iterations 20 \
  --output-dir data/ptv3_rulebook/bench_rulebook_no_mha
# FP16 backend equivalence: one dump per library, then compare
.venv/bin/python examples/onnx_ptq/ptv3/dump_outputs.py \
  --onnx "$HOME/autoware_data/ml_models/ptv3/ptv3_encoder.onnx" \
  --calibration-dir data/ptv3_calibration_v2/encoder --trt-plugins "$RB" \
  --engine data/ptv3_rulebook/engines/fp16_rulebook/encoder.engine \
  --output-dir data/ptv3_rulebook/dump_fp16_rulebook
.venv/bin/python examples/onnx_ptq/ptv3/compare_dumps.py \
  data/ptv3_rulebook/dump_fp16_autoware data/ptv3_rulebook/dump_fp16_rulebook
# fp8 sparse conv: record ranges during an FP16 replay, rewrite the graph, benchmark it
RULEBOOK_CALIB=data/ptv3_rulebook/rulebook_conv_calib.json .venv/bin/python examples/onnx_ptq/ptv3/dump_outputs.py \
  --onnx "$HOME/autoware_data/ml_models/ptv3/ptv3_encoder.onnx" \
  --calibration-dir data/ptv3_calibration_v2/encoder --trt-plugins "$RB" \
  --engine data/ptv3_rulebook/engines/fp16_rulebook/encoder.engine --reuse-engine \
  --output-dir /tmp/calib_dump
.venv/bin/python /path/to/spconv-replacement/tools/ptq_fp8.py \
  --onnx "$HOME/autoware_data/ml_models/ptv3/ptv3_encoder.onnx" \
  --calib data/ptv3_rulebook/rulebook_conv_calib.json \
  --out data/ptv3_rulebook/quantized_rulebook_fp8conv/ptv3_encoder.fp8conv.onnx \
  --report data/ptv3_rulebook/quantized_rulebook_fp8conv/fp8conv_scales.json
.venv/bin/python examples/onnx_ptq/ptv3/benchmark.py ... --quantized-dir data/ptv3_rulebook/quantized_rulebook_fp8conv \
  --candidate-suffix fp8conv --trt-plugins "$RB" --output-dir data/ptv3_rulebook/bench_rulebook_fp8conv
```

The pipeline arms are `pipeline.py` exactly as in section 7 with `--trt-plugins
"$RB"` and `--quantized-dir data/ptv3_rulebook/quantized_rulebook_no_mha` (the
plugin-free `ptv3_det3d_head.int8.onnx` symlinked in from
`data/ptv3_quantized_no_mha_v2`).

## Reproduction

The Autoware plugin links against `libnvinfer.so.10`, `libcudart.so.13`,
`libcuda_ops.so` and `libspconv.so`. All four must be on `LD_LIBRARY_PATH` or
the run fails at `ctypes.CDLL` before any engine is built:

```bash
SP=$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$HOME/autoware_data/plugins:$SP/tensorrt_libs:$SP/nvidia/cu13/lib:$LD_LIBRARY_PATH"

.venv/bin/python examples/onnx_ptq/ptv3/benchmark.py \
  --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_quantized_int8 \
  --calibration-dir data/ptv3_calibration \
  --models encoder \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --max-frames 64 \
  --warmup 10 \
  --iterations 100 \
  --output-dir data/ptv3_benchmark_int8_verified
```

Add `--profile-iterations 50 --reuse-engines` and a separate `--output-dir` to
reproduce the layer attribution in section 5:

```bash
.venv/bin/python examples/onnx_ptq/ptv3/benchmark.py \
  --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_quantized_int8 \
  --calibration-dir data/ptv3_calibration \
  --models encoder \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --max-frames 64 \
  --warmup 10 \
  --iterations 100 \
  --profile-iterations 50 \
  --reuse-engines \
  --output-dir data/ptv3_benchmark_perlayer
```

`--reuse-engines` matters here: it guarantees the timed and profiled passes
describe identical binaries. Full per-layer records for all 450 layers —
fused ONNX node lists, tactics and output formats — land in
`data/ptv3_benchmark_perlayer/benchmark.json`.

Section 6's A/B is two runs of the pair below, differing only in
`--disable-mha-qdq`. Quantize both arms first:

```bash
.venv/bin/python examples/onnx_ptq/ptv3/quantize.py \
  --calibration-dir data/ptv3_calibration \
  --models encoder \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --output-dir data/ptv3_quantized_control
```

```bash
.venv/bin/python examples/onnx_ptq/ptv3/quantize.py \
  --calibration-dir data/ptv3_calibration \
  --models encoder \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --disable-mha-qdq \
  --output-dir data/ptv3_quantized_no_mha
```

Then benchmark each with `--profile-iterations 20` and its own `--output-dir`
(`data/ptv3_bench_control`, `data/ptv3_bench_no_mha`), rebuilding engines —
**not** `--reuse-engines`, since the two arms need different binaries. Compare
the ten `_gemm_mha_v2` entries under `layer_profile`: that is the single number
that says whether the exclusion took effect.

### Section 7 — the full pipelines

Both arms need the heads quantized as well as the encoder, into the same two
directories section 6 already created:

```bash
.venv/bin/python examples/onnx_ptq/ptv3/quantize.py \
  --calibration-dir data/ptv3_calibration \
  --models det3d_head seg3d_head \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --output-dir data/ptv3_quantized_control
```

```bash
.venv/bin/python examples/onnx_ptq/ptv3/quantize.py \
  --calibration-dir data/ptv3_calibration \
  --models det3d_head seg3d_head \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --disable-mha-qdq \
  --output-dir data/ptv3_quantized_no_mha
```

Head calibration needs cuDNN on `LD_LIBRARY_PATH` in addition to the four
libraries listed above. Without it ONNX Runtime silently drops to the CPU
provider, which cannot execute the `trt.plugins` domain the detection head's
`ScatterElements` is mapped into, and calibration fails with
`ScatterElements(-1) is not a registered function/op`:

```bash
export LD_LIBRARY_PATH="$SP/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
```

Then run each of the four arms — two pipelines × two quantized directories:

```bash
.venv/bin/python examples/onnx_ptq/ptv3/pipeline.py \
  --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_quantized_no_mha \
  --calibration-dir data/ptv3_calibration \
  --pipeline det3d \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --max-frames 64 \
  --warmup 10 \
  --iterations 100 \
  --profile-iterations 20 \
  --accuracy-sweep \
  --stage-attribution \
  --output-dir data/ptv3_pipeline_det3d_no_mha
```

Substitute `--pipeline seg3d` and `--quantized-dir data/ptv3_quantized_control`
for the other three. Each writes one `pipeline.json` holding the timing,
per-stage split, memory, 64-frame accuracy sweep, stage attribution and both
engines' layer profiles.

The chaining validation and the argmax tie-noise control are the two checks
worth repeating before trusting any of it: compare the encoder engine's
`point_feat_*` against the recorded values in the `seg3d_head` batch for the
same frame, then feed the FP16 head both and compare `pred_labels`. The first
should agree to ~1e-3, the second to ~99.9%.
