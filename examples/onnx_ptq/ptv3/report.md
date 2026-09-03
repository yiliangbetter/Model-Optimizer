# PTv3 encoder INT8 PTQ — benchmark findings

Comparison of the FP16 baseline against the INT8 post-training-quantized PTv3
encoder, measured with [`benchmark.py`](benchmark.py).

**Headline: INT8 quantization of the full PTv3 encoder is a regression on both
axes it was meant to improve — it is 16% slower and needs 38% more device
memory at runtime. Accuracy cost is moderate (5.8–9.1% relative L2 error,
21–25 dB SNR) and still needs task-level validation. The performance cause is
graph composition, not a quantization bug, and the fix is selective
quantization rather than whole-graph INT8.**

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

Downstream detection and segmentation quality remains unvalidated. These are
encoder-output metrics on a single calibration frame, not task accuracy, and
they cannot tell you whether the heads tolerate this drift.

## 4. Root cause — the encoder is not GEMM-bound

Node counts for the two graphs:

| Graph | Total nodes | QuantizeLinear | DequantizeLinear | Gemm |
| --- | ---: | ---: | ---: | ---: |
| `ptv3_encoder.onnx` (FP16) | 877 | 0 | 0 | 55 |
| `ptv3_encoder.int8.onnx` | 1193 | 198 | 198 | 55 |

Most-common ops in the baseline graph: `Constant` (227), `Cast` (91), `Gather`
(80), `Add` (65), `Gemm` (55), `Mul` (50), `Squeeze` (32).

Quantization added **396 Q/DQ nodes** — a 36% increase in node count — while the
graph contains only **55 Gemm** ops. PTv3's encoder is dominated by gather,
cast and elementwise work, which INT8 does not accelerate. The scratch buffers
for intermediate quantized and dequantized tensors also explain the +40 MiB
workspace growth. INT8 therefore pays reformat cost across the whole graph to
speed up a small minority of it.

This is a property of the model, not a defect in the quantization pipeline.

## 5. Recommendation

1. **Do not ship whole-graph INT8 for the PTv3 encoder.** It is slower, larger
   in runtime memory, and buys no accuracy headroom worth the tradeoff.
2. **Try selective quantization** restricted to the Gemm-heavy stages, excluding
   the gather/elementwise regions where Q/DQ pairs dominate. The 55 Gemm ops are
   the only plausible source of gain.
3. **Re-measure per stage before broadening scope.** The whole-graph result gives
   no signal about which individual stages would benefit.
4. **Validate task accuracy on a labeled split** before drawing any accuracy
   conclusion. The 5.8–9.1% figure here is encoder-output drift on a single
   calibration frame, and the deeper stages degrade most — which is where the
   detection and segmentation heads read from.

## 6. Known gap in the report format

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
