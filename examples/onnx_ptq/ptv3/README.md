# PTv3 (Autoware) ONNX PTQ

Quantizes the [Autoware Point Transformer V3](https://huggingface.co/AutowareFoundation/ptv3)
LiDAR perception models to INT8 or FP8 with Model Optimizer, calibrating on real
T4dataset point clouds.

Autoware deploys PTv3 as three ONNX graphs, and they do not calibrate the same way:

| Model | Inputs | Custom ops | Calibration EP |
| --- | --- | --- | --- |
| `ptv3_encoder.onnx` | 27 voxel/serialization tensors | `autoware` domain (`ImplicitGemm`, `GetIndicePairsImplicitGemm`, `SegmentCSR`, `Argsort`) | TensorRT, with plugins |
| `ptv3_seg3d_head.onnx` | encoder features + pooling metadata | `autoware` domain | TensorRT, with plugins |
| `ptv3_det3d_head.onnx` | two coarsest encoder stages | none | CUDA or CPU |

The encoder and segmentation head reference sparse-convolution operators that
only exist as TensorRT plugins, so ONNX Runtime can execute them solely through
the TensorRT execution provider with `libautoware_tensorrt_plugins.so` loaded.
The detection head is plain ONNX and needs no plugins.

## Why preprocessing matters

These graphs do not take raw points. Voxelization, z-order serialization and the
per-stage pooling metadata all run in the Autoware node, ahead of the ONNX
graphs, and the encoder bakes in a serialization depth derived from the deployed
point-cloud range and voxel size. Calibrating on anything other than faithfully
preprocessed frames collects activation ranges for tensors the deployed engine
never sees.

`ptv3_preprocess.py` therefore reproduces the `val_transforms` pipeline of the
autoware-ml `voxel012_122m_t4dataset_j6gen2` config — range filtering,
deterministic grid sampling, feature packing, serialization, pooling metadata —
by importing the Autoware-ML transforms directly, so calibration follows the same
code path that produced the exported ONNX files.

## Requirements

- An [autoware-ml](https://github.com/tier4/AWML) checkout for the preprocessing
  transforms. Only pure-PyTorch modules are imported, so a full autoware-ml
  environment is not needed — `torch` and `numpy` suffice.
- T4dataset LiDAR sweeps, laid out as `<db>/<scene>/<version>/data/LIDAR_CONCAT/*.pcd.bin`.
- For the encoder and segmentation head: TensorRT 10+, an `onnxruntime-gpu` built
  with TensorRT EP support, and the Autoware plugin shared objects.

The plugin links against `libnvinfer.so.10`, `libcudart.so.13`, and its sibling
`libcuda_ops.so` and `libspconv.so`, so put the plugin directory and TensorRT's
`lib/` on `LD_LIBRARY_PATH`:

```bash
export LD_LIBRARY_PATH="$HOME/autoware_data/plugins:/path/to/TensorRT/lib:$LD_LIBRARY_PATH"
```

## 1. Prepare calibration batches

Each frame has a different voxel count, so batches are written one `.npz` per
frame rather than as a single stacked array.

Encoder batches need no plugins:

```bash
python prepare_calibration.py \
  --dataset-root /mnt/qnapdata/t4dataset \
  --datasets db_j6gen2_v1 \
  --output-dir data/ptv3_calibration \
  --num-frames 64 \
  --autoware-ml-root /path/to/autoware-ml
```

Add `--encoder-onnx` to also emit segmentation and detection head batches. Those
need the encoder's per-stage features, so the encoder is run under the TensorRT
EP with the plugins:

```bash
python prepare_calibration.py \
  --dataset-root /mnt/qnapdata/t4dataset \
  --datasets db_j6gen2_v1 \
  --output-dir data/ptv3_calibration \
  --num-frames 64 \
  --autoware-ml-root /path/to/autoware-ml \
  --encoder-onnx $HOME/autoware_data/ml_models/ptv3/ptv3_encoder.onnx \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so
```

Frames are picked round-robin across scenes, with `--frame-stride` spacing inside
each scene, so the calibration set spans locations and traffic conditions instead
of concentrating on the first few recordings.

## 2. Quantize

```bash
python quantize.py \
  --model-dir $HOME/autoware_data/ml_models/ptv3 \
  --calibration-dir data/ptv3_calibration \
  --output-dir data/ptv3_quantized \
  --models all \
  --quantize-mode int8 \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so
```

This writes `ptv3_<model>.<mode>.onnx` per graph. Use `--models det3d_head` to
quantize only the graph that needs no plugins, and `--quantize-mode fp8` for FP8
(requires an FP8-capable GPU at deployment). `--high-precision-dtype` defaults to
`fp16`, matching the FP16 precision Autoware runs PTv3 at.

### Leave attention in FP16

`--disable-mha-qdq` keeps the two batched matmuls of each attention block out of
INT8. Softmax cannot execute in INT8, so quantizing them makes TensorRT
dequantize before it and requantize after, inside the same fused MHA kernel.
At PTv3's small per-window attention sizes that conversion traffic costs more
than the INT8 matmuls save: the ten fused kernels run 2.4× slower and drag the
whole encoder 14.7% below FP16. With the flag they return to parity and the
encoder comes out 1.8% ahead of FP16, at no measurable accuracy cost. Numbers
and method are in [`report.md`](report.md) section 6.

The same effect appears in the **segmentation head**, whose decoder has two
attention blocks: without the flag their fused kernels regress 2.60× and the
`encoder+seg3d` pipeline runs 15.9% slower than FP16; with it they sit at parity
and the pipeline comes out 4.6% ahead. The flag is a **no-op on the detection
head** — Model Optimizer finds no QK_AV partition in its TransFusion decoder, so
the output is byte-identical either way. Pass it for every graph regardless;
it costs nothing where it does not apply. The detection head's four attention
matmuls therefore stay INT8 unless excluded by name, and they cost 0.04 mAP on
their own (section 12 of [`validation_plan.md`](validation_plan.md)); the
detection-head recipe below takes them out along with the rest of `bbox_head`.

Recommended, for all three graphs:

```bash
python quantize.py \
  --calibration-dir data/ptv3_calibration \
  --models all \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so \
  --disable-mha-qdq \
  --output-dir data/ptv3_quantized_no_mha
```

Calibrating the heads needs cuDNN on `LD_LIBRARY_PATH` as well as the four
libraries listed above. Without it ONNX Runtime falls back to the CPU provider,
which cannot execute the `trt.plugins` domain that the detection head's
`ScatterElements` is mapped into, and calibration fails with
`ScatterElements(-1) is not a registered function/op`.

The source models are copied to a temporary directory before quantization:
Model Optimizer runs shape inference through `onnx.shape_inference.infer_shapes_path`,
which rewrites the model it is handed in place, and the deployed artifacts under
`--model-dir` should not be modified.

### Calibration method and the layers to leave in FP16

`--calibration-method` defaults to `max` to match the earlier measurements in
[`report.md`](report.md); use `entropy`. PTv3's activations are heavy-tailed,
and `max` ranges cost the encoder 0.29 mIoU on labeled frames where `entropy`
ranges cost 0.03 ([`validation_plan.md`](validation_plan.md) section 11).

`--nodes-to-exclude REGEX...` leaves every node whose name matches in FP16
(`re.match` against the ONNX node name), and the layer-sensitivity sweep in
[`validation_plan.md`](validation_plan.md) section 12 says which ones matter.
In the **encoder** the entire remaining segmentation loss is one Q/DQ pair, the
one on the stem linear's output just before its BatchNorm: the stem mixes
metre-scale coordinates with unit-scale intensity, and a per-tensor INT8 step
is up to 1.8 standard deviations of the intensity channels. Excluding the stem
(`'^/embedding/'`, 1 of 158 pairs) returns the INT8 encoder to FP16 mIoU on the
lidarseg val split, and since the stem Gemm is never INT8 anyway it changes no
kernel. No other stage, first or last, moves the metric, so leave them all
INT8:

```bash
python quantize.py \
  --calibration-dir data/ptv3_calibration_v2 --calibration-method entropy \
  --models encoder seg3d_head --disable-mha-qdq \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so \
  --nodes-to-exclude '^/embedding/' \
  --output-dir data/ptv3_quantized_recipe
```

In the **detection head** the loss sits inside the TransFusion `bbox_head`:
its four attention matmuls (0.04 mAP) and its ten regression convolutions
(0.14 mAP); the BEV neck and the dense classification path (`shared_conv`,
`heatmap_head`, `class_encoding`, the heatmap branch) are INT8-safe. Keep
those and exclude the rest of `bbox_head` — a negative lookahead does it in one
pattern; `'^/bbox_head/'` is the simpler, 12-pairs-smaller alternative:

```bash
python quantize.py \
  --calibration-dir data/ptv3_calibration_v2 --calibration-method entropy \
  --models det3d_head --disable-mha-qdq \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so \
  --nodes-to-exclude '^/bbox_head/(?!shared_conv/|shared_norm/|shared_act/|heatmap_head/|class_encoding/|prediction_heads\.0/heatmap/)' \
  --output-dir data/ptv3_quantized_recipe
```

The segmentation head is INT8-safe as exported; it needs no exclusions.

### Letting Autotune choose the Q/DQ placement

By default every supported op gets Q/DQ nodes. `--autotune` instead has Model
Optimizer search for a placement, scoring candidates by building a TensorRT
engine and timing it:

```bash
python quantize.py \
  --model-dir $HOME/autoware_data/ml_models/ptv3 \
  --calibration-dir data/ptv3_calibration \
  --output-dir data/ptv3_quantized_int8_autotune \
  --models encoder \
  --quantize-mode int8 \
  --autotune extensive \
  --autotune-output-dir data/ptv3_autotune_extensive \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so
```

The mode presets trade search breadth for time — `quick`, `default` and
`extensive` set schemes per region pattern to 30, 50 and 200. PTv3's encoder
discovers 1224 regions that collapse to 86 distinct patterns, so those cost
roughly 1500, 2000 and 4000 engine builds. Autotune writes its state, pattern
cache and per-region logs under `--autotune-output-dir`, and resumes from that
state file if a run is interrupted.

Autotune benchmarks a workload, and its default one does not fit PTv3. It pins
every dynamic dimension to 1 and fills every input with random normal values,
which for these graphs is not merely unrepresentative but unbuildable: the
encoder's windowed attention gathers along a serialization axis, so a one-voxel
network fails with `cannot do non-empty gather from an empty axis`, every
candidate scores `inf`, and the search has nothing to rank. `autotune_frames.py`
therefore replays one preprocessed frame instead, pinning its voxel counts as
the optimization profile and staging its real serialization codes and pooling
indices as the benchmark inputs. `--autotune-frame` selects that frame; the
default is the calibration batch of median size, since autotune measures a
single static shape and a typical frame represents the deployed workload better
than the smallest or largest one.

Autotune measures candidates in the precision the model deploys at. Every
candidate is converted to `--high-precision-dtype` — FP16 here, plugins
included — before TensorRT builds it, so the reference a placement has to beat
is the FP16 graph Autoware runs rather than the FP32 export, which INT8 clears
far more easily. After calibration Model Optimizer times the finished artifact
once more against a no-Q/DQ FP16 copy and keeps the Q/DQ only if the speedup
reaches 1.02×; otherwise `--output-dir` receives the FP16 model with no Q/DQ
at all and the log reports `no_qdq`. The guard is whole-graph, so it says
whether the placement pays but not which region spent the budget, and its
threshold is not adjustable from this script. Two costs follow: each candidate
pays an FP16 conversion before its engine build, so a run takes longer than the
build count alone suggests, and resuming from an `--autotune-output-dir`
written by an older Model Optimizer re-profiles every cached measurement.

Left to itself the search fits noise. It ranks Q/DQ placements inside every
region, including the ones made only of `Add`, `LayerNormalization`, GELU
arithmetic and sparse-convolution plugins, where INT8 has nothing to
accelerate and a placement can only win by measurement scatter. On the encoder
the unfiltered `default` search selected 151 activation Q/DQ pairs, of which
31 fed a `Gemm`, 35 an `Add`, 30 a `LayerNormalization` and 5 a plugin input,
and the calibrated result ran 3.6% *slower* than FP16 ([`report.md`](report.md)
section 8, item 7). `--autotune-node-filter` confines the search to regions
holding a node whose name matches a wildcard pattern:

```bash
python quantize.py ... --autotune default \
  --autotune-node-filter '*/Gemm*' '*/MatMul*' \
  --disable-mha-qdq
```

The heads of PTv3's blocks are named after their modules — `/enc/enc2/block1/attn/qkv/Gemm`,
`/enc/enc2/block1/mlp/fc1/Gemm` — so `*/Gemm*` and `*/MatMul*` keep exactly the
regions that contain a matmul. Pass `--disable-mha-qdq` alongside it; the
filter admits the attention regions, and that flag is what keeps the
softmax-adjacent matmuls in FP16 at calibration time.

Do not expect the search to beat the default placement where that placement
already wins. On the detection head, whose plain `--disable-mha-qdq` INT8 runs
1.28× FP16, a `quick` search composed a placement the guard measured at 1.012×
and discarded. It had quantized 1 of the 34 matmul inputs the default placement
quantizes: each region is scored alone against a graph holding no other Q/DQ,
and an INT8 matmul only pays once its neighbours are INT8 too. Treat autotune
on this model as a check on a placement, not a way to discover one
([`report.md`](report.md) section 8, item 7).

The tuned placement is still chosen at one frame's shapes, while the deployed
engine serves a range of voxel counts. Benchmark the result across the
calibration frames with `benchmark.py` before shipping it.

## 3. Deploy

Autoware builds the TensorRT engines from the ONNX files on first launch. Point
the node at a model directory holding the quantized graphs under the names the
node expects, and keep the `ml_package_ptv3_*.param.yaml` files alongside them:

```bash
ros2 launch autoware_ptv3 ptv3.launch.xml model_path:=/path/to/quantized/ptv3
```

Serialized engines are not portable across TensorRT versions or GPU
architectures, so build them on the target.

## Accuracy

`pipeline.py --accuracy-sweep` measures how far the quantized pipeline drifts
from the FP16 one end to end. Drift is not a verdict: agreement stays high when
both models are wrong in the same way, which is how the intensity-normalization
defect ([`validation_plan.md`](validation_plan.md) section 10) went unnoticed.
`evaluate_labeled.py` scores each pipeline against ground truth instead, with
Autoware-ML's own decode, NMS, ground-truth filters and metric suites, in three
restartable steps:

```bash
AML=$HOME/Desktop/Engineering/Repos/autoware-ml
# 1. Preprocess the labeled split once (corrected intensity, per-frame point width).
python evaluate_labeled.py prepare \
  --split-info /mnt/qnapdata/t4dataset/info/segdet3d/t4dataset_j6gen2_segdet3d_infos_val.pkl \
  --dataset-root /mnt/qnapdata/t4dataset --autoware-ml-root $AML \
  --output-dir data/ptv3_labeled_val_cache
# 2. One run per graph set; the encoder feeds both heads on one CUDA stream.
python evaluate_labeled.py infer --cache-dir data/ptv3_labeled_val_cache \
  --model-dir $HOME/autoware_data/ml_models/ptv3 --output-dir data/ptv3_labeled_eval/fp16 \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so --max-voxels 256000
python evaluate_labeled.py infer --cache-dir data/ptv3_labeled_val_cache \
  --model-dir data/ptv3_quantized_no_mha --output-dir data/ptv3_labeled_eval/int8_no_mha \
  --trt-plugins $HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so --max-voxels 256000
# 3. Metric suites, paired deltas and scene-bootstrap intervals.
python evaluate_labeled.py score --cache-dir data/ptv3_labeled_val_cache --autoware-ml-root $AML \
  --runs fp16=data/ptv3_labeled_eval/fp16 int8_no_mha=data/ptv3_labeled_eval/int8_no_mha \
  --reference fp16 --output data/ptv3_labeled_eval/score.json
```

Two things to know before reading the numbers. The labeled pool stores 7 floats
per point and is about 2.7x denser than the `db_*` calibration pool, so the
TensorRT profiles come from the labeled frames themselves. `--max-voxels 256000`
matches the deployed node's encoder profile (`voxels_num` in `ptv3.param.yaml`):
the Autoware spconv plugin sizes its index-pair buffer for that many voxels and
aborts the process on denser frames, which the node itself avoids by dropping
voxels over the limit. Frames within a scene are near-duplicates, so every
interval resamples scenes, not frames; the effective sample size is the scene
count (14 on val).

The T4dataset databases with official splits label one task each:
`db_j6gen2_semaseg_v1` carries lidarseg labels and no boxes
(`info/lidarseg/t4dataset_j6gen2_lidarseg_infos_val.pkl`), the `db_j6gen2_v*`
detection databases carry boxes and no point labels
(`info/detection3d/t4dataset_j6gen2_infos_val.pkl`). Prepare one cache per
database; `prepare` records which tasks the split labels (`label_tasks` in the
manifest) and `score` follows it, so a detection database is never scored as if
every point were unlabeled. `--exclude-calibration-manifest` drops frames from
scenes that supplied calibration batches, and `--frame-stride` thins the
near-duplicate frames within a scene:

```bash
python evaluate_labeled.py prepare \
  --split-info /mnt/qnapdata/t4dataset/info/detection3d/t4dataset_j6gen2_infos_val.pkl \
  --dataset-root /mnt/qnapdata/t4dataset --autoware-ml-root $AML \
  --output-dir data/ptv3_eval_det_val --frame-stride 5 \
  --exclude-calibration-manifest data/ptv3_calibration_v2/manifest.json
```

These databases sit at the calibration pool's density (84k–169k voxels per
frame), so no frame hits the plugin limit, and their val splits hold 36
(lidarseg) and 98 (detection) scenes against the 12 usable ones of the
`segdet3d` subset. Section 12 of [`validation_plan.md`](validation_plan.md) is
the layer-sensitivity sweep run on them.

## TensorRT benchmark comparison

`benchmark.py` builds matched TensorRT engines from the FP16 and quantized ONNX
graphs, replays the same preprocessed `.npz` frames, and writes a JSON report.
The timed region is device-only: CUDA events are recorded around TensorRT's
`execute_async_v3` on the inference stream. Host loading and input transfers are
outside the reported GPU latency. Warm-up iterations are discarded.

For the encoder quantization shown above:

```bash
python benchmark.py \
  --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_quantized_int8 \
  --calibration-dir data/ptv3_calibration \
  --models encoder \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --max-frames 64 \
  --warmup 10 \
  --iterations 100 \
  --output-dir data/ptv3_benchmark_int8
```

The report contains min/mean/p50/p90/p99/max GPU milliseconds, GPU frames per
second, engine/device memory usage, quantized speedup, and output tensor
differences. Runtime GPU memory is sampled before execution, after warm-up, and
after timed iterations; the TensorRT engine footprint is reported separately.
CuPy's cached blocks are released before each variant's first sample so the
baseline and candidate memory numbers stay comparable.

`max_relative` is computed only over elements whose baseline value is nonzero,
and `relative_elements` / `zero_baseline_elements` report that coverage. PTv3
head outputs are sparse, so dividing by a near-zero floor would turn every
exact zero into a huge outlier that hides real drift; `max_relative` is `null`
when a tensor's baseline is entirely zero.

Use a separate labeled validation/test split for accuracy metrics; calibration
batches measure runtime and numerical drift only. Add `--reuse-engines` to
benchmark existing engines without rebuilding them.

## Full-pipeline benchmark

`benchmark.py` times each graph on its own, and it replays head inputs that were
captured from the **FP16** encoder — so its head numbers describe head-only
drift. Deployment runs the quantized encoder into the quantized head, where the
two error sources compound. `pipeline.py` chains them: it runs both engines on
one CUDA stream and hands the encoder's device-resident `point_feat_*` outputs
straight to the head, with no host round trip.

```bash
python pipeline.py \
  --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_quantized_no_mha \
  --calibration-dir data/ptv3_calibration \
  --pipeline seg3d \
  --trt-plugins "$HOME/autoware_data/plugins/libautoware_tensorrt_plugins.so" \
  --max-frames 64 --warmup 10 --iterations 100 \
  --accuracy-sweep --stage-attribution \
  --output-dir data/ptv3_pipeline_seg3d
```

`--pipeline` selects the head: `det3d` or `seg3d`. Latency is reported split
per stage as well as end to end, so it is visible which of the two a change
moved. Both stages are bound before the timed region, so the CUDA events cover
only the two `execute_async_v3` launches.

- `--accuracy-sweep` compares both variants on every replay frame and reports
  the spread, rather than only the last timed frame.
- `--stage-attribution` additionally sweeps the two mixed pipelines — FP16
  encoder with INT8 head, and INT8 encoder with FP16 head — against the same
  FP16 reference. Quantizing both at once cannot say which stage spent the
  accuracy budget; this splits it.
- `--profile-iterations` works as it does in `benchmark.py`, profiling both
  stages in a separate chained pass.

The detection head's per-query outputs (`center`, `dim`, `rot`, `vel`, …) are
indexed by object query, and each variant picks its own query set from the
heatmap. The report flags those tensors `query_indexed` and adds a
`proposal_agreement` top-K overlap on `dense_heatmap`, which is the only
detection output indexed by BEV cell and therefore comparable between variants.

Measured results for both pipelines are in [`report.md`](report.md) section 9.

## Swapping the sparse-convolution backend

The `autoware` domain ops are only names: whichever plugin library is loaded
provides `GetIndicePairsImplicitGemm`, `ImplicitGemm`, `Argsort` and
`SegmentCSR`. Every script here takes the library through `--trt-plugins`, so a
different sparse-convolution implementation is a different path, with nothing
re-exported. [rulebook](https://github.com/tier4/spconv-replacement)'s
`librulebook_trt_plugins.so` is one such drop-in: it registers the same four
plugin names (its own CUTLASS implicit GEMM for the two sparse-conv ops, and the
vendored Autoware `Argsort`/`SegmentCSR`), so the encoder and segmentation head
bind to it as-is.

Two rules when comparing backends:

- **One plugin library per process.** Both libraries register the same plugin
  names, and TensorRT's registry keeps whichever registered first, so never pass
  both to one run. `dump_outputs.py` writes one variant's per-frame outputs so
  that two libraries can be compared across processes with `compare_dumps.py`.
- **Calibrate the plugin at the precision it implements.** Model Optimizer
  calibrates the exported FP32 graph on the TensorRT EP without the FP16 flag.
  The Autoware plugin has fp32 kernels; rulebook has fp16/bf16/fp8 only, so its
  calibration engine fails with `could not find any supported formats consistent
  with input/output data types` (and ONNX Runtime's CPU fallback then reports a
  misleading `Argsort` error). Pass `--trt-plugins-precision ImplicitGemm:fp16`
  and Model Optimizer casts that op's float inputs to fp16 and its output back
  before calibration — which is also the precision the deployed FP16 engine runs
  it at.

```bash
RB=/path/to/spconv-replacement/build-trt/librulebook_trt_plugins.so
python quantize.py --calibration-dir data/ptv3_calibration_v2 --models encoder \
  --trt-plugins "$RB" --trt-plugins-precision ImplicitGemm:fp16 --disable-mha-qdq \
  --output-dir data/ptv3_rulebook/quantized_rulebook_no_mha
python benchmark.py --baseline-dir "$HOME/autoware_data/ml_models/ptv3" \
  --quantized-dir data/ptv3_rulebook/quantized_rulebook_no_mha \
  --calibration-dir data/ptv3_calibration_v2 --models encoder --trt-plugins "$RB" \
  --max-frames 64 --warmup 10 --iterations 100 --output-dir data/ptv3_rulebook/bench_rulebook_no_mha
```

`RULEBOOK_KERNELS=1` in the environment makes the rulebook plugin print the
kernel each convolution node runs on. Its library links the TensorRT and CUDA
runtimes it was built against through an RPATH, so only the Autoware plugin
needs the `LD_LIBRARY_PATH` recipe above.

Measured results with both backends are in [`report.md`](report.md) section 10.
