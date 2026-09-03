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

The source models are copied to a temporary directory before quantization:
Model Optimizer runs shape inference through `onnx.shape_inference.infer_shapes_path`,
which rewrites the model it is handed in place, and the deployed artifacts under
`--model-dir` should not be modified.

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

Quantization here is calibration-only; no accuracy evaluation is included. PTv3
detection and segmentation quality should be validated on a T4dataset split
before the quantized models replace the FP16 ones, and per-node exclusions added
if a specific stage proves sensitive.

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
