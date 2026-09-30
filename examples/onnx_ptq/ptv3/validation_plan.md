# PTv3 INT8 — systematic verification plan

Closes section 8 item 8 of [`report.md`](report.md): *"Validate task accuracy on a
labeled split."* Everything measured so far is in-sample, N=64, and scored against
an FP16 reference rather than ground truth. This plan replaces that with a
protocol whose verdict can be signed off.

---

## 0. What the current evidence can and cannot support

| Claim in `report.md` | Status | Why |
| --- | --- | --- |
| `--disable-mha-qdq` is always right on this model | **Solid.** Mechanism identified (Softmax round trip in the fused kernel), reproduces in a second graph, effect size ≫ noise | Keep |
| `encoder+det3d` INT8 is ~14.6% faster, −22% device memory | **Probably right, unproven.** One engine build per arm, arms measured sequentially, thermal state uncontrolled, baseline spread 0.2–2.7% is the only noise estimate | Section 5 |
| Segmentation changes 22.8% of point labels; detection moves 20% of proposals | **Real drift, unknown cost.** Measured on the 64 calibration frames themselves, against FP16, before decode/NMS | Sections 2–4 |
| "Do not ship either pipeline in INT8" | **Not yet supportable.** Agreement-vs-FP16 is not mIoU/mAP; a 22.8% label change concentrated in `vegetation`/`manmade` is a different decision from one in `pedestrian` | Sections 2–4 |

Three defects drive the whole plan:

1. **In-sample.** Replay frames *are* the calibration frames. Quantization error is
   measured exactly where calibration minimized it.
2. **Proxy metrics.** Agreement against FP16 says the two engines compute different
   things. It cannot say which is closer to the world, and it cannot see the
   post-processing that decides what Autoware actually publishes — the det3d head
   outputs are pre-decode, pre-NMS, pre-score-threshold.
3. **No noise model.** One calibration draw, one engine build, one measurement
   session, N=64, no confidence intervals.

---

## 1. Blocking substrate fixes

None of the measurement below is trustworthy until these land. All three are
small.

### 1.1 `LOAD_DIM = 5` corrupts every labeled frame

[`ptv3_preprocess.py:56`](ptv3_preprocess.py:56) hard-codes 5 floats per point and
[`load_t4_frame`](ptv3_preprocess.py:204) reshapes on it. That is correct for the
`db_*` folders the current calibration set was drawn from, but **the labeled pool
stores 7** (`num_pts_feats: 7` in the info dicts; a verified file is 5,016,802
floats — divisible by 7, not by 5). Autoware-ML resolves this per frame:

```python
# autoware_ml/transforms/point_cloud/sweeps.py:82
load_dim = int(input_dict.get("num_pts_feats", self.load_dim))
```

Reshaping a 7-feature file as 5 does not fail — it silently interleaves fields into
garbage coordinates. Fix: take `num_pts_feats` from the info entry, keep
`use_dim=[0,1,2,3]`.

### 1.2 The calibration set has no provenance

[`prepare_calibration.py:67`](prepare_calibration.py:67) globs `db_*` only. The
official splits live in `semseg_batch1_fixed_v1/` and `semseg_batch3_fixed_v1/`,
so the current 64 frames are from a **disjoint, unlabeled pool** — and nothing on
disk records which frames they were. Fix: select from the split info pickles, and
write `manifest.json` next to the batches recording, per frame, the source
`lidar_path`, `token`, `scene_token`, `split`, `num_pts_feats`, point count, voxel
count and a content hash. Every result below keys off that manifest.

The upside of the accident: there is no existing calibration/val leakage to undo.

### 1.3 Do not cache head inputs for evaluation

[`prepare_calibration.py:177`](prepare_calibration.py:177) records `point_feat_*`
from the **FP16** encoder. Those cached features are correct for calibrating a head
in isolation and wrong as evaluation input — they bake the baseline encoder into
the candidate pipeline. [`pipeline.py`](pipeline.py) already chains device-to-device
and must stay the only path used for accuracy. This is also what makes scale
affordable: a seg3d head batch is 35 MB/frame on disk, an encoder batch 7.9 MB, so
chaining live turns a 12 GB cache into 2.2 GB for the whole val split.

---

## 2. Data design

### Available, verified

| Split | Frames | Scenes | GT boxes | Lidarseg |
| --- | ---: | ---: | ---: | ---: |
| train | 1,258 | 64 | 71,325 | all |
| val | 278 | 14 | 12,146 | all |
| test | 140 | 7 | 11,382 | all |
| **labeled total** | **1,676** | **85** | **94,853** | all |
| unlabeled `db_*` | ~10⁵ sweeps | 27 dataset dirs | — | — |

Every labeled frame carries both tasks: `pts_semantic_mask_path` (15 classes,
`ignore_index=-1`) and `instances` (7 classes). Splits are **scene-disjoint**,
which is the property the statistics in section 4 depend on.

### Two tiers

**Tier A — task accuracy, on labeled frames.** This produces the verdict. val (278)
for development, test (140) as a single confirmatory run.

**Tier B — drift and tail risk, on unlabeled frames.** Agreement/L2/NaN metrics need
no labels, so run them at N ≈ 2,000–5,000 across the `db_*` pool. Purpose is not the
verdict, it is the things N=64 structurally cannot see: rare catastrophic frames,
NaN incidence, behaviour at extreme voxel counts, and whether the val split's drift
is representative. A 1-in-500 failure mode is invisible at N=64 and disqualifying in
deployment.

### Calibration set, rebuilt

Draw **only from train scenes**, round-robin across scenes as today, and record the
manifest. Build three sizes (64 / 256 / 512 frames) and two disjoint draws at 256,
for the robustness factorial in section 3.5.

---

## 3. Accuracy protocol

### 3.1 Arms

Six engine configurations per pipeline, all built from the same ONNX exports:

| Arm | Encoder | Head | Answers |
| --- | --- | --- | --- |
| `fp32_ref` | ONNX Runtime FP32 | ORT FP32 | Export-vs-framework sanity; upper bound |
| `fp16` | TRT FP16 | TRT FP16 | **The deployed baseline** |
| `int8` | TRT INT8 | TRT INT8 | The candidate |
| `int8_enc` | TRT INT8 | TRT FP16 | Stage attribution |
| `int8_head` | TRT FP16 | TRT INT8 | Stage attribution |
| `int8_head_recal` | TRT FP16 | TRT INT8, percentile/entropy calib | Tests report item 5 |

`--disable-mha-qdq` is on everywhere; section 6 settled that. `fp32_ref` matters
because it separates *quantization* error from *export/TensorRT* error — if FP16
already costs mAP against the PyTorch model, the INT8 budget is smaller than it
looks.

### 3.2 Metrics — reuse Autoware-ML, do not reimplement

The same principle `ptv3_preprocess.py` already follows for transforms. Everything
needed exists:

- `autoware_ml.metrics.segmentation3d.suite.Segmentation3DMetricSuite` — IoU,
  accuracy, precision/recall/F1, 15 classes, `ignore_index=-1`
- `autoware_ml.metrics.detection3d.suite.Detection3DMetricSuite` — mAP, NDS,
  heading AP, TP errors (mATE/mASE/mAOE/mAVE)
- `autoware_ml.models.detection3d.task_modules.bbox_coders.TransFusionBBoxCoder.decode`
  and `heads/transfusion.py:_apply_circle_nms` — **the post-processing the ONNX
  graph does not contain**
- Range bands already configured: 0–50 m / 50–90 m / 90–121 m / 0–121 m

Two correctness details the harness must get right:

- **Segmentation is scored on original points, not voxels.** The val pipeline copies
  `segment → origin_segment`, `coord → origin_coord` before `GridSample` and keeps
  `inverse`. Predictions must be scattered back through `inverse` to full resolution
  before scoring, exactly as `val_transforms` does. Scoring on voxel centres would
  quietly change the metric.
- **Detection must run the real decode path**, including the per-class
  `score_threshold` `[0.015, 0.010, 0.010, 0.020, 0.030, 0.040, 0.020]` and circle
  NMS. This is where the +8.1 logit bias either does or does not matter.

### 3.3 The score-calibration question — the single most informative experiment

`report.md` found the det3d heatmap error is ~94% a uniform **+8.109** logit offset,
and inferred that ranking survives but calibration does not. That inference is
directly testable, and the answer changes the recommendation:

1. **mAP with production thresholds unchanged.** A uniform positive logit shift
   pushes low-confidence proposals over fixed thresholds → expect a precision
   collapse, mAP down, false positives up.
2. **mAP with thresholds re-tuned on val, evaluated on test.** If mAP recovers to
   near-FP16, the "failure" is a recoverable deployment-config issue, not a model
   defect — and the whole item-0 recommendation softens.
3. **Score-threshold sweep** for both arms: precision/recall curves per class. Also
   report a reliability diagram — if the shift is uniform in logit space it is a
   monotone map on scores, and AP (threshold-free, ranking-only) should barely move
   while any fixed operating point does.

If (2) recovers mAP, the cheap fix ordering in report item 5 is confirmed with a
number rather than a mechanism argument.

### 3.4 Stratification

Aggregate numbers hid the problem once already. Report every delta broken down by:

- **class** — per-class IoU and AP, with GT counts alongside (bicycle,
  traffic_cone, barrier are rare; per-class AP on 14 scenes is noisy and must be
  labelled as such)
- **range band** — the three configured bands. Voxel density falls off with range,
  so quantization error should not be uniform in range
- **scene** — 14 val scenes; a delta driven by one scene is a different finding
- **voxel count** — the report already observed drift varies with it
- **VRU vs. rest** — pedestrian/bicycle degradation is the safety-relevant cut and
  should never be averaged into a fleet mIoU

### 3.5 Calibration robustness factorial

The entire INT8 result currently rests on one draw of 64 frames from an unlabeled
pool. Before concluding anything about INT8 *as a method*, separate it from that
draw. Grid, on val, det3d pipeline only (the tractable one):

| Factor | Levels |
| --- | --- |
| Calibration size | 64 / 256 / 512 |
| Calibration draw | two disjoint draws at 256 |
| Calibration algorithm | max / entropy / percentile 99.9 / percentile 99.99 |

That is 6 calibration runs × 4 algorithms = 24 quantizations, each evaluated on 278
frames. If ΔmAP spread across draws at fixed size is comparable to the FP16→INT8
gap, the current single-draw conclusion is not a conclusion. If percentile/entropy
closes the logit bias, that is report item 5 resolved.

### 3.6 Statistics

- **Pair everything.** Same frames through every arm. Paired deltas remove
  scene-composition variance, which dominates absolute mIoU/mAP.
- **Cluster bootstrap over scenes, not frames.** Frames within a scene are heavily
  correlated (20-frame stride, same location, same traffic). The effective sample
  size is **14 scenes on val, 7 on test** — this is the binding constraint and must
  be stated in the report. 10,000 resamples of scenes with replacement → 95% CI on
  each Δ.
- **Report the noise floor separately.** TensorRT is not bit-deterministic here
  (`report.md` measured 0.05 pt drift re-running the *same* engines; the
  sparse-conv plugin almost certainly uses atomics). Run the full accuracy sweep
  **twice per engine** and **rebuild each engine 3×**. Any Δ smaller than the
  build-to-build spread is not a finding.
- **Optional CI tightening on the delta.** The FP16→INT8 delta is a property of
  quantization, not of model fit, so it can also be estimated on the 64 train
  scenes (1,258 frames) — 6× the scene count. Absolute mAP/mIoU there is optimistic
  and must not be quoted; only the delta, clearly labelled. Use this to check
  whether the val delta CI is honest, not to replace it.
- **Test split is spent once.** All tuning, threshold selection and metric choices
  are frozen on val. One confirmatory test run at the end. If the test run is
  re-run after seeing it, the report must say so.

---

## 4. Performance protocol

The accuracy work is the critical path, but the latency numbers currently carry a
single build and a single session, so fix the protocol while re-measuring.

### 4.1 Environment lockdown

Current state, verified: RTX 6000 Ada, persistence **on**, SM clock pinned
**2100 MHz** (max 3105), 300 W limit, 59 °C idle, compute mode **Default**. The
lifetime `SW Power Capping` counter is non-zero, so the pin is not self-enforcing —
2100 MHz is a ceiling, and a power-capped GPU sits below it.

Before each session:

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 2100,2100
sudo nvidia-smi -lmc 2500,2500          # memory clocks too; Q/DQ work is bandwidth-bound
sudo nvidia-smi -c EXCLUSIVE_PROCESS     # fail fast instead of sharing silently
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # must be empty
sudo cpupower frequency-set -g performance                      # host launch latency
```

Pin the benchmark process to fixed cores (`taskset -c 0-7`), and **thermally soak**
before timing — 10 warm-up iterations is ~0.1 s of GPU work, nowhere near steady
state. Soak for 60 s of the same workload, then measure.

### 4.2 In-run telemetry and a rejection rule

Sample `clocks.sm`, `clocks.mem`, `power.draw`, `temperature.gpu` and
`clocks_event_reasons.*` at 10 Hz for the duration of every timed region, store the
trace in the report JSON, and **invalidate any run whose SM clock deviated from
2100 MHz or that logged a throttle reason**. Without this, a power-capped arm is
indistinguishable from a slow arm.

### 4.3 Separate build variance from precision effect

TensorRT tactic selection varies between builds of identical input. So:

- **3–5 independent builds per arm**, identical builder config, no `--reuse-engines`
- Report per-build medians; the arm difference must exceed the build spread
- **Interleave arms in short blocks** (A/B/A/B/A/B, ~2 s each) instead of all-A then
  all-B. This cancels thermal and clock drift, which is exactly what the observed
  0.2% (det3d) / 2.7% (seg3d) baseline spread looks like
- Randomize block order across sessions; run ≥ 2 sessions on different days

### 4.4 Reporting

Median and 95% bootstrap CI over (build × block × iteration), not mean over 100
consecutive iterations. Report p50/p90/p99 as today, plus the clock trace summary.
A speedup claim is only made when the CI lower bound exceeds 1.0.

---

## 5. Pre-registered acceptance criteria

Write these down and get them signed off **before** the test run. Placeholders —
the actual tolerances are the Autoware owners' call, not ours:

| Gate | Proposed criterion |
| --- | --- |
| Segmentation | ΔmIoU ≥ −1.0 pt (0–50 m band), 95% CI upper bound inside the gate |
| Segmentation, VRU | Δ IoU ≥ −2.0 pt for `pedestrian`, `bicycle` |
| Detection | ΔmAP ≥ −1.0 pt and ΔNDS ≥ −1.0 pt at 0–121 m |
| Detection, VRU | ΔAP ≥ −2.0 pt for `pedestrian`, `bicycle` |
| Detection, calibration | Production thresholds either unchanged or re-tuned *and* re-validated on test |
| Tail risk | No frame in Tier B with catastrophic divergence; NaN incidence ≤ FP16 baseline |
| Performance | ≥ 1.10× median end-to-end on `encoder+det3d`, CI lower bound > 1.0 |
| Memory | No increase in TensorRT device memory at pipeline level |

Note the FP16 baseline itself emits NaN on 5 of 64 frames (report section 7). That
needs a root cause before it becomes the reference in a sign-off — a baseline that
produces NaN is not a baseline.

---

## 6. Phasing and cost

| Phase | Work | GPU time | Wall clock |
| --- | --- | ---: | ---: |
| 0 | Substrate fixes (§1) + manifest + eval harness (decode/NMS/metric wiring) + smoke on 32 val frames | minutes | 1–2 days |
| 1 | Tier A accuracy, val, 6 arms × 3 builds × 2 sweeps | ~1 h | 1 day |
| 2 | Calibration factorial (§3.5), 24 quantizations on val | ~6 h | 1–2 days |
| 3 | Tier B drift, 2,000–5,000 unlabeled frames, 3 arms | ~2 h | 1 day (preprocessing-bound) |
| 4 | Performance re-measurement under §4, 2 sessions | ~4 h | 1 day |
| 5 | Confirmatory test-split run, locked protocol, once | ~20 min | 0.5 day |

GPU time is trivial throughout — at ~10 ms/frame, 278 frames × 6 arms × 3 builds ×
2 sweeps is about 100 s of actual inference. **Preprocessing and I/O dominate**:
20 MB/frame raw, plus the Autoware-ML transform chain on CPU. Cache preprocessed
encoder inputs (7.9 MB/frame → 2.2 GB for val, ~16 GB for Tier B at 2,000 frames;
460 GB free). Never cache head inputs (§1.3).

Deliverables: `validation.json` per run keyed to the manifest, one aggregation
script, and a new `report.md` section that states absolute mAP/NDS/mIoU for FP32,
FP16 and INT8 with paired CIs — replacing every agreement-vs-FP16 number currently
doing duty as an accuracy claim.

---

## 7. What this changes about the current recommendation

Report item 0 says "do not ship either pipeline in INT8 — the blocker is accuracy."
That may well survive. But three of its supports are testable and could move:

- 22.8% label change could be concentrated in classes nobody brakes for.
- The det3d heatmap's +8.1 bias may cost almost no mAP once decode, NMS and
  thresholds run — or may be removable outright by percentile calibration.
- Both numbers are in-sample on a single 64-frame draw from a pool that is not even
  the labeled distribution.

The plan is designed so that whichever way those land, the answer is defensible.

---

## 8. Execution order (verified 2026-09-14)

Sections 1–7 are the design. This is the order to actually run it, cheapest
signal first, with what was re-verified against the tree today.

### Verified today

- §1.1 still open: `LOAD_DIM = 5` is still hard-coded
  ([`ptv3_preprocess.py:56`](ptv3_preprocess.py:56), used at
  [`:204`](ptv3_preprocess.py:204)). Blocking for anything labeled.
- §1.2 still open: [`prepare_calibration.py:67`](prepare_calibration.py:67) still
  globs `db_*` only; no manifest is written. `select_frames` is deterministic
  round-robin with `--frame-stride`, and there is **no seed or offset argument**,
  so a held-out draw needs either a new `--frame-offset` or a `--datasets`
  holdout.
- **The scoring stack runs in the ModelOpt venv — no container needed.** Neither
  `autoware_ml/metrics/`, `models/detection3d/task_modules/` nor
  `models/common/layers/` references `mmdet3d`/`mmcv`/`mmengine`, and every
  `__init__.py` on the path is empty. Cost of entry was two `--no-deps` installs
  (`torchmetrics`, `lightning_utilities`, both now present in `.venv`); with
  `PYTHONPATH=~/Desktop/Engineering/Repos/autoware-ml`, both metric suites and
  `TransFusionBBoxCoder` import and instantiate.
- **Detection decode is a 1:1 wire-up.** `TransFusionBBoxCoder.decode(heatmap,
  rot, dim, center, height, vel, filter_predictions)` takes exactly the names
  `ptv3_det3d_head.onnx` emits (`heatmap, center, height, dim, rot, vel`), and
  per-class `score_threshold` is a field on the coder applied inside `decode`
  when `filter_predictions=True`. Circle NMS is the only piece still behind
  `heads/transfusion.py`'s heavy import chain.
- Substrate present: all five split pickles under
  `/mnt/qnapdata/t4dataset/info/segdet3d/`, autoware-ml metrics checkout, 457 GB
  free, GPU persistence on and SM pinned at 2100 MHz.

### Step 1 — out-of-sample drift, before any new metric code

The one defect that needs no harness at all is §0.1, in-sample replay. Re-run the
**existing** agreement pipeline on a held-out, scene-disjoint draw of unlabeled
`db_*` frames (Tier B, small N). Only change needed is frame selection.

- Drift materially worse than the in-sample 22.8% / 20% → calibration is overfit
  to its 64 frames, which is actionable on its own.
- Drift unchanged → in-sample bias is eliminated as an explanation and the open
  question is purely *proxy metric*, which is what Step 2 answers.

Either way this is hours, not days, and it sequences the rest.

### Step 2 — the verdict run, labeled val

§1.1 fix → manifest → harness (decode + `inverse` scatter + suites) → **three
arms only**: `fp16`, `int8`, `int8` with attention excluded. 278 val frames,
paired, cluster bootstrap over scenes. This is what converts every
agreement-vs-FP16 number in `report.md` into mIoU/mAP. Hold the six-arm grid of
§3.1 back until these three disagree in an interesting way.

### Step 3 — only if Step 2 lands marginal

§3.3 threshold re-tuning (the +8.109 logit bias), §3.5 calibration factorial, §4
performance re-measurement, then the single confirmatory test run.

### The constraint that governs all of it

**Broader data means more scenes, not more frames.** val is 278 frames but only
**14 scenes**, and frames within a scene are near-duplicates at stride 20 — the
effective N for any CI is 14, and 7 on test. Sampling more frames from the same
scenes tightens nothing. This is why §3.6's optional train-split delta estimate
(64 scenes, delta only, absolute numbers unquotable) is the only cheap route to
real statistical breadth, and why Tier B breadth must be drawn across `db_*`
dataset directories rather than deeper within a few.

---

## 9. Step 1 result — out-of-sample drift (run 2026-09-14)

**Answer: the drift is not an in-sample artifact.** Moving off the calibration
frames changes nothing measurable; moving to a different collection does.

### What was run

The calibration draw was first *recovered*, since no manifest existed:
`--datasets db_j6gen2_v1 --num-frames 64 --frame-stride 20`, i.e. sweep 0 of
each of the first 64 of that folder's 272 scenes. Confirmed by re-preprocessing
frames 0 and 63 and matching `grid_coord` against the stored `.npz` exactly. The
README's documented command was right and §1.2's "no recorded provenance" is now
closed for this set.

Three draws, 64 frames each, each frame from a distinct scene:

| draw | selection | scenes | mean points | relation to calibration |
| --- | --- | ---: | ---: | --- |
| `calib` | `db_j6gen2_v1`, scenes 0–63 | 64 | 87,308 | in-sample |
| `near` | `db_j6gen2_v1`, `--scene-offset 64` | 64 | 87,699 | scene-disjoint, same collection |
| `cross` | `db_j6gen2_v2` | 64 | 111,450 | different collection, **+28% denser** |

Disjointness verified: 0/64 frame overlap and 0/64 scene overlap against the
recovered calibration list. Quantized models are unchanged — still calibrated on
`calib` — so the only thing varying is the evaluation frames.

Every arm was built twice into independent output roots
(`data/ptv3_holdout_eval{,_b}`), because TensorRT tactic selection varies between
builds. Six sweeps per build: 3 draws x {`det3d`, `seg3d`}, each with
`--stage-attribution`.

### Findings

1. **The reported numbers reproduce.** Fresh engines on `calib` give seg3d
   agreement 0.7705 (report: 0.770), det3d top-500 0.7937 (0.793), top-100
   0.8030 (0.803), heatmap mean bias 8.099 (8.109).
2. **Build variance is negligible for accuracy**: |A−B| <= 0.0013 on every metric.
   This is the opposite of the latency picture in §4.3 — rebuilds matter there,
   not here.
3. **`near` is within noise on every metric.** Label agreement −0.0087, 95% CI
   [−0.0266, +0.0097]; top-500 overlap −0.0091, CI [−0.0275, +0.0098]. So the
   22.8% label change is a genuine property of the quantized pipeline, not an
   artifact of scoring on the calibration frames. Out-of-sample it is 23.8%.
4. **`cross` degrades for real**: label agreement −0.0284, CI [−0.0496, −0.0073];
   top-500 overlap −0.0495, CI [−0.0686, −0.0299]; probs relative L2 +0.0430.
   Confounded with the +28% density difference — content and density cannot be
   separated by this draw.
5. **Top-100 proposal overlap is flat everywhere** (0.8030 / 0.8067 / 0.8034,
   both CIs spanning zero) while top-500 falls on `cross`. The highest-confidence
   proposals are stable and the degradation sits in the tail — which is where
   fixed score thresholds operate, so §3.3 gets more important, not less.
6. **The +8.1 logit bias is systematic**: 8.099 / 8.001 / 7.426. It survives
   scene change and collection change, so it is a property of the quantized head
   rather than of those 64 frames.

### What this does and does not close

Closes §0 defect 1 (in-sample) for the encoder+head pipelines, and supplies the
first noise model (§0 defect 3) for the agreement metrics. Defect 2 is untouched:
these are still agreement-against-FP16 numbers measured before decode and NMS.
**Step 1 shows the drift is real; it still says nothing about what the drift
costs in mIoU or mAP.** Section 2's Tier A remains the verdict run.

One methodological upside: each draw is 64 frames from 64 distinct scenes, so the
effective sample size is 64 scenes — larger than labeled val's 14. The tightest
CIs available on *drift* will come from unlabeled draws like these; labeled data
buys task metrics, not statistical power.

### Tooling added

- `prepare_calibration.py` gained `--scene-offset` / `--frame-offset` and now
  writes `manifest.json` (path, scene, sha1, selection parameters) per batch
  directory, so §1.2 cannot recur.
- `pipeline.py` retains per-frame metric values next to each summary; a mean
  alone cannot support an interval.
- `compare_draws.py` tabulates draws against a reference with an unpaired
  bootstrap and the build-variance floor. Reproduce with:

```bash
python compare_draws.py --root data/ptv3_holdout_eval \
  --root-b data/ptv3_holdout_eval_b --reference calib --draws near cross
```

---

## 10. Correction — the inputs were wrong (2026-09-14)

Wiring up Tier A immediately invalidated everything above it. Scoring the FP16
baseline against ground truth gave **mIoU 0.028, accuracy 0.070** — chance level
for 15 classes, with the head calling 62% of voxels `noise` regardless of what
was there.

### Cause

`autoware_ml.transforms.point_cloud.formatting.PreparePointCloudInput` builds
`strength` as `intensity / 255.0`. [`ptv3_preprocess.py`](ptv3_preprocess.py)
skipped that transform and passed raw 0–255 intensity, so every point carried a
feature ~255x outside the trained range. The stored batches show it directly:
`feat` column 3 in `data/ptv3_calibration/encoder/frame_*.npz` spans [0, 255].

Fixing the one line, same frames and same graphs: **accuracy 0.070 → 0.778,
mIoU 0.028 → 0.354** (10 labeled val frames).

### Blast radius

`quantize.py` reads those batches through `FrameCalibrationReader`, so the INT8
scales themselves were fit to out-of-distribution activations. Every accuracy
number in `report.md` and in §9 above was measured between two models both fed
inputs they were never trained for. Latency and memory results survive —
they depend on shapes and voxel counts, which intensity does not affect.

**Why it survived this long:** every metric to date was INT8-vs-FP16 *agreement*,
and agreement stays high when both models are wrong in the same way. This is
§0 defect 2 causing a real failure, not a hypothetical one.

### Re-run on corrected inputs

Batches regenerated (frame selection byte-identical to the recovered original),
re-quantized with the same `--disable-mha-qdq` flags, Step 1 repeated:

| metric, `calib` draw | wrong inputs | corrected |
| --- | ---: | ---: |
| seg3d label agreement | 0.7705 | **0.6155** |
| seg3d probs relative L2 | 0.5572 | 0.7337 |
| det3d top-500 proposal overlap | 0.7937 | **0.2862** |
| det3d top-100 proposal overlap | 0.8030 | 0.3652 |
| det3d heatmap relative L2 | 0.9887 | **0.2448** |
| det3d heatmap mean bias | **+8.099** | **−0.861** |

Two conclusions, opposite in direction:

1. **The +8.109 uniform logit bias was an artifact.** It is gone (−0.86), and
   heatmap relative L2 collapsed from 0.99 to 0.24. Report item 5 and the whole
   "INT8 scores are no longer calibrated" mechanism rested on it, as did the
   score-threshold experiment in §3.3, which is now far less motivated.
2. **Agreement got worse, not better.** Segmentation changes 38.5% of point
   labels (was 22.8%) and top-500 proposal overlap fell to 0.29. The earlier
   high overlap is explained by the artifact: a large constant offset preserves
   top-K ranking, so overlap looked healthy while the outputs were meaningless.
   With a real heatmap, the smaller but unstructured INT8 error reshuffles
   ranking much more.

**§9's structural finding survives.** `near` is within noise of `calib` on every
metric again, so out-of-sample bias is still not detectable; the magnitudes
changed, the conclusion did not. `cross` now scores *better* than `calib` on
several metrics, reversing its earlier direction.

### Second distribution gap found

The labeled pool is **2.7x denser** than the calibration pool: 695k vs 261k raw
points per frame, 228k vs 92k voxels. So the calibration set is not
representative of the evaluation distribution, and TensorRT engines for Tier A
must take their optimization profiles from labeled frames. This makes §1.2's
"draw calibration from train scenes" a correctness requirement rather than a
tidiness one.

### Blocked path, for whoever runs Tier A

ONNX Runtime's TensorRT EP **cannot build the quantized graphs** — it rejects
`*_bias_dq` nodes (`input has type Int32 but must have type FP8, FP4, Int4, or
Int8`) and then hits contradictory optimization-profile bounds. `pipeline.py`'s
direct TensorRT path builds the same models without complaint. Tier A must go
through engine building, not an ORT session. The FP16 arm runs fine under ORT,
which is how the numbers above were produced.

### Still open

Task metrics for the INT8 arm. The FP16 baseline is now measurable
(mIoU 0.354 / accuracy 0.778 on 10 frames — too few frames and scenes to quote
as a baseline, since absent classes drag mIoU down). Nothing here yet says what
INT8 costs in mIoU or mAP; it says the previous answer to that question was
measured on broken inputs.

---

## 11. Tier A result — task accuracy on labelled val (2026-09-16)

Run with `evaluate_labeled.py` (see README, *Accuracy*) on the `j6gen2 segdet3d` **val** split: 179 of 278 frames in 12 of 14 scenes — the frames with at most 256,000 encoder voxels, the top of the deployed `voxels_num` profile. The other 99 frames overflow the spconv plugin's static index-pair buffer (2 × 256k) and abort the process; the deployed node drops voxels over that limit instead. TensorRT 10.16.1.11 on the NVIDIA RTX 6000 Ada Generation; FP16 encoder is byte-identical in weights and graph to the bench package. Paired deltas, 95% percentile intervals from a cluster bootstrap over scenes (2000 replicates for segmentation, 200 for detection); the effective sample size is 12 scenes.

| arm | mIoU | Δ mIoU [95% CI] | point acc | mAP | Δ mAP [95% CI] | mAPH | detections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 (deployed package) | 0.535 | — | 0.850 | 0.465 | — | 0.423 | 9,267 |
| INT8 all, v1 calibration (bench arm) | 0.010 | -0.525 [-0.584, -0.440] | 0.061 | 0.000 | -0.465 [-0.524, -0.375] | 0.000 | 7 |
| INT8 no-MHA, v1 calibration (bench arm) | 0.031 | -0.504 [-0.561, -0.420] | 0.402 | 0.000 | -0.465 [-0.524, -0.375] | 0.000 | 0 |
| INT8 all, re-calibrated | 0.241 | -0.295 [-0.360, -0.211] | 0.539 | 0.075 | -0.390 [-0.447, -0.313] | 0.045 | 46,278 |
| INT8 no-MHA, re-calibrated | 0.242 | -0.294 [-0.358, -0.211] | 0.539 | 0.075 | -0.390 [-0.447, -0.312] | 0.046 | 46,371 |

Per-class IoU (segmentation, classes with ground truth in the split):

| class | FP16 | INT8 all v1 | INT8 no-MHA v1 | INT8 all v2 | INT8 no-MHA v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| car | 0.946 | 0.000 | 0.000 | 0.403 | 0.411 |
| truck | 0.960 | 0.000 | 0.000 | 0.254 | 0.245 |
| bus | 0.817 | 0.000 | 0.000 | 0.054 | 0.057 |
| two-wheeler | 0.651 | 0.000 | 0.000 | 0.321 | 0.320 |
| pedestrian | 0.881 | 0.000 | 0.000 | 0.710 | 0.710 |
| traffic cone | 0.307 | 0.000 | 0.000 | 0.048 | 0.049 |
| barrier | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| debris | 0.053 | 0.000 | 0.000 | 0.045 | 0.047 |
| drivable | 0.913 | 0.000 | 0.000 | 0.301 | 0.306 |
| sidewalk/flat | 0.522 | 0.000 | 0.000 | 0.221 | 0.222 |
| vegetation | 0.899 | 0.118 | 0.402 | 0.761 | 0.760 |
| other | 0.000 | 0.013 | 0.000 | 0.000 | 0.000 |
| noise | 0.009 | 0.000 | 0.000 | 0.011 | 0.011 |

Per-class AP (detection, mean over 0.5/1/2/4 m centre distance; GT boxes after the val-pipeline filters):

| class | GT | FP16 | INT8 all v1 | INT8 no-MHA v1 | INT8 all v2 | INT8 no-MHA v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| car | 1796 | 0.813 | 0.000 | 0.000 | 0.079 | 0.082 |
| truck | 809 | 0.670 | 0.000 | 0.000 | 0.113 | 0.113 |
| bus | 35 | 0.220 | 0.000 | 0.000 | 0.000 | 0.000 |
| bicycle | 27 | 0.753 | 0.000 | 0.000 | 0.052 | 0.050 |
| pedestrian | 563 | 0.783 | 0.000 | 0.000 | 0.279 | 0.280 |
| traffic_cone | 779 | 0.017 | 0.000 | 0.000 | 0.000 | 0.000 |
| barrier | 979 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### What it settles

1. **The two graph sets timed on sensing-bench (series `int8-3arm-20260915`) are not
   usable models.** Calibrated on 0–255 intensity and fed the [0, 1] the node
   produces, they predict one segmentation class for nearly every point and put no
   detection query above threshold. The latency numbers on that page are correct for
   graphs that must not be deployed; Q/DQ placement is unchanged by re-calibration, so
   the speed is expected to carry over, but it has not been re-measured.
2. **Re-calibration is necessary and nowhere near sufficient.** With corrected
   batches the same placements recover to mIoU 0.24 and mAP 0.075 against 0.535 /
   0.465 — more than half the mIoU and 84% of the mAP gone, every interval far from
   zero. INT8 produces five times as many boxes above threshold as FP16 at a fifth of
   the precision. Section 0's "do not ship" now rests on task metrics, not agreement.
3. **`--disable-mha-qdq` costs nothing in accuracy.** The two re-calibrated arms
   agree to the third decimal on every metric, as `report.md` section 6 predicted; the
   flag remains a pure latency decision.
4. **Stage attribution and the calibration factorial (§3.5) are now the actionable
   next steps**, in that order: the drop is large enough that a single stage or a
   single calibration choice may dominate it. The calibration set was drawn from the
   sparser `db_*` pool (§10, second gap); redrawing it from train scenes at the labelled
   density is the first thing to try.

Caveats that travel with the numbers: 12 scenes is the sample size; dense frames
(>256k voxels, 36% of val) are excluded rather than truncated as the node would;
barrier and traffic-cone AP are near zero for FP16 itself at the training thresholds,
so those two classes carry no signal on quantization; detection is decoded with the
training config's thresholds, whereas the node adds its own 0.1 / 0.01 confidence
floors. Raw outputs and per-frame predictions are under `data/ptv3_labeled_eval/`, the
preprocessed split under `data/ptv3_labeled_val_cache/`, and the rendered comparison on
the sensing-bench page (artifact `9454ce88`).

### Stage attribution (same 179 frames, re-calibrated no-MHA graphs, run 2026-09-16)

`evaluate_labeled.py infer --stage-model-dir` swaps one stage's graph; scored in
`data/ptv3_labeled_eval/score_stage_attribution.json`.

| pipeline | mIoU | Δ mIoU [95% CI] | mAP | Δ mAP [95% CI] | boxes above threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 everywhere | 0.535 | — | 0.465 | — | 9,267 |
| INT8 encoder + FP16 heads | 0.244 | −0.291 [−0.355, −0.208] | 0.172 | −0.293 [−0.385, −0.216] | 6,103 |
| FP16 encoder + INT8 heads | 0.534 | −0.001 [−0.005, +0.001] | 0.242 | −0.223 [−0.251, −0.155] | 48,022 |
| INT8 everywhere | 0.242 | −0.294 [−0.358, −0.211] | 0.075 | −0.390 [−0.445, −0.296] | 46,371 |

- **The segmentation head is INT8-safe**: with an FP16 encoder it reproduces FP16 mIoU
  to the third decimal. The entire segmentation loss is the encoder.
- **Detection loses in both stages, independently.** The INT8 detection head alone costs
  0.22 mAP and emits five times as many boxes above threshold — its heatmap/class logits
  are the source of the false-positive flood — while the INT8 encoder alone costs 0.29 mAP
  through lost recall (fewer boxes, AP car 0.81 → 0.17). The two compound to 0.075.
- Implication for the sweep: fix the encoder's activation ranges first (it is >60% of the
  latency and 100% of the segmentation loss); treat the detection head separately — its
  classification layers are the natural first exclusion candidates.

### Calibration method (same graphs, same 64 corrected frames, `entropy` instead of `max`; run 2026-09-16)

`data/ptv3_quantized_no_mha_v2_entropy/`, scored in `data/ptv3_labeled_eval/score_entropy.json`.
Q/DQ placement is identical to the `max` graphs (158 pairs in the encoder), only the scales differ.

| arm | mIoU | Δ mIoU [95% CI] | acc | mAP | Δ mAP [95% CI] | boxes above threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 0.535 | — | 0.850 | 0.465 | — | 9,267 |
| INT8 no-MHA, `max` | 0.242 | −0.294 [−0.358, −0.211] | 0.539 | 0.075 | −0.390 [−0.445, −0.296] | 46,371 |
| INT8 no-MHA, `entropy` | **0.517** | **−0.018 [−0.035, −0.000]** | 0.842 | 0.245 | −0.221 [−0.257, −0.144] | 11,724 |

`entropy` recovers essentially all of the segmentation loss (car 0.41 → 0.92, truck 0.24 →
0.91, drivable 0.31 → 0.90 IoU) and ends the false-positive flood; the 0.22 mAP that remains
is the same figure the FP16-encoder + INT8-head pipeline showed above, i.e. it sits in the
detection head. Every previous INT8 number in this plan and in `report.md` was measured
with `max` ranges, which the heavy-tailed PTv3 activations defeat. Latency is unaffected by
the scale constants, so the bench series for this graph set is still owed.

### Stage attribution under entropy calibration (run 2026-09-16, `score_entropy_attribution.json`)

| pipeline | mIoU | Δ mIoU [95% CI] | mAP | Δ mAP [95% CI] | boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 everywhere | 0.535 | — | 0.465 | — | 9,267 |
| **INT8 encoder (entropy) + FP16 heads** | 0.516 | −0.019 [−0.036, −0.002] | **0.450** | **−0.015 [−0.030, −0.008]** | 10,901 |
| FP16 encoder + INT8 heads (entropy) | 0.536 | +0.001 [−0.002, +0.002] | 0.263 | −0.202 [−0.227, −0.133] | 10,311 |
| INT8 everywhere (entropy) | 0.517 | −0.018 [−0.035, −0.000] | 0.245 | −0.221 [−0.257, −0.144] | 11,724 |

With entropy ranges the encoder costs 1.9 pt mIoU and 1.5 pt mAP on its own — the first
INT8 configuration in this project that is close to a deployable budget. The segmentation
head is exactly FP16-equivalent in INT8. The detection head is the whole remaining
problem: 0.20 mAP by itself, and it is not the box flood any more (10.3k boxes vs 9.3k), so
its class logits are *ranking* wrongly rather than firing everywhere. Per-class AP under an
INT8 head: car 0.81 → 0.52, truck 0.67 → 0.28, bicycle 0.75 → 0.34, pedestrian 0.78 → 0.54.
Exclusion sets inside the head (classification path only; whole `bbox_head`) are the next
measurement; the candidate that has to reach the bench first is the INT8 encoder with FP16
heads, whose latency is not yet known.

### Detection-head exclusions (entropy encoder + seg head throughout; run 2026-09-16)

`score_det_exclusions.json`. Q/DQ pairs are for the detection head alone (96 unexcluded).

| detection head | Q/DQ | mIoU | mAP | Δ mAP [95% CI] | boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | — | 0.535 | 0.465 | — | 9,267 |
| INT8, no exclusions | 96 | 0.517 | 0.245 | −0.221 [−0.257, −0.144] | 11,724 |
| INT8, classification path excluded | 83 | 0.517 | 0.239 | −0.226 [−0.263, −0.147] | 11,183 |
| INT8, whole `bbox_head` excluded (BEV neck stays INT8) | 30 | 0.517 | **0.443** | **−0.023 [−0.041, −0.012]** | 10,591 |

**The classification path is not the culprit.** Excluding the heatmap convs, the per-class
heatmap branch and the class encoding changes nothing (0.239 vs 0.245, well inside the
interval) — so the earlier "score calibration is destroyed" reading, already weakened when
the +8.1 logit bias turned out to be an artifact of the intensity defect, does not survive
here either. Taking the whole TransFusion `bbox_head` out of INT8 recovers the mAP almost
entirely (car 0.48 → 0.75, truck 0.25 → 0.66, bicycle 0.30 → 0.75), which places the damage
in the decoder attention and/or the regression convolutions, not the classifier.

**Best configuration measured so far** — INT8 encoder (entropy, `--disable-mha-qdq`), INT8
segmentation head, INT8 detection head with `bbox_head` in FP16:
**mIoU 0.517 (−1.8 pt), mAP 0.443 (−2.3 pt)**, both intervals excluding zero but an order of
magnitude better than anything previous. Against the §5 placeholder gates (≥ −1.0 pt on
both) it is still short, and its latency is unknown: the head is a large share of pipeline
time, so excluding most of it likely gives back much of the INT8 win. Bisecting `bbox_head`
into decoder-attention and prediction-convolution halves is the next measurement.

### Bisecting `bbox_head` (run 2026-09-16, `score_det_bisect.json`)

Entropy encoder and segmentation head throughout; only the detection head's exclusions vary.
Segmentation is unchanged at mIoU 0.516–0.517 in every row.

| detection head, INT8 except | Q/DQ | mAP | Δ mAP [95% CI] | mAP recovered |
| --- | ---: | ---: | ---: | ---: |
| — (all INT8) | 96 | 0.245 | −0.221 [−0.257, −0.144] | — |
| classification path | 83 | 0.239 | −0.226 [−0.263, −0.147] | 0.000 |
| decoder attention (`decoder.0`) | 61 | 0.309 | −0.157 [−0.184, −0.120] | +0.064 |
| prediction convs + `shared_conv` | 65 | 0.361 | −0.104 [−0.129, −0.058] | +0.116 |
| whole `bbox_head` | 30 | 0.443 | −0.023 [−0.041, −0.012] | +0.198 |

**The loss is distributed, not localized.** The two halves recover 0.064 and 0.116 separately
and 0.198 together — roughly additive, with the *regression* path the larger contributor, not
the attention. This rules out the hypothesis that quantizing the attention probabilities is
the whole story: the decoder's Softmax outputs do feed `QuantizeLinear` directly (ModelOpt's
`--disable-mha-qdq` pattern matcher does not recognise the TransFusion decoder, so the flag is
a silent no-op on this graph), and that is worth 0.064 mAP — real, but a third of the problem.

Two consequences. First, there is no cheap subset: keeping detection accuracy costs the whole
`bbox_head`, leaving only the BEV neck (13 linear ops) in INT8. Second, the per-class pattern
fits box regression rather than classification — excluding only the classifier changes nothing,
while excluding the regression convs lifts truck 0.25 → 0.36 and bicycle 0.30 → 0.51 — so the
INT8 boxes are landing outside the 0.5–4 m centre-distance match radii rather than being
mislabelled.

**Candidate for the bench:** INT8 entropy encoder (`--disable-mha-qdq`) + INT8 segmentation
head + detection head with `^/bbox_head/` excluded → **mIoU 0.517 (−1.8 pt), mAP 0.443
(−2.3 pt)**. Its latency is unmeasured and materially lower than the all-INT8 arm's −19.2%,
since the detection head is a large share of pipeline time and now runs almost entirely FP16.

---

## 12. Layer sensitivity on the proper T4dataset splits (2026-09-16)

### Why the data changed

The 12-scene `semseg_batch{1,3}_fixed_v1` val subset gave ±0.017 mIoU intervals — wide
enough that no per-stage effect could be ranked — and its frames are not what the
`db_*` databases look like (3x denser, 7 floats per point, 36% of frames over the
plugin's 256k-voxel limit). The proper databases under `/mnt/qnapdata/t4dataset/`
have official splits and match the calibration pool's density:

| database | labels | split used | frames / scenes in the cache | voxels per frame |
| --- | --- | --- | --- | --- |
| `db_j6gen2_semaseg_v1` | lidarseg only | `info/lidarseg/…_infos_val.pkl`, every 2nd frame | 516 / 36 (all val scenes) | 84k–160k |
| `db_j6gen2_v1…v9` | 3D boxes only (car, truck, bus, bicycle, pedestrian) | `info/detection3d/t4dataset_j6gen2_infos_val.pkl`, every 5th frame | 479 / 98 | 84k–169k |

Neither carries the other task's labels, so each task is scored on its own cache;
`prepare` records `label_tasks` in the manifest and `score --tasks auto` follows it.
The one detection-val scene that also supplied `ptv3_calibration_v2` batches is dropped
(`prepare --exclude-calibration-manifest`, 19 frames). No frame is skipped for density.
The deployed checkpoint was trained on the denser `semseg_batch` data, so FP16 accuracy
here (mIoU 0.734, mAP see below) is a property of the model on this data, not of
quantization; only the paired deltas are the object of study. Caches:
`data/ptv3_eval_lidarseg_val/`, `data/ptv3_eval_det_val/`; arms and score files under
`data/ptv3_sens_eval/{seg,det}/`; quantized variants under `data/ptv3_sens/`.

### Design

All variants: ModelOpt INT8, `--calibration-method entropy`, `--disable-mha-qdq`, the
64 corrected calibration frames, re-quantized per variant with `--nodes-to-exclude`
(entropy ranges are per tensor, so every kept tensor carries the same scale in every
variant — only placement differs). Encoder variants run with FP16 heads so the metric
isolates the encoder; detection-head variants run on the INT8-entropy encoder and
segmentation head. Three encoder designs over the six stages (`embedding/stem`, `enc0`…`enc4`):
quantize one stage only, leave one stage in FP16, and the first/last combinations the
question asked for (stem+enc0, stem+enc0+enc1, stem+enc0+enc4, enc3+enc4), plus a
variant that leaves the four `down/proj` Gemms in FP16 so the stage outputs handed to
the heads are not INT8-rounded (`no_out_q`). FP16 head engines are shared across encoder
variants (byte-identical ONNX), removing engine-build variance from the comparison.

### Segmentation: one Q/DQ pair is the whole loss

`score_batch2_vs_fp16.json` (deltas vs FP16, scene bootstrap, 36 scenes):

| encoder variant | Q/DQ pairs | mIoU | Δ mIoU [95% CI] |
| --- | ---: | ---: | ---: |
| FP16 | 0 | 0.7336 | — |
| INT8, all pairs | 158 | 0.7002 | −0.0334 [−0.0406, −0.0261] |
| only `embedding/stem` INT8 | **1** | 0.7006 | **−0.0330 [−0.0404, −0.0257]** |
| only enc0 / enc1 / enc2 / enc3 / enc4 INT8 | 29–32 | 0.7334–0.7341 | −0.0002 … +0.0005, every CI spans 0 |
| all but `embedding/stem` (`--nodes-to-exclude '^/embedding/'`) | 157 | **0.7334** | **−0.0002 [−0.0009, +0.0007]** |
| all but enc0 / enc1 / enc2 / enc3 / enc4 | 126–129 | 0.6995–0.7008 | −0.0328 … −0.0341 |
| stem + enc0 FP16 / stem + enc0 + enc1 FP16 / stem + enc0 + enc4 FP16 | 128 / 96 / 96 | 0.7336 / 0.7335 / 0.7339 | −0.0000 / −0.0001 / +0.0003 |
| enc3 + enc4 FP16 | 94 | 0.7004 | −0.0332 [−0.0405, −0.0259] |
| `down/proj` FP16 (stage outputs un-rounded) | 150 | 0.7015 | −0.0322 [−0.0393, −0.0253] |

The pattern is binary: every variant that keeps the quantizer on
`/embedding/stem/stem.0/Gemm_output_0` (the stem linear's output, feeding its
BatchNorm) loses 3.3 pt; every variant without it is within ±0.001 of FP16. Paired
against the all-INT8 encoder (`score_batch1_vs_int8enc.json`), removing that pair
recovers +0.0332 [+0.0259, +0.0406]; removing any other stage recovers −0.0008 … +0.0006.
Per class, the INT8 encoder's losses (debris 0.223→0.127, sidewalk 0.818→0.757, cone
0.570→0.513, noise 0.141→0.099) all return to FP16 within 0.001 when the pair is removed.

**Mechanism.** The stem is a 4→32 Gemm on `(x, y, z, intensity)`. Its output mixes
metre-scale coordinate terms (±123 m × |w| ≈ 0.2–0.3) with unit-scale intensity terms, so
the per-tensor INT8 range is ±48.4 with a step of 0.381. The BatchNorm that follows divides
each channel by its own running std, 0.21–14.8 across the 32 channels; for the four
intensity-dominated channels one INT8 step is 0.6–1.8 std of the trained signal, i.e. the
network downstream sees intensity as noise. ModelOpt never quantizes the stem Gemm itself
(K = 4), so the pair exists only because BatchNormalization is a quantizable op type: it
buys no INT8 kernel, and removing it changes no engine layer. This is the "first layer"
of the classic PTQ recipe, but narrowed to one tensor: leaving whole early stages in FP16
would have thrown away ~30 useful Q/DQ pairs per stage for the same gain.

Consequences: the §3.5 calibration factorial has nothing left to recover for
segmentation; the correct recipe is `--nodes-to-exclude '^/embedding/'` on the encoder
(157 pairs kept). The `int8_ent_all` arm confirms the INT8 segmentation head adds
nothing on top (mIoU 0.7002 vs 0.7002).

### Detection: the encoder's loss is the same pair; the head's loss is in `bbox_head`

`score_batch1_vs_fp16.json` on the detection cache (479 frames, 98 scenes, FP16 mAP 0.5758
over car/truck/bus/bicycle/pedestrian). Encoder variants with FP16 heads:

| encoder variant | Q/DQ pairs | mAP | Δ mAP [95% CI] | boxes above threshold |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 0 | 0.5758 | — | 45,620 |
| INT8, all pairs | 158 | 0.5499 | −0.0259 [−0.0318, −0.0223] | 53,079 |
| all but `embedding/stem` | 157 | **0.5757** | **−0.0000 [−0.0012, +0.0011]** | 45,461 |
| stem + enc0 FP16 | 128 | 0.5759 | +0.0001 [−0.0010, +0.0012] | 45,472 |
| all but enc0 / enc1 / enc2 / enc3 / enc4 | 126–129 | 0.5485–0.5504 | −0.0254 … −0.0273 | ~53,100 |
| enc3 + enc4 FP16 | 94 | 0.5499 | −0.0259 [−0.0309, −0.0230] | 53,425 |
| `down/proj` FP16 | 150 | 0.5499 | −0.0259 [−0.0309, −0.0228] | 53,214 |

Same binary pattern: the stem-output quantizer costs 2.6 pt mAP and 16% extra boxes above
threshold (the corrupted intensity channels leak into the BEV features as false positives);
without it the encoder is FP16-equivalent on detection as well. Per class, car 0.856→0.885,
truck 0.680→0.705, bus 0.806→0.846, bicycle 0.787→0.838, pedestrian 0.721→0.755 — every
class returns to within 0.005 of FP16.

Detection-head variants on the INT8-entropy encoder (stem quantizer still present, so the
−0.026 above is included in every row) and INT8 segmentation head:

| detection head | Q/DQ pairs | mAP | Δ mAP [95% CI] | car | truck | bicycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8, all pairs | 96 | 0.3276 | −0.2482 [−0.2581, −0.2401] | 0.536 | 0.346 | 0.406 |
| classification path FP16 | 83 | 0.3195 | −0.2563 [−0.2657, −0.2463] | 0.534 | 0.327 | 0.384 |
| the four attention matmuls (QKᵀ, AV) FP16 | 88 | 0.3659 | −0.2099 [−0.2152, −0.2042] | 0.550 | 0.457 | 0.496 |
| whole TransFusion decoder FP16 | 61 | 0.3697 | −0.2061 [−0.2110, −0.2007] | 0.554 | 0.461 | 0.501 |
| regression convs (center/height/dim/rot/vel) FP16 | 80 | 0.4649 | −0.1109 [−0.1307, −0.0956] | 0.798 | 0.452 | 0.569 |
| shared conv + prediction heads FP16 | 65 | 0.4745 | −0.1013 [−0.1198, −0.0864] | 0.806 | 0.484 | 0.588 |
| `bbox_head` FP16 except the dense classification path | 42 | **0.5410** | **−0.0348 [−0.0446, −0.0304]** | 0.832 | 0.673 | 0.772 |
| whole `bbox_head` FP16 (BEV neck INT8) | 30 | 0.5396 | −0.0362 [−0.0467, −0.0313] | 0.832 | 0.672 | 0.768 |

- **Attention.** The decoder's whole contribution (+0.042 recovered) is its four attention
  matmuls (+0.038): `--disable-mha-qdq` does not recognise the TransFusion decoder, so the
  Softmax probabilities and their inputs are quantized. Everything else in the decoder
  (projections, FFN, positional encodings) is INT8-safe.
- **Regression.** The ten regression convolutions are the largest single item (+0.137
  recovered): INT8 boxes land outside the 0.5–4 m match radii (truck 0.35→0.45, bicycle
  0.41→0.57 with only those convs in FP16).
- **The dense classification path is INT8-safe.** `shared_conv`, `heatmap_head`,
  `class_encoding` and the heatmap prediction branch can stay INT8: the 42-pair head scores
  the same as the 30-pair one (0.5410 vs 0.5396) and keeps the three dense convolutions that
  carry `bbox_head`'s compute in INT8. Neither the query-selection glue nor the classifier
  moves the metric.
- What remains with `bbox_head` mostly FP16 is −0.035, of which −0.026 is the encoder's stem
  quantizer; the head's own residual is ≈ −0.010 (BEV neck + dense classification in INT8).

### Candidate pipelines (scored 2026-09-18; `score_cand_vs_fp16.json`, `score_batch2_vs_fp16.json`)

Full pipelines built from the findings — stem quantizer removed from the encoder
(`--nodes-to-exclude '^/embedding/'`), segmentation head fully INT8, detection head at
three exclusion levels. Q/DQ pairs are encoder · segmentation head · detection head.

| pipeline | Q/DQ | mIoU (lidarseg val) | Δ mIoU [95% CI] | mAP (detection val) | Δ mAP [95% CI] | boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 everywhere | 0 · 0 · 0 | 0.7336 | — | 0.5758 | — | 45,620 |
| INT8 everywhere (starting point) | 158 · 58 · 96 | 0.7002 | −0.0334 [−0.0404, −0.0264] | 0.3276 | −0.2482 [−0.2581, −0.2401] | 56,309 |
| stem quantizer removed, rest INT8 | 157 · 58 · 96 | 0.7333 | −0.0003 [−0.0009, +0.0004] | 0.3438 | −0.2319 [−0.2383, −0.2216] | 48,970 |
| … + regression convs FP16 | 157 · 58 · 80 | 0.7333 | −0.0003 | 0.4934 | −0.0824 [−0.0981, −0.0676] | 49,383 |
| **… + `bbox_head` FP16 except dense classification** | **157 · 58 · 42** | **0.7333** | **−0.0003 [−0.0008, +0.0005]** | **0.5684** | **−0.0074 [−0.0120, −0.0039]** | 45,166 |
| … + whole `bbox_head` FP16 | 157 · 58 · 30 | 0.7333 | −0.0003 [−0.0008, +0.0005] | 0.5687 | −0.0071 [−0.0115, −0.0032] | 44,935 |

The detection-only confirmation of the stem finding also landed: quantizing *only* the stem
pair costs 0.5758 → 0.5502 (−0.0256 [−0.0312, −0.0220]), the same as the whole INT8 encoder,
while enc0…enc4 quantized one at a time are 0.5756–0.5759 (every CI spans 0).

**Recommendation.** Encoder `--nodes-to-exclude '^/embedding/'` (157 pairs), segmentation
head as exported (58 pairs), detection head
`--nodes-to-exclude '^/bbox_head/(?!shared_conv/|shared_norm/|shared_act/|heatmap_head/|class_encoding/|prediction_heads\.0/heatmap/)'`
(42 pairs; keeps the BEV neck and the three dense `bbox_head` convolutions in INT8):
**mIoU −0.03 pt (CI spans 0), mAP −0.7 pt** against the §5 placeholder gate of −1.0 pt on
both. The 30-pair alternative (`'^/bbox_head/'`) is equivalent within the interval and 12
pairs cheaper to reason about; the bench decides between them. Per class the recommended
pipeline sits within 0.02 AP of FP16 on every class (car 0.865 vs 0.885, truck 0.702 vs
0.706, bus 0.832 vs 0.842, bicycle 0.828 vs 0.841, pedestrian 0.753 vs 0.756) and produces
FP16's box count (45.2k vs 45.6k).

Still open: latency of these graphs on sensing-bench (encoder unchanged except one pair on a
GEMM that was never INT8; the detection head gives back the INT8 kernels of its 200-query
decoder and prediction convolutions), and whether the residual −0.7 pt mAP — the BEV neck
and dense classification in INT8 — is worth a further look once the bench numbers exist.
