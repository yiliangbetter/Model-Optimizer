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
