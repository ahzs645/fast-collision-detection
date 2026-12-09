# Dynamic workloads and GPU contact response — 9 December 2026

The improved browser backend passed its fixed sampled-recall policy on **all twelve original-size upstream workloads**, including the 32K meshes. The same release passed **26 CPU tests, 30 GPU detector checks, all twelve reduced-size trajectories, and four GPU simulation checks**. A separate cloth example now consumes contacts and renders shared position buffers without normal-frame position or contact readback.

**These new measurements ran in Chromium with SwiftShader, a software adapter.** They establish WGSL execution, measured sampled accuracy, and a working integration path. They do not establish physical-GPU speed. The [initial Apple Metal run](PHASE1.md) tested an earlier implementation and must not be attributed to this improved release.

[Try the cloth example](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/simulation/) · [Run a paired benchmark](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/) · [Backend API](../BACKENDS.md) · [Machine-readable summary](phase2/summary.json)

## Provenance and execution

- Tested implementation: [`27bb7fa`](https://github.com/ahzs645/fast-collision-detection/commit/27bb7faf03f611cf58beb06149c2f0906a02e5ae). Later documentation commits do not change these measurements.
- [Detector, quick-workload, and simulation CI run](https://github.com/ahzs645/fast-collision-detection/actions/runs/48273772356).
- [Twelve original-size trajectory jobs](https://github.com/ahzs645/fast-collision-detection/actions/runs/48273772577).
- Environment: Headless Chromium 151.0.7922.34 on Linux; adapter vendor `google`, architecture `swiftshader`, fallback adapter `true`.
- Detector modes use independent temporal histories and process every intermediate frame. The original-size matrix executed **385 trajectory steps per mode**, scoring **84 frame positions per mode**.
- Original schedules use 25 or 30 steps. Only **fast flick** additionally ran through step 64 (65 positions including step 0). At the upstream 1/300-second step, that extension reaches about 0.213 simulated seconds; this is not long-duration stability coverage.
- The [manifest](phase2/manifest.json) gives SHA-256 hashes of preserved files. Raw measured JSON is copied without modification from the CI artifacts; `summary.json` aggregates it.

## What changed in the detector

The first browser backend remains available as `mode: 'baseline'`. The default `quality` mode increases each rotating hash reservoir from 8 to 32 slots, retains discovered near-miss candidates up to twice the contact radius, performs two bounded best-first propagation rounds, and exchanges reverse proposals. Contact emission still requires the actual radius, and each query emits at most four contacts. Retaining candidates at twice the radius does not create a complete search over that larger region.

These changes improve observed recall while adding work. The hash and reverse-proposal stores remain bounded and lossy. GPU scheduling may change retained candidates. This is approximate discrete proximity detection; the evidence does not establish completeness or equivalence to the native Metal/CUDA implementation.

## Original-size recall

Each percentage is the **worst evaluated-frame, tie-aware nearest-four recall** for the recorded query sample. Frames without reference contacts are excluded from recall minima. VT means vertex–triangle, EE means edge–edge. The quality candidate had to reach at least 90% for each contact kind on every contact-bearing evaluated frame; both modes also had to pass validity and output-capacity checks.

| Scene | Vertices | Baseline VT | Quality VT | Baseline EE | Quality EE |
|---|---:|---:|---:|---:|---:|
| 8K Two-Layer Shear | 8,192 | 97.34% | 100.00% | 100.00% | 100.00% |
| 8K Folding Impact | 8,192 | 100.00% | 100.00% | 100.00% | 100.00% |
| 8K Single-Layer Fold | 8,100 | 94.60% | 100.00% | 98.60% | 100.00% |
| 8K Rotated Crossing | 8,192 | 99.80% | 100.00% | 100.00% | 100.00% |
| 32K Two-Layer Shear | 32,768 | 91.02% | 100.00% | 88.68% | 100.00% |
| 32K Single-Layer Fold | 32,400 | 55.76% | 90.72% | 84.52% | 99.22% |
| 8K Tight Twist | 8,100 | 89.10% | 100.00% | 99.89% | 99.89% |
| 8K Fast Flick | 8,192 | 94.51% | 100.00% | 100.00% | 100.00% |
| Coarse X-Crossing | 1,152 | 96.46% | 100.00% | 100.00% | 100.00% |
| 10K Unstructured Fold | 10,000 | 92.23% | 100.00% | 96.12% | 99.66% |
| 12K Irregular Sleeve | 12,000 | 73.83% | 98.44% | 83.41% | 98.06% |
| Coarse-on-Fine Contact | 8,884 | 95.32% | 99.77% | 94.26% | 99.66% |

**The 32K fold remains a meaningful limitation.** At cold step 0, quality mode credited 929 of 1,024 sampled VT nearest-four slots (90.72%), compared with 571 of 1,024 (55.76%) for baseline. The quality run still missed 95 slots. Its critical VT subset—nearest-four contacts closer than half the contact radius—scored 530 of 625 (84.8%); critical recall is reported but is not an acceptance gate. Quality reached 100% VT and EE sampled recall at the later native evaluation steps 15, 20, and 24. Passing the 90% target should not be read as a complete-contact or penetration-free guarantee.

Remaining quality-mode misses are preserved in the report:

- **32K Single-Layer Fold**, step 0, VT: 95 missed reference slot(s) of 1024; tie-aware recall 90.722656%.
- **32K Single-Layer Fold**, step 1, VT: 21 missed reference slot(s) of 1024; tie-aware recall 97.949219%.
- **32K Single-Layer Fold**, step 2, VT: 9 missed reference slot(s) of 1024; tie-aware recall 99.121094%.
- **32K Single-Layer Fold**, step 0, EE: 8 missed reference slot(s) of 1021; tie-aware recall 99.216454%.
- **32K Single-Layer Fold**, step 1, EE: 2 missed reference slot(s) of 1021; tie-aware recall 99.804114%.
- **32K Single-Layer Fold**, step 2, EE: 2 missed reference slot(s) of 1021; tie-aware recall 99.804114%.
- **8K Tight Twist**, step 2, EE: 1 missed reference slot(s) of 895; tie-aware recall 99.888268%.
- **8K Tight Twist**, step 29, EE: 1 missed reference slot(s) of 959; tie-aware recall 99.895725%.
- **10K Unstructured Fold**, step 0, EE: 3 missed reference slot(s) of 876; tie-aware recall 99.657534%.
- **12K Irregular Sleeve**, step 0, VT: 16 missed reference slot(s) of 1024; tie-aware recall 98.437500%.
- **12K Irregular Sleeve**, step 1, VT: 2 missed reference slot(s) of 1024; tie-aware recall 99.804688%.
- **12K Irregular Sleeve**, step 25, VT: 3 missed reference slot(s) of 1024; tie-aware recall 99.707031%.
- **12K Irregular Sleeve**, step 0, EE: 18 missed reference slot(s) of 928; tie-aware recall 98.060345%.
- **12K Irregular Sleeve**, step 1, EE: 1 missed reference slot(s) of 933; tie-aware recall 99.892819%.
- **12K Irregular Sleeve**, step 2, EE: 2 missed reference slot(s) of 935; tie-aware recall 99.786096%.
- **12K Irregular Sleeve**, step 25, EE: 1 missed reference slot(s) of 986; tie-aware recall 99.898580%.
- **12K Irregular Sleeve**, step 29, EE: 2 missed reference slot(s) of 984; tie-aware recall 99.796748%.
- **Coarse-on-Fine Contact**, step 0, VT: 2 missed reference slot(s) of 854; tie-aware recall 99.765808%.
- **Coarse-on-Fine Contact**, step 0, EE: 2 missed reference slot(s) of 592; tie-aware recall 99.662162%.
- **Coarse-on-Fine Contact**, step 29, EE: 1 missed reference slot(s) of 474; tie-aware recall 99.789030%.

No ineligible contacts were found among the sampled queries. Global checks found no out-of-range IDs, duplicate pairs, invalid EE ownership, or excess outputs per query. No output-capacity overflow, page errors, or uncaptured GPU errors were observed in these runs. Hash reservoirs still saturated; zero output overflow does not imply an exhaustive candidate search.

## Sampling and score interpretation

Each original-size scene uses 256 stratified vertex queries and 256 stratified edge queries. A conservative CPU AABB hierarchy examines all relevant targets for each selected query, using independent binary64 distance functions. The reference does not share the detector's hash, candidate buffers, or search limits. Its eligible-contact lists were checked against exhaustive search on the small fixtures and all twelve workload families at dimension scale 0.07. That exhaustive cross-check uses smaller meshes than the quick benchmark profile (scale 0.25).

| Original-size scene | Vertex sample | Edge sample | Executed steps | Scored steps |
|---|---:|---:|---:|---|
| 8K Two-Layer Shear | 256/8,192 (3.125%) | 256/24,066 (1.064%) | 30 | 0, 1, 2, 15, 20, 25, 29 |
| 8K Folding Impact | 256/8,192 (3.125%) | 256/24,066 (1.064%) | 30 | 0, 1, 2, 18, 22, 26, 29 |
| 8K Single-Layer Fold | 256/8,100 (3.160%) | 256/23,941 (1.069%) | 30 | 0, 1, 2, 15, 20, 25, 29 |
| 8K Rotated Crossing | 256/8,192 (3.125%) | 256/24,066 (1.064%) | 30 | 0, 1, 2, 15, 20, 25, 29 |
| 32K Two-Layer Shear | 256/32,768 (0.781%) | 256/97,282 (0.263%) | 25 | 0, 1, 2, 15, 20, 24 |
| 32K Single-Layer Fold | 256/32,400 (0.790%) | 256/96,481 (0.265%) | 25 | 0, 1, 2, 15, 20, 24 |
| 8K Tight Twist | 256/8,100 (3.160%) | 256/23,941 (1.069%) | 30 | 0, 1, 2, 18, 22, 26, 29 |
| 8K Fast Flick | 256/8,192 (3.125%) | 256/24,066 (1.064%) | 65 | 0, 1, 2, 15, 20, 25, 29, 32, 64 |
| Coarse X-Crossing | 256/1,152 (22.222%) | 256/3,266 (7.838%) | 30 | 0, 1, 2, 15, 20, 25, 29 |
| 10K Unstructured Fold | 256/10,000 (2.560%) | 256/29,601 (0.865%) | 30 | 0, 1, 2, 15, 20, 25, 29 |
| 12K Irregular Sleeve | 256/12,000 (2.133%) | 256/35,760 (0.716%) | 30 | 0, 1, 2, 15, 20, 25, 29 |
| Coarse-on-Fine Contact | 256/8,884 (2.882%) | 256/26,182 (0.978%) | 30 | 0, 1, 2, 15, 20, 25, 29 |

The complete query IDs are in each raw report. Geometry and recall are checked only for those queries; structural checks cover every emitted pair. One fixed sample and a finite set of frames cannot establish whole-mesh accuracy. Repeated observations of the same query across frames are not independent statistical samples.

Tie-aware nearest-four credit permits equivalent-distance alternatives at the fourth-contact boundary. A 100% score does not mean every contact within the radius was emitted. The JSON separately records all-within-radius counts and recall, strict-ID matches, critical-contact scores, contact-bearing query counts, and empty-contact frames. Critical and all-within-radius recall are diagnostics, not additional acceptance gates.

For transparency, pooled credits are shown below, but the per-frame minima above determine the acceptance result:

| Profile / mode | VT credited / reference | VT recall | EE credited / reference | EE recall |
|---|---:|---:|---:|---:|
| Original size / baseline | 65,949 / 68,019 | 96.956733% | 52,576 / 53,285 | 98.669419% |
| Original size / quality | 67,871 / 68,019 | 99.782414% | 53,241 / 53,285 | 99.917425% |
| Quick / reduced / baseline | 42,338 / 42,465 | 99.700930% | 33,134 / 33,163 | 99.912553% |
| Quick / reduced / quality | 42,465 / 42,465 | 100.000000% | 33,163 / 33,163 | 100.000000% |

The browser compares each evaluated frame separately. The native scoreboard uses a three-substep temporal matching window, different arithmetic and aggregation, and a different timing procedure. These percentages are therefore not directly comparable with upstream's advertised benchmark percentages.

## Reduced-size results

The quick profile reduces grid dimensions to approximately one quarter, preserving the physical dimensions, radii, and motion expressions. The actual vertex counts below differ from the original-size names. This density change alters the contact problem; it is a convenient regression suite rather than a replacement for the original-size tests.

| Scene | Vertices | Baseline VT | Quality VT | Baseline EE | Quality EE |
|---|---:|---:|---:|---:|---:|
| 8K Two-Layer Shear | 512 | 99.27% | 100.00% | 100.00% | 100.00% |
| 8K Folding Impact | 512 | 100.00% | 100.00% | 100.00% | 100.00% |
| 8K Single-Layer Fold | 529 | 98.50% | 100.00% | 99.74% | 100.00% |
| 8K Rotated Crossing | 512 | 100.00% | 100.00% | 100.00% | 100.00% |
| 32K Two-Layer Shear | 2,048 | 99.20% | 100.00% | 100.00% | 100.00% |
| 32K Single-Layer Fold | 2,025 | 97.71% | 100.00% | 100.00% | 100.00% |
| 8K Tight Twist | 529 | 97.86% | 100.00% | 99.76% | 100.00% |
| 8K Fast Flick | 512 | 94.02% | 100.00% | 98.96% | 100.00% |
| Coarse X-Crossing | 72 | 89.58% | 100.00% | 92.16% | 100.00% |
| 10K Unstructured Fold | 625 | 99.23% | 100.00% | 100.00% | 100.00% |
| 12K Irregular Sleeve | 750 | 98.62% | 100.00% | 100.00% | 100.00% |
| Coarse-on-Fine Contact | 578 | 98.56% | 100.00% | 98.94% | 100.00% |

All twelve quality runs met the policy. [Complete reduced-size report](phase2/dynamic-quick.json).

## Timing: software execution only

Optional timestamp queries were available and enabled. These medians cover the detector's clear/hash/query compute passes, excluding position upload, reference computation, result readback, rendering, and a solver. Each distribution uses selected evaluation frames, including the first execution. With six or seven samples on the original schedule, p95 is the maximum observed sample, not a reliable tail estimate.

| Original-size scene | Baseline median (ms) | Quality median (ms) | Quality / baseline |
|---|---:|---:|---:|
| 8K Two-Layer Shear | 1,001.71 | 1,989.05 | 1.99× |
| 8K Folding Impact | 797.23 | 1,567.95 | 1.97× |
| 8K Single-Layer Fold | 1,199.37 | 2,151.42 | 1.79× |
| 8K Rotated Crossing | 1,157.80 | 2,300.89 | 1.99× |
| 32K Two-Layer Shear | 7,092.27 | 13,787.89 | 1.94× |
| 32K Single-Layer Fold | 3,949.56 | 7,695.42 | 1.95× |
| 8K Tight Twist | 632.94 | 1,534.67 | 2.42× |
| 8K Fast Flick | 844.31 | 1,630.19 | 1.93× |
| Coarse X-Crossing | 124.42 | 189.38 | 1.52× |
| 10K Unstructured Fold | 862.45 | 1,852.90 | 2.15× |
| 12K Irregular Sleeve | 2,150.28 | 5,021.14 | 2.34× |
| Coarse-on-Fine Contact | 1,783.45 | 3,011.10 | 1.69× |

Quality mode costs more in these measured software runs. Those absolute times and ratios must not be extrapolated to physical GPUs. The JSON also contains submission-plus-readback wall times, after draining earlier unmeasured steps. Timing on physical Apple, Intel, AMD, NVIDIA, and mobile adapters remains necessary before making a real-time performance claim for the larger meshes.

## GPU-resident contact response

![Cloth simulation after 122 GPU simulation substeps in Chromium / SwiftShader](phase2/simulation.png)

The visible scene has **441 cloth vertices**, two fixed corners, a rigid box, and a floor. The full mesh has 453 vertices and 814 triangles. Each displayed frame performs two simulation substeps: Verlet prediction, Jacobi distance constraints, detector dispatch, static-obstacle VT projection, then rendering directly from the GPU position buffer. The captured animation advanced **122 substeps**, approximately 61 displayed frames and 1.017 simulated seconds. No full positions or contacts are read back during normal animation. Explicit validation diagnostics do use readback.

The [four measured simulation checks](phase2/simulation.json) passed:

| Check | Observed result |
|---|---|
| Response enabled versus disabled | A detected contact leaves a particle at y ≈ 0.005 with response off; response on moves it to y ≈ 0.025, matching the target separation. |
| Distance relaxation | A constraint initially 0.8 units long converged to approximately 0.400000006 for a 0.4 rest length. |
| Small-cloth stability | A separate 9×9 cloth remained finite through 120 substeps, with zero fixed-vertex drift, mean relative constraint strain about 0.279%, maximum about 1.936%, and no output overflow. |
| Reset | Positions restored exactly and the step count returned to zero. |

The stability measurements above are for the separate **81-cloth-vertex test**, using 24 constraint iterations. They are not strain measurements of the visible 441-cloth-vertex example, which uses 16 iterations.

This response example handles outward-wound static obstacles using VT contacts. It does not apply EE or self-collision response and does not implement continuous collision detection. Static contacts are filtered after global nearest-four selection, so nearby cloth contacts can displace obstacle candidates. Projection has a finite distance band and can miss fast crossings. The screenshot and checks demonstrate integration and a response effect; they do not establish settled equilibrium or a penetration-free solver. See the [simulation API and limitations](../simulation/README.md).

## Workload fidelity and remaining work

The twelve geometry/motion generators were checked against the pinned upstream C++ generator compiled without CUDA. All triangle indices matched exactly. The largest checked coordinate discrepancy was approximately **5.96×10⁻⁸ metres**, below the predefined 5×10⁻⁷ tolerance. Every vertex was compared at rest, step 0, the native last step, and extrapolated step 64. [Generator report](2026-12-09-upstream-generator-parity.json). This establishes close workload reproduction, not bitwise motion or detector parity.

The next engineering decisions should be based on physical-GPU profiles, larger and varied query samples, longer motion sequences, and penetration measurements for a solver. EE/self response, robust collision handling, device-loss recovery, mobile browser coverage, CFL-based hash reuse, and a conservative BVH-based alternative remain outside this completed experiment.

## Raw reports

- [Detector validation: 30 checks](phase2/validation.json)
- [Quick trajectories: twelve scenes](phase2/dynamic-quick.json)
- [Simulation: four checks and visible animation](phase2/simulation.json)
- [Aggregated summary](phase2/summary.json)
- [Artifact hash manifest](phase2/manifest.json)

Original-size trajectory reports:

- [shear-8k](phase2/dynamic-native-shear-8k.json)
- [impact-8k](phase2/dynamic-native-impact-8k.json)
- [fold-8k](phase2/dynamic-native-fold-8k.json)
- [rotated-8k](phase2/dynamic-native-rotated-8k.json)
- [shear-32k](phase2/dynamic-native-shear-32k.json)
- [fold-32k](phase2/dynamic-native-fold-32k.json)
- [twist-8k](phase2/dynamic-native-twist-8k.json)
- [flick-8k](phase2/dynamic-native-flick-8k-extended.json)
- [coarse-crossing](phase2/dynamic-native-coarse-crossing.json)
- [unstructured-fold](phase2/dynamic-native-unstructured-fold.json)
- [irregular-sleeve](phase2/dynamic-native-irregular-sleeve.json)
- [coarse-on-fine](phase2/dynamic-native-coarse-on-fine.json)

Reproduction commands, scoring boundaries, and URL options are documented in the [benchmark guide](../benchmark/README.md). The original hardware feasibility measurements remain available in the [phase-one report](PHASE1.md).
