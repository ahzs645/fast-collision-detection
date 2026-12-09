# Upstream workload port and scalable reference

`upstream-scenes.js` ports the twelve `makeScenarios()` generators from [`cuda/bench/main.cpp` at 9705664](https://github.com/LuckyIYI/fast-collision-detection/blob/970566411c6a435bb3719e8490dbc93eb35493de/cuda/bench/main.cpp). The corresponding Swift benchmark uses the same suite design. The source commit, path, time step, and numerical distinction travel with each scene in its metadata.

| ID | Original vertices | Original triangles |
|---|---:|---:|
| `shear-8k` | 8,192 | 15,876 |
| `impact-8k` | 8,192 | 15,876 |
| `fold-8k` | 8,100 | 15,842 |
| `rotated-8k` | 8,192 | 15,876 |
| `shear-32k` | 32,768 | 64,516 |
| `fold-32k` | 32,400 | 64,082 |
| `twist-8k` | 8,100 | 15,842 |
| `flick-8k` | 8,192 | 15,876 |
| `coarse-crossing` | 1,152 | 2,116 |
| `unstructured-fold` | 10,000 | 19,602 |
| `irregular-sleeve` | 12,000 | 23,760 |
| `coarse-on-fine` | 8,884 | 17,300 |

## Geometry and time

```js
import { createUpstreamScene, upstreamEvaluationFrames } from './upstream-scenes.js';

const scene = createUpstreamScene('fold-32k'); // scale: 1, original resolution
const frames = upstreamEvaluationFrames(scene); // cold 0,1,2 and native eval steps
const positions = scene.positionsAt(15); // one native substep is 1/300 second
```

`scale` changes grid resolution linearly. For example, `{ scale: 0.25 }` uses approximately one sixteenth of the vertices, while preserving metre dimensions, radii, and motion equations. Minimum grid dimensions are two, with at least three angular samples for the sleeve. A reduced scene is explicitly labelled with `originalResolution: false`; its collision difficulty is not equivalent to the original density.

The returned mesh has Float32 XYZ positions, Uint32 triangle indices, and stable lexicographic undirected edge IDs. Random topology and ID shuffling use the native 64-bit LCG with exact BigInt wraparound, matching all random integer decisions. Motion evaluates the ported expressions with JavaScript binary64 intermediates and writes Float32 output. It is numerically close to the native Float32 implementation but is not bitwise-identical motion.

`upstreamEvaluationFrames(scene, { extended: true })` adds frames 32 and 64. They extrapolate the original formulas beyond the 25/30-step native schedule and are labelled as extensions. A temporal detector should execute every intervening substep before scoring a sampled frame. Starting independently at each evaluation frame would measure a different cold-start workload.

## Native generator verification

```sh
node webgpu/test/verify-upstream-scenes.mjs --output webgpu/results/native-generator-parity.json
```

This optional check requires `g++`. It verifies the SHA-256 of the pinned source, extracts only the geometry/motion generator declarations, and compiles them without CUDA. It then compares all triangle indices and every vertex at rest, frame 0, the last native frame, and extrapolated frame 64 against the JavaScript generator.

The recorded [9 December 2026 check](../results/2026-12-09-upstream-generator-parity.json) found exact triangle-index agreement for all twelve original meshes. The largest coordinate discrepancy was approximately `5.96e-8` metres, below the `5e-7` metre acceptance tolerance set in the check. This validates the workload port; it provides no collision-accuracy evidence.

## Scalable independent reference

`spatial-oracle.js` builds a conservative CPU AABB hierarchy over every triangle and edge. It reuses the independently tested binary64 distance functions in `oracle.js`. It does not reuse the detector's hash, reservoir limits, neighbor propagation, or candidate buffers.

```js
import { sampleQueryIds, spatialOracleContacts, compareSpatialContacts } from './spatial-oracle.js';

const expected = spatialOracleContacts(scene.mesh, positions, {
  radius: scene.radius,
  localCreaseRadius: scene.localCreaseRadius,
  vertexQueries: sampleQueryIds(scene.metadata.vertexCount, 256, 123),
  edgeQueries: sampleQueryIds(scene.metadata.edgeCount, 256, 456),
});
const comparison = compareSpatialContacts(gpuReadback, expected);
```

Omitting query lists checks every query. Supplying lists samples queries only: each selected query searches every potential target through conservative bounds and evaluates exact reference geometry without a target cap. The seeded sampler takes one query from each nearly equal integer-ID stratum; the complete selected IDs are included in `coverage`. Sampling is stratified over query IDs, not weighted by contact count; integer strata differ by at most one ID. The report counts queries that actually had eligible contacts, and zero expected contacts provide no accuracy evidence.

`compareSpatialContacts` checks geometric eligibility and nearest-four recall only for selected queries. It also checks ranges, duplicates, canonical edge ownership, and the maximum output count for **every output pair**, including unselected queries. The returned `eligibilityScope`, `coverage.kind`, population sizes, sample sizes, fractions, and evidence flags distinguish those claims.

The workload/reference tests in `upstream-scenes.test.js` check dimensions, determinism, conservative-reference agreement with exhaustive results, sampling coverage, malformed output detection, and empty-query evidence. They compare every eligible hit against the exhaustive reference on all small demo fixtures and all twelve upstream workload families at dimension scale 0.07 (smaller than the quick benchmark profile at 0.25), including irregular topology, coarse triangles, a 3D sleeve, and degenerate geometry. Sampling regressions also check uniqueness and reproducibility across every native and reduced workload population, both benchmark seeds, and populations near the query budget.

## Scoring boundary

The browser benchmark scores each evaluated frame independently. The original native scoreboard credits contacts across a three-substep temporal window, uses its own Float32 reference and timing protocol, and aggregates a different set of measurements. Reusing the original geometry and motion does not make the browser's recall or wall-clock timing directly comparable to the native scoreboard. Neither detection test demonstrates collision response or a penetration guarantee.
