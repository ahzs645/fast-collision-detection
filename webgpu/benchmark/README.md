# Paired dynamic WebGPU benchmark

[Open the benchmark](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/) · [Recorded results](../results/PHASE2.md) · [Backend API](../BACKENDS.md)

This page runs the first browser backend (`baseline`) and the improved backend (`quality`) on the same moving geometry. Each detector maintains its own temporal history. A separate worker computes an independent CPU reference for a reproducible selection of queries.

The twelve workloads come from the pinned upstream `makeScenarios()` implementation. The [workload documentation](../test/UPSTREAM.md) records mesh dimensions, numerical differences from C++, generator verification, and the reference algorithm. This is a browser experiment using the original geometry and trajectories; its scoring and timing protocol differ from the native scoreboard.

## Run a comparison

Serve the `webgpu` directory over HTTPS or localhost, then open `/benchmark/`. The page requires WebGPU and gives a visible error when no adapter is available.

1. Choose a scene or all twelve scenes.
2. Choose **Quick / reduced** for a smaller workload or **Original resolution** for the upstream mesh sizes, including 32,768 vertices.
3. Choose the original trajectory or the extension through step 64.
4. Choose 256 or 1,024 reference queries per contact kind.
5. Run the comparison and download the JSON report.

The quick profile multiplies each grid dimension by 0.25, giving approximately one sixteenth as many vertices. It preserves physical dimensions, radii, and motion expressions. Changing mesh density changes collision difficulty; quick results do not substitute for original-resolution results.

Useful links:

- [All scenes at original resolution](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/?profile=native)
- [Original 32K folding sheet](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/?profile=native&scene=fold-32k)
- [Original 8K flick, extended through step 64](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/?profile=native&scene=flick-8k&extended=1)

The extension evaluates the same formulas beyond the native 25- or 30-step schedule. It is an extrapolation, not a longer upstream reference run. The detector executes every intermediate frame, including frames without reference scoring. Evaluated frames include cold steps 0, 1, and 2, the upstream evaluation steps, and optionally 32 and 64.

**Stop** finishes the current check before stopping. A stopped run is explicitly incomplete. A runtime error preserves completed and partial frame data where available; it does not turn into a successful accuracy result.

## What the score means

VT is vertex–triangle proximity; EE is edge–edge proximity. Each query can emit at most its four nearest discovered eligible contacts. The CPU reference applies the same eligibility rules, including the local-crease exclusion and canonical EE ownership.

The reference samples queries, not targets. For each selected vertex or edge, it searches all potential targets through a conservative CPU AABB hierarchy, then uses independent binary64 distance calculations. It does not use the GPU hash, candidate buffers, reservoir limits, or propagation algorithm. The reference was checked against exhaustive per-contact results on all small fixtures and all twelve workload families at dimension scale 0.07, smaller than the quick benchmark profile (scale 0.25).

Sampling uses fixed seeds and disjoint, nearly equal integer-ID strata. The same selected queries are used for both modes and all evaluated frames of a scene. Reports include the complete query IDs, population sizes, sample fractions, eligible-query counts, and expected contact counts. A 256-query sample of a 32,768-vertex mesh covers 0.78125% of vertex queries; whole-mesh recall is not measured by that sample.

Nearest-four recall is tie-aware: geometrically equivalent contacts at the fourth-distance boundary can receive credit. The results table shows the **minimum per-frame recall** among evaluated frames that contain reference contacts. It is not a pooled average. The JSON also retains every per-frame numerator and denominator, strict matches, critical-contact scores, and all-within-radius counts and recall. The last two metrics are diagnostics, not additional acceptance gates.

The fixed acceptance policy is:

- At least 90% sampled nearest-four recall for each contact kind on every evaluated frame with reference contacts.
- No sampled geometric eligibility violations.
- No global structural violations in any emitted pair: IDs in range, no duplicates, canonical EE ordering, and at most four outputs per query.
- No output-capacity overflow or GPU validation errors.
- At least one contact-bearing frame; a run with no reference contacts is inconclusive.

A scene passes when the quality candidate meets this policy and both modes have valid output. A baseline recall below 90% remains visible but does not fail the candidate comparison. Empty-contact frames are included in timing and validity checks while providing no recall evidence. Hash saturation is recorded separately; it is neither output overflow nor a count of missed contacts.

All returned pairs receive structural checks, but geometric eligibility and recall are checked only for the selected query IDs. A 100% sampled score therefore means all recorded reference nearest-four contacts were credited for those queries and frames. It does not prove complete broad-phase coverage, all contacts within the radius, continuous collision detection, or penetration-free simulation.

## What the timings mean

The page requests `timestamp-query` only when the adapter exposes it. If enabled, **GPU pass** timing covers the detector's hash clearing, insertion, and query passes. It excludes CPU topology preparation, position upload, reference computation, output readback, rendering, and a downstream solver. Unsupported timestamps are reported as unavailable, not zero.

**Submission + readback** measures the convenience detection call: packing and upload, command encoding and submission, detector execution, copied outputs, and mapping. Previously queued unmeasured trajectory work is drained before the evaluation-frame wall timer. The two modes alternate execution order by step to avoid always placing one second.

Distributions contain only the evaluated frames, including the cold first frame. There are six or seven samples for the original schedules and additional samples for an extension. These are diagnostic distributions, not a warmed-up performance study or the native benchmark's timing protocol. Device and browser information accompany every report. SwiftShader timings describe software execution and cannot establish a physical GPU's frame rate.

## Automated execution

From `webgpu/`, install the pinned browser-test dependency and Chromium once:

```sh
npm install --no-save --ignore-scripts playwright@1.62.1
npx playwright install --with-deps chromium
npm run test:browser
```

The standard runner executes both-mode detector validation, all twelve quick trajectories, the simulation checks, and a visible cloth animation. It saves JSON and PNG artifacts in `test-output/`.

For one original-size workload:

```sh
FCD_NATIVE_SCENE=fold-32k npm run test:browser
FCD_NATIVE_SCENE=flick-8k FCD_EXTENDED=true npm run test:browser
```

The dedicated [original-size workflow](../../.github/workflows/webgpu-native.yml) runs all twelve scenes with a separate job per scene; the flick scene includes the extension. The runner deliberately selects Chromium's SwiftShader adapter for reproducible shader execution coverage. Use the interactive page on a physical GPU to collect hardware timing and adapter-specific accuracy evidence.

## Source map

| File | Responsibility |
|---|---|
| `benchmark.js` | Paired histories, dispatch, frame selection, measurement, acceptance policy, complete report |
| `oracle-worker.js` | Independent CPU reference and comparisons off the UI thread |
| `page.js` | Controls, status, result table, visible JSON, report download |
| `../test/upstream-scenes.js` | Pinned workload generators and trajectories |
| `../test/spatial-oracle.js` | Conservative reference search, query sampling, global structural checks |
| `../src/detector.js` | Baseline/quality WebGPU implementation and optional timestamps |
