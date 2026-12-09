# Experimental WebGPU backend

A dependency-free browser experiment based on FastCollision's ST-kNN design. It runs WGSL compute shaders on the browser's GPU and includes a small 3D contact viewer and an independent exhaustive CPU reference.

**Status:** experimental. This is an adaptation, not numerical or performance parity with the native Metal/CUDA implementation. The animation uses prescribed motion and displays detected contacts; it does not apply collision response.

**[Open the live demo](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/)** · **[Read the measured results](results/README.md)**

The next experiment adds a [paired dynamic benchmark](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/) and a [GPU-resident cloth response example](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/simulation/). The first backend remains selectable as `mode: 'baseline'`; the default `mode: 'quality'` adds 32-slot hash reservoirs, off-radius candidate tracking, bounded best-first propagation and reverse proposals. Current GPU execution results are recorded separately from the initial prototype below.

The initial version passed all 13 GPU validation cases in Chrome on an Apple Metal adapter and in Chromium/SwiftShader. The independent CPU suite also passed 13 tests. The result report includes the missed contacts and the distinction between nearest-four recall and all contacts within the radius.

Fork base: `970566411c6a435bb3719e8490dbc93eb35493de` (2026-12-09). Initial source audit: `7be53d23b22d00a2e4518c927c4e25bbc864f1ae`. Original source and license: [LuckyIYI/fast-collision-detection](https://github.com/LuckyIYI/fast-collision-detection), MIT. The upstream native benchmark remains separate from this experiment.

## Try locally

```sh
git clone --branch webgpu-browser https://github.com/ahzs645/fast-collision-detection.git
cd fast-collision-detection/webgpu
npm test
npm run serve
```

Open `http://127.0.0.1:8080/` in a WebGPU-capable browser. No dependency installation or build is required for the viewer or CPU tests. Use the **Run validation** button, or open `/test/` for the dedicated test page. Static hosting must use HTTPS. An unsupported browser receives a visible diagnostic; this prototype does not silently substitute a CPU detector.

## Implemented

- FP32 vertex–triangle and edge–edge distance queries with degenerate-geometry handling.
- Four nearest discovered eligible contacts per query.
- Persistent candidate buffers and bounded mesh-neighbor propagation.
- Configurable atomic rotating hash reservoirs (eight slots in baseline; 32 by default in quality), rebuilt every detection step.
- Face and edge AABB insertion, with bounded work and explicit oversized-primitive diagnostics.
- Full CSR one-ring adjacency for eligibility; propagation uses smaller bounded neighbor lists.
- Seven storage-buffer bindings, 64/128-thread workgroups, no optional f16 or subgroup requirement.
- GPU-buffer input/output, immutable per-encode uniform snapshots, and an asynchronous readback convenience API.
- Explicit output overflow counts, hash saturation counts, and reset support.
- Orbitable WebGPU viewer with contact highlights and seven deterministic fixtures.

## Intentional differences from upstream

This first version uses JavaScript mesh preprocessing. The native C++ core is not compiled to Wasm in this prototype. Automatically extracted edges have stable lexicographic IDs; caller-supplied edges retain their supplied order after endpoint canonicalization.

The browser version adds an edge hash to support first-frame edge discovery. It samples primitive AABBs and uses a 27-cell vertex query, rather than reproducing all native spatial-sampling optimizations. Baseline caches active in-radius candidates; quality retains discovered candidates up to twice the radius, with strict in-radius contact output. Quality also adds reverse-proposal feedback and bounded best-first graph expansion. CFL-gated skipped hash refreshes, SIMD compaction, BVH8, and meshlet-kNN are not implemented.

Hash reservoirs are lossy. Oversized primitives use bounded fallback sampling when their AABB would exceed 4,096 grid cells. GPU scheduling can change which samples survive. These choices mean missed contacts remain possible. The result is discrete proximity detection, not continuous collision detection and not a penetration guarantee.

## API

```js
import { createDetector } from './src/detector.js';

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('No WebGPU adapter');
const device = await adapter.requestDevice();
const detector = await createDetector(device, {
  positions: restPositionsXYZ, // Float32Array, three floats per vertex
  faces: triangleIndices,     // Uint32Array, three indices per triangle
}, { radius: 0.0075, localCreaseRadius: 0.0024 });

// Diagnostic / CPU-consumer route: upload, dispatch, and read back.
const contacts = await detector.detect(currentPositionsXYZ);
console.log(contacts.vtCount, contacts.eeCount, contacts.vtOverflow, contacts.eeOverflow);

// GPU-resident route: share the solver/renderer's GPUDevice and buffers.
// Each position record is a 16-byte vec4<f32> (xyz plus unused w).
const encoder = device.createCommandEncoder();
const submission = detector.encode(encoder, positionsGPU, { radius: 0.0075 });
// Encode a solver/render pass using detector.outputs here.
device.queue.submit([encoder.finish()]);
await submission.releaseAfterSubmission();
```

The encoded GPU contact arrays are interleaved `vec2<u32>` pairs: `(vertex, face)` and `(edge, otherEdge)`. EE ownership is canonical: `edge < otherEdge`. Readback returns copied `Uint32Array`s and clamped stored counts. The raw GPU counter layout is:

| Index | Meaning |
|---|---|
| 0, 1 | Attempted VT, EE output reservations; clamp to configured capacities when consuming on the GPU |
| 2, 3 | VT, EE contacts dropped because output capacity was exceeded |
| 4, 5 | Face, edge hash insertions that encountered a full eight-slot reservoir |
| 6, 7 | Face, edge primitives using the oversized-AABB fallback |

`maxVtPairs` and `maxEePairs` default to four slots per query (minimum allocation 64). Set explicit capacities at construction. Zero is a supported capacity and still reports overflow. Hash saturation is not an output overflow count and is not a direct count of missed contacts.

Call `detector.reset()` after a teleport or simulation reset, after submitting any encoded work. `detect()` and `readback()` serialize their own asynchronous operations. Do not mix pending convenience calls with external encoding/reset/destruction. Multiple `encode()` calls can share one command encoder; each captures its own parameters. Call each returned `releaseAfterSubmission()` after submission, or use `readback()`, to retire temporary parameter buffers. Call `destroy()` after completing work.

Use local model coordinates. The CPU convenience input checks finite f32 values and signed hash-cell range; external GPU-buffer integrations must meet the same input assumptions. Geometry precision still depends on float32 scale. The 64/-32/16 translated fixture is a limited regression test, not a guarantee for GIS-sized world coordinates.

## Validation

`npm test` runs hand-calculated geometry, adjacency, edge ordering, tie-aware scoring, and oracle tests without a GPU.

The browser suite compiles the WGSL and runs real dispatches for four frames of each fixture. It compares output against independent exhaustive binary64 calculations, checks exact eligibility and duplicates, and scores distance ties at the Top-4 boundary fairly. It also exercises external GPU input, two encodes in one submission, capacity overflow, radius changes, temporal reset, high-valence adjacency, and invalid inputs.

The policy is fixed in `test/validation.js`: at least 90% per-frame nearest-four recall for the mesh fixtures, 100% for the small crossing/degenerate/empty fixtures, no illegal or duplicate pairs, and no unexpected output overflow. Every case and frame is included in the visible JSON, including failures. All-within-radius recall is reported separately and is not interchangeable with Top-4 recall. These fixtures are **not upstream Suite v3**.

For reproducible headless CI:

```sh
npm install --no-save --ignore-scripts playwright@1.62.1
npx playwright install --with-deps chromium
npm run test:browser
```

The optional runner writes `test-output/validation.json` and a screenshot. Its software-adapter configuration tests shader behavior, not hardware performance. The checked-in GitHub Actions workflow uploads those artifacts.

The viewer and report label timings as **submission + readback**. They include JavaScript/driver work, GPU completion, copying, and mapping. They are not isolated GPU timestamps, do not measure a full physics solver, and must not be compared directly with the native README's GPU-only scoreboard.

## Next steps after this experiment

1. Reproduce the original dynamic trajectories and measure relevant inter-surface contacts.
2. Profile on more physical GPUs, Safari/iOS, and Android.
3. Add original reverse proposals and off-radius temporal candidates, then evaluate CFL reuse.
4. Integrate the GPU-resident API with a solver and evaluate actual penetration behavior.
5. Port BVH8 only after the browser contact and performance baselines are established.
