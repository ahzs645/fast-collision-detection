# WebGPU detector backends and integration contract

This browser implementation adapts ST-kNN into WGSL. Both modes return **up to four nearest discovered eligible contacts per query**. They are approximate, discrete proximity detectors. A contact pair supplies primitive IDs; a solver still needs to compute and apply its response.

See [README.md](README.md) for local startup, [phase-two results](results/PHASE2.md) for recorded measurements, the [benchmark protocol](benchmark/README.md) for sampling and trajectories, and [simulation](simulation/README.md) for an example that consumes contacts without reading them back each frame.

## Choose a mode

| Behavior | `baseline` | `quality` — default |
|---|---|---|
| Hash reservoir slots per bucket | 8 | 32 by default; configurable |
| Temporal candidates | Discovered contacts inside radius `r` | Discovered candidates inside `2r` by default |
| Graph expansion | One frozen four-candidate frontier | Best-first expansion, at most eight seeds by default |
| Reverse proposals | Disabled | Enabled by default |
| Emitted contacts | Strictly `distance < r` | Strictly `distance < r` |
| Hash rebuild | Every detection | Every detection |

Baseline preserves the initial browser algorithm for paired comparisons. It is not the upstream native Metal/CUDA implementation.

Quality allocates larger reservoirs and performs additional candidate work. That can improve discovery at a memory and execution-time cost. Its name is not an accuracy guarantee, and it should not be assumed faster. Compare modes on the same geometry, trajectory, device, radius, and evaluation protocol.

**The tracking radius is a retention limit, not a complete spatial query.** Quality keeps an already discovered near miss while it remains within the tracking limit. Spatial probes still use the bounded vertex/edge search described below; setting `trackingRadiusScale: 2` does not enumerate every primitive within `2r`.

Reverse proposals are also bounded and lossy. A vertex proposes up to two of its incident faces back to vertices of discovered faces, reserving different slots for local-crease and opposing-surface proposals. VT-derived edge discovery can send a candidate to the smaller edge that owns the pair. These proposals are consumed on the following detection step. Atomic replacement means different GPU schedules can retain different seeds.

## Construction options

`createDetector(device, mesh, options)` is asynchronous because it loads WGSL and compiles compute pipelines.

| Option | Default | Accepted values / meaning |
|---|---|---|
| `mode` | `'quality'` | `'baseline'` or `'quality'` |
| `radius` | `0.0075` | Positive finite f32 value with finite, nonzero f32 square |
| `localCreaseRadius` | `0.0024` | Nonnegative finite f32 value with finite square |
| `maxVtPairs` | `max(64, vertexCount * 4)` | Nonnegative integer capacity; zero is supported |
| `maxEePairs` | `max(64, edgeCount * 4)` | Nonnegative integer capacity; zero is supported |
| `hashBuckets` | Automatically chosen | Power of two from 256 through 131072 |
| `hashSlots` | Quality: 32; baseline: 8 | Quality accepts 8, 16, 32, or 64; baseline requires 8 |
| `trackingRadiusScale` | Quality: 2; baseline: 1 | Quality accepts 1 through 4; baseline requires 1 |
| `propagationRounds` | Quality: 2; baseline: 1 | Integer 1 through 4; quality allows at most `rounds * 4` graph seed expansions |
| `reverseProposals` | Quality: true; baseline: false | Boolean; baseline requires false |
| `measureGpuTime` | false | Enables timestamps only if `timestamp-query` is enabled on the supplied device |

Automatic bucket selection starts at 16384 and doubles toward the larger face/edge count, capped at 131072. Changing slot count does not change this automatic selection.

Topology and these options are fixed after construction. `detect(positions, {radius})` and `encode(encoder, positionsBuffer, {radius})` can override the radius for one detection. The configured tracking scale applies to that radius. Create a new detector when topology changes.

The mesh uses flat xyz `positions`, triangle-index triples in `faces`, and optional edge-index pairs in `edges`. Extracted edges receive stable lexicographic IDs. Supplied edges preserve their order after endpoint canonicalization and must be unique undirected pairs. Degenerate geometry is supported; invalid indices and nonfinite initial positions are rejected.

## Eligibility and output meaning

A vertex never contacts a triangle containing that vertex. An edge pair never shares an endpoint. Full, untruncated one-ring adjacency determines local eligibility: a pair touching the relevant direct-neighbor rings is accepted only below `localCreaseRadius`. A zero crease radius therefore excludes such local contacts.

EE ownership is canonical: `edge < otherEdge`. The smaller edge selects its nearest four discovered **higher-ID** eligible edges. This is not an undirected global nearest-neighbor graph.

`detector.outputs` exposes GPU storage buffers:

| Buffer | Element layout |
|---|---|
| `vtPairs` | `vec2<u32>(vertexId, faceId)`, 8 bytes per pair |
| `eePairs` | `vec2<u32>(edgeId, otherEdgeId)`, 8 bytes per pair |
| `counters` | Eight `u32` values, 32 bytes total |

The raw counter layout is stable across both modes:

| Index | Meaning |
|---:|---|
| 0 | Attempted VT output reservations |
| 1 | Attempted EE output reservations |
| 2 | VT pairs dropped because output capacity was exhausted |
| 3 | EE pairs dropped because output capacity was exhausted |
| 4 | Face hash insertions encountering a full configured reservoir |
| 5 | Edge hash insertions encountering a full configured reservoir |
| 6 | Oversized face-AABB insertion fallbacks |
| 7 | Oversized edge-AABB insertion **or edge-query** fallbacks |

**GPU consumers must clamp counters 0 and 1 to the configured capacities.** Unused output entries are stale and must not be read as contacts. Output ordering and which queries survive a deliberately insufficient capacity can vary with scheduling.

`await detector.detect(xyz)` uploads current positions and returns copied CPU arrays. `await detector.readback()` copies the latest submitted results. Both return `vtPairs`, `eePairs`, clamped stored `vtCount`/`eeCount`, numeric `vtOverflow`/`eeOverflow`, `vtAttempted`/`eeAttempted`, hash saturation and wide-fallback diagnostics, plus `gpuMs` or `null`.

Hash saturation is not output overflow. It reports pressure on lossy discovery reservoirs, not a direct count of missed contacts. Increasing output capacity cannot repair a candidate that was never discovered.

## GPU-resident usage and lifecycle

Use the **same GPUDevice** for the detector, simulation, and rendering. GPU input is a STORAGE buffer containing 16-byte `vec4<f32>` records starting at offset zero. Only xyz is consumed; w may hold an inverse mass or another application value. The detector binds exactly the required position range, so a larger allocation is acceptable.

```js
const detector = await createDetector(device, mesh, { mode: 'quality' });

const encoder = device.createCommandEncoder();
// Encode integration into positionsGPU before detection.
const detection = detector.encode(encoder, positionsGPU);
// Encode a consumer after detection; clamp the raw output counts there.
// Encode rendering using the updated simulation positions.
device.queue.submit([encoder.finish()]);

// Retire the immutable per-encode parameter buffer after submission.
// This does not wait for the GPU queue to drain.
await detection.releaseAfterSubmission();
```

`encode()` neither uploads positions nor performs readback. Each call snapshots its parameters, so multiple calls with different radii can share a command encoder. Submit command buffers in the order their detector calls were encoded. The detector owns shared history, counters, output buffers, and optional timestamps; independent simulations need separate detector instances.

Output buffers are overwritten by the next detection. Consume or copy an intermediate result before encoding the following detection if it must be retained. The same applies to timestamps: readback reports the latest encoded detection, not a history of timings.

Call every returned token's `releaseAfterSubmission()` after submitting its encoder. The method destroys host ownership of the parameter buffer; WebGPU releases its GPU memory after submitted uses complete. Convenience `detect()`/`readback()` calls retire the parameter snapshots they consume.

`detect()` and `readback()` serialize their own asynchronous calls. Do not interleave pending convenience calls with manual encoding, reset, or destruction. Submit pending work before `reset()`; reset clears candidates, reverse proposals, counters, and the temporal step. It does not restore positions. Update your simulation positions separately.

Call `destroy()` when the detector is no longer needed. Discarding an encoded command buffer without submitting it also discards a history update; reset or recreate the detector before continuing.

## Optional GPU timestamps

Request the optional feature when creating the device:

```js
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('No WebGPU adapter');

const requiredFeatures = adapter.features.has('timestamp-query')
  ? ['timestamp-query']
  : [];
const device = await adapter.requestDevice({ requiredFeatures });
const detector = await createDetector(device, mesh, { measureGpuTime: true });

const result = await detector.detect(currentPositionsXYZ);
console.log(detector.config.gpuTiming, result.gpuMs);
```

`config.gpuTiming` contains `requested`, `supported`, `enabled`, and an unavailable `reason`. Here “supported” means the feature is present on **this device**; an adapter feature omitted from `requestDevice()` is unavailable to the detector.

The duration covers the detector's compute pass: clearing, hash construction, VT queries, and EE queries. It excludes position uploads, timestamp resolution, result copying/mapping, and downstream simulation/rendering. The resolved unsigned 64-bit values are subtracted before conversion from nanoseconds to milliseconds. No timestamp resources are allocated when timing is disabled. Zero can be a valid quantized duration; unavailable timing or a reversed timestamp delta is `null`.

The [WebGPU timestamp specification](https://www.w3.org/TR/webgpu/#timestamp) defines nanosecond values but leaves their implementation and precision subject to the browser/device. Counter resets can produce anomalous deltas. The API does not make these timestamps interchangeable with CPU clocks or another device's measurements.

CPU wall time around `await detect()` measures submission plus completion and readback. Keep it separate from `gpuMs`. A software adapter such as SwiftShader can produce WebGPU timestamps but does not provide physical-GPU performance evidence.

The paired benchmark drains earlier unmeasured submissions before starting each evaluated-frame wall timer. Geometry generation and CPU-reference scoring run outside that timer; packing/upload, dispatch, and full result readback run inside it. Modes alternate execution order while keeping independent history. Statistics summarize selected trajectory frames, including the first execution, rather than repeated steady-state measurements. With only six or seven scored frames, the displayed p95 is the largest sampled value, not a reliable tail-latency estimate.

## Limits, precision, and assessment

The implementation uses seven storage bindings, 64/128-thread workgroups, and f32 arithmetic. It requires no f16 or subgroup feature. Buffer sizes and one-dimensional dispatch counts are checked against device limits. `config.bufferBytes` reports major detector buffer allocations, including both history buffers and reverse tails; it excludes transient staging/uniform allocations, pipeline/compiler memory, and driver overhead.

Use HTTPS or localhost and runtime feature detection. An available browser API does not guarantee a usable adapter or sufficient limits. Device loss requires rebuilding the application device and its resources.

Use local model coordinates and an appropriate scale. The CPU upload path checks finite f32 values and signed hash-cell range. External GPU buffers must satisfy those assumptions themselves. Even finite inputs can lose geometric precision or overflow intermediate f32 products at extreme scales.

Vertex queries scan 27 cells. Edge queries scan a radius-expanded AABB. Face/edge insertion and edge-query work is bounded at 4096 cells; larger bounds use sparse fallback probes. Neither mode is conservative or exhaustive under reservoir saturation or fallback. Both rebuild hashes every step; CFL-based reuse, native SIMD optimizations, BVH8, and meshlet-kNN are outside this backend.

Assess nearest-four recall, critical-contact recall, and all-within-radius recall separately. A nearest-four detector cannot be expected to emit every eligible contact in a dense neighborhood. Sampled-query results additionally describe the sampled queries, not every mesh primitive. Follow the recorded report's sampling and temporal protocol before comparing numbers.

At this documentation snapshot, Chromium/SwiftShader CI has executed all 30 small-fixture/API/kernel checks successfully, including optional timestamps, and all 12 reduced-size dynamic scenes meet the configured sampled recall target. The separate simulation checks also pass. Original-size reports and tested-device details are maintained in the [phase-two results](results/PHASE2.md). These checks do not establish physical-GPU speed, native benchmark parity, complete collision response, or prevention of interpenetration.
