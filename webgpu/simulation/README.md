# GPU-resident cloth response example

**[Open the simulation](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/simulation/)** · [Detector API](../README.md) · [Larger workloads](../benchmark/)

This example connects the WebGPU contact detector to a small deformable simulation. A cloth sheet has two pinned corners, falls under gravity, and responds to detected vertex–triangle contacts against a rigid block and floor. The **Obstacle collisions** switch disables that response; **Reset** restores the same starting state for comparison.

The normal animation keeps positions and contact pairs on the GPU. It performs no position or contact readbacks. Its explicit validation button reads results back to check the computation.

## What one frame does

The default frame contains two fixed steps of approximately 1/120 second each. Every step performs Verlet prediction, sixteen Jacobi distance-constraint iterations, contact detection at the predicted positions, and static-obstacle contact response. The renderer then reads the final position buffer directly in its vertex shader. All these operations share the same `GPUDevice` and command encoder.

The default scene is a 21 × 21 cloth grid, with two zero-inverse-mass pinned corners. The block has twelve outward-wound triangles; the floor has two upward-facing triangles. Cloth constraints include structural, diagonal, and longer distance links. This is a simple positional solver, not a calibrated material model.

## Create a simulation

```js
import { createClothScene, createGPUSimulation } from './simulation.js';
import { SimulationRenderer } from './renderer.js';

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('No WebGPU adapter');
const device = await adapter.requestDevice();

const simulation = await createGPUSimulation(
  device,
  createClothScene(21),
  {
    dt: 1 / 120,
    iterations: 16,
    gravity: -2.5,
    damping: 0.995,
    omega: 0.85,
    maxSpeed: 3,
    separation: 0.025,
    radius: 0.05,
    response: true,
    detectorMode: 'quality',
  },
);
const renderer = new SimulationRenderer(device, canvas, simulation);

function submitFrame() {
  const encoder = device.createCommandEncoder();
  const submission = simulation.encode(encoder, { substeps: 2 });
  renderer.encode(encoder);
  device.queue.submit([encoder.finish()]);
  void submission.releaseAfterSubmission();
}
```

`createClothScene(size)` accepts integer grid widths from 3 to 41. It returns mesh positions and triangle indices, inverse masses, distance constraints, and the boundaries separating cloth vertices and obstacle faces.

`createGPUSimulation(device, scene, options)` owns the detector and its simulation buffers. The caller owns the `GPUDevice`. The optional `SimulationRenderer` owns its canvas context, index buffers, camera uniform, and depth texture, but borrows the simulation's position buffer.

### Parameters

| Option | Default | Meaning and accepted range |
|---|---:|---|
| `dt` | `1 / 120` | Positive fixed timestep representable in f32, with a finite nonzero f32 square |
| `iterations` | `16` | Even number of Jacobi iterations, from 0 through 64 |
| `gravity` | `-2.5` | Finite f32 acceleration along the vertical axis |
| `damping` | `0.995` | Inherited displacement multiplier per step, from 0 through 1 |
| `omega` | `0.85` | Jacobi correction multiplier, from 0 through 1 |
| `maxSpeed` | `3` | Nonnegative finite f32 limit on the inherited displacement divided by the timestep; gravity is applied afterward |
| `separation` | `0.025` | Positive target distance from an obstacle surface |
| `radius` | `2 × separation` | Detector radius; must be at least `separation` |
| `response` | `true` | Whether gathered obstacle contacts apply a positional correction |
| `detectorMode` | `'quality'` | Passed to `createDetector` |

Distances must have finite, nonzero f32 squares. Timestep motion must remain finite. Damping and iteration count affect the behavior of this example; their values are not material properties transferable unchanged to every mesh or timestep.

## Supply your own fixed topology

A scene has this shape:

```js
const scene = {
  mesh: {
    positions: new Float32Array(/* xyz triples */),
    faces: new Uint32Array(/* triangle vertex-index triples */),
  },
  weights: new Float32Array(/* inverse mass per vertex; zero means fixed */),
  constraints: [
    // [clothVertexA, clothVertexB, positiveRestLength]
  ],
  clothVertexCount: /* cloth vertices occupy [0, this count) */,
  obstacleFaceStart: /* obstacle faces occupy [this index, faceCount) */,
};
```

All vertices outside the cloth range must have zero inverse mass. Every obstacle face must reference only static vertices. Static faces must be wound outward; floor triangles must point upward. The response is one-sided, so reversing a triangle's winding changes the direction of its correction.

The constructor normalizes host inputs to f32 and rejects invalid geometry indices, nonfinite or negative inverse masses, duplicate or invalid distance constraints, invalid option ranges, and unsupported dynamic obstacle declarations before accessing GPU resources. Initialization failures release any simulation buffers and detector that were already created. The pure `validateSimulationInput(scene, options)` helper performs the same input checks without a GPU.

## Buffers and lifecycle

`simulation.positionsBuffer` is the stable final-position buffer. Each vertex is a 16-byte `vec4<f32>` record: xyz position followed by inverse mass in w. Both prediction and response preserve that weight. The detector reads xyz only. The renderer borrows this buffer and never reconstructs positions in JavaScript.

`simulation.detector.outputs` exposes the detector's VT, EE, and counter buffers. This example consumes VT pairs. The gather pass clamps the raw attempted VT count to `detector.config.maxVtPairs` before reading the output. It then keeps at most four static-face contacts per cloth vertex.

Submit all previously encoded work **before** calling `reset()`, `setResponse()`, `readState()`, or `destroy()`. In particular, do not change response parameters or reset position buffers while an encoder using their old values remains unsubmitted. Once earlier work is submitted, subsequent writes are ordered through the device queue; resetting does not require a geometry readback.

```js
simulation.setResponse(false); // Changes the next submitted step's behavior.
simulation.reset();            // Restores positions, history, and detector state.

// Explicit diagnostic operation, not part of the normal animation path:
const diagnostic = await simulation.readState();
// diagnostic.positions: copied Float32Array of vec4 records
// diagnostic.counters: copied Uint32Array of the detector's eight counters
// diagnostic.stepCount: number of encoded simulation steps since reset

// Stop scheduling frames and submit any outstanding encoder first.
renderer.destroy();
simulation.destroy();
// Destroy device only if this application owns it and has no other consumers.
```

Call the token's `releaseAfterSubmission()` after `queue.submit()`. It releases the detector's temporary parameter resources. Do not call `detector.detect()`, `detector.reset()`, or other independent detector operations while the simulation is encoding or consuming that detector's buffers.

The UI limits work in flight using queue-completion promises. Those promises provide backpressure; they do not copy geometry or contact arrays to the CPU. The displayed simulated time is the encoded fixed-step count multiplied by `dt`, not a promise that the simulation advances at wall-clock speed on every device.

## Scope and known limits

This is **vertex–triangle response against static obstacles**. It does not apply cloth self-collision response, edge–edge response, rigid-body dynamics, continuous collision detection, or a guarantee against interpenetration.

The detector chooses an approximate nearest four from all eligible faces before the response pass filters for static obstacles. Nearby cloth faces can therefore occupy those four positions and exclude an obstacle face that the solver would have needed. Increasing the output buffer capacity does not remove this Top-4 selection limit. The detector's bounded spatial discovery can also miss candidates.

Projection uses the obstacle triangle's outward normal and a closest-point test. It only acts within a band of about `2.1 × separation`. Deep initial overlap and fast motion through an obstacle can escape this band or skip detection altogether. Small fixed timesteps reduce that risk without eliminating it. Thin edge-only contacts are outside this solver's response scope. Multiple simultaneous contacts may be resolved in a different order across GPU schedules.

The scene is intended to demonstrate the GPU buffer connection and an observable contact response. It is not a substitute for validation against the target application's mesh sizes, materials, trajectories, and required penetration tolerances.

## Validation

Click **Run simulation checks**, or open `./?autorun=1`. A script can import:

```js
import { runSimulationChecks } from './simulation.js';

const report = await runSimulationChecks(device, {
  adapterInfo,
  onCase(result) { console.log(result.name, result.passed); },
});
```

The visible JSON is in `#validation-json`. Completion is indicated by `#validation-status[data-state="passed"]` or `#validation-status[data-state="failed"]`.

The four GPU checks are:

1. **Contact response enabled versus disabled.** An isolated movable point starts 0.005 units above a static triangle. Both runs must detect a VT contact. With response disabled the point remains at that height; with response enabled it must reach the 0.025-unit target separation. This tests consumption of the detector's actual output, rather than an independent analytic floor clamp.
2. **Distance-constraint relaxation.** A stretched pair with initial distance 0.8 must converge to its 0.4 rest distance after sixteen GPU constraint passes.
3. **Motion, pins, and finite positions.** A 9 × 9 sheet advances 120 steps. The check requires finite positions, fixed vertices remaining fixed, movement under gravity, bounded measured constraint strain, and no VT/EE output overflow. Its acceptance limits are mean relative constraint strain below 0.25 and maximum below 1; these are prototype stability checks, not material-accuracy tolerances.
4. **Reset.** After advancing a small sheet, reset must restore its initial positions exactly and clear the step count.

The dedicated CPU tests check obstacle winding and constraint geometry, then reject invalid f32 options and masses before GPU access. They run as part of `npm test` from `webgpu/`.

The four GPU checks passed on the SwiftShader CI backend during development. That result establishes software-backend execution of these cases; it does not establish physical-GPU performance or broad browser support. Use the report produced by the deployed page for the current device, and the repository's recorded results for measured environments and commit provenance.
