import { createDetector as constructDetector } from '../src/detector.js?v=2.0.0-c';
import { createScene } from './scenes.js?v=2.0.0-c';
import { oracleContacts, compareContacts } from './oracle.js?v=2.0.0-c';

// These thresholds are fixed before running the GPU tests. This is a small
// experimental-port suite, NOT the native upstream Suite v3 scoreboard.
export const VALIDATION_POLICY = Object.freeze({
  suite: 'webgpu-prototype-v1',
  meshMinimumTop4Recall: 0.90,
  primitiveMinimumTop4Recall: 1,
  frames: [0, 1, 2, 3],
  noIllegalPairs: true,
  noDuplicatePairs: true,
  noUnexpectedOverflow: true,
});

const clock = () => performance.now();
const assert = (ok, message) => { if (!ok) throw new Error(message); };
const overflow = result => (result.vtOverflow || 0) + (result.eeOverflow || 0);
function validateReadback(result) {
  for (const kind of ['vt', 'ee']) {
    const pairs = result[`${kind}Pairs`], count = result[`${kind}Count`], dropped = result[`${kind}Overflow`];
    assert(pairs instanceof Uint32Array, `${kind}Pairs must be a Uint32Array`);
    assert(Number.isInteger(count) && count >= 0, `${kind}Count must be a nonnegative integer`);
    assert(pairs.length === count * 2, `${kind}Count does not match the returned pair array`);
    assert(Number.isInteger(dropped) && dropped >= 0, `${kind}Overflow must be a nonnegative integer`);
  }
  return result;
}
const compact = comparison => ({
  valid: comparison.valid,
  vt: comparison.vt,
  ee: comparison.ee,
});

/** Runs actual GPU dispatches and compares their readback to an independent CPU oracle. */
export async function runValidation(device, { onCase = () => {}, adapterInfo = {}, detectorOptions = {} } = {}) {
  const createDetector = (gpu, mesh, options = {}) => constructDetector(gpu, mesh, { ...detectorOptions, ...options });
  const cases = [];
  const uncaptured = [];
  const listener = event => uncaptured.push(event.error?.message || String(event.error));
  device.addEventListener('uncapturederror', listener);
  const started = clock();
  async function check(name, operation) {
    let item;
    device.pushErrorScope('validation');
    let scopeActive = true;
    const began = clock();
    try {
      const details = await operation();
      await device.queue.onSubmittedWorkDone();
      const validationError = await device.popErrorScope();
      scopeActive = false;
      if (validationError) throw new Error(validationError.message);
      item = { name, passed: true, elapsedMs: clock() - began, ...details };
    } catch (error) {
      if (scopeActive) { try { await device.popErrorScope(); } catch { /* device lost */ } }
      item = { name, passed: false, elapsedMs: clock() - began, error: error.message || String(error), ...(error.details || {}) };
    }
    cases.push(item);
    await onCase(item);
  }

  try {
    for (const name of ['parallel-layers', 'folding-sheet', 'crossing-edges', 'degenerate', 'irregular', 'translated', 'empty']) {
      await check(name, async () => {
        const scene = createScene(name);
        const detector = await createDetector(device, scene.mesh, scene);
        const frames = [];
        const minimum = ['crossing-edges', 'degenerate', 'empty'].includes(name) ? 1 : VALIDATION_POLICY.meshMinimumTop4Recall;
        try {
          for (const step of VALIDATION_POLICY.frames) {
            const positions = scene.positionsAt(step);
            const expected = oracleContacts(scene.mesh, positions, scene);
            const t = clock();
            const actual = validateReadback(await detector.detect(positions));
            const wallMs = clock() - t;
            const comparison = compareContacts(actual, expected);
            frames.push({ step, submissionAndReadbackMs: wallMs, vtCount: actual.vtCount, eeCount: actual.eeCount,
              vtOverflow: actual.vtOverflow || 0, eeOverflow: actual.eeOverflow || 0,
              faceHashSaturation: actual.faceHashSaturation || 0, edgeHashSaturation: actual.edgeHashSaturation || 0,
              wideFaceFallbacks: actual.wideFaceFallbacks || 0, wideEdgeFallbacks: actual.wideEdgeFallbacks || 0,
              ...compact(comparison) });
          }
          const vtRecall = Math.min(...frames.map(f => f.vt.topKRecall));
          const eeRecall = Math.min(...frames.map(f => f.ee.topKRecall));
          const passed = frames.every(f => f.valid && f.vtOverflow === 0 && f.eeOverflow === 0) && vtRecall + 1e-9 >= minimum && eeRecall + 1e-9 >= minimum;
          return { passed, vertices: scene.mesh.positions.length / 3, faces: scene.mesh.faces.length / 3,
            minimumRequiredRecall: minimum, minimumVtRecall: vtRecall, minimumEeRecall: eeRecall, frames };
        } finally { detector.destroy(); }
      });
    }

    await check('external-gpu-position-buffer', async () => {
      const scene = createScene('parallel-layers', 5);
      const detector = await createDetector(device, scene.mesh, scene);
      const positions = scene.positionsAt(2);
      const packed = new Float32Array(positions.length / 3 * 4);
      for (let v = 0; v < positions.length / 3; v++) packed.set(positions.subarray(v * 3, v * 3 + 3), v * 4);
      const buffer = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      try {
        device.queue.writeBuffer(buffer, 0, packed);
        const encoder = device.createCommandEncoder();
        detector.encode(encoder, buffer, { radius: scene.radius });
        device.queue.submit([encoder.finish()]);
        const actual = validateReadback(await detector.readback());
        const comparison = compareContacts(actual, oracleContacts(scene.mesh, positions, scene));
        assert(comparison.valid && comparison.vtRecall >= 0.9 && comparison.eeRecall >= 0.9 && overflow(actual) === 0, 'GPU-resident input failed contact checks');
        return compact(comparison);
      } finally { buffer.destroy(); detector.destroy(); }
    });

    await check('capacity-overflow-is-reported', async () => {
      const scene = createScene('parallel-layers', 5);
      const detector = await createDetector(device, scene.mesh, { ...scene, maxVtPairs: 1, maxEePairs: 1 });
      try {
        const positions = scene.positionsAt(0);
        const result = validateReadback(await detector.detect(positions));
        const expected = oracleContacts(scene.mesh, positions, scene);
        assert(expected.vtPairs.length > 2 && expected.eePairs.length > 2, 'Overflow fixture does not exercise both capacities');
        assert(result.vtCount <= 1 && result.eeCount <= 1, 'Returned counts exceed configured capacities');
        assert(result.vtPairs.length <= 2 && result.eePairs.length <= 2, 'Readback exceeds configured capacities');
        assert(result.vtOverflow > 0 && result.eeOverflow > 0, 'Overflow was silently dropped');
        assert(compareContacts(result, expected).valid, 'Overflow path produced invalid or duplicate pairs');
        return { vtCount: result.vtCount, eeCount: result.eeCount, vtOverflow: result.vtOverflow, eeOverflow: result.eeOverflow };
      } finally { detector.destroy(); }
    });

    await check('radius-change-and-reset', async () => {
      const scene = createScene('parallel-layers', 5);
      const detector = await createDetector(device, scene.mesh, scene);
      const positions = scene.positionsAt(0);
      try {
        await detector.detect(positions);
        const small = validateReadback(await detector.detect(positions, { radius: 0.001 }));
        assert(small.vtCount === 0 && small.eeCount === 0, 'Radius shrink emitted stale contacts');
        detector.reset();
        const restored = validateReadback(await detector.detect(positions, { radius: scene.radius }));
        const comparison = compareContacts(restored, oracleContacts(scene.mesh, positions, scene));
        assert(restored.vtCount > 0 && restored.eeCount > 0, 'Reset failed to rediscover contacts');
        assert(comparison.valid && comparison.vtRecall >= 0.9 && comparison.eeRecall >= 0.9, 'Reset/radius restore failed contact checks');
        return { smallRadiusVt: small.vtCount, smallRadiusEe: small.eeCount, ...compact(comparison) };
      } finally { detector.destroy(); }
    });

    await check('multiple-encodes-preserve-parameters', async () => {
      const scene = createScene('parallel-layers', 4);
      const detector = await createDetector(device, scene.mesh, scene);
      const positions = scene.positionsAt(0);
      const packed = new Float32Array(positions.length / 3 * 4);
      for (let v = 0; v < positions.length / 3; v++) packed.set(positions.subarray(v * 3, v * 3 + 3), v * 4);
      const positionBuffer = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const counts = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      try {
        device.queue.writeBuffer(positionBuffer, 0, packed);
        const encoder = device.createCommandEncoder();
        detector.encode(encoder, positionBuffer, { radius: scene.radius });
        encoder.copyBufferToBuffer(detector.outputs.counters, 0, counts, 0, 16);
        detector.encode(encoder, positionBuffer, { radius: 0.001 });
        encoder.copyBufferToBuffer(detector.outputs.counters, 0, counts, 16, 16);
        device.queue.submit([encoder.finish()]);
        await counts.mapAsync(GPUMapMode.READ);
        const observed = Array.from(new Uint32Array(counts.getMappedRange()));
        counts.unmap();
        assert(observed[0] > 0 && observed[1] > 0, 'First encode lost its original radius parameters');
        assert(observed[4] === 0 && observed[5] === 0, 'Second encode did not use the smaller radius');
        validateReadback(await detector.readback());
        return { firstVt: observed[0], firstEe: observed[1], secondVt: observed[4], secondEe: observed[5] };
      } finally { positionBuffer.destroy(); counts.destroy(); detector.destroy(); }
    });

    await check('high-valence-crease-filter', async () => {
      const p = [0, 0, 0.003];
      for (let i = 0; i < 10; i++) p.push(i + 10, 1, 0);
      p.push(-0.1, -0.1, 0, 0.1, -0.1, 0, 0, 0.1, 0);
      const e = [];
      for (let i = 1; i <= 11; i++) e.push(0, i);
      e.push(11, 12, 11, 13, 12, 13);
      const mesh = { positions: Float32Array.from(p), faces: Uint32Array.from([11, 12, 13]), edges: Uint32Array.from(e) };
      const detector = await createDetector(device, mesh);
      const contains = pairs => { for (let i = 0; i < pairs.length; i += 2) if (pairs[i] === 0 && pairs[i + 1] === 0) return true; return false; };
      try {
        const above = validateReadback(await detector.detect(mesh.positions));
        assert(!contains(above.vtPairs), 'A neighbor beyond the eighth CSR entry bypassed the crease exclusion');
        const below = new Float32Array(mesh.positions); below[2] = 0.002;
        const near = validateReadback(await detector.detect(below));
        assert(contains(near.vtPairs), 'A legitimate local crease contact was rejected');
        return { valence: 11, excludedAboveCrease: true, includedBelowCrease: true };
      } finally { detector.destroy(); }
    });

    await check('invalid-input-is-rejected', async () => {
      const bad = createScene('invalid');
      let rejected = false;
      try { const detector = await createDetector(device, bad.mesh, bad); detector.destroy(); } catch { rejected = true; }
      assert(rejected, 'Out-of-range face index was accepted');
      const scene = createScene('parallel-layers', 3);
      const detector = await createDetector(device, scene.mesh, scene);
      try {
        let shortRejected = false;
        try { await detector.detect(new Float32Array(3)); } catch { shortRejected = true; }
        assert(shortRejected, 'Mismatched position count was accepted');
      } finally { detector.destroy(); }
      return { rejectedInvalidFace: true, rejectedPositionLength: true };
    });
  } finally {
    device.removeEventListener('uncapturederror', listener);
  }
  const passed = cases.every(item => item.passed) && uncaptured.length === 0;
  const passedCases = cases.filter(item => item.passed).length;
  return {
    suite: VALIDATION_POLICY.suite, generatedAt: new Date().toISOString(), passed,
    summary: `${passedCases}/${cases.length} cases passed`, passedCases, totalCases: cases.length,
    elapsedMs: clock() - started, policy: VALIDATION_POLICY, detectorOptions, adapter: adapterInfo,
    userAgent: navigator.userAgent,
    timingNote: 'Wall times include submission, GPU completion, and CPU readback. They are not isolated GPU timestamps or native benchmark comparisons.',
    uncapturedErrors: uncaptured, cases,
  };
}
