/** Browser regressions for the quality backend. Uses the independent oracle. */
import { createDetector } from '../src/detector.js?v=2.0.0-c';
import { compareContacts, oracleContacts } from './oracle.js?v=2.0.0-c';

function layers(gap) {
  return {
    positions: new Float32Array([0, 0, 0, 0.01, 0, 0, 0, 0.01, 0,
      0, 0, gap, 0.01, 0, gap, 0, 0.01, gap]),
    faces: new Uint32Array([0, 1, 2, 3, 4, 5]),
  };
}

const radius = 0.01;
const localCreaseRadius = 0.0024;

function checkContacts(result, mesh, positions = mesh.positions) {
  const expected = oracleContacts(mesh, positions, { radius, localCreaseRadius });
  const comparison = compareContacts(result, expected);
  if (!comparison.valid || comparison.vt.topKRecall !== 1 || comparison.ee.topKRecall !== 1
    || result.vtOverflow || result.eeOverflow) {
    throw new Error(`Contact mismatch: ${JSON.stringify(comparison)}`);
  }
  return { vtCount: result.vtCount, eeCount: result.eeCount,
    vtRecall: comparison.vt.topKRecall, eeRecall: comparison.ee.topKRecall };
}

export async function runKernelQualityChecks(device, { onCase = () => {} } = {}) {
  const cases = [];
  async function run(name, callback) {
    let result;
    device.pushErrorScope('validation');
    try {
      result = { name, passed: true, ...await callback() };
    } catch (error) {
      result = { name, passed: false, error: error.message };
    }
    const gpuError = await device.popErrorScope();
    if (gpuError) { result.passed = false; result.gpuError = gpuError.message; }
    cases.push(result); onCase(result);
  }

  await run('quality-retains-near-misses-without-emitting-them', async () => {
    const mesh = layers(radius * 1.5);
    const detector = await createDetector(device, mesh, { radius, localCreaseRadius, mode: 'quality' });
    try {
      const outside = await detector.detect(mesh.positions);
      checkContacts(outside, mesh);
      if (outside.vtCount || outside.eeCount) throw new Error('Off-radius tracking leaked into contact output');
      const close = layers(radius * 0.5).positions;
      const entered = await detector.detect(close);
      const contact = checkContacts(entered, mesh, close);
      if (!contact.vtCount || !contact.eeCount) throw new Error('Approaching layers produced no contacts');
      const outsideAgain = await detector.detect(mesh.positions);
      checkContacts(outsideAgain, mesh);
      if (outsideAgain.vtCount || outsideAgain.eeCount) throw new Error('Old contacts persisted outside the emission radius');
      return { outsideVt: outside.vtCount, outsideEe: outside.eeCount, ...contact,
        trackingRadiusScale: detector.config.trackingRadiusScale };
    } finally { detector.destroy(); }
  });

  await run('quality-configurable-hash-layout', async () => {
    const mesh = layers(radius * 0.5), configurations = [];
    for (const mode of ['baseline', 'quality']) {
      for (const hashSlots of mode === 'baseline' ? [8] : [8, 16, 32, 64]) {
        const detector = await createDetector(device, mesh, { radius, localCreaseRadius, mode, hashSlots, hashBuckets: 256 });
        try {
          const result = await detector.detect(mesh.positions);
          configurations.push({ mode, hashSlots, ...checkContacts(result, mesh) });
        } finally { detector.destroy(); }
      }
    }
    return { configurations };
  });

  await run('encoded-uniform-retirement-keeps-submitted-work-valid', async () => {
    const mesh = layers(radius * 0.5);
    const detector = await createDetector(device, mesh, { radius, localCreaseRadius });
    try {
      const encoder = device.createCommandEncoder();
      const submission = detector.encode(encoder);
      device.queue.submit([encoder.finish()]);
      await submission.releaseAfterSubmission();
      return checkContacts(await detector.readback(), mesh);
    } finally { detector.destroy(); }
  });

  await run('optional-gpu-timing-preserves-readback-layout', async () => {
    const mesh = layers(radius * 0.5);
    const detector = await createDetector(device, mesh, { radius, localCreaseRadius, measureGpuTime: true });
    try {
      const result = await detector.detect(mesh.positions);
      const contact = checkContacts(result, mesh);
      if (detector.config.gpuTiming.enabled) {
        if (!Number.isFinite(result.gpuMs) || result.gpuMs < 0) throw new Error('Invalid detector GPU timestamp duration');
      } else if (result.gpuMs !== null) throw new Error('Unsupported GPU timing must be reported as null');
      return { ...contact, gpuMs: result.gpuMs, timing: detector.config.gpuTiming };
    } finally { detector.destroy(); }
  });

  return { passed: cases.every(result => result.passed),
    summary: `${cases.filter(result => result.passed).length}/${cases.length} kernel quality cases passed`, cases };
}
