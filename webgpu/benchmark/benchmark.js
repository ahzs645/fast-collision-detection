import { createDetector } from '../src/detector.js?v=2.0.0-c';
import { packPositions } from '../src/topology.js?v=2.0.0-c';
import { UPSTREAM_SCENES, UPSTREAM_SOURCE, createUpstreamScene, upstreamEvaluationFrames } from '../test/upstream-scenes.js?v=2.0.0-c';
import { sampleQueryIds } from '../test/spatial-oracle.js?v=2.0.0-c';

export const BENCHMARK_POLICY = Object.freeze({
  suite: 'webgpu-upstream-trajectories-v1',
  minimumSampledTop4Recall: 0.90,
  seed: 0x5eedc011,
  queryBudgetPerKind: 256,
  baselineMode: 'baseline',
  candidateMode: 'quality',
  score: 'Per-frame, tie-aware nearest-four; no temporal matching window.',
  scope: 'Sampled queries, every target eligible for each sampled query; not an exhaustive whole-mesh accuracy guarantee.',
});

function makeOracleWorker() {
  const worker = new Worker(new URL('./oracle-worker.js?v=2.0.0-c', import.meta.url), { type: 'module' });
  const pending = new Map();
  let nextId = 0;
  worker.addEventListener('message', event => {
    const { id, result, error } = event.data;
    const task = pending.get(id);
    if (!task) return;
    pending.delete(id);
    if (error) task.reject(new Error(error)); else task.resolve(result);
  });
  worker.addEventListener('error', event => {
    for (const task of pending.values()) task.reject(new Error(event.message || 'Oracle worker failed'));
    pending.clear();
  });
  return {
    call(type, payload) {
      return new Promise((resolve, reject) => {
        const id = ++nextId;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, type, payload });
      });
    },
    close() {
      worker.terminate();
      for (const task of pending.values()) task.reject(new Error('Benchmark stopped'));
      pending.clear();
    },
  };
}

function distribution(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const at = p => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
  return { samples: sorted.length, minimum: sorted[0], median: at(0.5), p95: at(0.95), maximum: sorted.at(-1), mean: sorted.reduce((a, b) => a + b, 0) / sorted.length };
}

function summarizeRun(mode, frames, detectorConfig) {
  const vtEvidence = frames.filter(f => f.vt.expectedCount > 0);
  const eeEvidence = frames.filter(f => f.ee.expectedCount > 0);
  const minimumVtRecall = vtEvidence.length ? Math.min(...vtEvidence.map(f => f.vt.topKRecall)) : null;
  const minimumEeRecall = eeEvidence.length ? Math.min(...eeEvidence.map(f => f.ee.topKRecall)) : null;
  const valid = frames.length > 0 && frames.every(f => f.valid && f.vtOverflow === 0 && f.eeOverflow === 0);
  const hasAccuracyEvidence = vtEvidence.length + eeEvidence.length > 0;
  const targetMet = hasAccuracyEvidence && valid && (minimumVtRecall === null || minimumVtRecall + 1e-9 >= BENCHMARK_POLICY.minimumSampledTop4Recall)
    && (minimumEeRecall === null || minimumEeRecall + 1e-9 >= BENCHMARK_POLICY.minimumSampledTop4Recall);
  return {
    mode, detectorConfig, valid, targetMet, hasAccuracyEvidence, inconclusive: !hasAccuracyEvidence, minimumVtRecall, minimumEeRecall,
    vtEvidenceFrames: vtEvidence.length, eeEvidenceFrames: eeEvidence.length,
    gpuMs: distribution(frames.map(f => f.gpuMs)),
    submissionAndReadbackMs: distribution(frames.map(f => f.submissionAndReadbackMs)),
    frames,
  };
}

/** Paired runs keep independent histories and process every intermediate frame. */
export async function runUpstreamBenchmark(device, {
  profile = 'quick', sceneIds = UPSTREAM_SCENES.map(scene => scene.id),
  modes = ['baseline', 'quality'], extended = false, queryBudget = BENCHMARK_POLICY.queryBudgetPerKind,
  adapterInfo = {}, onProgress = () => {}, signal,
} = {}) {
  if (!['quick', 'native'].includes(profile)) throw new RangeError('Unknown benchmark profile');
  if (!sceneIds.length || new Set(sceneIds).size !== sceneIds.length || sceneIds.some(id => !UPSTREAM_SCENES.some(scene => scene.id === id))) throw new RangeError('Select unique, known scene IDs; at least one scene is required');
  if (!Number.isInteger(queryBudget) || queryBudget < 1 || queryBudget > 4096) throw new RangeError('Query budget must be between 1 and 4096');
  if (!modes.length || modes.some(mode => !['baseline', 'quality'].includes(mode))) throw new RangeError('Unsupported detector mode');
  const resolutionScale = profile === 'native' ? 1 : 0.25;
  const cases = [], uncapturedErrors = [];
  const onError = event => uncapturedErrors.push(event.error?.message || String(event.error));
  device.addEventListener('uncapturederror', onError);
  const started = performance.now();
  let aborted = false;
  try {
    for (const id of sceneIds) {
      if (signal?.aborted) { aborted = true; break; }
      const scene = createUpstreamScene(id, { scale: resolutionScale });
      const evaluationSteps = upstreamEvaluationFrames(scene, { extended });
      const finalStep = Math.max(scene.steps - 1, ...evaluationSteps);
      const evaluated = new Set(evaluationSteps);
      const frameRecords = Object.fromEntries(modes.map(mode => [mode, []]));
      const configs = {}, detectors = new Map();
      let querySelection;
      let oracle;
      let scopeActive = false;
      const caseStart = performance.now();
      try {
        await onProgress({ stage: 'prepare', id, name: scene.name, vertices: scene.metadata.vertexCount, sceneIndex: cases.length, sceneCount: sceneIds.length });
        oracle = makeOracleWorker();
        await oracle.call('initialize', {
          mesh: { positions: scene.mesh.positions, faces: scene.mesh.faces, edges: scene.mesh.edges },
          options: {
            radius: scene.radius, localCreaseRadius: scene.localCreaseRadius, k: 4,
            vertexQueries: sampleQueryIds(scene.metadata.vertexCount, queryBudget, BENCHMARK_POLICY.seed),
            edgeQueries: sampleQueryIds(scene.metadata.edgeCount, queryBudget, BENCHMARK_POLICY.seed ^ 0xe11e),
          },
        });
        device.pushErrorScope('validation'); scopeActive = true;
        for (const mode of modes) {
          const detector = await createDetector(device, scene.mesh, {
            mode, radius: scene.radius, localCreaseRadius: scene.localCreaseRadius, measureGpuTime: true,
          });
          detectors.set(mode, detector); configs[mode] = detector.config;
          if (detector.config.mode !== mode) throw new Error('A cached detector module is stale. Reload the updated release.');
        }
        for (let step = 0; step <= finalStep; step++) {
          if (signal?.aborted) { aborted = true; break; }
          const positions = scene.positionsAt(step), outputs = [], observations = {};
          // Drain preceding unmeasured trajectory steps outside the wall timer.
          if (evaluated.has(step)) await device.queue.onSubmittedWorkDone();
          // Alternate order to avoid always measuring one mode second.
          const orderedModes = step & 1 ? [...modes].reverse() : modes;
          for (const mode of orderedModes) {
            const detector = detectors.get(mode);
            if (evaluated.has(step)) {
              const before = performance.now();
              const result = await detector.detect(positions);
              observations[mode] = {
                step, gpuMs: Number.isFinite(result.gpuMs) ? result.gpuMs : null,
                submissionAndReadbackMs: performance.now() - before,
                vtCount: result.vtCount, eeCount: result.eeCount,
                vtOverflow: result.vtOverflow, eeOverflow: result.eeOverflow,
                faceHashSaturation: result.faceHashSaturation, edgeHashSaturation: result.edgeHashSaturation,
                wideFaceFallbacks: result.wideFaceFallbacks, wideEdgeFallbacks: result.wideEdgeFallbacks,
              };
              outputs.push({ mode, vtPairs: result.vtPairs, eePairs: result.eePairs });
            } else {
              const packed = packPositions(positions, detector.vertexCount);
              device.queue.writeBuffer(detector.positionBuffer, 0, packed);
              const encoder = device.createCommandEncoder({ label: `${mode} trajectory step ${step}` });
              const token = detector.encode(encoder, detector.positionBuffer);
              device.queue.submit([encoder.finish()]);
              await token.releaseAfterSubmission();
            }
          }
          if (evaluated.has(step)) {
            const reference = await oracle.call('evaluate', { positions, outputs });
            for (const comparison of reference.comparisons) {
              const { mode, coverage, ...scores } = comparison;
              const { vertexQueries, edgeQueries, ...coverageSummary } = coverage;
              querySelection ||= { vertexQueries, edgeQueries, populationVertices: coverage.populationVertices, populationEdges: coverage.populationEdges };
              frameRecords[mode].push({ ...observations[mode], oracleMs: reference.oracleMs, ...scores, coverage: coverageSummary });
            }
            await onProgress({ stage: 'frame', id, name: scene.name, step, finalStep, sceneIndex: cases.length, sceneCount: sceneIds.length, observations, comparisons: reference.comparisons });
          }
          // Release the event loop even when intermediate frames need no readback.
          if (step % 4 === 3) await new Promise(resolve => setTimeout(resolve, 0));
        }
        await device.queue.onSubmittedWorkDone();
        const error = await device.popErrorScope(); scopeActive = false;
        if (error) throw new Error(error.message);
        const runs = modes.map(mode => summarizeRun(mode, frameRecords[mode], configs[mode]));
        const candidate = runs.find(run => run.mode === 'quality') || runs[0];
        const item = {
          id, name: scene.name, metadata: scene.metadata, querySelection, evaluationSteps, executedSteps: aborted ? null : finalStep + 1,
          elapsedMs: performance.now() - caseStart, aborted,
          passed: !aborted && candidate.targetMet && runs.every(run => run.valid),
          completed: !aborted, runs,
        };
        cases.push(item); await onProgress({ stage: 'case', item, sceneIndex: cases.length, sceneCount: sceneIds.length });
      } catch (error) {
        if (scopeActive) { try { await device.popErrorScope(); } catch { /* device lost */ } }
        const item = { id, name: scene.name, metadata: scene.metadata, querySelection, evaluationSteps, passed: false, completed: false, error: error.message || String(error), partialFrames: frameRecords };
        cases.push(item); await onProgress({ stage: 'case', item, sceneIndex: cases.length, sceneCount: sceneIds.length });
      } finally {
        oracle?.close();
        for (const detector of detectors.values()) detector.destroy();
      }
      if (aborted) break;
    }
  } finally { device.removeEventListener('uncapturederror', onError); }
  const completed = !aborted && cases.length === sceneIds.length && cases.every(item => item.completed) && uncapturedErrors.length === 0;
  const passed = completed && cases.every(item => item.passed);
  return {
    suite: BENCHMARK_POLICY.suite, generatedAt: new Date().toISOString(), profile, resolutionScale,
    extended, queryBudget, modes, policy: BENCHMARK_POLICY, source: UPSTREAM_SOURCE,
    passed, completed, aborted, summary: `${cases.filter(item => item.passed).length}/${sceneIds.length} scenes meet the candidate recall target`,
    elapsedMs: performance.now() - started, adapter: adapterInfo, userAgent: navigator.userAgent,
    timestampQueryEnabled: device.features.has('timestamp-query'),
    timingNote: 'GPU timestamps cover detector passes when supported. Wall times include upload, submission and full result readback. Statistics use evaluation frames, including the cold first frame; this is not the native Suite v3 timing protocol.',
    accuracyNote: 'The independent CPU AABB reference exhaustively considers targets for the recorded sampled query IDs. Unchecked query eligibility and whole-mesh recall are not implied. Global structural checks cover every returned pair.',
    uncapturedErrors, cases,
  };
}
