/*
 * FastCollision experimental WebGPU backend.
 * Copyright (c) 2026 FastCollision contributors. MIT; see ../../LICENSE.
 * Independent WGSL adaptation of upstream ST-kNN, with an additional edge hash.
 */
import { buildTopology, packPositions, INVALID_ID } from './topology.js?v=2.0.0-c';

const WORKGROUP_QUERY = 64;
const WORKGROUP_BUILD = 128;
const PARAMETER_BYTES = 96;
const COUNTER_BYTES = 32;

function positiveFloat(value, name) {
  const result = Math.fround(value);
  if (!Number.isFinite(result) || result <= 0 || !Number.isFinite(Math.fround(result * result))
    || Math.fround(result * result) === 0) {
    throw new RangeError(`${name} must be positive and have a finite, nonzero f32 square`);
  }
  return result;
}

function capacity(value, fallback, name) {
  const result = value ?? fallback;
  if (!Number.isSafeInteger(result) || result < 0 || result > 0xffffffff) {
    throw new RangeError(`${name} must be a nonnegative 32-bit integer`);
  }
  return result;
}

async function shaderSource() {
  const files = ['common.wgsl', 'st-knn.wgsl'];
  return (await Promise.all(files.map(async file => {
    const url = new URL(`./shaders/${file}`, import.meta.url);
    url.search = new URL(import.meta.url).search;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Cannot load ${file}: HTTP ${response.status}`);
    return response.text();
  }))).join('\n');
}

/**
 * A GPU-resident, approximate Top-4 VT/EE detector. No shader-f16 or subgroups.
 * encode() accepts positions as 16-byte vec4<f32> records. Submit the encoder
 * before readback(), reset(), or releaseAfterSubmission(). A fresh immutable
 * uniform snapshot makes multiple encode() calls in one submission safe.
 */
export async function createDetector(device, mesh, options = {}) {
  if (!device?.createBuffer || !device?.createComputePipelineAsync) {
    throw new TypeError('createDetector requires a WebGPU GPUDevice');
  }
  const topology = buildTopology(mesh);
  const { vertexCount, faceCount, edgeCount, edges } = topology;
  const mode = options.mode ?? 'quality';
  if (mode !== 'quality' && mode !== 'baseline') throw new RangeError('mode must be quality or baseline');
  const quality = mode === 'quality';
  const hashSlots = options.hashSlots ?? (quality ? 32 : 8);
  if (![8, 16, 32, 64].includes(hashSlots) || (!quality && hashSlots !== 8)) {
    throw new RangeError('hashSlots must be 8, 16, 32, or 64 (baseline requires 8)');
  }
  const trackingRadiusScale = options.trackingRadiusScale ?? (quality ? 2 : 1);
  if (!Number.isFinite(trackingRadiusScale) || trackingRadiusScale < 1 || trackingRadiusScale > 4
    || (!quality && trackingRadiusScale !== 1)) {
    throw new RangeError('trackingRadiusScale must be between 1 and 4 (baseline requires 1)');
  }
  const propagationRounds = options.propagationRounds ?? (quality ? 2 : 1);
  if (!Number.isInteger(propagationRounds) || propagationRounds < 1 || propagationRounds > 4
    || (!quality && propagationRounds !== 1)) {
    throw new RangeError('propagationRounds must be an integer from 1 to 4 (baseline requires 1)');
  }
  const reverseProposals = options.reverseProposals ?? quality;
  if (typeof reverseProposals !== 'boolean' || (!quality && reverseProposals)) {
    throw new RangeError('reverseProposals must be boolean (baseline requires false)');
  }
  const gpuTimingRequested = options.measureGpuTime === true;
  const gpuTimingSupported = device.features?.has('timestamp-query') === true;
  const gpuTimingEnabled = gpuTimingRequested && gpuTimingSupported;
  const timingBytes = gpuTimingEnabled ? 16 : 0;
  const defaultRadius = positiveFloat(options.radius ?? 0.0075, 'radius');
  positiveFloat(defaultRadius * trackingRadiusScale, 'tracking radius');
  const crease = Math.fround(options.localCreaseRadius ?? 0.0024);
  if (!Number.isFinite(crease) || crease < 0 || !Number.isFinite(Math.fround(crease * crease))) {
    throw new RangeError('localCreaseRadius must be a finite, nonnegative f32 value');
  }
  const maxVtPairs = capacity(options.maxVtPairs, Math.max(64, vertexCount * 4), 'maxVtPairs');
  const maxEePairs = capacity(options.maxEePairs, Math.max(64, edgeCount * 4), 'maxEePairs');
  let hashBuckets = 16384;
  while (hashBuckets < Math.max(faceCount, edgeCount) && hashBuckets < 131072) hashBuckets *= 2;
  if (options.hashBuckets !== undefined) {
    hashBuckets = options.hashBuckets;
    if (!Number.isSafeInteger(hashBuckets) || hashBuckets < 256 || hashBuckets > 131072
      || (hashBuckets & (hashBuckets - 1)) !== 0) {
      throw new RangeError('hashBuckets must be a power of two between 256 and 131072');
    }
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 7 || device.limits.maxComputeInvocationsPerWorkgroup < 128) {
    throw new Error('This detector needs seven storage bindings and 128 workgroup invocations');
  }
  const dispatchLimit = device.limits.maxComputeWorkgroupsPerDimension;
  const reverseWords = reverseProposals ? (vertexCount + edgeCount) * 4 : 0;
  const hashTableWords = hashBuckets * (hashSlots + 1) * 2;
  const clearInvocations = Math.max(hashBuckets, reverseWords);
  if (Math.ceil(Math.max(vertexCount, edgeCount) / WORKGROUP_QUERY) > dispatchLimit
    || Math.ceil(faceCount / WORKGROUP_BUILD) > dispatchLimit
    || Math.ceil(clearInvocations / WORKGROUP_BUILD) > dispatchLimit) {
    throw new RangeError('Mesh exceeds the one-dimensional dispatch limit');
  }
  const sizes = {
    positions: Math.max(16, vertexCount * 16),
    topology: Math.max(4, topology.packed.byteLength),
    hash: (hashTableWords + reverseWords * 2) * 4,
    candidates: Math.max(16, (vertexCount + edgeCount) * 16),
    vt: Math.max(8, maxVtPairs * 8),
    ee: Math.max(8, maxEePairs * 8),
  };
  for (const [name, size] of Object.entries(sizes)) {
    if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize) {
      throw new RangeError(`${name} buffer (${size} bytes) exceeds this device's limits`);
    }
  }
  const pairReadbackOffset = COUNTER_BYTES + timingBytes;
  const readbackBytes = pairReadbackOffset + maxVtPairs * 8 + maxEePairs * 8;
  if (readbackBytes > device.limits.maxBufferSize) throw new RangeError('Combined readback exceeds maxBufferSize');

  const module = device.createShaderModule({ label: 'FastCollision experimental ST-kNN', code: await shaderSource() });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter(message => message.type === 'error');
  if (errors.length) throw new Error(errors.map(message => `WGSL ${message.lineNum}:${message.linePos} ${message.message}`).join('\n'));
  const layout = device.createBindGroupLayout({ label: 'FastCollision packed bindings', entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: PARAMETER_BYTES } },
    ...[1, 2, 4].map(binding => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } })),
    ...[3, 5, 6, 7].map(binding => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } })),
  ] });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const names = ['clear', 'build_hash', 'query_vt', 'query_ee'];
  const created = await Promise.all(names.map(entryPoint => device.createComputePipelineAsync({
    label: `FastCollision ${entryPoint}`, layout: pipelineLayout, compute: { module, entryPoint },
  })));
  const pipelines = Object.fromEntries(names.map((name, index) => [name, created[index]]));
  const owned = [];
  const snapshots = new Set();
  let destroyed = false;
  let step = 0;
  let hasEncoded = false;
  let tail = Promise.resolve();
  const makeBuffer = (label, size, usage, initial) => {
    const buffer = device.createBuffer({ label, size, usage, mappedAtCreation: Boolean(initial) });
    if (initial) {
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(initial.buffer, initial.byteOffset, initial.byteLength));
      buffer.unmap();
    }
    owned.push(buffer);
    return buffer;
  };
  const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const positionBuffer = makeBuffer('FastCollision positions vec4', sizes.positions, storageUsage | GPUBufferUsage.VERTEX,
    packPositions(topology.positions, vertexCount));
  const topologyBuffer = makeBuffer('FastCollision packed topology', sizes.topology, storageUsage, topology.packed);
  const initialHash = reverseProposals ? new Uint32Array(sizes.hash / 4) : null;
  initialHash?.fill(INVALID_ID, hashTableWords);
  const hashBuffer = makeBuffer('FastCollision hash and reverse proposals', sizes.hash, storageUsage, initialHash);
  const emptyCandidates = new Uint32Array(sizes.candidates / 4).fill(INVALID_ID);
  const candidateBuffers = [0, 1].map(i => makeBuffer(`FastCollision candidates ${i}`, sizes.candidates, storageUsage, emptyCandidates));
  const vtPairsBuffer = makeBuffer('FastCollision VT pairs', sizes.vt, storageUsage);
  const eePairsBuffer = makeBuffer('FastCollision EE pairs', sizes.ee, storageUsage);
  const counterBuffer = makeBuffer('FastCollision counters', COUNTER_BYTES, storageUsage);
  const timestampQuery = gpuTimingEnabled ? device.createQuerySet({ label: 'FastCollision GPU timer', type: 'timestamp', count: 2 }) : null;
  if (timestampQuery) owned.push(timestampQuery);
  const timestampBuffer = gpuTimingEnabled ? makeBuffer('FastCollision resolved timestamps', 16,
    GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC) : null;
  const assertAlive = () => { if (destroyed) throw new Error('Detector has been destroyed'); };
  const serialize = task => {
    const operation = tail.then(task);
    tail = operation.catch(() => {});
    return operation;
  };

  function cellSize(radius) {
    return Math.max(radius, topology.averageEdgeLength, radius * 0.75 + topology.averageEdgeLength * 0.65, 1e-6);
  }

  function makeParameters(radius) {
    const data = new ArrayBuffer(PARAMETER_BYTES);
    const u = new Uint32Array(data), f = new Float32Array(data);
    u.set([vertexCount, faceCount, edgeCount, hashBuckets - 1]);
    f[4] = radius; f[5] = 1 / cellSize(radius); f[6] = crease * crease; u[7] = step;
    u[8] = maxVtPairs; u[9] = maxEePairs;
    u[10] = hashSlots; u[11] = Number(quality) | (Number(reverseProposals) << 1);
    const o = topology.offsets;
    u.set([o.faces, o.edges, o.faceEdges, o.neighborOffsets, o.neighborIds, o.vertexGraph, o.edgeGraph, o.faceGraph], 12);
    const trackingRadius = positiveFloat(radius * trackingRadiusScale, 'tracking radius');
    f[20] = trackingRadius * trackingRadius; u[21] = o.vertexFaceSeeds; u[22] = propagationRounds;
    const uniform = device.createBuffer({ label: `FastCollision immutable params ${step}`,
      size: PARAMETER_BYTES, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
    new Uint8Array(uniform.getMappedRange()).set(new Uint8Array(data));
    uniform.unmap();
    snapshots.add(uniform);
    return uniform;
  }

  function encode(encoder, sourcePositions = positionBuffer, overrides = {}) {
    assertAlive();
    const radius = positiveFloat(overrides.radius ?? defaultRadius, 'radius');
    if (!sourcePositions || sourcePositions.size < sizes.positions || !(sourcePositions.usage & GPUBufferUsage.STORAGE)) {
      throw new RangeError(`positionsBuffer must have STORAGE usage and at least ${sizes.positions} bytes of vec4<f32> records`);
    }
    const uniform = makeParameters(radius);
    const input = candidateBuffers[step & 1];
    const output = candidateBuffers[(step & 1) ^ 1];
    const bind = pairsBuffer => device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: uniform } },
      { binding: 1, resource: { buffer: sourcePositions, size: sizes.positions } },
      { binding: 2, resource: { buffer: topologyBuffer } },
      { binding: 3, resource: { buffer: hashBuffer } },
      { binding: 4, resource: { buffer: input } },
      { binding: 5, resource: { buffer: output } },
      { binding: 6, resource: { buffer: pairsBuffer } },
      { binding: 7, resource: { buffer: counterBuffer } },
    ] });
    const vtBindings = bind(vtPairsBuffer), eeBindings = bind(eePairsBuffer);
    const pass = encoder.beginComputePass({ label: 'FastCollision clear / hash / VT / EE',
      ...(timestampQuery ? { timestampWrites: { querySet: timestampQuery,
        beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {}),
    });
    pass.setBindGroup(0, vtBindings);
    pass.setPipeline(pipelines.clear);
    pass.dispatchWorkgroups(Math.ceil(clearInvocations / WORKGROUP_BUILD));
    pass.setPipeline(pipelines.build_hash);
    if (faceCount || edgeCount) pass.dispatchWorkgroups(Math.ceil(Math.max(faceCount, edgeCount) / WORKGROUP_BUILD));
    pass.setPipeline(pipelines.query_vt);
    if (vertexCount) pass.dispatchWorkgroups(Math.ceil(vertexCount / WORKGROUP_QUERY));
    pass.setBindGroup(0, eeBindings);
    pass.setPipeline(pipelines.query_ee);
    if (edgeCount) pass.dispatchWorkgroups(Math.ceil(edgeCount / WORKGROUP_QUERY));
    pass.end();
    if (timestampQuery) encoder.resolveQuerySet(timestampQuery, 0, 2, timestampBuffer, 0);
    const encodedStep = step;
    step = (step + 1) >>> 0;
    hasEncoded = true;
    return {
      step: encodedStep,
      // GPU-only integrations should call this AFTER submitting their encoder.
      // detect()/readback() already retire the snapshots they consume.
      async releaseAfterSubmission() {
        // Submitted work retains the resource until it is finished; destruction
        // here retires host ownership without forcing a CPU/GPU queue drain.
        uniform.destroy(); snapshots.delete(uniform);
      },
    };
  }

  async function readbackNow() {
    assertAlive();
    const completedSnapshots = [...snapshots];
    const staging = device.createBuffer({ label: 'FastCollision result readback', size: readbackBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder({ label: 'FastCollision result copies' });
    encoder.copyBufferToBuffer(counterBuffer, 0, staging, 0, COUNTER_BYTES);
    if (timestampBuffer) encoder.copyBufferToBuffer(timestampBuffer, 0, staging, COUNTER_BYTES, 16);
    if (maxVtPairs) encoder.copyBufferToBuffer(vtPairsBuffer, 0, staging, pairReadbackOffset, maxVtPairs * 8);
    if (maxEePairs) encoder.copyBufferToBuffer(eePairsBuffer, 0, staging, pairReadbackOffset + maxVtPairs * 8, maxEePairs * 8);
    device.queue.submit([encoder.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = staging.getMappedRange();
      const words = new Uint32Array(mapped);
      const counts = words.slice(0, 8);
      const vtCount = Math.min(counts[0], maxVtPairs), eeCount = Math.min(counts[1], maxEePairs);
      const eeStart = pairReadbackOffset / 4 + maxVtPairs * 2;
      let gpuMs = null;
      if (gpuTimingEnabled && hasEncoded) {
        const timestamps = new BigUint64Array(mapped, COUNTER_BYTES, 2);
        if (timestamps[1] >= timestamps[0]) gpuMs = Number(timestamps[1] - timestamps[0]) / 1e6;
      }
      return {
        vtPairs: words.slice(pairReadbackOffset / 4, pairReadbackOffset / 4 + vtCount * 2),
        eePairs: words.slice(eeStart, eeStart + eeCount * 2),
        vtCount, eeCount, vtOverflow: counts[2], eeOverflow: counts[3],
        vtAttempted: counts[0], eeAttempted: counts[1],
        faceHashSaturation: counts[4], edgeHashSaturation: counts[5],
        wideFaceFallbacks: counts[6], wideEdgeFallbacks: counts[7],
        gpuMs,
      };
    } finally {
      staging.destroy();
      for (const uniform of completedSnapshots) { uniform.destroy(); snapshots.delete(uniform); }
    }
  }

  return {
    vertexCount, faceCount, edgeCount, edges, positionBuffer,
    approximate: true,
    backend: 'st-knn-webgpu-experimental',
    config: { radius: defaultRadius, localCreaseRadius: crease, maxVtPairs, maxEePairs, hashBuckets,
      mode, hashSlots, trackingRadiusScale, propagationRounds, reverseProposals,
      maximumVertexValence: topology.maximumVertexValence,
      bufferBytes: { ...sizes, candidates: sizes.candidates * 2, counters: COUNTER_BYTES, timestamps: timingBytes },
      gpuTiming: { requested: gpuTimingRequested, supported: gpuTimingSupported, enabled: gpuTimingEnabled,
        reason: gpuTimingEnabled ? null : gpuTimingRequested ? 'timestamp-query was not enabled on this GPUDevice' : 'not requested' },
    },
    outputs: { vtPairs: vtPairsBuffer, eePairs: eePairsBuffer, counters: counterBuffer },
    encode,
    detect(positions, overrides = {}) {
      return serialize(async () => {
        assertAlive();
        const radius = positiveFloat(overrides.radius ?? defaultRadius, 'radius');
        const packed = packPositions(positions, vertexCount);
        // The grid uses signed 32-bit cells. Use a local origin for large worlds.
        const inverseCell = 1 / cellSize(radius);
        for (let v = 0; v < vertexCount; v++) {
          for (let axis = 0; axis < 3; axis++) {
            if (Math.abs(packed[v * 4 + axis] * inverseCell) >= 0x3fffffff) {
              throw new RangeError('Coordinates exceed the spatial hash range; subtract a local origin');
            }
          }
        }
        if (packed.byteLength) device.queue.writeBuffer(positionBuffer, 0, packed);
        const encoder = device.createCommandEncoder({ label: 'FastCollision standalone detection' });
        encode(encoder, positionBuffer, { radius });
        device.queue.submit([encoder.finish()]);
        return readbackNow();
      });
    },
    readback() { return serialize(readbackNow); },
    reset() {
      assertAlive();
      for (const buffer of candidateBuffers) device.queue.writeBuffer(buffer, 0, emptyCandidates);
      if (reverseProposals) device.queue.writeBuffer(hashBuffer, hashTableWords * 4,
        new Uint32Array(reverseWords * 2).fill(INVALID_ID));
      device.queue.writeBuffer(counterBuffer, 0, new Uint32Array(8));
      step = 0;
      hasEncoded = false;
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      for (const buffer of owned) buffer.destroy();
      for (const uniform of snapshots) uniform.destroy();
      snapshots.clear();
    },
  };
}
