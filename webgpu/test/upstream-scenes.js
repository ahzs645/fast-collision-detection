/** Suite v3 geometry and motion port; source and numerical limits below. */
import { buildEdges } from './oracle.js?v=2.0.0-a';

export const UPSTREAM_SOURCE = Object.freeze({
  repository: 'https://github.com/LuckyIYI/fast-collision-detection',
  commit: '970566411c6a435bb3719e8490dbc93eb35493de',
  path: 'cuda/bench/main.cpp',
  generator: 'makeScenarios',
  dt: 1 / 300,
  arithmetic: 'Same formulas and exact 64-bit PRNG/topology; JavaScript binary64 intermediates, Float32 coordinates. Not bitwise native motion parity.',
  evaluation: 'Per-frame nearest-four scoring. The native scoreboard uses a three-substep temporal window; its percentages are not directly comparable.',
});

const descriptor = (id, name, originalVertices, originalFaces, dimensions, evalSteps = [15, 20, 25, 29], radius = 0.0075, steps = 30) => Object.freeze({ id, name, originalVertices, originalFaces, dimensions, evalSteps, radius, steps });
export const UPSTREAM_SCENES = Object.freeze([
  descriptor('shear-8k', '8K Two-Layer Shear', 8192, 15876, [64, 64, 2]),
  descriptor('impact-8k', '8K Folding Impact', 8192, 15876, [64, 64, 2], [18, 22, 26, 29]),
  descriptor('fold-8k', '8K Single-Layer Fold', 8100, 15842, [90, 90, 1]),
  descriptor('rotated-8k', '8K Rotated Crossing', 8192, 15876, [64, 64, 2], [15, 20, 25, 29], 0.005),
  descriptor('shear-32k', '32K Two-Layer Shear', 32768, 64516, [128, 128, 2], [15, 20, 24], 0.0075, 25),
  descriptor('fold-32k', '32K Single-Layer Fold', 32400, 64082, [180, 180, 1], [15, 20, 24], 0.0075, 25),
  descriptor('twist-8k', '8K Tight Twist', 8100, 15842, [90, 90, 1], [18, 22, 26, 29]),
  descriptor('flick-8k', '8K Fast Flick', 8192, 15876, [64, 64, 2]),
  descriptor('coarse-crossing', 'Coarse X-Crossing', 1152, 2116, [24, 24, 2]),
  descriptor('unstructured-fold', '10K Unstructured Fold', 10000, 19602, [100, 100, 1]),
  descriptor('irregular-sleeve', '12K Irregular Sleeve', 12000, 23760, [120, 100, 1]),
  descriptor('coarse-on-fine', 'Coarse-on-Fine Contact', 8884, 17300, [28, 28, 90, 90]),
]);

const f32 = Math.fround;
const PI = f32(Math.PI);
const DT = f32(1 / 300);
const FLOAT_UNIT = 1 / 16777216;
const MASK64 = (1n << 64n) - 1n;
function random64(seed) {
  let state = BigInt(seed);
  const next = () => { state = (state * 6364136223846793005n + 1442695040888963407n) & MASK64; return Number(state >> 32n); };
  return { next, unit: () => (next() >>> 8) * FLOAT_UNIT };
}

function grid(nx, nz, { size = 0.6, layers = 1, gap = 0, seed = null } = {}) {
  size = f32(size); gap = f32(gap);
  const positions = new Float32Array(nx * nz * layers * 3), faces = [];
  const rng = seed == null ? null : random64(seed), dx = f32(size / (nx - 1)), dz = f32(size / (nz - 1));
  for (let layer = 0; layer < layers; layer++) {
    const base = layer * nx * nz;
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
      const offset = (base + j * nx + i) * 3;
      let x = f32(f32(f32(i / (nx - 1)) - 0.5) * size);
      let z = f32(f32(f32(j / (nz - 1)) - 0.5) * size);
      if (rng) {
        x = f32(x + ((j & 1) ? f32(0.5 * dx) : 0));
        if (i > 0 && i < nx - 1 && j > 0 && j < nz - 1) {
          x = f32(x + f32(f32(f32(rng.unit() - 0.5) * f32(0.44)) * dx));
          z = f32(z + f32(f32(f32(rng.unit() - 0.5) * f32(0.44)) * dz));
        }
      }
      positions[offset] = x; positions[offset + 1] = layer * gap; positions[offset + 2] = z;
    }
    for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const a = base + j * nx + i, b = a + 1, c = a + nx, d = c + 1;
      if (rng && (rng.next() & 1)) faces.push(a, c, d, a, d, b);
      else faces.push(a, c, b, b, c, d);
    }
  }
  return { positions, faces: Uint32Array.from(faces) };
}

function shuffleMesh(mesh, seed) {
  const rng = random64(seed), count = mesh.positions.length / 3, faceCount = mesh.faces.length / 3;
  const permutation = Uint32Array.from({ length: count }, (_, i) => i), oldToNew = new Uint32Array(count);
  for (let i = count - 1; i >= 1; i--) { const j = rng.next() % (i + 1); [permutation[i], permutation[j]] = [permutation[j], permutation[i]]; }
  const positions = new Float32Array(mesh.positions.length);
  for (let v = 0; v < count; v++) { oldToNew[permutation[v]] = v; positions.set(mesh.positions.subarray(3 * permutation[v], 3 * permutation[v] + 3), 3 * v); }
  const faceOrder = Uint32Array.from({ length: faceCount }, (_, i) => i);
  for (let i = faceCount - 1; i >= 1; i--) { const j = rng.next() % (i + 1); [faceOrder[i], faceOrder[j]] = [faceOrder[j], faceOrder[i]]; }
  const faces = new Uint32Array(mesh.faces.length);
  for (let f = 0; f < faceCount; f++) for (let k = 0; k < 3; k++) faces[3 * f + k] = oldToNew[mesh.faces[3 * faceOrder[f] + k]];
  return { positions, faces, permutation };
}

function rotate(x, y, z) {
  const ca = f32(0.70710678), sa = ca, cb = f32(0.86602540), sb = 0.5;
  const x1 = x * ca - y * sa, y1 = x * sa + y * ca;
  return [x1, y1 * cb - z * sb, y1 * sb + z * cb];
}

function sleeve(nPhi, nZ) {
  const rng = random64(0x51a00011), radius = f32(0.055), length = f32(0.42);
  const dPhi = f32(f32(2 * PI) / nPhi), dZ = f32(length / (nZ - 1));
  const positions = new Float32Array(nPhi * nZ * 3), theta = new Float32Array(nPhi * nZ), zValues = new Float32Array(nPhi * nZ), faces = [];
  for (let j = 0; j < nZ; j++) for (let i = 0; i < nPhi; i++) {
    let phi = f32(f32(i * dPhi) + ((j & 1) ? f32(0.5 * dPhi) : 0));
    let z = f32(f32(f32(j / (nZ - 1)) - 0.5) * length);
    if (j > 0 && j < nZ - 1) {
      phi = f32(phi + f32(f32(f32(rng.unit() - 0.5) * f32(0.40)) * dPhi));
      z = f32(z + f32(f32(f32(rng.unit() - 0.5) * f32(0.40)) * dZ));
    }
    const v = j * nPhi + i;
    theta[v] = phi; zValues[v] = z;
    positions.set([radius * f32(Math.cos(phi)), radius * f32(Math.sin(phi)), z], 3 * v);
  }
  for (let j = 0; j < nZ - 1; j++) for (let i = 0; i < nPhi; i++) {
    const next = (i + 1) % nPhi, a = j * nPhi + i, b = j * nPhi + next, c = (j + 1) * nPhi + i, d = (j + 1) * nPhi + next;
    if (rng.next() & 1) faces.push(a, c, d, a, d, b); else faces.push(a, c, b, b, c, d);
  }
  return { ...shuffleMesh({ positions, faces: Uint32Array.from(faces) }, 0x51a01011), theta, zValues };
}

/** scale changes grid resolution linearly, preserving dimensions in metres and motion. */
export function createUpstreamScene(id = 'shear-8k', { scale = 1 } = {}) {
  const spec = UPSTREAM_SCENES.find(s => s.id === id || s.name === id);
  if (!spec) throw new RangeError(`Unknown upstream scene: ${id}`);
  if (!Number.isFinite(scale) || scale <= 0 || scale > 1) throw new RangeError('scale must be in (0, 1]');
  const resolution = n => Math.max(2, Math.round(n * scale));
  const dimensions = spec.dimensions.map((value, index) => index > 1 && spec.id !== 'coarse-on-fine' ? value : resolution(value));
  let mesh, original, coarseCount = 0;
  const n = resolution(spec.dimensions[0]);
  if (spec.id === 'irregular-sleeve') { dimensions[0] = Math.max(3, dimensions[0]); mesh = sleeve(dimensions[0], dimensions[1]); }
  else if (spec.id === 'unstructured-fold') mesh = shuffleMesh(grid(n, n, { seed: 0x51a00010 }), 0x51a01010);
  else if (spec.id === 'coarse-on-fine') {
    const a = grid(dimensions[0], dimensions[1], { seed: 0x51a00012 });
    const b = grid(dimensions[2], dimensions[3], { seed: 0x51a00013 });
    for (let v = 0; v < b.positions.length / 3; v++) b.positions[3 * v + 1] = 0.0038;
    coarseCount = a.positions.length / 3;
    const positions = new Float32Array(a.positions.length + b.positions.length), faces = new Uint32Array(a.faces.length + b.faces.length);
    positions.set(a.positions); positions.set(b.positions, a.positions.length); faces.set(a.faces); faces.set(b.faces.map(v => v + coarseCount), a.faces.length);
    mesh = shuffleMesh({ positions, faces }, 0x51a01012);
  } else {
    const layers = ['fold-8k', 'fold-32k', 'twist-8k'].includes(spec.id) ? 1 : 2;
    mesh = grid(n, n, { layers, size: spec.id === 'rotated-8k' ? 0.42 : 0.6, gap: spec.id === 'rotated-8k' ? 0.0032 : spec.id === 'coarse-crossing' ? 0.0035 : 0.0045 });
    dimensions[2] = layers;
    if (spec.id === 'rotated-8k') {
      original = new Float32Array(mesh.positions);
      for (let v = 0; v < mesh.positions.length / 3; v++) mesh.positions.set(rotate(...original.subarray(3 * v, 3 * v + 3)), 3 * v);
    }
  }
  mesh.edges = buildEdges(mesh.faces);
  const rest = mesh.positions, vertexCount = rest.length / 3;
  const result = {
    ...spec, mesh, radius: f32(spec.radius), localCreaseRadius: f32(0.0024),
    metadata: { source: UPSTREAM_SOURCE, resolutionScale: scale, dimensions, originalResolution: scale === 1, vertexCount, faceCount: mesh.faces.length / 3, edgeCount: mesh.edges.length / 2, nativeSteps: spec.steps, nativeEvalSteps: [...spec.evalSteps], extendedStepsAreExtrapolations: true },
    positionsAt(step = 0) {
      if (!Number.isFinite(step) || step < 0) throw new RangeError('step must be finite and nonnegative');
      const t = f32(f32(step) * DT), out = new Float32Array(rest);
      for (let v = 0; v < vertexCount; v++) {
        const x = rest[3 * v], y = rest[3 * v + 1], z = rest[3 * v + 2];
        const sign = v < vertexCount / 2 ? 1 : -1;
        switch (spec.id) {
          case 'shear-8k': case 'shear-32k':
            out.set([x + sign * 0.15 * t, y + 0.0032 * Math.sin(12 * x + 18 * t * sign) * Math.cos(10 * z), z + sign * 0.08 * Math.sin(6 * t)], 3 * v); break;
          case 'impact-8k':
            if (v >= vertexCount / 2) out[3 * v + 1] = y + Math.max(0, 0.016 - 0.35 * t) + 0.0022 * Math.sin(14 * x + 22 * t) * Math.cos(10 * z); break;
          case 'fold-8k': case 'fold-32k': case 'unstructured-fold': {
            const unstructured = spec.id === 'unstructured-fold', bend = unstructured ? f32(0.0024) : f32(0.0022);
            const slide = unstructured ? 0.07 * Math.sin(11 * t) : 0.06 * Math.sin(10 * t);
            if (x < -bend) { out[3 * v] = -x - bend; out[3 * v + 1] = unstructured ? 0.001 * Math.sin(12 * x - 14 * t) * Math.cos(9 * z) : 0; }
            else if (x <= bend) { const angle = ((x + bend) / (2 * bend)) * PI; out[3 * v] = -Math.sin(angle) * bend; out[3 * v + 1] = (1 - Math.cos(angle)) * bend; }
            else { out[3 * v] = x - bend + slide; out[3 * v + 1] = 2 * bend + (unstructured ? 0.002 * Math.sin(15 * x + 18 * t) * Math.cos(11 * z) : 0.0018 * Math.sin(14 * x + 16 * t) * Math.cos(10 * z)); }
            out[3 * v + 2] = z + (unstructured ? 0.015 * Math.sin(8 * t) : 0); break;
          }
          case 'rotated-8k': {
            const bx = original[3 * v], by = original[3 * v + 1], bz = original[3 * v + 2];
            out.set(rotate(bx + sign * 0.24 * t, by + 0.0022 * Math.sin(18 * bx + 26 * t * sign) * Math.cos(14 * bz), bz - sign * 0.16 * t), 3 * v); break;
          }
          case 'twist-8k': {
            const u = (x + f32(0.3)) / f32(0.15), pleat = Math.min(3, Math.max(0, Math.floor(u))), frac = u - pleat;
            const localX = ((pleat & 1) === 0 ? frac - 0.5 : 0.5 - frac) * 0.14, localY = (pleat - 1.5) * 0.0038 + 0.0012 * Math.sin(20 * z + 15 * t);
            const angle = 14 * t * (z / 0.3), c = Math.cos(angle), s = Math.sin(angle), pinch = 1 - 0.18 * (1 - (z / 0.3) ** 2) * Math.min(1, t * 10);
            out.set([(c * localX - s * localY) * pinch, (s * localX + c * localY) * pinch, z], 3 * v); break;
          }
          case 'flick-8k':
            out.set([x + sign * 1.2 * t, y + 0.003 * Math.sin(16 * x + 65 * t * sign) * Math.cos(12 * z), z + sign * 0.45 * Math.sin(28 * t)], 3 * v); break;
          case 'coarse-crossing': {
            if (v < vertexCount / 2) out.set([x + 0.18 * t, y + 0.0016 * Math.sin(10 * x + 16 * t), z], 3 * v);
            else { const c = f32(0.70710678), rx = c * x - c * z, rz = c * x + c * z; out.set([rx - 0.18 * t, y + 0.0016 * Math.cos(10 * rz - 16 * t), rz], 3 * v); } break;
          }
          case 'irregular-sleeve': {
            const oldV = mesh.permutation[v], phi0 = mesh.theta[oldV], z0 = mesh.zValues[oldV], zNorm = z0 / 0.21, collapse = Math.min(1, t * 12);
            const angle = 5.5 * t * zNorm, envelope = 1 - 0.65 * zNorm * zNorm, pinchX = 1 - 0.92 * collapse * envelope, pinchY = 1 + 0.35 * collapse * envelope;
            const ripple = 0.0028 * Math.sin(24 * z0 + 18 * t) * Math.cos(3 * phi0), rx = (0.055 * pinchX + ripple) * Math.cos(phi0), ry = (0.055 * pinchY + ripple) * Math.sin(phi0), c = Math.cos(angle), s = Math.sin(angle);
            out.set([c * rx - s * ry, s * rx + c * ry, z0 * (1 - 0.18 * collapse) + 0.003 * Math.sin(2 * phi0 + 10 * t)], 3 * v); break;
          }
          case 'coarse-on-fine': {
            const side = mesh.permutation[v] < coarseCount ? 1 : -1;
            out.set([x + side * 0.16 * t, y + 0.0024 * Math.sin(12 * x + 18 * t * side) * Math.cos(10 * z), z + side * 0.09 * Math.sin(7 * t)], 3 * v); break;
          }
        }
      }
      return out;
    },
  };
  return result;
}

/** Run all intervening steps, evaluating cold frames plus the original native schedule. */
export function upstreamEvaluationFrames(scene, { extended = false } = {}) {
  return [...new Set([0, 1, 2, ...scene.evalSteps, ...(extended ? [32, 64] : [])])].sort((a, b) => a - b);
}
