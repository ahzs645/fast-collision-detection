import { buildEdges } from './oracle.js?v=2.0.0-b';

/** Small deterministic fixtures; these are not the upstream Suite v3 dataset. */
export const SCENE_NAMES = ['parallel-layers', 'folding-sheet', 'crossing-edges', 'degenerate', 'irregular', 'translated', 'empty'];

function resolution(size, fallback = 8) {
  const n = size == null ? fallback : Number(size);
  if (!Number.isInteger(n) || n < 2 || n > 128) throw new RangeError('Scene grid size must be an integer from 2 to 128');
  return n;
}

function grid(n, position, diagonal = () => false) {
  const positions = [], faces = [];
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) positions.push(...position(x, y));
  for (let y = 0; y + 1 < n; y++) {
    for (let x = 0; x + 1 < n; x++) {
      const a = y * n + x, b = a + 1, c = a + n, d = c + 1;
      if (diagonal(x, y)) faces.push(a, b, c, b, d, c);
      else faces.push(a, b, d, a, d, c);
    }
  }
  return { positions, faces };
}

function finish(name, positions, faces, animate, options = {}) {
  const mesh = { positions: Float32Array.from(positions), faces: Uint32Array.from(faces) };
  mesh.edges = buildEdges(mesh.faces);
  return {
    name, mesh, radius: 0.0075, localCreaseRadius: 0.0024, ...options,
    positionsAt(step = 0) {
      if (!Number.isFinite(step)) throw new TypeError('step must be finite');
      const result = new Float32Array(mesh.positions);
      if (animate) animate(result, step);
      return result;
    },
  };
}

function parallelLayers(size) {
  const n = resolution(size), span = 0.24;
  const bottom = grid(n, (x, y) => [span * x / (n - 1) - span / 2, span * y / (n - 1) - span / 2, 0]);
  const top = grid(n, (x, y) => [span * x / (n - 1) - span / 2 + 0.0013, span * y / (n - 1) - span / 2 + 0.0007, 0.004]);
  const count = n * n;
  return finish('parallel-layers', [...bottom.positions, ...top.positions], [...bottom.faces, ...top.faces.map(v => v + count)], (p, step) => {
    for (let v = count; v < count * 2; v++) {
      p[v * 3] += 0.004 * Math.sin(step * 0.31);
      p[v * 3 + 2] += 0.001 * Math.sin(step * 0.19);
    }
  }, { description: 'Two disconnected sheets slide across each other at a small gap.' });
}

function foldingSheet(size) {
  const n = resolution(size, 12), span = 0.24;
  const g = grid(n, (x, y) => [span * x / (n - 1) - span / 2, span * y / (n - 1) - span / 2, 0]);
  return finish('folding-sheet', g.positions, g.faces, (p, step) => {
    const angle = Math.PI - 0.04 + 0.018 * Math.sin(step * 0.29);
    for (let v = 0; v < p.length / 3; v++) {
      const x = g.positions[v * 3];
      if (x > 0) { p[v * 3] = x * Math.cos(angle); p[v * 3 + 2] = x * Math.sin(angle); }
    }
  }, { description: 'One connected sheet folds almost back onto itself; the crease guard remains active.' });
}

function crossingEdges() {
  const width = 0.001, length = 0.12;
  const positions = [
    -length, -width, 0, length, -width, 0, length, width, 0, -length, width, 0,
    -width, -length, 0.0008, width, -length, 0.0008, width, length, 0.0008, -width, length, 0.0008,
  ];
  return finish('crossing-edges', positions, [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], (p, step) => {
    const angle = 0.07 * Math.sin(step * 0.4), c = Math.cos(angle), s = Math.sin(angle);
    for (let v = 4; v < 8; v++) {
      const x = positions[v * 3], y = positions[v * 3 + 1];
      p[v * 3] = x * c - y * s;
      p[v * 3 + 1] = x * s + y * c;
    }
  }, { radius: 0.003, description: 'Long thin triangles cross away from their endpoints; stresses edge contacts and coarse primitive discovery.' });
}

function degenerate() {
  return finish('degenerate', [
    0, 0, 0, 0.1, 0, 0, 0.05, 0, 0,
    0.05, 0.001, 0, 0.05, 0.002, 0, 0.05, 0.003, 0,
    0.05, 0, 0.001, 0.05, 0, 0.001, 0.05, 0, 0.001,
  ], [0, 1, 2, 3, 3, 4, 6, 7, 8], (p, step) => {
    p[5 * 3 + 2] = 0.0003 * Math.sin(step);
  }, { radius: 0.005, description: 'Collinear and collapsed triangles, a repeated index, point edges, and an isolated query vertex.' });
}

function random(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function irregular(size) {
  const n = resolution(size), rng = random(0x614c92e3), count = n * n;
  const layers = [];
  for (let layer = 0; layer < 2; layer++) {
    layers.push(grid(n, (x, y) => [
      0.24 * x / (n - 1) - 0.12 + (rng() - 0.5) * 0.006,
      0.24 * y / (n - 1) - 0.12 + (rng() - 0.5) * 0.006,
      layer * 0.003 + 0.0003 * Math.sin(x + y),
    ], () => rng() < 0.5));
  }
  const oldPositions = [...layers[0].positions, ...layers[1].positions];
  const oldFaces = [...layers[0].faces, ...layers[1].faces.map(v => v + count)];
  const permutation = Array.from({ length: count * 2 }, (_, i) => i);
  for (let i = permutation.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [permutation[i], permutation[j]] = [permutation[j], permutation[i]];
  }
  const oldToNew = new Uint32Array(permutation.length), positions = [], upper = [];
  for (let i = 0; i < permutation.length; i++) {
    const old = permutation[i]; oldToNew[old] = i;
    positions.push(...oldPositions.slice(old * 3, old * 3 + 3));
    if (old >= count) upper.push(i);
  }
  const triangles = Array.from({ length: oldFaces.length / 3 }, (_, i) => oldFaces.slice(i * 3, i * 3 + 3).map(v => oldToNew[v]));
  for (let i = triangles.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [triangles[i], triangles[j]] = [triangles[j], triangles[i]];
  }
  return finish('irregular', positions, triangles.flat(), (p, step) => {
    for (const v of upper) { p[v * 3] += Math.sin(step * 0.2) * 0.003; p[v * 3 + 2] += Math.cos(step * 0.3) * 0.0004; }
  }, { description: 'Jittered sheets with mixed triangulation and deterministic shuffled vertex and face IDs.' });
}

function translated(size) {
  const base = parallelLayers(size), offset = [64, -32, 16];
  const move = (positions) => Float32Array.from(positions, (value, i) => value + offset[i % 3]);
  return {
    ...base, name: 'translated', mesh: { ...base.mesh, positions: move(base.mesh.positions) },
    positionsAt: (step = 0) => move(base.positionsAt(step)),
    description: 'The parallel-layer scene shifted by (64, -32, 16); checks sensitivity to the world origin.',
  };
}

/** `size` is grid width, not an approximate total vertex count. */
export function createScene(name = 'parallel-layers', size) {
  switch (name) {
    case 'parallel-layers': case 'parallel': case 'layers': return parallelLayers(size);
    case 'folding-sheet': case 'fold': case 'folding': return foldingSheet(size);
    case 'crossing-edges': case 'crossing': return crossingEdges();
    case 'degenerate': return degenerate();
    case 'irregular': return irregular(size);
    case 'translated': return translated(size);
    case 'empty': return finish('empty', [], [], null, { description: 'An empty mesh is a valid zero-contact input.' });
    case 'invalid': return {
      name: 'invalid', mesh: { positions: new Float32Array(9), faces: new Uint32Array([0, 1, 99]) },
      positionsAt: () => new Float32Array(9), radius: 0.0075, localCreaseRadius: 0.0024,
      description: 'Intentionally invalid face index; construction must reject this fixture.',
    };
    default: throw new RangeError(`Unknown scene: ${name}`);
  }
}
