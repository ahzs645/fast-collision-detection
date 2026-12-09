/**
 * Conservative CPU AABB hierarchy for larger-scene reference queries.
 * This is independent of the GPU's lossy spatial hash. It reuses the separately
 * tested binary64 geometry functions from the exhaustive CPU oracle.
 * Sampling selects queries only: every eligible target for a selected query is
 * considered, with no candidate cap. Unselected queries make no recall claim.
 */
import { buildEdges, pointTriangleDistanceSq, segmentSegmentDistanceSq, compareContacts } from './oracle.js?v=2.0.0-c';

export function sampleQueryIds(population, limit = 256, seed = 0x91e10da5) {
  if (!Number.isInteger(population) || population < 0 || !Number.isInteger(limit) || limit < 0) throw new RangeError('Population and sample limit must be nonnegative integers');
  const count = Math.min(population, limit), result = new Uint32Array(count);
  let state = seed >>> 0;
  for (let i = 0; i < count; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    // Partition integer IDs first. Flooring a sample from continuous strata can
    // map both sides of a fractional boundary to the same integer query ID.
    const start = Math.floor(i * population / count);
    const end = Math.floor((i + 1) * population / count);
    result[i] = start + Math.floor((state / 0x100000000) * (end - start));
  }
  return result;
}

function queryIds(values, population, name) {
  if (values == null) return Uint32Array.from({ length: population }, (_, i) => i);
  const unique = new Set();
  for (const id of values) {
    if (!Number.isInteger(id) || id < 0 || id >= population) throw new RangeError(`${name} contains an out-of-range query ID`);
    if (unique.has(id)) throw new RangeError(`${name} contains a duplicate query ID`);
    unique.add(id);
  }
  return Uint32Array.from(unique).sort();
}

function makeBounds(points, indices, width) {
  const result = new Float64Array(indices.length / width * 6);
  for (let p = 0; p < indices.length / width; p++) {
    const b = p * 6;
    result[b] = result[b + 1] = result[b + 2] = Infinity;
    result[b + 3] = result[b + 4] = result[b + 5] = -Infinity;
    for (let k = 0; k < width; k++) {
      const point = points[indices[p * width + k]];
      for (let axis = 0; axis < 3; axis++) { result[b + axis] = Math.min(result[b + axis], point[axis]); result[b + 3 + axis] = Math.max(result[b + 3 + axis], point[axis]); }
    }
  }
  return result;
}

function buildHierarchy(bounds) {
  const count = bounds.length / 6, ids = Uint32Array.from({ length: count }, (_, i) => i), nodes = [];
  if (!count) return { nodes, ids, bounds };
  const centroid = (id, axis) => bounds[6 * id + axis] + bounds[6 * id + axis + 3];
  const partition = (start, end, middle, axis) => {
    let left = start, right = end - 1;
    while (left < right) {
      const pivot = centroid(ids[(left + right) >>> 1], axis);
      let i = left, j = right;
      while (i <= j) {
        while (centroid(ids[i], axis) < pivot) i++;
        while (centroid(ids[j], axis) > pivot) j--;
        if (i <= j) { const swap = ids[i]; ids[i++] = ids[j]; ids[j--] = swap; }
      }
      if (middle <= j) right = j;
      else if (middle >= i) left = i;
      else break;
    }
  };
  const build = (start, end) => {
    const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let i = start; i < end; i++) for (let axis = 0; axis < 3; axis++) {
      box[axis] = Math.min(box[axis], bounds[6 * ids[i] + axis]);
      box[axis + 3] = Math.max(box[axis + 3], bounds[6 * ids[i] + axis + 3]);
    }
    const index = nodes.length, node = { box, start, end, left: -1, right: -1 }; nodes.push(node);
    if (end - start > 8) {
      const spans = [box[3] - box[0], box[4] - box[1], box[5] - box[2]], axis = spans[1] > spans[0] ? (spans[2] > spans[1] ? 2 : 1) : (spans[2] > spans[0] ? 2 : 0);
      const middle = (start + end) >>> 1;
      partition(start, end, middle, axis);
      node.left = build(start, middle); node.right = build(middle, end);
    }
    return index;
  };
  build(0, count);
  return { nodes, ids, bounds };
}

function overlap(a, b, offset = 0) {
  return a[0] <= b[offset + 3] && a[3] >= b[offset] && a[1] <= b[offset + 4] && a[4] >= b[offset + 1] && a[2] <= b[offset + 5] && a[5] >= b[offset + 2];
}

function visitHierarchy(tree, box, visit) {
  if (!tree.nodes.length) return;
  const stack = [0];
  while (stack.length) {
    const node = tree.nodes[stack.pop()];
    if (!overlap(box, node.box)) continue;
    if (node.left >= 0) { stack.push(node.left, node.right); continue; }
    for (let i = node.start; i < node.end; i++) { const id = tree.ids[i]; if (overlap(box, tree.bounds, 6 * id)) visit(id); }
  }
}

function summarize(all, k) {
  const pairs = [], distances = [];
  let allCount = 0;
  for (let query = 0; query < all.length; query++) {
    all[query].sort((a, b) => a.distanceSq - b.distanceSq || a.target - b.target);
    allCount += all[query].length;
    for (const hit of all[query].slice(0, k)) { pairs.push(query, hit.target); distances.push(hit.distanceSq); }
  }
  return { pairs: Uint32Array.from(pairs), distances: Float64Array.from(distances), allCount };
}

export function spatialOracleContacts(mesh, positions = mesh.positions, config = {}) {
  const options = { radius: 0.0075, k: 4, localCreaseRadius: 0.0024, ...config };
  if (!positions || !mesh.positions || positions.length % 3 || positions.length !== mesh.positions.length) throw new TypeError('positions must match the mesh xyz array');
  const vertexCount = positions.length / 3;
  let maxCoordinate = 0;
  for (const p of positions) { if (!Number.isFinite(p)) throw new TypeError('positions must be finite'); maxCoordinate = Math.max(maxCoordinate, Math.abs(p)); }
  if (!mesh.faces || mesh.faces.length % 3) throw new TypeError('faces must contain triplets');
  for (const index of mesh.faces) if (!Number.isInteger(index) || index < 0 || index >= vertexCount) throw new RangeError('face index out of range');
  if (mesh.edges != null) {
    if (mesh.edges.length % 2) throw new TypeError('edges must contain pairs');
    for (const index of mesh.edges) if (!Number.isInteger(index) || index < 0 || index >= vertexCount) throw new RangeError('edge index out of range');
  }
  const edges = mesh.edges == null ? buildEdges(mesh.faces) : Uint32Array.from(mesh.edges);
  if (!(options.radius > 0) || !Number.isFinite(options.radius) || !(options.localCreaseRadius >= 0) || !Number.isFinite(options.localCreaseRadius) || !Number.isInteger(options.k) || options.k < 1) throw new RangeError('Invalid reference query configuration');
  const faceCount = mesh.faces.length / 3, edgeCount = edges.length / 2;
  const vertexQueries = queryIds(options.vertexQueries, vertexCount, 'vertexQueries'), edgeQueries = queryIds(options.edgeQueries, edgeCount, 'edgeQueries');
  const points = Array.from({ length: vertexCount }, (_, v) => [positions[3 * v], positions[3 * v + 1], positions[3 * v + 2]]);
  const ring = Array.from({ length: vertexCount }, () => new Set());
  for (let e = 0; e < edgeCount; e++) { const a = edges[2 * e], b = edges[2 * e + 1]; ring[a].add(b); ring[b].add(a); }
  const faceTree = buildHierarchy(makeBounds(points, mesh.faces, 3)), edgeTree = buildHierarchy(makeBounds(points, edges, 2));
  const vtAll = Array.from({ length: vertexCount }, () => []), eeAll = Array.from({ length: edgeCount }, () => []);
  const radiusSq = options.radius ** 2, creaseSq = options.localCreaseRadius ** 2;
  // Conservative padding affects broad phase only. Geometric eligibility below
  // still uses the exact requested radius and crease comparisons.
  const expandedRadius = options.radius + Math.max(1e-12, maxCoordinate * Number.EPSILON * 8);
  let candidateVt = 0, candidateEe = 0;
  for (const v of vertexQueries) {
    const p = points[v], box = [p[0] - expandedRadius, p[1] - expandedRadius, p[2] - expandedRadius, p[0] + expandedRadius, p[1] + expandedRadius, p[2] + expandedRadius];
    visitHierarchy(faceTree, box, f => {
      candidateVt++;
      const a = mesh.faces[3 * f], b = mesh.faces[3 * f + 1], c = mesh.faces[3 * f + 2];
      if (a === v || b === v || c === v) return;
      const distanceSq = pointTriangleDistanceSq(p, points[a], points[b], points[c]);
      if (distanceSq >= radiusSq || ((ring[v].has(a) || ring[v].has(b) || ring[v].has(c)) && distanceSq >= creaseSq)) return;
      vtAll[v].push({ target: f, distanceSq });
    });
  }
  for (const e of edgeQueries) {
    const a = edges[2 * e], b = edges[2 * e + 1], eb = edgeTree.bounds.subarray(6 * e, 6 * e + 6);
    const box = [eb[0] - expandedRadius, eb[1] - expandedRadius, eb[2] - expandedRadius, eb[3] + expandedRadius, eb[4] + expandedRadius, eb[5] + expandedRadius];
    visitHierarchy(edgeTree, box, other => {
      if (other <= e) return;
      candidateEe++;
      const c = edges[2 * other], d = edges[2 * other + 1];
      if (a === c || a === d || b === c || b === d) return;
      const distanceSq = segmentSegmentDistanceSq(points[a], points[b], points[c], points[d]);
      if (distanceSq >= radiusSq || ((ring[a].has(c) || ring[a].has(d) || ring[b].has(c) || ring[b].has(d)) && distanceSq >= creaseSq)) return;
      eeAll[e].push({ target: other, distanceSq });
    });
  }
  const vt = summarize(vtAll, options.k), ee = summarize(eeAll, options.k);
  const coverage = {
    kind: vertexQueries.length === vertexCount && edgeQueries.length === edgeCount ? 'full' : 'sampled',
    populationVertices: vertexCount, populationEdges: edgeCount, sampledVertices: vertexQueries.length, sampledEdges: edgeQueries.length,
    vertexFraction: vertexCount ? vertexQueries.length / vertexCount : 1, edgeFraction: edgeCount ? edgeQueries.length / edgeCount : 1,
    vertexQueries: Array.from(vertexQueries), edgeQueries: Array.from(edgeQueries),
    eligibleVertexQueries: vertexQueries.reduce((n, v) => n + Number(vtAll[v].length > 0), 0),
    eligibleEdgeQueries: edgeQueries.reduce((n, e) => n + Number(eeAll[e].length > 0), 0),
    referenceTargets: 'Every target intersecting conservative AABB bounds; no cap or lossy sampling.',
    zeroExpectedMeans: 'No accuracy evidence for a contact kind with zero expected contacts.',
  };
  return {
    edges, vertexCount, faceCount, edgeCount, options, coverage,
    vtPairs: vt.pairs, eePairs: ee.pairs, vtDistances: vt.distances, eeDistances: ee.distances,
    vtAll, eeAll, vtAllCount: vt.allCount, eeAllCount: ee.allCount,
    diagnostics: { method: 'independent-conservative-cpu-aabb-bvh', faceNodes: faceTree.nodes.length, edgeNodes: edgeTree.nodes.length, candidateVt, candidateEe },
  };
}

function subsetPairs(pairs, selected) {
  const result = [];
  for (let i = 0; i + 1 < pairs.length; i += 2) if (selected.has(pairs[i])) result.push(pairs[i], pairs[i + 1]);
  return Uint32Array.from(result);
}

function structure(pairs, queryCount, targetCount, canonical, k) {
  const seen = new Set(), counts = new Map();
  let outOfRange = pairs.length % 2, duplicates = 0, ownership = 0, topKExcess = 0;
  for (let i = 0; i + 1 < pairs.length; i += 2) {
    const a = pairs[i], b = pairs[i + 1];
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < 0 || a >= queryCount || b >= targetCount) outOfRange++;
    if (canonical && a >= b) ownership++;
    const key = `${a}:${b}`;
    if (seen.has(key)) duplicates++; else seen.add(key);
    counts.set(a, (counts.get(a) ?? 0) + 1);
  }
  for (const count of counts.values()) topKExcess += Math.max(0, count - k);
  return { outOfRange, duplicates, ownership, topKExcess, valid: outOfRange + duplicates + ownership + topKExcess === 0 };
}

export function compareSpatialContacts(actual, expected, tolerance = {}) {
  const vtPairs = actual.vtPairs ?? [], eePairs = actual.eePairs ?? [];
  const sampled = { vtPairs: subsetPairs(vtPairs, new Set(expected.coverage.vertexQueries)), eePairs: subsetPairs(eePairs, new Set(expected.coverage.edgeQueries)) };
  const result = compareContacts(sampled, expected, tolerance);
  const globalStructure = { vt: structure(vtPairs, expected.vertexCount, expected.faceCount, false, expected.options.k), ee: structure(eePairs, expected.edgeCount, expected.edgeCount, true, expected.options.k) };
  const valid = result.valid && globalStructure.vt.valid && globalStructure.ee.valid;
  return {
    ...result, valid, exactMatch: valid && result.exactMatch, coverage: expected.coverage, globalStructure,
    eligibilityScope: expected.coverage.kind === 'full' ? 'Every output pair.' : 'Sampled queries only; ranges, duplicates, ownership, and output counts checked globally.',
    hasVtAccuracyEvidence: result.vt.expectedCount > 0, hasEeAccuracyEvidence: result.ee.expectedCount > 0,
  };
}
