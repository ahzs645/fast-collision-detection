/**
 * Independent, exhaustive CPU reference for the experimental WebGPU backend.
 * Geometry is evaluated with JavaScript's binary64 arithmetic, without importing
 * detector code or reproducing its spatial hash. Inputs may be Float32Arrays so
 * the CPU and GPU evaluate the same uploaded coordinates.
 *
 * These are discrete proximity contacts, not continuous collision detection.
 * "Exact" below means exhaustive eligible nearest-K for the supplied frame.
 */

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const key = (a, b) => `${a}:${b}`;

export function pointSegmentDistanceSq(p, a, b) {
  const u = sub(b, a), w = sub(p, a);
  const lengthSq = dot(u, u);
  if (lengthSq === 0) return dot(w, w);
  const t = clamp01(dot(w, u) / lengthSq);
  const d = [w[0] - t * u[0], w[1] - t * u[1], w[2] - t * u[2]];
  return dot(d, d);
}

export function pointTriangleDistanceSq(p, a, b, c) {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const n = cross(ab, ac), areaSq = dot(n, n);
  if (areaSq > 0) {
    // Cross-product barycentrics avoid subtracting almost-equal dot products.
    const v = dot(cross(ap, ac), n) / areaSq;
    const w = dot(cross(ab, ap), n) / areaSq;
    if (v >= 0 && w >= 0 && v + w <= 1) {
      const height = dot(ap, n);
      return height * height / areaSq;
    }
  }
  // Also handles collinear, collapsed-edge and point triangles.
  return Math.min(pointSegmentDistanceSq(p, a, b), pointSegmentDistanceSq(p, b, c), pointSegmentDistanceSq(p, c, a));
}

export function segmentSegmentDistanceSq(a, b, c, d) {
  const u = sub(b, a), v = sub(d, c), w = sub(c, a);
  const n = cross(u, v), denominator = dot(n, n);
  if (denominator > 0) {
    const sNumerator = dot(cross(w, v), n);
    const tNumerator = dot(cross(w, u), n);
    if (sNumerator >= 0 && sNumerator <= denominator && tNumerator >= 0 && tNumerator <= denominator) {
      const height = dot(w, n);
      return height * height / denominator;
    }
  }
  // Otherwise at least one nearest point is a segment endpoint. This also
  // covers parallel and zero-length edges without a scale-dependent epsilon.
  return Math.min(pointSegmentDistanceSq(a, c, d), pointSegmentDistanceSq(b, c, d), pointSegmentDistanceSq(c, a, b), pointSegmentDistanceSq(d, a, b));
}

function requireIndices(values, width, name, vertexCount = 0x100000000) {
  if (!values || typeof values.length !== 'number' || values.length % width !== 0) throw new TypeError(`${name} must contain groups of ${width} indices`);
  for (const value of values) {
    if (!Number.isInteger(value) || value < 0 || value >= vertexCount) throw new RangeError(`${name} index ${value} is outside the vertex range`);
  }
}

/** Stable, lexicographically sorted undirected edge IDs; self edges are retained. */
export function buildEdges(faces) {
  requireIndices(faces, 3, 'faces');
  const unique = new Map();
  for (let i = 0; i < faces.length; i += 3) {
    for (let j = 0; j < 3; j++) {
      const a = faces[i + j], b = faces[i + (j + 1) % 3];
      const lo = Math.min(a, b), hi = Math.max(a, b);
      unique.set(key(lo, hi), [lo, hi]);
    }
  }
  return Uint32Array.from([...unique.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]).flat());
}

function validate(mesh, positions, options) {
  if (!mesh || !mesh.positions || !positions || mesh.positions.length % 3 !== 0 || positions.length !== mesh.positions.length) throw new TypeError('positions must match the mesh xyz array');
  for (const value of positions) if (!Number.isFinite(value)) throw new TypeError('positions must be finite');
  const vertexCount = positions.length / 3;
  requireIndices(mesh.faces, 3, 'faces', vertexCount);
  const edges = mesh.edges == null ? buildEdges(mesh.faces) : Uint32Array.from(mesh.edges);
  if (mesh.edges != null) requireIndices(mesh.edges, 2, 'edges', vertexCount);
  if (!(options.radius > 0) || !Number.isFinite(options.radius)) throw new RangeError('radius must be finite and positive');
  if (!Number.isInteger(options.k) || options.k < 1) throw new RangeError('k must be a positive integer');
  if (options.localCreaseRadius < 0 || !Number.isFinite(options.localCreaseRadius)) throw new RangeError('localCreaseRadius must be finite and nonnegative');
  return { vertexCount, edges };
}

function bounds(points) {
  return [
    Math.min(...points.map(p => p[0])), Math.min(...points.map(p => p[1])), Math.min(...points.map(p => p[2])),
    Math.max(...points.map(p => p[0])), Math.max(...points.map(p => p[1])), Math.max(...points.map(p => p[2])),
  ];
}

function boxesWithin(a, b, radius) {
  return a[0] <= b[3] + radius && b[0] <= a[3] + radius && a[1] <= b[4] + radius && b[1] <= a[4] + radius && a[2] <= b[5] + radius && b[2] <= a[5] + radius;
}

/**
 * Full per-frame reference. EE ownership is e0 < e1, and each e0 selects its
 * own nearest K higher-ID edges. This is not a global nearest-neighbour graph.
 * Full 1-ring sets are used, with no maximum-valence truncation.
 */
export function oracleContacts(mesh, positions = mesh.positions, config = {}) {
  const options = { radius: 0.0075, k: 4, localCreaseRadius: 0.0024, ...config };
  const { vertexCount, edges } = validate(mesh, positions, options);
  const points = Array.from({ length: vertexCount }, (_, i) => Array.from(positions.slice(i * 3, i * 3 + 3)));
  const faces = Array.from({ length: mesh.faces.length / 3 }, (_, i) => Array.from(mesh.faces.slice(i * 3, i * 3 + 3)));
  const edgeList = Array.from({ length: edges.length / 2 }, (_, i) => [edges[i * 2], edges[i * 2 + 1]]);
  const ring = Array.from({ length: vertexCount }, () => new Set());
  for (const [a, b] of edgeList) { ring[a].add(b); ring[b].add(a); }
  const faceBoxes = faces.map(f => bounds(f.map(v => points[v])));
  const edgeBoxes = edgeList.map(e => bounds(e.map(v => points[v])));
  const vtAll = Array.from({ length: vertexCount }, () => []);
  const eeAll = Array.from({ length: edgeList.length }, () => []);
  const radiusSq = options.radius * options.radius, creaseSq = options.localCreaseRadius * options.localCreaseRadius;
  for (let v = 0; v < vertexCount; v++) {
    const p = points[v], pBox = [...p, ...p];
    for (let f = 0; f < faces.length; f++) {
      const tri = faces[f];
      if (tri.includes(v) || !boxesWithin(pBox, faceBoxes[f], options.radius)) continue;
      const distanceSq = pointTriangleDistanceSq(p, points[tri[0]], points[tri[1]], points[tri[2]]);
      if (distanceSq >= radiusSq) continue;
      if (tri.some(target => ring[v].has(target)) && distanceSq >= creaseSq) continue;
      vtAll[v].push({ target: f, distanceSq });
    }
  }
  for (let e = 0; e < edgeList.length; e++) {
    const [a, b] = edgeList[e];
    for (let other = e + 1; other < edgeList.length; other++) {
      const [c, d] = edgeList[other];
      if (a === c || a === d || b === c || b === d || !boxesWithin(edgeBoxes[e], edgeBoxes[other], options.radius)) continue;
      const distanceSq = segmentSegmentDistanceSq(points[a], points[b], points[c], points[d]);
      if (distanceSq >= radiusSq) continue;
      if ((ring[a].has(c) || ring[a].has(d) || ring[b].has(c) || ring[b].has(d)) && distanceSq >= creaseSq) continue;
      eeAll[e].push({ target: other, distanceSq });
    }
  }
  const summarize = (all) => {
    const pairs = [], distances = [];
    let allCount = 0;
    for (let query = 0; query < all.length; query++) {
      all[query].sort((a, b) => a.distanceSq - b.distanceSq || a.target - b.target);
      allCount += all[query].length;
      for (const hit of all[query].slice(0, options.k)) { pairs.push(query, hit.target); distances.push(hit.distanceSq); }
    }
    return { pairs: Uint32Array.from(pairs), distances: Float64Array.from(distances), allCount };
  };
  const vt = summarize(vtAll), ee = summarize(eeAll);
  return {
    edges, vertexCount, faceCount: faces.length, edgeCount: edgeList.length, options,
    vtPairs: vt.pairs, eePairs: ee.pairs, vtDistances: vt.distances, eeDistances: ee.distances,
    vtAll, eeAll, vtAllCount: vt.allCount, eeAllCount: ee.allCount,
  };
}

function compareKind(flatPairs, all, queryLimit, targetLimit, expected, kind, tolerance) {
  const accepted = new Set(), seen = new Set(), counts = new Map();
  const problems = [];
  let invalid = 0, duplicates = 0, outOfRange = 0, topKExcess = 0;
  const eligible = all.map(hits => new Set(hits.map(h => h.target)));
  const pairs = flatPairs ?? [];
  if (pairs.length % 2) { invalid++; problems.push('Odd-length pair array'); }
  for (let i = 0; i + 1 < pairs.length; i += 2) {
    const a = pairs[i], b = pairs[i + 1], pairKey = key(a, b);
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < 0 || a >= queryLimit || b >= targetLimit) {
      outOfRange++; invalid++; problems.push(`Out-of-range ${pairKey}`); continue;
    }
    if (seen.has(pairKey)) { duplicates++; problems.push(`Duplicate ${pairKey}`); continue; }
    seen.add(pairKey);
    counts.set(a, (counts.get(a) ?? 0) + 1);
    if ((kind === 'ee' && a >= b) || !eligible[a].has(b)) { invalid++; problems.push(`Ineligible ${pairKey}`); continue; }
    accepted.add(pairKey);
  }
  for (const count of counts.values()) topKExcess += Math.max(0, count - expected.options.k);
  let required = 0, credited = 0, criticalRequired = 0, criticalCredited = 0;
  let strictMatches = 0, allCount = 0;
  const criticalSq = expected.options.radius * expected.options.radius * 0.25;
  for (let query = 0; query < all.length; query++) {
    const hits = all[query], limit = Math.min(expected.options.k, hits.length);
    required += limit; allCount += hits.length;
    for (const hit of hits.slice(0, limit)) if (accepted.has(key(query, hit.target))) strictMatches++;
    // Distance ties spanning the K boundary may be filled by any member, but
    // duplicate pairs never earn multiple slots. No temporal window is used.
    for (let start = 0; start < limit;) {
      let end = start + 1;
      const anchor = hits[start].distanceSq;
      const epsilon = Math.max(tolerance.absolute, Math.abs(anchor) * tolerance.relative);
      while (end < hits.length && hits[end].distanceSq - anchor <= epsilon) end++;
      const slots = Math.min(end, limit) - start;
      const members = hits.slice(start, end);
      const found = members.reduce((n, h) => n + Number(accepted.has(key(query, h.target))), 0);
      credited += Math.min(slots, found);
      const criticalSlots = hits.slice(start, Math.min(end, limit)).filter(h => h.distanceSq < criticalSq).length;
      criticalRequired += criticalSlots;
      criticalCredited += Math.min(criticalSlots, members.filter(h => h.distanceSq < criticalSq && accepted.has(key(query, h.target))).length);
      start = end;
    }
  }
  const actualCount = Math.floor(pairs.length / 2);
  return {
    topKRecall: required ? credited / required : 1,
    criticalRecall: criticalRequired ? criticalCredited / criticalRequired : 1,
    allWithinRadiusRecall: allCount ? accepted.size / allCount : 1,
    expectedCount: required, actualCount, allWithinRadiusCount: allCount,
    matchedCount: credited, missingCount: required - credited, strictMatches,
    invalid, duplicates, outOfRange, topKExcess, problems: problems.slice(0, 20),
    criticalExpectedCount: criticalRequired, criticalMatchedCount: criticalCredited,
  };
}

/**
 * Fair nearest-K recall with explicit validity checks. All-within-radius recall
 * is a separate metric: a nearest-four detector need not emit all contacts.
 * The absolute tolerance is on squared distance (default 1e-12 m²); it only
 * groups already-eligible contacts and never expands radius/crease eligibility.
 */
export function compareContacts(actual, expected, { relativeTolerance = 1e-5, absoluteTolerance = 1e-12 } = {}) {
  const tolerance = { relative: relativeTolerance, absolute: absoluteTolerance };
  const vt = compareKind(actual.vtPairs, expected.vtAll, expected.vertexCount, expected.faceCount, expected, 'vt', tolerance);
  const ee = compareKind(actual.eePairs, expected.eeAll, expected.edgeCount, expected.edgeCount, expected, 'ee', tolerance);
  const invalidCount = vt.invalid + ee.invalid, duplicateCount = vt.duplicates + ee.duplicates;
  const valid = invalidCount === 0 && duplicateCount === 0 && vt.topKExcess + ee.topKExcess === 0;
  return { vt, ee, valid, exactMatch: valid && vt.topKRecall === 1 && ee.topKRecall === 1, invalidCount, duplicateCount, vtRecall: vt.topKRecall, eeRecall: ee.topKRecall };
}
