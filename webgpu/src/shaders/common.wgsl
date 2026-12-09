// FastCollision experimental WebGPU backend. MIT; see ../../../LICENSE.
// Geometry and Top-K queries adapted from the upstream FastCollision design.

const INVALID: u32 = 0xffffffffu;
const MAX_HASH_CELLS: f32 = 4096.0;

struct Params {
  vertexCount: u32,
  faceCount: u32,
  edgeCount: u32,
  hashMask: u32,
  radius: f32,
  invCell: f32,
  creaseSquared: f32,
  step: u32,
  maxVtPairs: u32,
  maxEePairs: u32,
  hashSlots: u32,
  qualityFlags: u32,
  facesOffset: u32,
  edgesOffset: u32,
  faceEdgesOffset: u32,
  neighborOffsetsOffset: u32,
  neighborIdsOffset: u32,
  vertexGraphOffset: u32,
  edgeGraphOffset: u32,
  faceGraphOffset: u32,
  trackingSquared: f32,
  vertexFaceSeedsOffset: u32,
  propagationRounds: u32,
  reserved0: u32,
};

// Seven storage bindings, within the standard eight-binding WebGPU budget.
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> topology: array<u32>;
@group(0) @binding(3) var<storage, read_write> hashWords: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> previous: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> current: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> pairs: array<vec2<u32>>;
// attempted VT, attempted EE, dropped VT, dropped EE, saturated face insertions,
// saturated edge insertions, oversized face fallbacks, oversized edge fallbacks.
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

struct Top4 {
  ids: array<u32, 4>,
  d2: array<f32, 4>,
};

fn emptyTop() -> Top4 {
  var result: Top4;
  for (var i = 0u; i < 4u; i++) {
    result.ids[i] = INVALID;
    result.d2[i] = params.trackingSquared;
  }
  return result;
}

fn insertTop(result: ptr<function, Top4>, id: u32, d2: f32) {
  for (var i = 0u; i < 4u; i++) {
    if ((*result).ids[i] == id) { return; }
  }
  if (d2 > (*result).d2[3] || (d2 == (*result).d2[3] && id >= (*result).ids[3])) { return; }
  var slot = 3u;
  while (slot > 0u) {
    let prior = slot - 1u;
    if (d2 > (*result).d2[prior] || (d2 == (*result).d2[prior] && id >= (*result).ids[prior])) { break; }
    (*result).ids[slot] = (*result).ids[prior];
    (*result).d2[slot] = (*result).d2[prior];
    slot = prior;
  }
  (*result).ids[slot] = id;
  (*result).d2[slot] = d2;
}

fn faceVertices(face: u32) -> vec3<u32> {
  let base = params.facesOffset + face * 3u;
  return vec3<u32>(topology[base], topology[base + 1u], topology[base + 2u]);
}

fn edgeVertices(edge: u32) -> vec2<u32> {
  let base = params.edgesOffset + edge * 2u;
  return vec2<u32>(topology[base], topology[base + 1u]);
}

fn adjacent(a: u32, b: u32) -> bool {
  var begin = topology[params.neighborOffsetsOffset + a];
  var end = topology[params.neighborOffsetsOffset + a + 1u];
  // CSR rings are sorted and complete, including vertices of valence > 8.
  while (begin < end) {
    let middle = begin + (end - begin) / 2u;
    let value = topology[params.neighborIdsOffset + middle];
    if (value == b) { return true; }
    if (value < b) { begin = middle + 1u; } else { end = middle; }
  }
  return false;
}

fn pointSegmentSquared(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
  let edge = b - a;
  let lengthSquared = dot(edge, edge);
  var t = 0.0;
  if (lengthSquared > 0.0) { t = clamp(dot(p - a, edge) / lengthSquared, 0.0, 1.0); }
  let delta = (p - a) - edge * t;
  return dot(delta, delta);
}

// Segment minima also handle collinear, coincident and repeated-index triangles.
// For a non-degenerate triangle the projected point is accepted only inside it.
fn pointTriangleSquared(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  var best = min(pointSegmentSquared(p, a, b), min(pointSegmentSquared(p, b, c), pointSegmentSquared(p, c, a)));
  let n = cross(b - a, c - a);
  let nn = dot(n, n);
  if (nn > 0.0) {
    let pa = a - p;
    let pb = b - p;
    let pc = c - p;
    let u = dot(cross(pb, pc), n);
    let v = dot(cross(pc, pa), n);
    let w = dot(cross(pa, pb), n);
    if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
      let height = dot(p - a, n);
      best = min(best, height * height / nn);
    }
  }
  return max(best, 0.0);
}

// Endpoint minima plus the interior/interior closest points are exhaustive.
// Cross products avoid cancellation in a*e-b*b for nearly parallel segments.
fn segmentSegmentSquared(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> f32 {
  var best = min(min(pointSegmentSquared(a, c, d), pointSegmentSquared(b, c, d)),
    min(pointSegmentSquared(c, a, b), pointSegmentSquared(d, a, b)));
  let first = b - a;
  let second = d - c;
  let relative = a - c;
  let n = cross(first, second);
  let denominator = dot(n, n);
  if (denominator > 0.0) {
    let s = dot(cross(second, relative), n) / denominator;
    let t = dot(cross(first, relative), n) / denominator;
    if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0) {
      let delta = relative + first * s - second * t;
      best = min(best, dot(delta, delta));
    }
  }
  return max(best, 0.0);
}

fn evaluateFace(result: ptr<function, Top4>, vertex: u32, face: u32) {
  if (face == INVALID || face >= params.faceCount) { return; }
  if ((params.qualityFlags & 1u) != 0u) {
    for (var k = 0u; k < 4u; k++) { if ((*result).ids[k] == face) { return; } }
  }
  let ids = faceVertices(face);
  if (any(ids == vec3<u32>(vertex))) { return; }
  let p = positions[vertex].xyz;
  let a = positions[ids.x].xyz;
  let b = positions[ids.y].xyz;
  let c = positions[ids.z].xyz;
  let gap = max(max(p - max(a, max(b, c)), min(a, min(b, c)) - p), vec3<f32>(0.0));
  if (dot(gap, gap) > (*result).d2[3]) { return; }
  let d2 = pointTriangleSquared(p, a, b, c);
  if (!(d2 < params.trackingSquared) || d2 > (*result).d2[3]) { return; }
  if (adjacent(vertex, ids.x) || adjacent(vertex, ids.y) || adjacent(vertex, ids.z)) {
    if (!(d2 < params.creaseSquared)) { return; }
  }
  insertTop(result, face, d2);
}

fn evaluateEdge(result: ptr<function, Top4>, edge: u32, other: u32) {
  if (other == INVALID || other >= params.edgeCount || other <= edge) { return; }
  if ((params.qualityFlags & 1u) != 0u) {
    for (var k = 0u; k < 4u; k++) { if ((*result).ids[k] == other) { return; } }
  }
  let ids = edgeVertices(edge);
  let otherIds = edgeVertices(other);
  if (any(otherIds == vec2<u32>(ids.x)) || any(otherIds == vec2<u32>(ids.y))) { return; }
  let a = positions[ids.x].xyz;
  let b = positions[ids.y].xyz;
  let c = positions[otherIds.x].xyz;
  let d = positions[otherIds.y].xyz;
  let gap = max(max(min(a, b) - max(c, d), min(c, d) - max(a, b)), vec3<f32>(0.0));
  if (dot(gap, gap) > (*result).d2[3]) { return; }
  let d2 = segmentSegmentSquared(a, b, c, d);
  if (!(d2 < params.trackingSquared) || d2 > (*result).d2[3]) { return; }
  if (adjacent(ids.x, otherIds.x) || adjacent(ids.x, otherIds.y)
    || adjacent(ids.y, otherIds.x) || adjacent(ids.y, otherIds.y)) {
    if (!(d2 < params.creaseSquared)) { return; }
  }
  insertTop(result, other, d2);
}

fn hashCell(cell: vec3<i32>) -> u32 {
  let c = bitcast<vec3<u32>>(cell);
  return ((c.x * 73856093u) ^ (c.y * 19349663u) ^ (c.z * 83492791u)) & params.hashMask;
}

fn cellFor(position: vec3<f32>) -> vec3<i32> {
  return vec3<i32>(floor(position * params.invCell));
}

fn reservoirHash(id: u32, bucket: u32) -> u32 {
  var value = id ^ (params.step * 2654435761u) ^ (bucket * 2246822519u);
  value = value ^ (value >> 16u);
  value = value * 2246822519u;
  value = value ^ (value >> 13u);
  return value;
}

// Reverse proposals share the atomic hash binding. Two tails alternate so a
// dispatch only consumes the previous step and atomically publishes the next.
fn reverseBase(phase: u32) -> u32 {
  let hashSize = 2u * (params.hashMask + 1u) * (params.hashSlots + 1u);
  return hashSize + phase * (params.vertexCount + params.edgeCount) * 4u;
}

fn previousReverse(query: u32) -> vec4<u32> {
  let base = reverseBase(params.step & 1u) + query * 4u;
  return vec4<u32>(atomicLoad(&hashWords[base]), atomicLoad(&hashWords[base + 1u]),
    atomicLoad(&hashWords[base + 2u]), atomicLoad(&hashWords[base + 3u]));
}

fn propose(query: u32, slot: u32, candidate: u32) {
  let base = reverseBase((params.step & 1u) ^ 1u) + query * 4u;
  atomicStore(&hashWords[base + slot], candidate);
}

fn reverseFaces(vertex: u32, result: Top4) {
  if ((params.qualityFlags & 2u) == 0u) { return; }
  let face0 = topology[params.vertexFaceSeedsOffset + vertex * 2u];
  if (face0 == INVALID) { return; }
  let second = topology[params.vertexFaceSeedsOffset + vertex * 2u + 1u];
  let face1 = select(second, face0, second == INVALID);
  let baseSlot = reservoirHash(vertex, 0u) % 3u;
  for (var k = 0u; k < 4u; k++) {
    let face = result.ids[k];
    if (face == INVALID) { continue; }
    let ids = faceVertices(face);
    let local = adjacent(vertex, ids.x) || adjacent(vertex, ids.y) || adjacent(vertex, ids.z);
    for (var corner = 0u; corner < 3u; corner++) {
      let recipient = ids[corner];
      let source = select(face0, face1, ((corner + k + params.step) & 1u) != 0u);
      if (!local) {
        // Keep three slots for opposite-surface proposals and one for a crease.
        propose(recipient, (baseSlot + corner + k) % 3u, source);
      } else if (recipient != vertex && !adjacent(vertex, recipient)) {
        propose(recipient, 3u, source);
      }
    }
  }
}

fn evaluateDerivedEdge(result: ptr<function, Top4>, edge: u32, other: u32) {
  if (other != INVALID && other < edge && (params.qualityFlags & 2u) != 0u) {
    // The smaller edge owns the pair. Give it a seed for its next dispatch.
    propose(params.vertexCount + other, reservoirHash(edge, other) & 3u, edge);
  } else {
    evaluateEdge(result, edge, other);
  }
}

fn expandFaces(result: ptr<function, Top4>, vertex: u32) {
  if ((params.qualityFlags & 1u) == 0u) {
    // Retain the initial prototype's one frozen frontier in baseline mode.
    var frontier = (*result).ids;
    for (var k = 0u; k < 4u; k++) {
      if (frontier[k] == INVALID) { continue; }
      for (var j = 0u; j < 4u; j++) {
        evaluateFace(result, vertex, topology[params.faceGraphOffset + frontier[k] * 4u + j]);
      }
    }
    return;
  }
  var expanded: array<u32, 16>;
  let budget = params.propagationRounds * 4u;
  for (var expansion = 0u; expansion < budget; expansion++) {
    var seed = INVALID;
    for (var k = 0u; k < 4u; k++) {
      let candidate = (*result).ids[k];
      var seen = candidate == INVALID;
      for (var j = 0u; j < expansion; j++) { seen = seen || expanded[j] == candidate; }
      if (!seen) { seed = candidate; break; }
    }
    if (seed == INVALID) { break; }
    expanded[expansion] = seed;
    for (var j = 0u; j < 4u; j++) {
      evaluateFace(result, vertex, topology[params.faceGraphOffset + seed * 4u + j]);
    }
  }
}

fn expandEdges(result: ptr<function, Top4>, edge: u32) {
  if ((params.qualityFlags & 1u) == 0u) {
    var frontier = (*result).ids;
    for (var k = 0u; k < 4u; k++) {
      if (frontier[k] == INVALID) { continue; }
      for (var j = 0u; j < 8u; j++) {
        evaluateEdge(result, edge, topology[params.edgeGraphOffset + frontier[k] * 8u + j]);
      }
    }
    return;
  }
  var expanded: array<u32, 16>;
  let budget = params.propagationRounds * 4u;
  for (var expansion = 0u; expansion < budget; expansion++) {
    var seed = INVALID;
    for (var k = 0u; k < 4u; k++) {
      let candidate = (*result).ids[k];
      var seen = candidate == INVALID;
      for (var j = 0u; j < expansion; j++) { seen = seen || expanded[j] == candidate; }
      if (!seen) { seed = candidate; break; }
    }
    if (seed == INVALID) { break; }
    expanded[expansion] = seed;
    for (var j = 0u; j < 8u; j++) {
      evaluateEdge(result, edge, topology[params.edgeGraphOffset + seed * 8u + j]);
    }
  }
}

fn filePrimitive(id: u32, cell: vec3<i32>, kind: u32) {
  let buckets = params.hashMask + 1u;
  let base = kind * buckets * (params.hashSlots + 1u);
  let bucket = hashCell(cell);
  let count = atomicAdd(&hashWords[base + bucket], 1u);
  var slot = count;
  if (count >= params.hashSlots) {
    atomicAdd(&counters[4u + kind], 1u);
    slot = reservoirHash(id, bucket) % (count + 1u);
  }
  if (slot < params.hashSlots) {
    // Atomics make competing reservoir replacement writes well-defined.
    atomicStore(&hashWords[base + buckets + bucket * params.hashSlots + slot], id);
  }
}

fn manageableCells(span: vec3<i32>) -> bool {
  return all(span > vec3<i32>(0)) && all(span <= vec3<i32>(4096))
    && f32(span.x) * f32(span.y) * f32(span.z) <= MAX_HASH_CELLS;
}

fn fileBounds(id: u32, lo: vec3<f32>, hi: vec3<f32>, kind: u32) {
  let first = cellFor(lo);
  let last = cellFor(hi);
  let span = last - first + vec3<i32>(1);
  if (!manageableCells(span)) {
    atomicAdd(&counters[6u + kind], 1u);
    filePrimitive(id, cellFor((lo + hi) * 0.5), kind);
    filePrimitive(id, first, kind);
    if (any(first != last)) { filePrimitive(id, last, kind); }
    return;
  }
  for (var z = 0; z < span.z; z++) {
    for (var y = 0; y < span.y; y++) {
      for (var x = 0; x < span.x; x++) {
        filePrimitive(id, first + vec3<i32>(x, y, z), kind);
      }
    }
  }
}

fn scanFaceCell(result: ptr<function, Top4>, vertex: u32, cell: vec3<i32>) {
  let buckets = params.hashMask + 1u;
  let bucket = hashCell(cell);
  let count = min(params.hashSlots, atomicLoad(&hashWords[bucket]));
  for (var k = 0u; k < count; k++) {
    evaluateFace(result, vertex, atomicLoad(&hashWords[buckets + bucket * params.hashSlots + k]));
  }
}

fn scanEdgeCell(result: ptr<function, Top4>, edge: u32, cell: vec3<i32>) {
  let buckets = params.hashMask + 1u;
  let base = buckets * (params.hashSlots + 1u);
  let bucket = hashCell(cell);
  let count = min(params.hashSlots, atomicLoad(&hashWords[base + bucket]));
  for (var k = 0u; k < count; k++) {
    evaluateEdge(result, edge, atomicLoad(&hashWords[base + buckets + bucket * params.hashSlots + k]));
  }
}

fn scanEdgeNeighborhood(result: ptr<function, Top4>, edge: u32, position: vec3<f32>) {
  let cell = cellFor(position);
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) { scanEdgeCell(result, edge, cell + vec3<i32>(x, y, z)); }
    }
  }
}

fn emit(result: Top4, query: u32, kind: u32) {
  var count = 0u;
  for (var i = 0u; i < 4u; i++) {
    // Tracking can retain a near miss. Only strict in-radius hits are contacts.
    if (result.ids[i] != INVALID && result.d2[i] < params.radius * params.radius) { count++; }
  }
  if (count == 0u) { return; }
  let offset = atomicAdd(&counters[kind], count);
  let capacity = select(params.maxVtPairs, params.maxEePairs, kind == 1u);
  let available = capacity - min(offset, capacity);
  let written = min(count, available);
  for (var i = 0u; i < written; i++) { pairs[offset + i] = vec2<u32>(query, result.ids[i]); }
  if (written < count) { atomicAdd(&counters[2u + kind], count - written); }
}
