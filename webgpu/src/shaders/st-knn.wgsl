// FastCollision experimental WebGPU backend. MIT; see ../../../LICENSE.
// This version intentionally rebuilds both spatial hashes on every detection.

@compute @workgroup_size(128)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let buckets = params.hashMask + 1u;
  if (i < buckets) {
    atomicStore(&hashWords[i], 0u);
    atomicStore(&hashWords[buckets * (params.hashSlots + 1u) + i], 0u);
  }
  if ((params.qualityFlags & 2u) != 0u && i < (params.vertexCount + params.edgeCount) * 4u) {
    atomicStore(&hashWords[reverseBase((params.step & 1u) ^ 1u) + i], INVALID);
  }
  if (i < 8u) { atomicStore(&counters[i], 0u); }
}

@compute @workgroup_size(128)
fn build_hash(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id < params.faceCount) {
    let ids = faceVertices(id);
    let a = positions[ids.x].xyz;
    let b = positions[ids.y].xyz;
    let c = positions[ids.z].xyz;
    fileBounds(id, min(a, min(b, c)), max(a, max(b, c)), 0u);
  }
  if (id < params.edgeCount) {
    let ids = edgeVertices(id);
    let a = positions[ids.x].xyz;
    let b = positions[ids.y].xyz;
    fileBounds(id, min(a, b), max(a, b), 1u);
  }
}

@compute @workgroup_size(64)
fn query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
  let vertex = gid.x;
  if (vertex >= params.vertexCount) { return; }
  var best = emptyTop();
  let prior = previous[vertex];
  for (var k = 0u; k < 4u; k++) { evaluateFace(&best, vertex, prior[k]); }
  if ((params.qualityFlags & 2u) != 0u) {
    let reverse = previousReverse(vertex);
    for (var k = 0u; k < 4u; k++) { evaluateFace(&best, vertex, reverse[k]); }
  }
  for (var k = 0u; k < 8u; k++) {
    let neighbor = topology[params.vertexGraphOffset + vertex * 8u + k];
    if (neighbor != INVALID) {
      let seeds = previous[neighbor];
      evaluateFace(&best, vertex, seeds.x);
      evaluateFace(&best, vertex, seeds.y);
    }
  }
  let cell = cellFor(positions[vertex].xyz);
  // Cell size is at least the radius; all possible neighboring cells fit here.
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) { scanFaceCell(&best, vertex, cell + vec3<i32>(x, y, z)); }
    }
  }
  expandFaces(&best, vertex);
  current[vertex] = vec4<u32>(best.ids[0], best.ids[1], best.ids[2], best.ids[3]);
  reverseFaces(vertex, best);
  emit(best, vertex, 0u);
}

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let edge = gid.x;
  if (edge >= params.edgeCount) { return; }
  var best = emptyTop();
  let prior = previous[params.vertexCount + edge];
  for (var k = 0u; k < 4u; k++) { evaluateEdge(&best, edge, prior[k]); }
  if ((params.qualityFlags & 2u) != 0u) {
    let reverse = previousReverse(params.vertexCount + edge);
    for (var k = 0u; k < 4u; k++) { evaluateEdge(&best, edge, reverse[k]); }
  }
  for (var k = 0u; k < 8u; k++) {
    let neighbor = topology[params.edgeGraphOffset + edge * 8u + k];
    if (neighbor != INVALID) {
      let seeds = previous[params.vertexCount + neighbor];
      evaluateEdge(&best, edge, seeds.x);
      evaluateEdge(&best, edge, seeds.y);
    }
  }
  let ids = edgeVertices(edge);
  for (var endpoint = 0u; endpoint < 2u; endpoint++) {
    let candidates = current[ids[endpoint]];
    for (var k = 0u; k < 4u; k++) {
      let face = candidates[k];
      if (face == INVALID) { continue; }
      for (var j = 0u; j < 3u; j++) {
        evaluateDerivedEdge(&best, edge, topology[params.faceEdgesOffset + face * 3u + j]);
      }
    }
  }

  let a = positions[ids.x].xyz;
  let b = positions[ids.y].xyz;
  let first = cellFor(min(a, b) - vec3<f32>(params.radius));
  let last = cellFor(max(a, b) + vec3<f32>(params.radius));
  let span = last - first + vec3<i32>(1);
  if (manageableCells(span)) {
    for (var z = 0; z < span.z; z++) {
      for (var y = 0; y < span.y; y++) {
        for (var x = 0; x < span.x; x++) { scanEdgeCell(&best, edge, first + vec3<i32>(x, y, z)); }
      }
    }
  } else {
    atomicAdd(&counters[7], 1u);
    scanEdgeNeighborhood(&best, edge, a);
    scanEdgeNeighborhood(&best, edge, b);
    scanEdgeNeighborhood(&best, edge, (a + b) * 0.5);
  }
  expandEdges(&best, edge);
  current[params.vertexCount + edge] = vec4<u32>(best.ids[0], best.ids[1], best.ids[2], best.ids[3]);
  emit(best, edge, 1u);
}
