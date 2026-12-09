/*
 * FastCollision experimental WebGPU backend.
 * Copyright (c) 2026 FastCollision contributors. MIT; see ../../LICENSE.
 * Based on the upstream mesh-graph / temporal-candidate design.
 */

export const INVALID_ID = 0xffffffff;

function indexArray(values, name, stride, vertexCount) {
  if (!values || values.length % stride !== 0) {
    throw new TypeError(`${name} must contain complete groups of ${stride} indices`);
  }
  const result = new Uint32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!Number.isInteger(value) || value < 0 || value >= vertexCount) {
      throw new RangeError(`${name}[${i}] is outside the vertex array`);
    }
    result[i] = value;
  }
  return result;
}

/** Pack topology into one storage binding. Full CSR rings govern eligibility;
 * only propagation graphs are bounded to eight entries per query. */
export function buildTopology(mesh) {
  if (!mesh?.positions || mesh.positions.length % 3 !== 0) {
    throw new TypeError('positions must contain flat xyz triples');
  }
  const positions = new Float32Array(mesh.positions);
  for (const value of positions) {
    if (!Number.isFinite(value)) throw new RangeError('positions must be finite f32 values');
  }
  const vertexCount = positions.length / 3;
  const faces = indexArray(mesh.faces ?? [], 'faces', 3, vertexCount);
  const faceCount = faces.length / 3;
  const key = (a, b) => a <= b ? `${a},${b}` : `${b},${a}`;
  let edges;
  if (mesh.edges !== undefined) {
    edges = indexArray(mesh.edges, 'edges', 2, vertexCount);
    for (let i = 0; i < edges.length; i += 2) {
      if (edges[i] > edges[i + 1]) [edges[i], edges[i + 1]] = [edges[i + 1], edges[i]];
    }
  } else {
    const unique = new Map();
    for (let f = 0; f < faceCount; f++) {
      for (let k = 0; k < 3; k++) {
        const a = faces[f * 3 + k], b = faces[f * 3 + (k + 1) % 3];
        unique.set(key(a, b), [Math.min(a, b), Math.max(a, b)]);
      }
    }
    edges = new Uint32Array([...unique.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]).flat());
  }
  const edgeCount = edges.length / 2;
  const edgeIds = new Map();
  const rings = Array.from({ length: vertexCount }, () => new Set());
  const incident = Array.from({ length: vertexCount }, () => []);
  let lengthSum = 0;
  for (let e = 0; e < edgeCount; e++) {
    const a = edges[e * 2], b = edges[e * 2 + 1];
    if (edgeIds.has(key(a, b))) throw new RangeError('edges must be unique undirected pairs');
    edgeIds.set(key(a, b), e);
    if (a !== b) { rings[a].add(b); rings[b].add(a); }
    incident[a].push(e);
    if (a !== b) incident[b].push(e);
    lengthSum += Math.hypot(positions[a * 3] - positions[b * 3],
      positions[a * 3 + 1] - positions[b * 3 + 1], positions[a * 3 + 2] - positions[b * 3 + 2]);
  }
  const neighbors = rings.map(ring => [...ring].sort((a, b) => a - b));
  const neighborOffsets = new Uint32Array(vertexCount + 1);
  for (let v = 0; v < vertexCount; v++) neighborOffsets[v + 1] = neighborOffsets[v] + neighbors[v].length;
  const neighborIds = new Uint32Array(neighborOffsets[vertexCount]);
  for (let v = 0; v < vertexCount; v++) neighborIds.set(neighbors[v], neighborOffsets[v]);

  const vertexGraph = new Uint32Array(vertexCount * 8).fill(INVALID_ID);
  for (let v = 0; v < vertexCount; v++) {
    const links = neighbors[v].slice(0, 6);
    for (const n of neighbors[v]) {
      for (const hop of neighbors[n]) {
        if (hop !== v && !rings[v].has(hop) && !links.includes(hop)) links.push(hop);
        if (links.length === 8) break;
      }
      if (links.length === 8) break;
    }
    // Preserve available high-valence direct neighbors if no jump was found.
    for (const n of neighbors[v]) {
      if (links.length === 8) break;
      if (!links.includes(n)) links.push(n);
    }
    vertexGraph.set(links, v * 8);
  }

  const edgeGraph = new Uint32Array(edgeCount * 8).fill(INVALID_ID);
  for (let e = 0; e < edgeCount; e++) {
    const links = [];
    for (const endpoint of [edges[e * 2], edges[e * 2 + 1]]) {
      for (const n of incident[endpoint]) {
        if (n !== e && !links.includes(n)) links.push(n);
        if (links.length === 8) break;
      }
      if (links.length === 8) break;
    }
    edgeGraph.set(links, e * 8);
  }
  const faceEdges = new Uint32Array(faceCount * 3).fill(INVALID_ID);
  // Two incident faces provide reverse VT proposals back to the opposite side.
  const vertexFaceSeeds = new Uint32Array(vertexCount * 2).fill(INVALID_ID);
  const edgeFaces = Array.from({ length: edgeCount }, () => []);
  for (let f = 0; f < faceCount; f++) {
    for (let k = 0; k < 3; k++) {
      const base = faces[f * 3 + k] * 2;
      if (vertexFaceSeeds[base] === INVALID_ID) vertexFaceSeeds[base] = f;
      else if (vertexFaceSeeds[base] !== f && vertexFaceSeeds[base + 1] === INVALID_ID) vertexFaceSeeds[base + 1] = f;
    }
    for (let k = 0; k < 3; k++) {
      const e = edgeIds.get(key(faces[f * 3 + k], faces[f * 3 + (k + 1) % 3]));
      if (e !== undefined) { faceEdges[f * 3 + k] = e; edgeFaces[e].push(f); }
    }
  }
  const faceGraph = new Uint32Array(faceCount * 4).fill(INVALID_ID);
  for (let f = 0; f < faceCount; f++) {
    const links = [];
    for (let k = 0; k < 3; k++) {
      const e = faceEdges[f * 3 + k];
      if (e === INVALID_ID) continue;
      for (const n of edgeFaces[e]) {
        if (n !== f && !links.includes(n)) links.push(n);
        if (links.length === 4) break;
      }
      if (links.length === 4) break;
    }
    faceGraph.set(links, f * 4);
  }

  const arrays = { faces, edges, faceEdges, neighborOffsets, neighborIds, vertexGraph, edgeGraph, faceGraph, vertexFaceSeeds };
  const offsets = {};
  let words = 0;
  for (const [name, array] of Object.entries(arrays)) { offsets[name] = words; words += array.length; }
  const packed = new Uint32Array(Math.max(1, words));
  for (const [name, array] of Object.entries(arrays)) packed.set(array, offsets[name]);
  return { positions, faces, edges, vertexCount, faceCount, edgeCount, packed, offsets,
    averageEdgeLength: edgeCount ? lengthSum / edgeCount : 0.01,
    maximumVertexValence: neighbors.reduce((maximum, ring) => Math.max(maximum, ring.length), 0) };
}

export function packPositions(positions, vertexCount = positions.length / 3) {
  if (positions.length !== vertexCount * 3) throw new RangeError('position count must match the mesh');
  const packed = new Float32Array(vertexCount * 4);
  for (let v = 0; v < vertexCount; v++) {
    for (let axis = 0; axis < 3; axis++) {
      const value = Math.fround(positions[v * 3 + axis]);
      if (!Number.isFinite(value)) throw new RangeError('positions must be finite f32 values');
      packed[v * 4 + axis] = value;
    }
  }
  return packed;
}
