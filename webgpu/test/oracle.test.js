import test from 'node:test';
import assert from 'node:assert/strict';
import { buildEdges, oracleContacts, compareContacts, pointSegmentDistanceSq, pointTriangleDistanceSq, segmentSegmentDistanceSq } from './oracle.js?v=2.0.0-a';
import { createScene, SCENE_NAMES } from './scenes.js?v=2.0.0-a';

function close(actual, expected, epsilon = 1e-12) {
  assert.ok(Number.isFinite(actual), `non-finite distance: ${actual}`);
  assert.ok(Math.abs(actual - expected) <= epsilon, `${actual} != ${expected}`);
}
function hasPair(pairs, a, b) {
  for (let i = 0; i < pairs.length; i += 2) if (pairs[i] === a && pairs[i + 1] === b) return true;
  return false;
}

test('point/segment geometry includes projections, endpoints and zero-length edges', () => {
  close(pointSegmentDistanceSq([0.5, 2, 0], [0, 0, 0], [1, 0, 0]), 4);
  close(pointSegmentDistanceSq([2, 0, 0], [0, 0, 0], [1, 0, 0]), 1);
  close(pointSegmentDistanceSq([1, 2, 3], [0, 0, 0], [0, 0, 0]), 14);
});

test('point/triangle geometry handles interior, outside, collinear and collapsed triangles', () => {
  close(pointTriangleDistanceSq([0.25, 0.25, 2], [0, 0, 0], [1, 0, 0], [0, 1, 0]), 4);
  close(pointTriangleDistanceSq([2, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]), 1);
  close(pointTriangleDistanceSq([1, 2, 0], [0, 0, 0], [2, 0, 0], [1, 0, 0]), 4);
  close(pointTriangleDistanceSq([0, 0, 0], [2, 3, 4], [2, 3, 4], [2, 3, 4]), 29);
  close(pointTriangleDistanceSq([0.5, 2e-10, 0.1], [0, 0, 0], [1, 0, 0], [1, 1e-9, 0]), 0.01);
});

test('segment distance captures interior crossing, shallow crossings, skew and degeneracy', () => {
  close(segmentSegmentDistanceSq([-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]), 0);
  close(segmentSegmentDistanceSq([0, 0, 0], [1, 0, 0], [0, 1e-9, 0], [1, -1e-9, 0]), 0);
  close(segmentSegmentDistanceSq([-1, 0, 0], [1, 0, 0], [0, -1, 0.02], [0, 1, 0.02]), 0.0004);
  close(segmentSegmentDistanceSq([0, 0, 0], [1, 0, 0], [0, 0.001, 0], [1, 0.001, 0]), 0.000001);
  close(segmentSegmentDistanceSq([0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]), 1);
});

test('geometry distances are invariant under translation within binary64 tolerance', () => {
  const points = [[-0.1, 0.01, 0], [0.1, 0.03, 0], [0, -0.1, 0.004], [0, 0.1, 0.004]];
  const shifted = points.map(p => p.map((v, i) => v + [2048, -4096, 512][i]));
  close(segmentSegmentDistanceSq(...shifted), segmentSegmentDistanceSq(...points), 1e-11);
});

test('edge extraction is unique, canonical and sorted independently of face order', () => {
  const faces = [2, 0, 1, 2, 1, 3];
  assert.deepEqual([...buildEdges(faces)], [0, 1, 0, 2, 1, 2, 1, 3, 2, 3]);
  assert.deepEqual(buildEdges(faces), buildEdges([3, 1, 2, 1, 0, 2]));
  assert.deepEqual([...buildEdges([0, 0, 1])], [0, 0, 0, 1]);
  assert.throws(() => buildEdges([0, 1]), /groups of 3/);
  assert.throws(() => buildEdges([0, 1, -1]), /outside/);
});

function layeredTriangles(tied = false) {
  const positions = [0, 0, 0], faces = [];
  for (let f = 0; f < 5; f++) {
    const z = tied ? 0.001 : (f + 1) * 0.001;
    const first = positions.length / 3;
    positions.push(-0.02, -0.02, z, 0.02, -0.02, z, 0, 0.02, z);
    faces.push(first, first + 1, first + 2);
  }
  return { positions: Float64Array.from(positions), faces: Uint32Array.from(faces) };
}

test('nearest-K selection and all-within-radius count remain separate', () => {
  const mesh = layeredTriangles();
  const result = oracleContacts(mesh, mesh.positions, { radius: 0.01, localCreaseRadius: 0 });
  assert.equal(result.vtAll[0].length, 5);
  const targets = [];
  for (let i = 0; i < result.vtPairs.length; i += 2) if (result.vtPairs[i] === 0) targets.push(result.vtPairs[i + 1]);
  assert.deepEqual(targets, [0, 1, 2, 3]);
  close(result.vtAll[0][0].distanceSq, 0.000001);
  const compared = compareContacts(result, result);
  assert.equal(compared.exactMatch, true);
  assert.ok(compared.vt.allWithinRadiusRecall < 1, 'Top-K is deliberately not all eligible contacts');
});

test('distance ties at the K boundary accept an alternative equally close contact', () => {
  const mesh = layeredTriangles(true);
  const expected = oracleContacts(mesh, mesh.positions, { radius: 0.01, k: 4 });
  const actual = { vtPairs: new Uint32Array(expected.vtPairs), eePairs: expected.eePairs };
  for (let i = 0; i < actual.vtPairs.length; i += 2) if (actual.vtPairs[i] === 0 && actual.vtPairs[i + 1] === 3) actual.vtPairs[i + 1] = 4;
  const comparison = compareContacts(actual, expected);
  assert.equal(comparison.exactMatch, true);
  assert.ok(comparison.vt.strictMatches < comparison.vt.expectedCount);
});

test('comparator does not credit duplicates, invalid IDs, reversed EE ownership or excess K', () => {
  const mesh = layeredTriangles();
  const expected = oracleContacts(mesh, mesh.positions, { radius: 0.01 });
  const actual = {
    vtPairs: [...expected.vtPairs, 0, 0, 999, 0, 0, 4],
    eePairs: [...expected.eePairs, 1, 0],
  };
  const compared = compareContacts(actual, expected);
  assert.equal(compared.valid, false);
  assert.equal(compared.vt.duplicates, 1);
  assert.equal(compared.vt.outOfRange, 1);
  assert.equal(compared.vt.topKExcess, 1);
  assert.equal(compared.ee.invalid, 1);
});

test('VT membership is always excluded, and strict query radius excludes the boundary', () => {
  const mesh = { positions: [0, 0, 0.01, -1, -1, 0, 1, -1, 0, 0, 1, 0], faces: [1, 2, 3] };
  const result = oracleContacts(mesh, mesh.positions, { radius: 0.01 });
  assert.equal(hasPair(result.vtPairs, 0, 0), false);
  for (const v of [1, 2, 3]) assert.equal(hasPair(result.vtPairs, v, 0), false);
  mesh.positions[2] = 0.009;
  assert.equal(hasPair(oracleContacts(mesh, mesh.positions, { radius: 0.01 }).vtPairs, 0, 0), true);
});

test('VT crease guard uses every ring neighbour, including neighbours past eight', () => {
  const positions = [0, 0, 0.003];
  for (let i = 0; i < 10; i++) positions.push(i + 10, 1, 0);
  positions.push(-0.1, -0.1, 0, 0.1, -0.1, 0, 0, 0.1, 0);
  const faces = [11, 12, 13];
  const edges = [];
  for (let i = 1; i <= 11; i++) edges.push(0, i);
  edges.push(11, 12, 11, 13, 12, 13);
  const mesh = { positions, faces, edges };
  assert.equal(hasPair(oracleContacts(mesh).vtPairs, 0, 0), false);
  positions[2] = 0.002;
  assert.equal(hasPair(oracleContacts(mesh).vtPairs, 0, 0), true);
  assert.equal(hasPair(oracleContacts(mesh, positions, { localCreaseRadius: 0 }).vtPairs, 0, 0), false);
});

test('EE excludes shared endpoints and applies ring crease guard with canonical query ownership', () => {
  const positions = [-1, 0, 0, 1, 0, 0, 0, -1, 0.003, 0, 1, 0.003];
  const mesh = { positions, faces: [], edges: [0, 1, 2, 3, 0, 2] };
  let result = oracleContacts(mesh);
  assert.equal(hasPair(result.eePairs, 0, 1), false, 'ring-related edge is above crease distance');
  positions[8] = positions[11] = 0.002;
  result = oracleContacts(mesh);
  assert.equal(hasPair(result.eePairs, 0, 1), true);
  assert.equal(hasPair(result.eePairs, 1, 0), false);
  assert.equal(hasPair(result.eePairs, 0, 2), false, 'shared endpoint');
  assert.equal(hasPair(result.eePairs, 1, 2), false, 'shared endpoint');
});

test('empty geometry yields empty contacts; malformed inputs are rejected', () => {
  const empty = createScene('empty');
  const result = oracleContacts(empty.mesh);
  assert.equal(result.vtPairs.length + result.eePairs.length, 0);
  assert.equal(compareContacts(result, result).exactMatch, true);
  const invalid = createScene('invalid');
  assert.throws(() => oracleContacts(invalid.mesh), /outside/);
  assert.throws(() => oracleContacts({ positions: [0, 0, NaN], faces: [] }), /finite/);
  assert.throws(() => oracleContacts(empty.mesh, empty.mesh.positions, { radius: 0 }), /radius/);
  assert.throws(() => oracleContacts(empty.mesh, empty.mesh.positions, { k: 0 }), /k/);
  assert.throws(() => oracleContacts(empty.mesh, empty.mesh.positions, { localCreaseRadius: -1 }), /Crease/);
});

test('generated scenes are deterministic, preserve topology and exercise contacts', () => {
  for (const name of SCENE_NAMES) {
    const scene = createScene(name, 5);
    const a = scene.positionsAt(3), b = scene.positionsAt(3);
    assert.deepEqual(a, b, name);
    assert.notEqual(a, b, 'frames must be independent arrays');
    assert.equal(a.length, scene.mesh.positions.length);
    const result = oracleContacts(scene.mesh, a, { radius: scene.radius, localCreaseRadius: scene.localCreaseRadius });
    assert.equal(compareContacts(result, result).exactMatch, true, name);
    if (name !== 'empty') assert.ok(result.vtAllCount + result.eeAllCount > 0, `${name} must contain contact`);
  }
  assert.throws(() => createScene('parallel-layers', 1), /grid size/);
  assert.throws(() => createScene('not-a-scene'), /Unknown/);
});
