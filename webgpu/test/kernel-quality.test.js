import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildTopology, INVALID_ID } from '../src/topology.js?v=2.0.0-b';

test('reverse VT seeds are incident faces, handle repeated corners and retain isolated sentinels', () => {
  const mesh = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 3, 3, 3]),
    faces: new Uint32Array([0, 0, 1, 0, 1, 2, 0, 2, 3]),
  };
  const topology = buildTopology(mesh);
  const seeds = topology.packed.slice(topology.offsets.vertexFaceSeeds);
  assert.deepEqual(Array.from(seeds), [0, 1, 0, 1, 1, 2, 2, INVALID_ID, INVALID_ID, INVALID_ID]);
  for (let vertex = 0; vertex < 5; vertex++) {
    for (const face of seeds.slice(vertex * 2, vertex * 2 + 2)) {
      if (face !== INVALID_ID) assert.ok(mesh.faces.slice(face * 3, face * 3 + 3).includes(vertex));
    }
  }
});
