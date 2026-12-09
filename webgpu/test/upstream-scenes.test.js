import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, SCENE_NAMES } from './scenes.js?v=2.0.0-c';
import { oracleContacts } from './oracle.js?v=2.0.0-c';
import { UPSTREAM_SCENES, createUpstreamScene, upstreamEvaluationFrames } from './upstream-scenes.js?v=2.0.0-c';
import { sampleQueryIds, spatialOracleContacts, compareSpatialContacts } from './spatial-oracle.js?v=2.0.0-c';

test('all twelve upstream scenes retain original native dimensions and finite trajectories', () => {
  assert.equal(UPSTREAM_SCENES.length, 12);
  for (const descriptor of UPSTREAM_SCENES) {
    const scene = createUpstreamScene(descriptor.id);
    assert.equal(scene.mesh.positions.length / 3, descriptor.originalVertices, descriptor.id);
    assert.equal(scene.mesh.faces.length / 3, descriptor.originalFaces, descriptor.id);
    assert.equal(scene.metadata.originalResolution, true);
    assert.deepEqual(scene.metadata.dimensions, descriptor.dimensions);
    for (const step of [0, descriptor.steps - 1, 64]) {
      const positions = scene.positionsAt(step);
      assert.equal(positions.length, scene.mesh.positions.length);
      assert.ok(positions.every(Number.isFinite), descriptor.id);
    }
    for (const index of scene.mesh.faces) assert.ok(index < descriptor.originalVertices);
  }
});

test('scaled upstream fixtures preserve motion units and deterministic random topology', () => {
  for (const descriptor of UPSTREAM_SCENES) {
    const a = createUpstreamScene(descriptor.id, { scale: 0.1 }), b = createUpstreamScene(descriptor.id, { scale: 0.1 });
    assert.deepEqual(a.mesh.faces, b.mesh.faces);
    assert.deepEqual(a.positionsAt(23), b.positionsAt(23));
    assert.equal(a.radius, Math.fround(descriptor.radius));
    assert.equal(a.metadata.originalResolution, false);
    assert.ok(a.mesh.positions.length < descriptor.originalVertices * 3);
    assert.deepEqual(upstreamEvaluationFrames(a), [...new Set([0, 1, 2, ...a.evalSteps])].sort((x, y) => x - y));
    assert.deepEqual(upstreamEvaluationFrames(a, { extended: true }).slice(-2), [32, 64]);
  }
  assert.throws(() => createUpstreamScene('missing'), /Unknown/);
  assert.throws(() => createUpstreamScene('shear-8k', { scale: 0 }), /scale/);
  assert.throws(() => createUpstreamScene('shear-8k').positionsAt(-1), /nonnegative/);
});

test('conservative spatial reference exactly matches exhaustive reference on original small fixtures', () => {
  for (const name of SCENE_NAMES) {
    const scene = createScene(name, 5), positions = scene.positionsAt(2);
    const config = { radius: scene.radius, localCreaseRadius: scene.localCreaseRadius };
    const full = oracleContacts(scene.mesh, positions, config), indexed = spatialOracleContacts(scene.mesh, positions, config);
    assert.deepEqual(indexed.vtAll, full.vtAll, name);
    assert.deepEqual(indexed.eeAll, full.eeAll, name);
    assert.deepEqual(indexed.vtPairs, full.vtPairs, name);
    assert.deepEqual(indexed.eePairs, full.eePairs, name);
    assert.equal(indexed.coverage.kind, 'full');
    assert.equal(compareSpatialContacts(full, indexed).exactMatch, true);
  }
});

test('conservative spatial reference matches exhaustive reference for every reduced upstream workload', () => {
  for (const descriptor of UPSTREAM_SCENES) {
    const scene = createUpstreamScene(descriptor.id, { scale: 0.07 });
    const positions = scene.positionsAt(scene.steps - 1), config = { radius: scene.radius, localCreaseRadius: scene.localCreaseRadius };
    const full = oracleContacts(scene.mesh, positions, config), indexed = spatialOracleContacts(scene.mesh, positions, config);
    assert.deepEqual(indexed.vtPairs, full.vtPairs, descriptor.id);
    assert.deepEqual(indexed.eePairs, full.eePairs, descriptor.id);
    assert.deepEqual(indexed.vtAll, full.vtAll, descriptor.id);
    assert.deepEqual(indexed.eeAll, full.eeAll, descriptor.id);
  }
});

test('query sampling is seeded, stratified, unique and honest about untested geometry', () => {
  const first = sampleQueryIds(10000, 256, 77), again = sampleQueryIds(10000, 256, 77);
  assert.deepEqual(first, again); assert.equal(new Set(first).size, 256);
  assert.notDeepEqual(first, sampleQueryIds(10000, 256, 78));
  assert.deepEqual(sampleQueryIds(3, 256), Uint32Array.from([0, 1, 2]));
  assert.equal(sampleQueryIds(0).length, 0);
  const scene = createScene('parallel-layers', 4), positions = scene.positionsAt(1), options = { radius: scene.radius, localCreaseRadius: scene.localCreaseRadius };
  const full = oracleContacts(scene.mesh, positions, options);
  const sampled = spatialOracleContacts(scene.mesh, positions, { ...options, vertexQueries: [0, 2, 9], edgeQueries: [1, 8] });
  assert.equal(sampled.coverage.kind, 'sampled'); assert.equal(sampled.coverage.sampledVertices, 3); assert.equal(sampled.coverage.sampledEdges, 2);
  for (const id of [0, 2, 9]) assert.deepEqual(sampled.vtAll[id], full.vtAll[id]);
  for (const id of [1, 8]) assert.deepEqual(sampled.eeAll[id], full.eeAll[id]);
  assert.equal(compareSpatialContacts(full, sampled).exactMatch, true);
  const bad = { ...full, vtPairs: Uint32Array.from([...full.vtPairs, 9999, 0]) };
  assert.equal(compareSpatialContacts(bad, sampled).globalStructure.vt.outOfRange, 1);
  assert.equal(compareSpatialContacts(bad, sampled).valid, false);
  assert.throws(() => spatialOracleContacts(scene.mesh, positions, { ...options, vertexQueries: [0, 0] }), /duplicate/);
});

test('zero expected sampled contacts are marked as no accuracy evidence', () => {
  const scene = createScene('empty');
  const expected = spatialOracleContacts(scene.mesh);
  const result = compareSpatialContacts({ vtPairs: new Uint32Array(), eePairs: new Uint32Array() }, expected);
  assert.equal(result.valid, true); assert.equal(result.hasVtAccuracyEvidence, false); assert.equal(result.hasEeAccuracyEvidence, false);
});

test('integer query strata never duplicate IDs near the sampling budget', () => {
  for (let population = 0; population <= 513; population++) {
    for (const seed of [0x5eedc011, 0x5eedc011 ^ 0xe11e]) {
      const selected = sampleQueryIds(population, 256, seed);
      assert.equal(selected.length, Math.min(population, 256));
      assert.equal(new Set(selected).size, selected.length, `population=${population}, seed=${seed}`);
      for (let i = 0; i < selected.length; i++) {
        assert.ok(selected[i] < population);
        if (i) assert.ok(selected[i] > selected[i - 1]);
      }
    }
  }
});

test('all native and quick workload query populations produce unique samples for benchmark seeds', () => {
  const seeds = [0x5eedc011, 0x5eedc011 ^ 0xe11e];
  for (const descriptor of UPSTREAM_SCENES) for (const scale of [1, 0.25]) {
    const scene = createUpstreamScene(descriptor.id, { scale });
    for (const population of [scene.metadata.vertexCount, scene.metadata.edgeCount]) {
      for (const budget of [64, 128, 256, 1024]) for (const seed of seeds) {
        const selected = sampleQueryIds(population, budget, seed);
        const context = `${descriptor.id} scale=${scale} population=${population} budget=${budget} seed=${seed}`;
        assert.equal(selected.length, Math.min(population, budget), context);
        assert.equal(new Set(selected).size, selected.length, context);
        assert.ok(selected.every(id => id < population), context);
        assert.deepEqual(selected, sampleQueryIds(population, budget, seed), context);
      }
    }
  }
});
