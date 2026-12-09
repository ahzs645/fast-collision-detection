import { spatialOracleContacts, compareSpatialContacts } from '../test/spatial-oracle.js?v=2.0.0-a';

let mesh, options;
self.addEventListener('message', event => {
  const { id, type, payload } = event.data;
  try {
    if (type === 'initialize') {
      mesh = payload.mesh; options = payload.options;
      self.postMessage({ id, result: { ready: true } });
      return;
    }
    if (type !== 'evaluate' || !mesh) throw new Error('Oracle worker is not initialized');
    const began = performance.now();
    const expected = spatialOracleContacts(mesh, payload.positions, options);
    const oracleMs = performance.now() - began;
    const comparisons = payload.outputs.map(output => ({
      mode: output.mode,
      ...compareSpatialContacts(output, expected),
    }));
    self.postMessage({ id, result: { oracleMs, coverage: expected.coverage, comparisons } });
  } catch (error) {
    self.postMessage({ id, error: error.message || String(error) });
  }
});
