// Optional native-generator cross-check. Requires g++ and the unchanged pinned
// cuda/bench/main.cpp. It compiles only the inspected geometry/motion generators,
// without CUDA headers, collision kernels, or the benchmark executable.
import { readFile, writeFile, mkdtemp, rm } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { UPSTREAM_SCENES, UPSTREAM_SOURCE, createUpstreamScene } from './upstream-scenes.js?v=2.0.0-b';

const sourcePath = fileURLToPath(new URL('../../cuda/bench/main.cpp', import.meta.url));
const source = await readFile(sourcePath, 'utf8');
const sha256 = data => createHash('sha256').update(data).digest('hex');
const sourceSha256 = sha256(source);
if (sourceSha256 !== '17774f765a1cfa48d302d67f2077b176288a721b4142051c47cf2c37a83ac1dc') throw new Error('Pinned native generator source has changed; audit before updating parity expectations');
const start = source.indexOf('struct Scenario {'), end = source.indexOf('\nstruct AlgoSpec {');
if (start < 0 || end <= start) throw new Error('Native generator extraction markers missing');
const generated = `#include <algorithm>\n#include <cmath>\n#include <cstdint>\n#include <functional>\n#include <string>\n#include <utility>\n#include <vector>\n#include <iostream>\n${source.slice(start, end)}
int main() {
  auto scenes = makeScenarios();
  uint32_t count = static_cast<uint32_t>(scenes.size());
  std::cout.write(reinterpret_cast<const char*>(&count), sizeof(count));
  for (const auto& s : scenes) {
    uint32_t header[] = {static_cast<uint32_t>(s.restPos.size()), static_cast<uint32_t>(s.faces.size()), static_cast<uint32_t>(s.steps)};
    std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));
    std::cout.write(reinterpret_cast<const char*>(s.restPos.data()), s.restPos.size() * sizeof(float));
    std::cout.write(reinterpret_cast<const char*>(s.faces.data()), s.faces.size() * sizeof(uint32_t));
    for (int step : {0, s.steps - 1, 64}) {
      auto frame = s.makeFrame(step);
      std::cout.write(reinterpret_cast<const char*>(frame.data()), frame.size() * sizeof(float));
    }
  }
}`;
const directory = await mkdtemp(join(tmpdir(), 'fcd-native-scenes-'));
let report;
try {
  const cpp = join(directory, 'scenes.cpp'), executable = join(directory, 'scenes');
  await writeFile(cpp, generated);
  const compiler = process.env.CXX || 'g++';
  const build = spawnSync(compiler, ['-std=c++17', '-O2', '-ffp-contract=off', cpp, '-o', executable], { encoding: 'utf8' });
  if (build.status !== 0) throw new Error(`Native generator compilation failed: ${build.stderr || build.error}`);
  const run = spawnSync(executable, [], { maxBuffer: 128 * 1024 * 1024 });
  if (run.status !== 0) throw new Error(`Native generator failed: ${run.stderr?.toString() || run.error}`);
  const bytes = run.stdout;
  let offset = 0;
  const uint = () => { const value = bytes.readUInt32LE(offset); offset += 4; return value; };
  const floats = count => { const values = new Float32Array(count); for (let i = 0; i < count; i++) { values[i] = bytes.readFloatLE(offset); offset += 4; } return values; };
  const arrayHash = values => sha256(Buffer.from(values.buffer, values.byteOffset, values.byteLength));
  const delta = (a, b) => {
    if (a.length !== b.length) throw new Error('Native and JavaScript coordinate array lengths differ');
    let maximum = 0, sumSq = 0, differingValues = 0;
    for (let i = 0; i < a.length; i++) { const error = Math.abs(a[i] - b[i]); maximum = Math.max(maximum, error); sumSq += error * error; differingValues += Number(error !== 0); }
    return { maximumAbsoluteErrorMetres: maximum, rmsErrorMetres: Math.sqrt(sumSq / a.length), differingValues, totalValues: a.length, nativeSha256: arrayHash(a), javascriptSha256: arrayHash(b) };
  };
  const count = uint();
  if (count !== UPSTREAM_SCENES.length) throw new Error('Native scene count differs');
  const cases = [];
  for (let s = 0; s < count; s++) {
    const coordinateCount = uint(), indexCount = uint(), steps = uint(), nativeRest = floats(coordinateCount);
    const nativeFaces = new Uint32Array(indexCount);
    for (let i = 0; i < indexCount; i++) nativeFaces[i] = uint();
    const scene = createUpstreamScene(UPSTREAM_SCENES[s].id), frames = [];
    const facesMatchExactly = nativeFaces.length === scene.mesh.faces.length && nativeFaces.every((value, i) => value === scene.mesh.faces[i]);
    for (const step of [0, steps - 1, 64]) frames.push({ step, isNativeSchedule: step < steps, ...delta(floats(coordinateCount), scene.positionsAt(step)) });
    const rest = delta(nativeRest, scene.mesh.positions), maximum = Math.max(rest.maximumAbsoluteErrorMetres, ...frames.map(f => f.maximumAbsoluteErrorMetres));
    cases.push({ id: scene.id, name: scene.name, vertices: coordinateCount / 3, triangles: indexCount / 3, facesMatchExactly, nativeFacesSha256: arrayHash(nativeFaces), rest, frames, passed: facesMatchExactly && maximum <= 5e-7 });
  }
  if (offset !== bytes.length) throw new Error('Unexpected extra native-export bytes');
  report = {
    suite: 'upstream-scene-generator-parity-v1', generatedAt: new Date().toISOString(), source: UPSTREAM_SOURCE,
    sourceSha256, compiler: spawnSync(compiler, ['--version'], { encoding: 'utf8' }).stdout.split('\n')[0],
    compilerFlags: ['-std=c++17', '-O2', '-ffp-contract=off'], coordinateToleranceMetres: 5e-7,
    topologyRequirement: 'Every triangle index matches exactly, including deterministic shuffled vertex and face IDs.',
    frameCoverage: 'Every vertex at frame 0, final native frame, and extrapolated frame 64 for each of 12 scenes. This checks generator parity, not collision correctness.',
    passed: cases.every(c => c.passed), cases,
  };
} finally { await rm(directory, { recursive: true, force: true }); }
const outputIndex = process.argv.indexOf('--output');
if (outputIndex >= 0) {
  if (!process.argv[outputIndex + 1]) throw new Error('--output needs a path');
  await writeFile(process.argv[outputIndex + 1], JSON.stringify(report, null, 2) + '\n');
}
console.log(JSON.stringify({ passed: report.passed, cases: report.cases.map(c => ({ id: c.id, facesMatchExactly: c.facesMatchExactly, maximumErrorMetres: Math.max(c.rest.maximumAbsoluteErrorMetres, ...c.frames.map(f => f.maximumAbsoluteErrorMetres)), passed: c.passed })) }, null, 2));
if (!report.passed) process.exitCode = 1;
