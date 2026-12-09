import { runUpstreamBenchmark } from './benchmark.js?v=2.0.0-b';
import { UPSTREAM_SCENES } from '../test/upstream-scenes.js?v=2.0.0-b';

const $ = id => document.getElementById(id);
const status = $('status'), run = $('run'), stop = $('stop'), results = $('results'), output = $('benchmark-json');
let controller, report;
for (const scene of UPSTREAM_SCENES) {
  const option = document.createElement('option'); option.value = scene.id; option.textContent = scene.name; $('scene-select').append(option);
}
const percent = value => value == null ? 'No reference contacts' : `${(100 * value).toFixed(2)}%`;
const ms = value => value == null ? 'Unavailable' : `${value.toFixed(3)} ms`;
function addCase(item) {
  if (item.error) {
    const row = document.createElement('tr'), cell = document.createElement('td'); cell.colSpan = 7; cell.className = 'fail'; cell.textContent = `${item.name}: ${item.error}`; row.append(cell); results.append(row); return;
  }
  for (const measurement of item.runs) {
    const row = document.createElement('tr'); row.className = measurement.mode;
    const name = document.createElement('td'); name.textContent = item.name; const mode = document.createElement('small'); mode.textContent = measurement.mode === 'quality' ? 'Quality mode' : 'First browser backend'; name.append(mode); row.append(name);
    const values = [item.metadata.vertexCount.toLocaleString(), percent(measurement.minimumVtRecall), percent(measurement.minimumEeRecall), ms(measurement.gpuMs?.median), ms(measurement.submissionAndReadbackMs?.median), item.aborted ? 'Stopped / incomplete' : measurement.inconclusive ? 'No accuracy evidence' : measurement.targetMet ? 'Target met' : 'Below target'];
    for (let i = 0; i < values.length; i++) { const td = document.createElement('td'); td.textContent = values[i]; if (i === values.length - 1) td.className = measurement.targetMet ? 'pass' : 'fail'; row.append(td); }
    results.append(row);
  }
}
run.addEventListener('click', async () => {
  run.disabled = true; stop.disabled = false; $('download').disabled = true;
  for (const select of document.querySelectorAll('select')) select.disabled = true;
  status.dataset.state = 'running'; status.textContent = 'Requesting a GPU adapter…'; results.replaceChildren(); output.textContent = 'Running…'; report = null;
  controller = new AbortController(); let device;
  try {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable. Use a supported browser over HTTPS or localhost.');
    const adapter = await navigator.gpu.requestAdapter(); if (!adapter) throw new Error('No GPU adapter is available.');
    const requiredFeatures = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
    device = await adapter.requestDevice({ requiredFeatures });
    const info = adapter.info;
    const adapterInfo = info ? { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description, isFallbackAdapter: info.isFallbackAdapter } : {};
    report = await runUpstreamBenchmark(device, {
      profile: $('profile-select').value, extended: $('trajectory-select').value === 'extended', queryBudget: Number($('query-select').value),
      sceneIds: $('scene-select').value === 'all' ? UPSTREAM_SCENES.map(scene => scene.id) : [$('scene-select').value],
      adapterInfo, signal: controller.signal,
      onProgress(progress) {
        if (progress.stage === 'prepare') status.textContent = `${progress.sceneIndex + 1}/${progress.sceneCount} · ${progress.name} · preparing ${progress.vertices.toLocaleString()} vertices`;
        if (progress.stage === 'frame') status.textContent = `${progress.sceneIndex + 1}/${progress.sceneCount} · ${progress.name} · checked step ${progress.step}/${progress.finalStep}`;
        if (progress.stage === 'case') { addCase(progress.item); status.textContent = `${progress.sceneIndex}/${progress.sceneCount} scenes completed`; }
      },
    });
    output.textContent = JSON.stringify(report, null, 2);
    status.textContent = `${report.aborted ? 'Stopped. ' : ''}${report.summary}. ${report.timestampQueryEnabled ? 'GPU timestamps enabled.' : 'GPU timestamps unavailable; wall times reported.'}`;
    status.dataset.state = report.passed ? 'passed' : 'failed';
    $('download').disabled = false;
  } catch (error) {
    report = { passed: false, completed: false, error: error.message || String(error) };
    output.textContent = JSON.stringify(report, null, 2); status.textContent = report.error; status.dataset.state = 'failed'; $('download').disabled = false;
  } finally {
    device?.destroy(); run.disabled = false; stop.disabled = true;
    for (const select of document.querySelectorAll('select')) select.disabled = false;
  }
});
stop.addEventListener('click', () => { controller?.abort(); stop.disabled = true; status.textContent = 'Stopping after the current check…'; });
$('download').addEventListener('click', () => {
  if (!report) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2) + '\n'], { type: 'application/json' }));
  const link = document.createElement('a'); link.href = url; link.download = `fast-collision-${report.profile || 'benchmark'}-${new Date().toISOString().slice(0, 10)}.json`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
});
const params = new URLSearchParams(location.search);
if (params.get('profile') === 'native') $('profile-select').value = 'native';
if (params.get('extended') === '1') $('trajectory-select').value = 'extended';
if (UPSTREAM_SCENES.some(scene => scene.id === params.get('scene'))) $('scene-select').value = params.get('scene');
if (params.has('autorun')) run.click();
