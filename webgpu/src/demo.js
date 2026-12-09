import { createDetector } from './detector.js?v=2.0.0-c';
import { ContactRenderer } from './renderer.js?v=2.0.0-c';
import { createScene } from '../test/scenes.js?v=2.0.0-c';
import { runValidation } from '../test/validation.js?v=2.0.0-c';

const el = (id) => document.getElementById(id);
const names = { 'parallel-layers':'Sliding layers', 'folding-sheet':'Folded sheet', 'crossing-edges':'Crossing edges', irregular:'Irregular mesh', translated:'Translated layers', degenerate:'Degenerate geometry', empty:'Empty mesh' };
const state = { device:null, adapterInfo:{}, renderer:null, detector:null, scene:null, step:0, playing:!matchMedia('(prefers-reduced-motion: reduce)').matches, busy:false, validating:false, generation:0, positions:null, results:null, lost:false };
let animationId=0;

function error(message) {
  el('error-banner').hidden=false;el('error-banner').textContent=String(message);
  el('device-status').dataset.state='fail';
  el('canvas-placeholder').textContent='The viewer is unavailable. See the message above.';
  el('canvas-placeholder').hidden=false;
}

function playbackLabel() { el('play-button').textContent=state.playing?'Ⅱ Pause':'▶ Play'; }
function controls(disabled) { for(const id of ['scene-select','play-button','reset-button','validate-button'])el(id).disabled=disabled; }
function number(value) { return Number(value || 0).toLocaleString(); }

async function step() {
  if(state.busy||state.validating||state.lost||!state.detector)return;
  state.busy=true;
  const generation=state.generation;
  try {
    const positions=state.scene.positionsAt(state.step);
    const started=performance.now();
    const results=await state.detector.detect(positions,{radius:state.scene.radius});
    const milliseconds=performance.now()-started;
    if(generation!==state.generation)return;
    state.positions=positions;state.results=results;
    state.renderer.update(positions,results,el('contacts-toggle').checked);
    el('vt-count').textContent=number(results.vtCount ?? results.vtPairs.length/2);
    el('ee-count').textContent=number(results.eeCount ?? results.eePairs.length/2);
    el('frame-ms').textContent=milliseconds.toFixed(2);
    const overflow=(results.vtOverflow||0)+(results.eeOverflow||0);
    el('overflow-count').textContent=number(overflow);
    el('overflow-count').style.color=overflow?'#ffac87':'#dce5ef';
    el('canvas-placeholder').hidden=true;
    if(state.playing)state.step+=.08;
  } catch(cause) {
    state.playing=false;playbackLabel();
    error('The GPU detection step failed. '+(cause?.message||cause));
    console.error(cause);
  } finally { state.busy=false; }
}

async function waitForIdle() {
  while(state.busy)await new Promise(resolve=>setTimeout(resolve,16));
}

async function selectScene(name) {
  controls(true);
  const wasPlaying=state.playing;state.playing=false;
  await waitForIdle();state.generation++;
  try {
    const scene=createScene(name);
    const next=await createDetector(state.device,scene.mesh,{radius:scene.radius,localCreaseRadius:scene.localCreaseRadius});
    state.detector?.destroy();state.detector=next;state.scene=scene;state.step=0;
    state.renderer.setScene(scene.mesh,next.edges,scene.positionsAt(0));
    el('scene-description').textContent=scene.description;
    el('viewer-scene-label').textContent=names[name]||name;
    el('vertex-count').textContent=number(scene.mesh.positions.length/3);
    el('face-count').textContent=number(scene.mesh.faces.length/3);
    el('edge-count').textContent=number(next.edges.length/2);
    el('radius-value').textContent=scene.radius.toFixed(4)+' units';
    el('error-banner').hidden=true;
    await step();
    state.playing=wasPlaying;
  } catch(cause){error('Could not load this scene. '+(cause?.message||cause));console.error(cause);}
  finally{controls(state.lost);playbackLabel();}
}

async function validate() {
  if(state.validating)return;
  const wasPlaying=state.playing;state.playing=false;playbackLabel();controls(true);
  await waitForIdle();state.validating=true;
  el('validation-panel').hidden=false;
  el('validation-json').dataset.state='pending';
  el('validation-json').textContent='Running GPU contact detection and independent CPU comparisons…';
  el('validation-badge').dataset.state='pending';el('validation-badge').textContent='Running';
  el('validation-status').dataset.state='pending';el('validation-status').textContent='Validation is running. Animation is paused.';
  el('validation-progress').replaceChildren();
  try {
    const report=await runValidation(state.device,{adapterInfo:state.adapterInfo,onCase(result){
      const row=document.createElement('div');
      const label=result.name||result.scene||result.id||'Validation case';
      const passed=result.passed??result.pass??result.valid;
      row.textContent=(passed===false?'✕ ':'✓ ')+label;
      row.className=passed===false?'case-fail':'case-ok';
      el('validation-progress').append(row);
      el('validation-status').textContent='Checking '+label+'…';
    }});
    const passed=report.passed===true||(report.passed!==false&&report.ok===true);
    const status=passed?'pass':'fail';
    el('validation-json').textContent=JSON.stringify(report,null,2);
    el('validation-json').dataset.state=status;
    el('validation-badge').dataset.state=status;
    el('validation-badge').textContent=passed?'Checks passed':'Review results';
    el('validation-status').dataset.state=status;
    el('validation-status').textContent=passed?'Validation checks passed. Recall and timing are listed below.':'Validation completed with findings. See the report below.';
  } catch(cause) {
    const report={passed:false,error:String(cause?.message||cause)};
    el('validation-json').textContent=JSON.stringify(report,null,2);
    el('validation-json').dataset.state='fail';
    el('validation-badge').dataset.state='fail';el('validation-badge').textContent='Validation failed';
    el('validation-status').dataset.state='fail';el('validation-status').textContent='Validation failed. The full error is below.';
    console.error(cause);
  } finally {state.validating=false;state.playing=wasPlaying&&!state.lost;controls(state.lost);playbackLabel();}
}

el('play-button').addEventListener('click',()=>{state.playing=!state.playing;playbackLabel();});
el('reset-button').addEventListener('click',async()=>{if(state.validating)return;const wasPlaying=state.playing;state.playing=false;await waitForIdle();state.detector.reset();state.step=0;await step();state.playing=wasPlaying;playbackLabel();});
el('scene-select').addEventListener('change',()=>selectScene(el('scene-select').value));
el('contacts-toggle').addEventListener('change',()=>{if(state.positions)state.renderer.update(state.positions,state.results,el('contacts-toggle').checked);});
el('validate-button').addEventListener('click',validate);

let lastFrame=0;
function animate(time) {
  animationId=requestAnimationFrame(animate);
  if(state.playing&&!document.hidden&&time-lastFrame>33){lastFrame=time;void step();}
}

async function init() {
  playbackLabel();
  if(!window.isSecureContext){error('WebGPU requires HTTPS or localhost. Open this demo using a secure site or a local development server.');el('device-label').textContent='Secure context required';return;}
  if(!navigator.gpu){error('WebGPU is not available in this browser. Try a supported current browser and operating system with GPU acceleration enabled.');el('device-label').textContent='WebGPU unavailable';return;}
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter){error('The browser could not provide a WebGPU adapter. The device or driver may not support WebGPU.');el('device-label').textContent='No WebGPU adapter';return;}
  state.device=await adapter.requestDevice();
  const info=adapter.info||{};
  state.adapterInfo={vendor:info.vendor,architecture:info.architecture,device:info.device,description:info.description,isFallbackAdapter:info.isFallbackAdapter};
  const hardware=[info.vendor,info.architecture].filter(Boolean).join(' · ');
  el('device-label').textContent='WebGPU ready'+(hardware?' · '+hardware:'');
  el('device-status').dataset.state='pass';
  state.device.addEventListener('uncapturederror',event=>{console.error(event.error);error('WebGPU validation error: '+event.error.message);});
  state.device.lost.then(info=>{if(info.reason==='destroyed')return;state.lost=true;state.playing=false;controls(true);playbackLabel();error('The GPU device was lost. Reload the page to reconnect. '+(info.message||''));el('device-label').textContent='GPU device lost';});
  state.renderer=new ContactRenderer(state.device,el('viewer'));
  await selectScene(el('scene-select').value);
  animationId=requestAnimationFrame(animate);
}

window.addEventListener('pagehide',()=>{cancelAnimationFrame(animationId);state.playing=false;state.detector?.destroy();state.renderer?.destroy();state.device?.destroy();});
init().catch(cause=>{console.error(cause);error(cause?.message||cause);el('device-label').textContent='Initialization failed';});
