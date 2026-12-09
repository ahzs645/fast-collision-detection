import { createClothScene,createGPUSimulation,runSimulationChecks } from './simulation.js?v=2.0.0-c';
import { SimulationRenderer } from './renderer.js?v=2.0.0-c';
const el=id=>document.getElementById(id),autorun=new URL(location.href).searchParams.get('autorun')==='1';
const state={device:null,adapter:{},simulation:null,renderer:null,playing:!autorun&&!matchMedia('(prefers-reduced-motion: reduce)').matches,checking:false,inFlight:0,lost:false};
let frameId=0,lastFrame=0;
function controls(disabled){for(const id of['play-button','reset-button','response-toggle','validate-button'])el(id).disabled=disabled;}
function label(){el('play-button').textContent=state.playing?'Ⅱ Pause':'▶ Play';}
function stats(){el('sim-time').textContent=(state.simulation.stepCount*state.simulation.dt).toFixed(2);el('step-count').textContent=state.simulation.stepCount.toLocaleString();}
function failure(error){const message=String(error?.message??error);state.playing=false;label();el('error-banner').hidden=false;el('error-banner').textContent=message;el('device-status').dataset.state='fail';el('canvas-placeholder').hidden=false;el('canvas-placeholder').textContent='The simulation is unavailable. See the message above.';el('validation-status').dataset.state='failed';el('validation-status').textContent='Simulation unavailable';el('validation-json').dataset.state='failed';el('validation-json').textContent=JSON.stringify({passed:false,error:message},null,2);controls(true);}
function animate(time){
  frameId=requestAnimationFrame(animate);
  if(!state.playing||state.checking||state.lost||!state.simulation||document.hidden||state.inFlight>=2||time-lastFrame<15)return;
  lastFrame=time;
  try{
    const encoder=state.device.createCommandEncoder({label:'GPU-resident cloth frame'}),submission=state.simulation.encode(encoder,{substeps:2});
    state.renderer.encode(encoder);state.device.queue.submit([encoder.finish()]);void submission.releaseAfterSubmission().catch(failure);
    state.inFlight++;void state.device.queue.onSubmittedWorkDone().then(()=>{state.inFlight--;},error=>{state.inFlight--;failure(error);});stats();
  }catch(error){console.error(error);failure(error);}
}
async function validate(){
  if(state.checking)return;state.checking=true;const wasPlaying=state.playing;state.playing=false;label();controls(true);await state.device.queue.onSubmittedWorkDone();
  el('validation-panel').hidden=false;el('validation-status').dataset.state='running';el('validation-status').textContent='Checking the GPU response…';el('validation-badge').dataset.state='pending';el('validation-badge').textContent='Running';el('validation-json').dataset.state='running';el('validation-json').textContent='Running simulation checks…';el('validation-progress').replaceChildren();
  try{
    const report=await runSimulationChecks(state.device,{adapterInfo:state.adapter,onCase(result){const row=document.createElement('div');row.textContent=(result.passed?'✓ ':'✕ ')+result.name;row.className=result.passed?'case-ok':'case-fail';el('validation-progress').append(row);}});
    const result=report.passed?'passed':'failed';el('validation-json').textContent=JSON.stringify(report,null,2);el('validation-json').dataset.state=result;el('validation-status').dataset.state=result;el('validation-status').textContent=report.summary;el('validation-badge').dataset.state=report.passed?'pass':'fail';el('validation-badge').textContent=report.passed?'Checks passed':'Review results';
  }catch(error){el('validation-json').textContent=JSON.stringify({passed:false,error:String(error?.message??error)},null,2);el('validation-json').dataset.state='failed';el('validation-status').dataset.state='failed';el('validation-status').textContent='Simulation checks failed';el('validation-badge').textContent='Checks failed';el('validation-badge').dataset.state='fail';console.error(error);}
  finally{state.checking=false;state.playing=wasPlaying&&!state.lost;controls(state.lost);label();}
}
el('play-button').addEventListener('click',()=>{state.playing=!state.playing;label();});
el('reset-button').addEventListener('click',()=>{state.simulation.reset();state.renderer.draw();stats();});
el('response-toggle').addEventListener('change',()=>{state.simulation.setResponse(el('response-toggle').checked);el('response-label').textContent='Obstacle collisions '+(state.simulation.response?'on':'off');});
el('validate-button').addEventListener('click',validate);
async function init(){
  label();if(!isSecureContext||!navigator.gpu)throw new Error('WebGPU needs a supported browser with GPU acceleration, served through HTTPS or localhost.');
  const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw new Error('No WebGPU adapter is available.');
  state.device=await adapter.requestDevice();const info=adapter.info??{};state.adapter={vendor:info.vendor,architecture:info.architecture,device:info.device,description:info.description,isFallbackAdapter:info.isFallbackAdapter};
  el('device-label').textContent='WebGPU ready · '+[info.vendor,info.architecture].filter(Boolean).join(' · ');el('device-status').dataset.state='pass';
  state.device.addEventListener('uncapturederror',e=>{console.error(e.error);failure(e.error);});
  state.device.lost.then(info=>{if(info.reason==='destroyed')return;state.lost=true;failure('GPU device lost. Reload the page to reconnect. '+(info.message??''));});
  state.simulation=await createGPUSimulation(state.device,createClothScene());state.renderer=new SimulationRenderer(state.device,el('viewer'),state.simulation);state.renderer.draw();
  el('vertex-count').textContent=state.simulation.clothCount.toLocaleString();el('canvas-placeholder').hidden=true;controls(false);frameId=requestAnimationFrame(animate);if(autorun)await validate();
}
window.addEventListener('pagehide',()=>{cancelAnimationFrame(frameId);state.playing=false;state.renderer?.destroy();state.simulation?.destroy();state.device?.destroy();});
init().catch(error=>{console.error(error);failure(error);});
