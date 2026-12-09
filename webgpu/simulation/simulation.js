// GPU-resident integration example. SPDX-License-Identifier: MIT
import { createDetector } from '../src/detector.js?v=2.0.0-c';

let sourcePromise;
const pipelinesByDevice=new WeakMap();
const groups=count=>Math.max(1,Math.ceil(count/64));

export function createClothScene(size=21) {
  if(!Number.isInteger(size)||size<3||size>41)throw new RangeError('Cloth grid must be 3–41 vertices wide');
  const positions=[],faces=[],constraints=[],weights=[];
  for(let z=0;z<size;z++)for(let x=0;x<size;x++){
    positions.push(-.6+x*1.2/(size-1),.65,-.6+z*1.2/(size-1));
    weights.push(z===0&&(x===0||x===size-1)?0:1);
  }
  for(let z=0;z<size-1;z++)for(let x=0;x<size-1;x++){
    const a=z*size+x;faces.push(a,a+size,a+1,a+1,a+size,a+size+1);
  }
  const clothVertexCount=positions.length/3, obstacleFaceStart=faces.length/3;
  const addConstraint=(a,b)=>{const length=Math.hypot(...[0,1,2].map(k=>positions[a*3+k]-positions[b*3+k]));constraints.push([a,b,length]);};
  for(let z=0;z<size;z++)for(let x=0;x<size;x++){
    const a=z*size+x;
    for(const [dx,dz] of [[1,0],[0,1],[1,1],[-1,1],[2,0],[0,2]]){
      const xx=x+dx,zz=z+dz;if(xx>=0&&xx<size&&zz<size)addConstraint(a,zz*size+xx);
    }
  }
  const base=positions.length/3,w=.29,d=.25,b=-.6,t=.1;
  positions.push(-w,b,-d,w,b,-d,w,t,-d,-w,t,-d,-w,b,d,w,b,d,w,t,d,-w,t,d);
  const box=[0,2,1,0,3,2,4,5,6,4,6,7,0,4,7,0,7,3,1,2,6,1,6,5,3,7,6,3,6,2,0,1,5,0,5,4];
  faces.push(...box.map(i=>base+i));weights.push(...Array(8).fill(0));
  const floor=positions.length/3;
  positions.push(-1.4,-.6,-1.4,1.4,-.6,-1.4,1.4,-.6,1.4,-1.4,-.6,1.4);
  faces.push(floor,floor+3,floor+2,floor,floor+2,floor+1);weights.push(0,0,0,0);
  return {name:'Pinned cloth over a rigid block',mesh:{positions:new Float32Array(positions),faces:new Uint32Array(faces)},weights:new Float32Array(weights),constraints,clothVertexCount,obstacleFaceStart};
}

async function computePipelines(device) {
  if(!pipelinesByDevice.has(device))pipelinesByDevice.set(device,(async()=>{
    sourcePromise??=fetch(new URL('./solver.wgsl?v=2.0.0-c',import.meta.url)).then(r=>{if(!r.ok)throw new Error('Could not load the simulation shader');return r.text();});
    const module=device.createShaderModule({label:'Cloth integration and static contact response',code:await sourcePromise});
    const info=await module.getCompilationInfo(),errors=info.messages.filter(m=>m.type==='error');
    if(errors.length)throw new Error(errors.map(m=>`Simulation WGSL ${m.lineNum}:${m.linePos}: ${m.message}`).join('\n'));
    const layout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:64}},
      ...[1,4,6,7].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}})),
      ...[2,3,5].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}})),
    ]});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    const names=['predict','constrain','clear_contacts','gather_contacts','resolve_contacts'];
    const pipelines=await Promise.all(names.map(entryPoint=>device.createComputePipelineAsync({label:entryPoint,layout:pipelineLayout,compute:{module,entryPoint}})));
    return {layout,pipelines:Object.fromEntries(names.map((name,i)=>[name,pipelines[i]]))};
  })());
  return pipelinesByDevice.get(device);
}

/** Validate and normalize all host inputs before any GPU resources are allocated. */
export function validateSimulationInput(scene,options={}) {
  const scalar=(value,name,min=-Infinity,max=Infinity,positive=false)=>{const v=Math.fround(value);if(!Number.isFinite(value)||!Number.isFinite(v)||v<min||v>max||(positive&&v<=0))throw new RangeError(`${name} is outside its finite f32 range`);return v;};
  const positive=(value,name)=>{const v=scalar(value,name,0,Infinity,true),square=Math.fround(v*v);if(!Number.isFinite(square)||square===0)throw new RangeError(`${name} must have a finite, positive f32 square`);return v;};
  const iterations=options.iterations??16;
  if(!Number.isInteger(iterations)||iterations<0||iterations>64||iterations%2)throw new RangeError('Use an even constraint iteration count from 0 to 64');
  const dt=positive(options.dt??1/120,'dt'),separation=positive(options.separation??.025,'separation'),radius=positive(options.radius??separation*2,'radius');
  if(radius<separation)throw new RangeError('radius must be at least the contact separation');
  const gravity=scalar(options.gravity??-2.5,'gravity'),damping=scalar(options.damping??.995,'damping',0,1),omega=scalar(options.omega??.85,'omega',0,1),maxSpeed=scalar(options.maxSpeed??3,'maxSpeed',0);
  if(!Number.isFinite(Math.fround(gravity*dt*dt))||!Number.isFinite(Math.fround(maxSpeed*dt)))throw new RangeError('Time-step motion must remain finite in f32');
  if(!scene?.mesh?.positions||scene.mesh.positions.length%3||!scene.mesh.faces||scene.mesh.faces.length%3)throw new TypeError('Mesh positions and faces must contain complete triples');
  const positions=Float32Array.from(scene.mesh.positions,v=>scalar(v,'position')),vertexCount=positions.length/3,clothCount=scene.clothVertexCount;
  if(!Number.isInteger(clothCount)||clothCount<0||clothCount>vertexCount)throw new RangeError('clothVertexCount must be within the mesh');
  if(!scene.weights||scene.weights.length!==vertexCount)throw new RangeError('Every vertex needs an inverse mass');
  const weights=Float32Array.from(scene.weights,v=>{const w=scalar(v,'inverse mass',0);if(v>0&&w===0)throw new RangeError('Positive inverse mass underflows f32');return w;});
  for(let v=clothCount;v<vertexCount;v++)if(weights[v]!==0)throw new RangeError('Vertices outside the cloth range must be static');
  const faces=Uint32Array.from(scene.mesh.faces,id=>{if(!Number.isInteger(id)||id<0||id>=vertexCount)throw new RangeError('Face index outside the mesh');return id;});
  if(!Number.isInteger(scene.obstacleFaceStart)||scene.obstacleFaceStart<0||scene.obstacleFaceStart>faces.length/3)throw new RangeError('obstacleFaceStart must be within the triangle range');
  for(let i=scene.obstacleFaceStart*3;i<faces.length;i++)if(weights[faces[i]]!==0)throw new RangeError('Obstacle faces must contain only static vertices');
  if(!Array.isArray(scene.constraints))throw new TypeError('Distance constraints must be an array');
  const adjacency=Array.from({length:clothCount},()=>[]),pairs=new Set();
  const constraints=scene.constraints.map(constraint=>{
    if(!constraint||constraint.length!==3)throw new RangeError('A constraint needs two vertex indices and a rest length');
    const [a,b,value]=constraint;
    if(!Number.isInteger(a)||!Number.isInteger(b)||a<0||b<0||a>=clothCount||b>=clothCount||a===b)throw new RangeError('Constraint endpoints must be distinct cloth vertices');
    const rest=positive(value,'constraint rest length'),key=a<b?`${a}:${b}`:`${b}:${a}`;
    if(pairs.has(key))throw new RangeError('Duplicate distance constraint');pairs.add(key);
    if(!Number.isFinite(Math.fround(weights[a]+weights[b])))throw new RangeError('Combined inverse masses overflow f32');
    adjacency[a].push([b,rest]);adjacency[b].push([a,rest]);return [a,b,rest];
  });
  return {scene:{...scene,mesh:{...scene.mesh,positions,faces},weights,constraints},adjacency,vertexCount,clothCount,iterations,dt,separation,radius,gravity,damping,omega,maxSpeed};
}

/**
 * Fixed-topology VT response against outward-wound static triangles only.
 * Submit previously encoded work before reset(), setResponse(), or destroy().
 * Parameter/position writes cannot be interleaved with an unsubmitted encoder.
 */
export async function createGPUSimulation(device,scene=createClothScene(),options={}) {
  const prepared=validateSimulationInput(scene,options);
  const {adjacency,vertexCount,clothCount,iterations,dt,separation,radius,gravity,damping,omega,maxSpeed}=prepared;
  scene=prepared.scene;
  const owned=[];let detector;
  try {
  const {layout,pipelines}=await computePipelines(device);
  detector=await createDetector(device,scene.mesh,{radius,localCreaseRadius:0,mode:options.detectorMode??'quality'});
  const make=(label,size,usage,initial)=>{
    const buffer=device.createBuffer({label,size:Math.max(16,size),usage,mappedAtCreation:Boolean(initial)});
    owned.push(buffer);
    if(initial){new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(initial.buffer,initial.byteOffset,initial.byteLength));buffer.unmap();}
    return buffer;
  };
  const initial=new Float32Array(vertexCount*4);
  for(let v=0;v<vertexCount;v++){initial.set(scene.mesh.positions.subarray(v*3,v*3+3),v*4);initial[v*4+3]=scene.weights[v];}
  const usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST|GPUBufferUsage.VERTEX;
  const positions=make('Simulation positions used directly by the renderer',initial.byteLength,usage,initial);
  const scratch=make('Jacobi scratch positions',initial.byteLength,usage,initial);
  const previous=make('Verlet previous positions',initial.byteLength,usage,initial);
  const rowStride=1+Math.max(0,...adjacency.map(a=>a.length))*2,constraintOffset=scene.mesh.faces.length;
  const packed=new Uint32Array(Math.max(1,constraintOffset+clothCount*rowStride)),floats=new Float32Array(packed.buffer);
  packed.set(scene.mesh.faces);
  for(let v=0;v<clothCount;v++){const offset=constraintOffset+v*rowStride;packed[offset]=adjacency[v].length;adjacency[v].forEach(([other,rest],i)=>{packed[offset+1+i*2]=other;floats[offset+2+i*2]=rest;});}
  const geometry=make('Immutable triangle and distance constraint data',packed.byteLength,GPUBufferUsage.STORAGE,packed);
  const contactRows=make('Per-vertex static VT contacts',Math.max(1,clothCount)*20,GPUBufferUsage.STORAGE);
  const data=new ArrayBuffer(64),u=new Uint32Array(data),f=new Float32Array(data);
  u.set([vertexCount,clothCount,scene.obstacleFaceStart,detector.config.maxVtPairs]);
  f.set([dt,gravity,damping,separation],4);
  u.set([options.response===false?0:1,rowStride,0,constraintOffset],8);
  f[12]=omega;f[13]=maxSpeed;
  const params=make('Simulation parameters',64,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,new Uint8Array(data));
  const bindings=(input,output)=>device.createBindGroup({layout,entries:[
    {binding:0,resource:{buffer:params}},{binding:1,resource:{buffer:input}},{binding:2,resource:{buffer:output}},
    {binding:3,resource:{buffer:previous}},{binding:4,resource:{buffer:geometry}},{binding:5,resource:{buffer:contactRows}},
    {binding:6,resource:{buffer:detector.outputs.vtPairs}},{binding:7,resource:{buffer:detector.outputs.counters}},
  ]});
  const forward=bindings(positions,scratch),backward=bindings(scratch,positions);
  let destroyed=false,stepCount=0,response=options.response!==false;
  function encode(encoder,{substeps=2}={}) {
    if(destroyed)throw new Error('Simulation was destroyed');
    if(!Number.isInteger(substeps)||substeps<1||substeps>256)throw new RangeError('substeps must be 1–256');
    const submissions=[];
    for(let s=0;s<substeps;s++){
      let pass=encoder.beginComputePass({label:'Predict and Jacobi distance constraints'});
      pass.setPipeline(pipelines.predict);pass.setBindGroup(0,forward);pass.dispatchWorkgroups(groups(vertexCount));
      pass.setPipeline(pipelines.constrain);
      for(let i=0;i<iterations;i++){pass.setBindGroup(0,i%2===0?backward:forward);pass.dispatchWorkgroups(groups(vertexCount));}
      pass.end();
      // An even number of constraint passes leaves predicted positions in scratch.
      submissions.push(detector.encode(encoder,scratch));
      pass=encoder.beginComputePass({label:'Consume detector contacts and project against static obstacles'});
      pass.setBindGroup(0,backward);
      pass.setPipeline(pipelines.clear_contacts);pass.dispatchWorkgroups(groups(clothCount));
      pass.setPipeline(pipelines.gather_contacts);pass.dispatchWorkgroups(groups(detector.config.maxVtPairs));
      pass.setPipeline(pipelines.resolve_contacts);pass.dispatchWorkgroups(groups(vertexCount));
      pass.end();stepCount++;
    }
    return {releaseAfterSubmission(){return Promise.all(submissions.map(s=>s.releaseAfterSubmission()));}};
  }
  async function readState(){
    if(destroyed)throw new Error('Simulation was destroyed');
    const size=initial.byteLength+32,staging=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const encoder=device.createCommandEncoder();encoder.copyBufferToBuffer(positions,0,staging,0,initial.byteLength);encoder.copyBufferToBuffer(detector.outputs.counters,0,staging,initial.byteLength,32);device.queue.submit([encoder.finish()]);
    try{await staging.mapAsync(GPUMapMode.READ);const bytes=staging.getMappedRange();return {positions:new Float32Array(bytes,0,vertexCount*4).slice(),counters:new Uint32Array(bytes,initial.byteLength,8).slice(),stepCount};}finally{staging.destroy();}
  }
  return {scene,detector,positionsBuffer:positions,vertexCount,clothCount,iterations,dt,separation,radius,encode,readState,
    get stepCount(){return stepCount;},get response(){return response;},
    setResponse(enabled){if(destroyed)throw new Error('Simulation was destroyed');response=Boolean(enabled);device.queue.writeBuffer(params,32,new Uint32Array([response?1:0]));},
    reset(){if(destroyed)throw new Error('Simulation was destroyed');for(const buffer of [positions,scratch,previous])device.queue.writeBuffer(buffer,0,initial);detector.reset();stepCount=0;},
    destroy(){if(destroyed)return;destroyed=true;detector.destroy();for(const buffer of owned)buffer.destroy();},
  };
  } catch(error) {
    detector?.destroy();for(const buffer of owned)buffer.destroy();throw error;
  }
}

function diagnostic(scene,state){
  const p=state.positions,finite=p.every(Number.isFinite);let maxPinDrift=0,meanDrop=0,movable=0;
  for(let v=0;v<scene.mesh.positions.length/3;v++){
    const drift=Math.hypot(...[0,1,2].map(k=>p[v*4+k]-scene.mesh.positions[v*3+k]));
    if(scene.weights[v]===0)maxPinDrift=Math.max(maxPinDrift,drift);
    else{meanDrop+=scene.mesh.positions[v*3+1]-p[v*4+1];movable++;}
  }
  const strains=scene.constraints.map(([a,b,rest])=>Math.abs(Math.hypot(...[0,1,2].map(k=>p[a*4+k]-p[b*4+k]))/rest-1));
  return {finite,maxPinDrift,meanDrop:meanDrop/Math.max(1,movable),meanConstraintStrain:strains.reduce((a,b)=>a+b,0)/Math.max(1,strains.length),maxConstraintStrain:Math.max(0,...strains),vtAttempted:state.counters[0],eeAttempted:state.counters[1],vtOverflow:state.counters[2],eeOverflow:state.counters[3]};
}

async function runSteps(device,simulation,steps){
  for(let done=0;done<steps;){const count=Math.min(16,steps-done),encoder=device.createCommandEncoder();const submission=simulation.encode(encoder,{substeps:count});device.queue.submit([encoder.finish()]);await submission.releaseAfterSubmission();done+=count;}
  return simulation.readState();
}

export async function runSimulationChecks(device,{onCase=()=>{},adapterInfo={}}={}){
  const start=performance.now(),cases=[],errors=[];
  const errorListener=e=>errors.push(e.error?.message??String(e.error));device.addEventListener('uncapturederror',errorListener);
  async function test(name,task){
    device.pushErrorScope('validation');let result;
    try{result={name,...await task()};}catch(error){result={name,passed:false,error:String(error?.message??error)};}
    const gpuError=await device.popErrorScope();if(gpuError){result.passed=false;result.gpuError=gpuError.message;}
    cases.push(result);onCase(result);
  }
  try{
    await test('gpu-contact-response-on-off',async()=>{
      const scene={mesh:{positions:new Float32Array([0,.005,0,-1,0,-1,0,0,1,1,0,-1]),faces:new Uint32Array([1,2,3])},weights:new Float32Array([1,0,0,0]),constraints:[],clothVertexCount:1,obstacleFaceStart:0};
      const off=await createGPUSimulation(device,scene,{gravity:0,response:false,iterations:0}),on=await createGPUSimulation(device,scene,{gravity:0,response:true,iterations:0});
      try{const a=await runSteps(device,off,1),b=await runSteps(device,on,1);const disabledY=a.positions[1],enabledY=b.positions[1];return {passed:a.counters[0]>0&&b.counters[0]>0&&Math.abs(disabledY-.005)<1e-6&&Math.abs(enabledY-.025)<1e-5,disabledY,enabledY,targetSeparation:.025,disabledContacts:a.counters[0],enabledContacts:b.counters[0],note:'The same detected VT contact leaves the particle unchanged when response is disabled and separates it when enabled.'};}finally{off.destroy();on.destroy();}
    });
    await test('gpu-distance-constraint-relaxation',async()=>{
      const scene={mesh:{positions:new Float32Array([-.4,0,0,.4,0,0]),faces:new Uint32Array()},weights:new Float32Array([1,1]),constraints:[[0,1,.4]],clothVertexCount:2,obstacleFaceStart:0};
      const sim=await createGPUSimulation(device,scene,{gravity:0,response:false,iterations:16});
      try{const result=await runSteps(device,sim,1),length=Math.abs(result.positions[0]-result.positions[4]);return {passed:Math.abs(length-.4)<1e-5,initialLength:.8,restLength:.4,finalLength:length};}finally{sim.destroy();}
    });
    await test('gpu-cloth-motion-pins-and-finite-positions',async()=>{
      const scene=createClothScene(9),sim=await createGPUSimulation(device,scene,{iterations:24});
      try{const result=await runSteps(device,sim,120),d=diagnostic(scene,result);return {passed:d.finite&&d.maxPinDrift<1e-6&&d.meanDrop>.05&&d.meanConstraintStrain<.25&&d.maxConstraintStrain<1&&d.vtOverflow===0&&d.eeOverflow===0,steps:120,simulationSeconds:1,...d};}finally{sim.destroy();}
    });
    await test('gpu-reset-restores-positions',async()=>{
      const scene=createClothScene(5),sim=await createGPUSimulation(device,scene);
      try{await runSteps(device,sim,12);sim.reset();const result=await sim.readState();let maxError=0;for(let v=0;v<sim.vertexCount;v++)for(let k=0;k<3;k++)maxError=Math.max(maxError,Math.abs(result.positions[v*4+k]-scene.mesh.positions[v*3+k]));return {passed:maxError===0&&result.stepCount===0,maxPositionError:maxError,stepCount:result.stepCount};}finally{sim.destroy();}
    });
  }finally{await device.queue.onSubmittedWorkDone();device.removeEventListener('uncapturederror',errorListener);}
  const passed=cases.every(c=>c.passed)&&errors.length===0;
  return {suite:'gpu-resident-simulation-v1',generatedAt:new Date().toISOString(),passed,summary:`${cases.filter(c=>c.passed).length}/${cases.length} simulation checks passed`,adapter:adapterInfo,userAgent:globalThis.navigator?.userAgent??'',elapsedMs:performance.now()-start,normalAnimationPositionReadbacks:0,normalAnimationContactReadbacks:0,scope:'Verlet integration, Jacobi distance constraints, and discrete vertex–triangle response against outward-wound static obstacles. No self-collision or EE response; no CCD or penetration-free guarantee.',uncapturedErrors:errors,cases};
}
