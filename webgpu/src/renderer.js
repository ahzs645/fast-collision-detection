/**
 * Minimal diagnostic WebGPU renderer. Geometry is displayed in a model-local
 * frame; contact overlays highlight primitives, not a physical response.
 * SPDX-License-Identifier: MIT
 */
const SHADER = `
struct Uniforms { mvp: mat4x4<f32> };
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
struct Output { @builtin(position) position: vec4<f32>, @location(0) color: vec4<f32> };
@vertex fn vs(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> Output {
  var output: Output;
  output.position = uniforms.mvp * vec4<f32>(position, 1.0);
  output.color = color;
  return output;
}
@fragment fn fs(input: Output) -> @location(0) vec4<f32> { return input.color; }
`;

const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const normalized = (a) => { const length = Math.hypot(...a) || 1; return a.map(x => x / length); };

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let column=0; column<4; column++) for (let row=0; row<4; row++) {
    for (let k=0; k<4; k++) out[column*4+row] += a[k*4+row]*b[column*4+k];
  }
  return out;
}

function cameraMatrix(yaw, pitch, distance, aspect) {
  const eye = [distance*Math.sin(yaw)*Math.cos(pitch), distance*Math.sin(pitch), distance*Math.cos(yaw)*Math.cos(pitch)];
  const z = normalized(eye), x = normalized(cross([0,1,0],z)), y = cross(z,x);
  const view = [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot(x,eye),-dot(y,eye),-dot(z,eye),1];
  const near=0.05, far=50, focal=1/Math.tan(Math.PI/7);
  const projection = [focal/aspect,0,0,0, 0,focal,0,0, 0,0,far/(near-far),-1, 0,0,near*far/(near-far),0];
  return multiply(projection,view);
}

export class ContactRenderer {
  constructor(device, canvas) {
    this.device=device; this.canvas=canvas; this.context=canvas.getContext('webgpu');
    if (!this.context) throw new Error('This browser could not create a WebGPU canvas context.');
    this.format=navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({device,format:this.format,alphaMode:'opaque'});
    const shader=device.createShaderModule({label:'Contact viewer',code:SHADER});
    const buffers=[{arrayStride:28,attributes:[{shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x4'}]}];
    const target={format:this.format,blend:{color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha',operation:'add'},alpha:{srcFactor:'one',dstFactor:'one-minus-src-alpha',operation:'add'}}};
    const descriptor={layout:'auto',vertex:{module:shader,entryPoint:'vs',buffers},fragment:{module:shader,entryPoint:'fs',targets:[target]},primitive:{topology:'line-list'}};
    this.linePipeline=device.createRenderPipeline({...descriptor,label:'Mesh lines'});
    this.fillPipeline=device.createRenderPipeline({...descriptor,label:'Mesh surfaces',primitive:{topology:'triangle-list',cullMode:'none'}});
    this.uniform=device.createBuffer({label:'Viewer camera',size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.bindings = [this.linePipeline,this.fillPipeline].map(pipeline=>device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.uniform}}]}));
    this.buffers=new Map(); this.counts={grid:0,fill:0,wire:0,contacts:0};
    this.yaw=.45; this.pitch=.25; this.distance=3.1;
    this.center=[0,0,0]; this.scale=1; this.mesh=null; this.edges=null; this.disposed=false;
    this.abort=new AbortController(); const signal=this.abort.signal;
    let dragging=false, lastX=0,lastY=0;
    canvas.addEventListener('pointerdown',event=>{dragging=true;lastX=event.clientX;lastY=event.clientY;canvas.setPointerCapture(event.pointerId);},{signal});
    canvas.addEventListener('pointermove',event=>{if(!dragging)return;this.yaw-=(event.clientX-lastX)*.008;this.pitch=Math.max(-1.35,Math.min(1.35,this.pitch+(event.clientY-lastY)*.008));lastX=event.clientX;lastY=event.clientY;this.draw();},{signal});
    const end=()=>{dragging=false;};
    canvas.addEventListener('pointerup',end,{signal});canvas.addEventListener('pointercancel',end,{signal});
    canvas.addEventListener('wheel',event=>{event.preventDefault();this.distance=Math.max(1.1,Math.min(10,this.distance*Math.exp(event.deltaY*.001)));this.draw();},{passive:false,signal});
    canvas.addEventListener('keydown',event=>{let used=true;if(event.key==='ArrowLeft')this.yaw-=.1;else if(event.key==='ArrowRight')this.yaw+=.1;else if(event.key==='ArrowUp')this.pitch=Math.min(1.35,this.pitch+.1);else if(event.key==='ArrowDown')this.pitch=Math.max(-1.35,this.pitch-.1);else used=false;if(used){event.preventDefault();this.draw();}},{signal});
    this.resizeObserver=new ResizeObserver(()=>this.draw());this.resizeObserver.observe(canvas);
    const grid=[], gridColor=[.21,.32,.43,.27];
    for(let i=-6;i<=6;i++){const n=i/5;grid.push(-1.2,-.85,n,...gridColor,1.2,-.85,n,...gridColor,n,-.85,-1.2,...gridColor,n,-.85,1.2,...gridColor);}
    this.upload('grid',grid);
  }

  upload(name,values) {
    const data=values instanceof Float32Array?values:new Float32Array(values);
    this.counts[name]=data.length/7;
    if(!data.byteLength)return;
    let entry=this.buffers.get(name);
    if(!entry||entry.capacity<data.byteLength){entry?.buffer.destroy();let capacity=256;while(capacity<data.byteLength)capacity*=2;entry={capacity,buffer:this.device.createBuffer({label:'Viewer '+name,size:capacity,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})};this.buffers.set(name,entry);}
    this.device.queue.writeBuffer(entry.buffer,0,data);
  }

  setScene(mesh,edges,initialPositions=mesh.positions) {
    this.mesh=mesh;this.edges=edges;this.yaw=.45;this.pitch=.25;this.distance=3.1;
    const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
    for(let i=0;i<initialPositions.length;i++){const k=i%3;min[k]=Math.min(min[k],initialPositions[i]);max[k]=Math.max(max[k],initialPositions[i]);}
    this.center=initialPositions.length?min.map((value,k)=>(value+max[k])/2):[0,0,0];
    this.scale=initialPositions.length?1.65/Math.max(0.001,...max.map((value,k)=>value-min[k])):1;
    this.update(initialPositions,null,false);
  }

  update(positions,results,showContacts=true) {
    if(this.disposed||!this.mesh)return;
    const faces=this.mesh.faces,fill=[],wire=[],contacts=[];
    const point=(index)=>[(positions[index*3]-this.center[0])*this.scale,(positions[index*3+1]-this.center[1])*this.scale,(positions[index*3+2]-this.center[2])*this.scale];
    const emit=(list,index,color)=>{if(index<positions.length/3)list.push(...point(index),...color);};
    const line=(list,a,b,color)=>{emit(list,a,color);emit(list,b,color);};
    for(let f=0;f<faces.length/3;f++){const color=f<faces.length/6?[.19,.68,.75,.13]:[.30,.53,.83,.16];for(let k=0;k<3;k++)emit(fill,faces[f*3+k],color);}
    for(let i=0;i<this.edges.length;i+=2)line(wire,this.edges[i],this.edges[i+1],[.30,.76,.81,.5]);
    if(showContacts&&results){
      const contactFaces=new Set(),contactVertices=new Set(),contactEdges=new Set();
      for(let i=0;i<results.vtPairs.length;i+=2){contactVertices.add(results.vtPairs[i]);contactFaces.add(results.vtPairs[i+1]);}
      for(let i=0;i<results.eePairs.length;i+=2){contactEdges.add(results.eePairs[i]);contactEdges.add(results.eePairs[i+1]);}
      const triangleColor=[1,.64,.23,.48],edgeColor=[1,.72,.30,.9];
      for(const f of contactFaces)if(f*3+2<faces.length)for(let k=0;k<3;k++)line(contacts,faces[f*3+k],faces[f*3+(k+1)%3],triangleColor);
      for(const e of contactEdges)if(e*2+1<this.edges.length)line(contacts,this.edges[e*2],this.edges[e*2+1],edgeColor);
      for(const v of contactVertices){if(v>=positions.length/3)continue;const p=point(v),r=.006;for(let k=0;k<3;k++){const a=p.slice(),b=p.slice();a[k]-=r;b[k]+=r;contacts.push(...a,1,.85,.52,1,...b,1,.85,.52,1);}}
    }
    this.upload('fill',fill);this.upload('wire',wire);this.upload('contacts',contacts);this.draw();
  }

  draw() {
    if(this.disposed)return;
    const dpr=Math.min(2,window.devicePixelRatio||1),rect=this.canvas.getBoundingClientRect();
    const width=Math.max(1,Math.round(rect.width*dpr)),height=Math.max(1,Math.round(rect.height*dpr));
    if(this.canvas.width!==width||this.canvas.height!==height){this.canvas.width=width;this.canvas.height=height;}
    this.device.queue.writeBuffer(this.uniform,0,cameraMatrix(this.yaw,this.pitch,this.distance,width/height));
    const encoder=this.device.createCommandEncoder({label:'Contact viewer frame'});
    const pass=encoder.beginRenderPass({colorAttachments:[{view:this.context.getCurrentTexture().createView(),clearValue:{r:.035,g:.064,b:.105,a:1},loadOp:'clear',storeOp:'store'}]});
    for(const name of ['grid','fill','wire','contacts']){if(!this.counts[name])continue;const fill=name==='fill';pass.setPipeline(fill?this.fillPipeline:this.linePipeline);pass.setBindGroup(0,this.bindings[fill?1:0]);pass.setVertexBuffer(0,this.buffers.get(name).buffer);pass.draw(this.counts[name]);}
    pass.end();this.device.queue.submit([encoder.finish()]);
  }

  destroy(){if(this.disposed)return;this.disposed=true;this.abort.abort();this.resizeObserver.disconnect();this.uniform.destroy();for(const value of this.buffers.values())value.buffer.destroy();this.buffers.clear();this.context.unconfigure();}
}
