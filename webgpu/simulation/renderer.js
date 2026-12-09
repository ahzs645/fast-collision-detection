// Direct GPU-buffer renderer for the integration example. SPDX-License-Identifier: MIT
const SHADER=`
struct Camera { mvp: mat4x4<f32>, center_scale: vec4<f32>, counts: vec4<u32> };
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage,read> positions: array<vec4<f32>>;
struct Vertex { @builtin(position) position: vec4<f32>, @location(0) world: vec3<f32>, @location(1) color: vec3<f32> };
@vertex fn vs(@builtin(vertex_index) id:u32)->Vertex {
  var out:Vertex;
  let p=(positions[id].xyz-camera.center_scale.xyz)*camera.center_scale.w;
  out.position=camera.mvp*vec4<f32>(p,1.0);out.world=p;
  out.color=select(vec3<f32>(.28,.36,.46),vec3<f32>(.19,.72,.79),id<camera.counts.x);
  if(id<camera.counts.x&&positions[id].w==0.0){out.color=vec3<f32>(1.0,.69,.3);}
  return out;
}
@fragment fn fill(input:Vertex)->@location(0) vec4<f32> {
  let n=cross(dpdx(input.world),dpdy(input.world));
  let light=.34+.66*abs(dot(n/max(length(n),1e-8),normalize(vec3<f32>(.4,.8,.6))));
  return vec4<f32>(input.color*light,1.0);
}
@fragment fn wire(input:Vertex)->@location(0) vec4<f32> {return vec4<f32>(input.color*.72,1.0);}
`;
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
const norm=a=>{const d=Math.hypot(...a)||1;return a.map(v=>v/d);};
function matrix(yaw,pitch,distance,aspect){
  const eye=[distance*Math.sin(yaw)*Math.cos(pitch),distance*Math.sin(pitch),distance*Math.cos(yaw)*Math.cos(pitch)],z=norm(eye),x=norm(cross([0,1,0],z)),y=cross(z,x);
  const view=[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1];
  const f=1/Math.tan(Math.PI/7),near=.05,far=50,projection=[f/aspect,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0],out=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)out[c*4+r]+=projection[k*4+r]*view[c*4+k];
  return out;
}

export class SimulationRenderer {
  constructor(device,canvas,simulation){
    this.device=device;this.canvas=canvas;this.simulation=simulation;this.context=canvas.getContext('webgpu');
    if(!this.context)throw new Error('Could not create a WebGPU canvas');
    this.format=navigator.gpu.getPreferredCanvasFormat();this.context.configure({device,format:this.format,alphaMode:'opaque'});
    const module=device.createShaderModule({label:'GPU-resident cloth viewer',code:SHADER});
    const layout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},{binding:1,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}}]});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    const pipeline=(topology,entryPoint)=>device.createRenderPipeline({layout:pipelineLayout,vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint,targets:[{format:this.format}]},primitive:{topology,cullMode:'none'},depthStencil:{format:'depth24plus',depthWriteEnabled:topology==='triangle-list',depthCompare:'less-equal'}});
    this.fill=pipeline('triangle-list','fill');this.wire=pipeline('line-list','wire');
    this.uniform=device.createBuffer({size:96,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.bindings=device.createBindGroup({layout,entries:[{binding:0,resource:{buffer:this.uniform}},{binding:1,resource:{buffer:simulation.positionsBuffer}}]});
    const indices=data=>{const b=device.createBuffer({size:Math.max(4,data.byteLength),usage:GPUBufferUsage.INDEX,mappedAtCreation:true});new Uint32Array(b.getMappedRange()).set(data);b.unmap();return b;};
    this.faces=indices(simulation.scene.mesh.faces);this.edges=indices(simulation.detector.edges);
    this.yaw=.65;this.pitch=.55;this.distance=3.1;this.disposed=false;this.abort=new AbortController();const signal=this.abort.signal;
    let dragging=false,lastX=0,lastY=0;
    canvas.addEventListener('pointerdown',e=>{dragging=true;lastX=e.clientX;lastY=e.clientY;canvas.setPointerCapture(e.pointerId);},{signal});
    canvas.addEventListener('pointermove',e=>{if(!dragging)return;this.yaw-=(e.clientX-lastX)*.008;this.pitch=Math.max(-1.2,Math.min(1.4,this.pitch+(e.clientY-lastY)*.008));lastX=e.clientX;lastY=e.clientY;this.draw();},{signal});
    canvas.addEventListener('pointerup',()=>{dragging=false;},{signal});canvas.addEventListener('pointercancel',()=>{dragging=false;},{signal});
    canvas.addEventListener('wheel',e=>{e.preventDefault();this.distance=Math.max(1.2,Math.min(7,this.distance*Math.exp(e.deltaY*.001)));this.draw();},{signal,passive:false});
    canvas.addEventListener('keydown',e=>{let handled=true;if(e.key==='ArrowLeft')this.yaw-=.1;else if(e.key==='ArrowRight')this.yaw+=.1;else if(e.key==='ArrowUp')this.pitch=Math.min(1.4,this.pitch+.1);else if(e.key==='ArrowDown')this.pitch=Math.max(-1.2,this.pitch-.1);else handled=false;if(handled){e.preventDefault();this.draw();}},{signal});
    this.observer=new ResizeObserver(()=>this.draw());this.observer.observe(canvas);
  }
  encode(encoder){
    if(this.disposed)return;
    const rect=this.canvas.getBoundingClientRect(),dpr=Math.min(2,devicePixelRatio||1),width=Math.max(1,Math.round(rect.width*dpr)),height=Math.max(1,Math.round(rect.height*dpr));
    if(this.canvas.width!==width||this.canvas.height!==height||!this.depth){this.canvas.width=width;this.canvas.height=height;this.depth?.destroy();this.depth=this.device.createTexture({size:[width,height],format:'depth24plus',usage:GPUTextureUsage.RENDER_ATTACHMENT});}
    const data=new ArrayBuffer(96),f=new Float32Array(data),u=new Uint32Array(data);f.set(matrix(this.yaw,this.pitch,this.distance,width/height));f.set([0,.02,0,1.1],16);u[20]=this.simulation.clothCount;this.device.queue.writeBuffer(this.uniform,0,data);
    const pass=encoder.beginRenderPass({label:'Render the shared simulation position buffer',colorAttachments:[{view:this.context.getCurrentTexture().createView(),clearValue:{r:.035,g:.055,b:.085,a:1},loadOp:'clear',storeOp:'store'}],depthStencilAttachment:{view:this.depth.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
    pass.setBindGroup(0,this.bindings);pass.setPipeline(this.fill);pass.setIndexBuffer(this.faces,'uint32');pass.drawIndexed(this.simulation.scene.mesh.faces.length);pass.setPipeline(this.wire);pass.setIndexBuffer(this.edges,'uint32');pass.drawIndexed(this.simulation.detector.edges.length);pass.end();
  }
  draw(){if(this.disposed)return;const encoder=this.device.createCommandEncoder();this.encode(encoder);this.device.queue.submit([encoder.finish()]);}
  destroy(){if(this.disposed)return;this.disposed=true;this.abort.abort();this.observer.disconnect();for(const b of[this.uniform,this.faces,this.edges])b.destroy();this.depth?.destroy();this.context.unconfigure();}
}
