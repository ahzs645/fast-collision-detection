import test from 'node:test';
import assert from 'node:assert/strict';
import { createClothScene,createGPUSimulation,validateSimulationInput } from '../simulation/simulation.js?v=2.0.0-c';

test('static obstacle winding points outward and floor faces point upward',()=>{
  const scene=createClothScene(5),p=scene.mesh.positions,faces=scene.mesh.faces;
  const point=id=>Array.from(p.subarray(id*3,id*3+3));
  for(let face=scene.obstacleFaceStart;face<faces.length/3;face++){
    const [a,b,c]=[0,1,2].map(k=>point(faces[face*3+k])),ab=b.map((v,k)=>v-a[k]),ac=c.map((v,k)=>v-a[k]);
    const normal=[ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]];
    if(face<scene.obstacleFaceStart+12){const center=a.map((v,k)=>(v+b[k]+c[k])/3-[0,-.25,0][k]);assert.ok(normal.reduce((sum,v,k)=>sum+v*center[k],0)>0,`Box face ${face} must have outward winding`);}
    else assert.ok(normal[1]>0,'Floor faces must point upward');
  }
});

test('cloth constraints connect distinct cloth vertices with measured positive rest lengths',()=>{
  const scene=createClothScene(9),seen=new Set(),p=scene.mesh.positions;
  for(const [a,b,rest]of scene.constraints){assert.ok(a<scene.clothVertexCount&&b<scene.clothVertexCount&&a!==b);const key=[a,b].sort((x,y)=>x-y).join(':');assert.ok(!seen.has(key));seen.add(key);const distance=Math.hypot(...[0,1,2].map(k=>p[a*3+k]-p[b*3+k]));assert.ok(Math.abs(distance-rest)<1e-7);}
  assert.deepEqual(Array.from(scene.weights.subarray(0,scene.clothVertexCount)).flatMap((w,i)=>w===0?[i]:[]),[0,8]);
});

test('simulation rejects non-finite and underflowing f32 options before accessing a GPU device',async()=>{
  const scene=createClothScene(3),device=new Proxy({},{get(){throw new Error('GPU device must not be accessed for invalid input');}});
  for(const options of[{gravity:NaN},{gravity:1e40},{damping:Infinity},{damping:-.1},{damping:1.1},{omega:NaN},{omega:1.1},{maxSpeed:-1},{maxSpeed:1e40},{dt:1e-50},{radius:1e-30},{separation:1e40}])await assert.rejects(createGPUSimulation(device,scene,options),RangeError);
  const normalized=validateSimulationInput(scene,{damping:0,maxSpeed:0});assert.equal(normalized.damping,0);assert.equal(normalized.maxSpeed,0);
});

test('simulation rejects bad masses and dynamic obstacle declarations before allocation',()=>{
  for(const mass of[-1,NaN,Infinity,1e40]){const scene=createClothScene(3);scene.weights=Array.from(scene.weights);scene.weights[1]=mass;assert.throws(()=>validateSimulationInput(scene),RangeError);}
  const scene=createClothScene(3);scene.weights[scene.clothVertexCount]=1;assert.throws(()=>validateSimulationInput(scene),/static/);
  const badConstraint=createClothScene(3);badConstraint.constraints.push([-1,2,.2]);assert.throws(()=>validateSimulationInput(badConstraint),/endpoints/);
});
