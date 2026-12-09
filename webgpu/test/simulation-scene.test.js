import test from 'node:test';
import assert from 'node:assert/strict';
import { createClothScene } from '../simulation/simulation.js?v=2.0.0-a';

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
