// Experimental Jacobi cloth + static-triangle VT response. SPDX-License-Identifier: MIT
struct Params {
  vertex_count: u32, cloth_count: u32, obstacle_face_start: u32, max_vt: u32,
  dt: f32, gravity: f32, damping: f32, separation: f32,
  response: u32, row_stride: u32, face_offset: u32, constraint_offset: u32,
  omega: f32, max_speed: f32, padding0: u32, padding1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> previous_positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> geometry: array<u32>;
@group(0) @binding(5) var<storage, read_write> contact_rows: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> vt_pairs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> counters: array<u32>;

fn segment_point(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  let d=b-a; let denominator=dot(d,d);
  if (denominator<=1e-16) { return a; }
  return a+clamp(dot(p-a,d)/denominator,0.0,1.0)*d;
}

fn triangle_point(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  let ab=b-a; let ac=c-a; let n=cross(ab,ac);
  if (dot(n,n)<=1e-16) {
    let q0=segment_point(p,a,b); let q1=segment_point(p,b,c); let q2=segment_point(p,c,a);
    var q=q0;
    if (dot(p-q1,p-q1)<dot(p-q,p-q)) { q=q1; }
    if (dot(p-q2,p-q2)<dot(p-q,p-q)) { q=q2; }
    return q;
  }
  let ap=p-a; let d1=dot(ab,ap); let d2=dot(ac,ap);
  if (d1<=0.0 && d2<=0.0) { return a; }
  let bp=p-b; let d3=dot(ab,bp); let d4=dot(ac,bp);
  if (d3>=0.0 && d4<=d3) { return b; }
  let vc=d1*d4-d3*d2;
  if (vc<=0.0 && d1>=0.0 && d3<=0.0) { return a+ab*(d1/(d1-d3)); }
  let cp=p-c; let d5=dot(ab,cp); let d6=dot(ac,cp);
  if (d6>=0.0 && d5<=d6) { return c; }
  let vb=d5*d2-d1*d6;
  if (vb<=0.0 && d2>=0.0 && d6<=0.0) { return a+ac*(d2/(d2-d6)); }
  let va=d3*d6-d5*d4;
  if (va<=0.0 && d4-d3>=0.0 && d5-d6>=0.0) { return b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6))); }
  let inverse=1.0/(va+vb+vc);
  return a+ab*(vb*inverse)+ac*(vc*inverse);
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id=gid.x; if (id>=params.vertex_count) { return; }
  let current=input_positions[id];
  var point=current.xyz;
  if (current.w>0.0) {
    var displacement=(point-previous_positions[id].xyz)*params.damping;
    let limit=params.max_speed*params.dt;
    if (length(displacement)>limit) { displacement=normalize(displacement)*limit; }
    point+=displacement+vec3<f32>(0.0,params.gravity*params.dt*params.dt,0.0);
  }
  previous_positions[id]=current;
  output_positions[id]=vec4<f32>(point,current.w);
}

@compute @workgroup_size(64)
fn constrain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id=gid.x; if (id>=params.vertex_count) { return; }
  let current=input_positions[id];
  if (id>=params.cloth_count || current.w==0.0) { output_positions[id]=current; return; }
  let row=params.constraint_offset+id*params.row_stride;
  let degree=geometry[row];
  var correction=vec3<f32>(0.0);
  for (var j=0u;j<degree;j++) {
    let other=input_positions[geometry[row+1u+j*2u]];
    let rest=bitcast<f32>(geometry[row+2u+j*2u]);
    let delta=current.xyz-other.xyz; let distance=length(delta);
    if (distance>1e-8) {
      correction+=(delta/distance)*(distance-rest)*current.w/(current.w+other.w);
    }
  }
  let next=current.xyz-correction*(params.omega/f32(max(1u,degree)));
  output_positions[id]=vec4<f32>(next,current.w);
}

@compute @workgroup_size(64)
fn clear_contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id=gid.x; if (id<params.cloth_count) { atomicStore(&contact_rows[id*5u],0u); }
}

@compute @workgroup_size(64)
fn gather_contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index=gid.x;
  if (index>=min(counters[0],params.max_vt)) { return; }
  let pair=vt_pairs[index];
  if (pair.x>=params.cloth_count || pair.y<params.obstacle_face_start) { return; }
  let slot=atomicAdd(&contact_rows[pair.x*5u],1u);
  if (slot<4u) { atomicStore(&contact_rows[pair.x*5u+1u+slot],pair.y); }
}

@compute @workgroup_size(64)
fn resolve_contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id=gid.x; if (id>=params.vertex_count) { return; }
  let current=input_positions[id];
  if (params.response==0u || id>=params.cloth_count || current.w==0.0) { output_positions[id]=current; return; }
  var point=current.xyz;
  var displacement=current.xyz-previous_positions[id].xyz;
  let count=min(4u,atomicLoad(&contact_rows[id*5u]));
  for (var j=0u;j<count;j++) {
    let face=atomicLoad(&contact_rows[id*5u+1u+j]);
    let offset=params.face_offset+face*3u;
    let a=input_positions[geometry[offset]].xyz;
    let b=input_positions[geometry[offset+1u]].xyz;
    let c=input_positions[geometry[offset+2u]].xyz;
    let cross_normal=cross(b-a,c-a);
    if (dot(cross_normal,cross_normal)<=1e-16) { continue; }
    let normal=normalize(cross_normal);
    let closest=triangle_point(point,a,b,c);
    // Obstacles have outward winding. This is one-sided discrete projection.
    let signed_distance=dot(point-closest,normal);
    if (length(point-closest)<params.separation*2.1 && signed_distance<params.separation) {
      point+=normal*(params.separation-signed_distance);
      let inward=min(0.0,dot(displacement,normal));
      displacement=(displacement-normal*inward)*0.97;
    }
  }
  output_positions[id]=vec4<f32>(point,current.w);
  previous_positions[id]=vec4<f32>(point-displacement,current.w);
}
