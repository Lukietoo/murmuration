// Prelude for every simulation kernel (appended after shared.wgsl): the bindings all passes share,
// grid math and stateless hashing. Pipelines use layout 'auto', so each kernel's bind group holds
// only the bindings that kernel actually touches.
//
// Binding slots, mirrored by SLOT in simulation.ts:
//   0 SimParams   1 StepInfo    2 posState    3 velState    4 posSorted   5 velSorted
//   6 birdCell    7 cellCounts  8 cellStart   9 probeState 10 pickArgs   11 probe

const WORKGROUP_SIZE: u32 = 256u;

// Per-step bookkeeping that is not part of the public SimParams contract.
struct StepInfo {
  stateCount: u32,  // state entries holding birds this step: live ones plus any just deactivated
  sourceCount: u32, // birds live after the previous step; newly activated birds copy these
  spawnRadius: f32, // jitter radius for newly activated birds
  randomProbe: u32, // 1 = make a uniformly random live bird the X-ray probe this step
}

@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<uniform> S: StepInfo;

// Grid cells are numbered x-fastest. Positions outside the grid clamp into the edge cells: clamping
// is monotonic and never puts two birds within one cell size of each other more than one cell
// apart, so the 27-cell neighborhood still finds every neighbor.
fn cellCoord(p: vec3f) -> vec3i {
  let g = floor((p - P.gridOrigin.xyz) / P.gridOrigin.w);
  return vec3i(clamp(g, vec3f(0.0), vec3f(f32(P.gridDim - 1u))));
}

fn cellIndex(coord: vec3i) -> u32 {
  let c = vec3u(coord);
  return c.x + P.gridDim * (c.y + P.gridDim * c.z);
}

// PCG3D from Jarzynski & Olano, "Hash Functions for GPU Rendering" (JCGT 2020). Randomness is a
// pure function of (id, frame, stream): no RNG state to store, and the CPU reference can replay it.
fn pcg3d(seed: vec3u) -> vec3u {
  var v = seed * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  return v;
}

// Three uniforms in [0, 1). Keeping 24 bits makes the u32 -> f32 conversion exact.
fn random3(id: u32, frame: u32, stream: u32) -> vec3f {
  return vec3f(pcg3d(vec3u(id, frame, stream)) >> vec3u(8u)) * (1.0 / 16777216.0);
}
