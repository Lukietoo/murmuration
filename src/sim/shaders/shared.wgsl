// Shared GPU data layouts. Prepended to every sim and render shader.
// Must stay byte-for-byte in sync with src/sim/layout.ts (tested in tests/layout.test.ts).

// Bird state (two parallel storage arrays, `capacity` entries each):
//   pos[i] = vec4f(position.xyz, phase)   phase: persistent random in [0, 1)
//   vel[i] = vec4f(velocity.xyz, f32(id)) id: persistent bird id, exact as f32 (< 2^24)
// Entries are reordered every step (sorted by grid cell), so index != id.

struct SimParams {
  count: u32,          // active birds (entries [0, count) are live)
  gridDim: u32,        // cells per axis
  cellCount: u32,      // gridDim^3
  maxNeighbors: u32,   // topological cap on interacting neighbors

  gridOrigin: vec4f,   // xyz = world min corner of cell (0,0,0); w = cellSize
  hawkPos: vec4f,      // xyz = hawk position; w = 1 if the hawk is active
  hawkVel: vec4f,      // xyz = hawk velocity; w = fear radius
  roost: vec4f,        // xyz = roost center; w = roost radius
  probeTarget: vec4f,  // xyz = pick the probe bird nearest this point; w = 1 to re-pick this step

  dt: f32,
  time: f32,
  perception: f32,     // neighbor radius
  separationDist: f32,

  wSeparation: f32,
  wAlignment: f32,
  wCohesion: f32,
  wRoost: f32,

  wHawk: f32,
  minSpeed: f32,
  maxSpeed: f32,
  maxForce: f32,

  verticalDamping: f32, // 0..1, how strongly vertical velocity is damped (flattens the flock)
  noise: f32,           // small random steering
  maxCandidates: u32,   // hard cap on birds examined per bird per step
  frame: u32,
}

const PROBE_MAX_NEIGHBORS: u32 = 64u;
const NO_BIRD: u32 = 0xffffffffu;

// X-ray probe: one highlighted bird and what the neighbor search did for it this step.
struct Probe {
  id: u32,          // persistent id of the probe bird (NO_BIRD = none)
  index: u32,       // its index in the state buffers after this step
  candidates: u32,  // birds examined across its 27 neighbor cells
  used: u32,        // neighbors that actually influenced it (<= maxNeighbors)
  pos: vec4f,       // xyz = probe position; w = 1 if valid
  cell: vec4f,      // xyz = world min corner of the probe's own cell; w = cellSize
  neighbors: array<vec4f, PROBE_MAX_NEIGHBORS>, // first `used` entries: xyz = neighbor position, w = 1
}
