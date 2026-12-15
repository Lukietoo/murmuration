// X-ray probe: one persistent bird whose neighbor search is recorded for the renderer and HUD.
//
//   preparePick     a point request (probeTarget.w == 1) arms the nearest-bird pick below by writing
//                   the indirect dispatch size of the next two kernels (zero groups otherwise).
//                   A random request (StepInfo.randomProbe), or a probe id that is no longer live
//                   (first step, or setCount shrank the flock), picks a uniformly random live id
//                   directly: that lands in dense regions in proportion to their density, where a
//                   fixed point such as the roost center often finds a stray bird in empty sky.
//   pickNearest     minimum of bitcast<u32>(dist^2) to the point. Non-negative floats order like
//                   their bit patterns, so atomicMin on u32 is a float min. Reduced per workgroup
//                   first, so the global atomic sees one update per workgroup, not one per bird.
//   resolvePick     among birds at exactly that distance, the smallest id wins.
//   recordProbe     after the sort: replays the probe bird's neighbor search into `probe`.
// The pick runs before the sort, on the state buffers; scatterBirds then reports where the probe
// bird landed in sorted order.

struct ProbeState {
  id: atomic<u32>,      // persistent probe id (NO_BIRD while re-picking)
  index: u32,           // its sorted index this step, written by scatterBirds
  bestKey: atomic<u32>, // bitcast<u32>(nearest dist^2) during a pick
  _pad: u32,
}

struct DispatchArgs {
  x: u32,
  y: u32,
  z: u32,
}

@group(0) @binding(2) var<storage, read> posState: array<vec4f>;
@group(0) @binding(3) var<storage, read> velState: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> probeState: ProbeState;
@group(0) @binding(10) var<storage, read_write> pickArgs: DispatchArgs;
@group(0) @binding(11) var<storage, read_write> probe: Probe;

const NO_KEY: u32 = 0xffffffffu;
const RANDOM_PICK_STREAM: u32 = 0x50524f42u;

var<workgroup> groupBest: atomic<u32>;

@compute @workgroup_size(1)
fn preparePick() {
  let requested = P.probeTarget.w > 0.5;
  let groups = (S.stateCount + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
  pickArgs = DispatchArgs(select(0u, groups, requested), 1u, 1u);
  if (requested) {
    atomicStore(&probeState.id, NO_BIRD);
    atomicStore(&probeState.bestKey, NO_KEY);
  } else if (S.randomProbe != 0u || atomicLoad(&probeState.id) >= P.count) {
    atomicStore(&probeState.id, pcg3d(vec3u(P.frame, P.count, RANDOM_PICK_STREAM)).x % P.count);
  }
}

fn pickKey(i: u32) -> u32 {
  if (i >= S.stateCount || u32(velState[i].w) >= P.count) {
    return NO_KEY;
  }
  let d = posState[i].xyz - P.probeTarget.xyz;
  return bitcast<u32>(dot(d, d));
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn pickNearest(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) {
    atomicStore(&groupBest, NO_KEY);
  }
  workgroupBarrier();
  atomicMin(&groupBest, pickKey(gid.x));
  workgroupBarrier();
  if (t == 0u) {
    atomicMin(&probeState.bestKey, atomicLoad(&groupBest));
  }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn resolvePick(@builtin(global_invocation_id) gid: vec3u) {
  let key = pickKey(gid.x);
  if (key != NO_KEY && key == atomicLoad(&probeState.bestKey)) {
    atomicMin(&probeState.id, u32(velState[gid.x].w));
  }
}

@compute @workgroup_size(1)
fn recordProbe() {
  let id = atomicLoad(&probeState.id);
  let index = probeState.index;
  if (id == NO_BIRD || index >= P.count || u32(velSorted[index].w) != id) {
    probe.id = NO_BIRD;
    probe.candidates = 0u;
    probe.used = 0u;
    probe.pos = vec4f(0.0);
    return;
  }

  let pos = posSorted[index].xyz;
  beginSearch(index, pos);
  for (var k = 0u; k < search.steps && !searchDone(); k++) {
    let range = openCell(k);
    for (var j = range.x; j < range.y && !searchDone(); j++) {
      if (acceptCandidate(j) && search.used <= PROBE_MAX_NEIGHBORS) {
        probe.neighbors[search.used - 1u] = vec4f(search.found.xyz, f32(j));
      }
    }
  }

  probe.id = id;
  probe.index = index;
  probe.candidates = search.candidates;
  probe.used = search.used;
  probe.pos = vec4f(pos, 1.0);
  probe.cell = vec4f(P.gridOrigin.xyz + vec3f(search.cell) * P.gridOrigin.w, P.gridOrigin.w);
}
