// Counting sort of the birds by grid cell, in two kernels around the prefix scan:
//   countBirds    cell of every bird, and its rank inside that cell (the value atomicAdd returns)
//   (ExclusiveScan turns cellCounts into cellStart)
//   scatterBirds  copies each bird to cellStart[cell] + rank in the sorted buffers
// The state buffers were written in last step's sorted order, so both kernels walk memory almost
// in cell order and neighboring threads mostly hit the same counters and destinations.
//
// A bird whose id is >= count was just deactivated by setCount: it gets no cell, so the sort also
// compacts the live birds into [0, count) and keeps "entry i is live <=> i < count".

// View of the first two words of the probe state (probe.wgsl owns the full, atomic layout).
struct ProbeSlot {
  id: u32,
  index: u32,
}

@group(0) @binding(2) var<storage, read> posState: array<vec4f>;
@group(0) @binding(3) var<storage, read> velState: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> posSorted: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> velSorted: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> birdCell: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> cellStart: array<u32>;
@group(0) @binding(9) var<storage, read_write> probeSlot: ProbeSlot;

@compute @workgroup_size(WORKGROUP_SIZE)
fn countBirds(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= S.stateCount) {
    return;
  }
  // Only a shrinking step holds deactivated birds; this uniform test skips the id load otherwise.
  if (S.stateCount > P.count && u32(velState[i].w) >= P.count) {
    birdCell[i] = vec2u(NO_BIRD, 0u);
    return;
  }
  let cell = cellIndex(cellCoord(posState[i].xyz));
  birdCell[i] = vec2u(cell, atomicAdd(&cellCounts[cell], 1u));
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn scatterBirds(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= S.stateCount) {
    return;
  }
  let slot = birdCell[i];
  if (slot.x == NO_BIRD) {
    return;
  }
  let dst = cellStart[slot.x] + slot.y;
  let vel = velState[i];
  posSorted[dst] = posState[i];
  velSorted[dst] = vel;
  // Tracking the probe here is free (vel.w is already loaded) and saves a search by id later.
  if (u32(vel.w) == probeSlot.id) {
    probeSlot.index = dst;
  }
}
