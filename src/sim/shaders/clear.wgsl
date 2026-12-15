// Zeroes the per-cell counters ahead of countBirds, four cells per thread. The counter buffer is
// padded to whole scan blocks, so the vec4 at the tail stays inside the allocation.

@group(0) @binding(7) var<storage, read_write> cellCounts: array<vec4u>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn clearCellCounts(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x * 4u < P.cellCount) {
    cellCounts[gid.x] = vec4u(0u);
  }
}
