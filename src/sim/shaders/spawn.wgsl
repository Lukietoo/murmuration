// Grows the flock without a pop: each newly activated bird (ids [sourceCount, count), stored at
// index == id) starts as a jittered copy of a live bird, already flying with its neighbors. Live
// birds are in cell order, so taking sources round-robin spreads the newcomers evenly over the flock.

@group(0) @binding(2) var<storage, read_write> posState: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velState: array<vec4f>;

const SPAWN_STREAM: u32 = 0x5350574eu;

@compute @workgroup_size(WORKGROUP_SIZE)
fn spawnBirds(@builtin(global_invocation_id) gid: vec3u) {
  let id = S.sourceCount + gid.x;
  if (id >= P.count) {
    return;
  }
  let source = gid.x % S.sourceCount;
  let r = random3(id, P.frame, SPAWN_STREAM);
  let phase = random3(id, P.frame, SPAWN_STREAM + 1u).x;

  // Uniform point in a ball: uniform direction, cube-root radius.
  let z = 2.0 * r.y - 1.0;
  let ring = sqrt(max(1.0 - z * z, 0.0));
  let angle = 6.28318531 * r.z;
  let offset = vec3f(ring * cos(angle), z, ring * sin(angle)) * (S.spawnRadius * pow(r.x, 1.0 / 3.0));

  posState[id] = vec4f(posState[source].xyz + offset, phase);
  velState[id] = vec4f(velState[source].xyz, f32(id));
}
