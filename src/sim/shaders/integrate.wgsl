// Flocking forces over the capped neighbor set, then semi-implicit Euler. Reads the sorted copies
// and writes the state buffers at the same sorted index, so next step's count and scatter (and
// the renderer) walk birds in cell order. Mirrored on the CPU by integrateReference in reference.ts.

@group(0) @binding(2) var<storage, read_write> posState: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velState: array<vec4f>;

// Shape constants baked into the pipeline from SIM_TUNING (simulation.ts).
override HAWK_SIDESTEP: f32;      // extra weight on fleeing sideways out of the hawk's path
override CROWDING_LIMIT: f32;     // cap on the separation push from one neighbor, in units of wSeparation

const NOISE_STREAM: u32 = 0x4e4f4953u;

// Inverse-square push away from a neighbor inside separationDist: (1/q^2 - 1) with
// q = distance / separationDist, so it fades to zero at the edge and keeps the same shape at any
// bird count (separationDist shrinks with N).
fn separationPush(offset: vec3f, dist2: f32, sep2: f32) -> vec3f {
  let push = min(sep2 / max(dist2, 1e-12) - 1.0, CROWDING_LIMIT);
  return -offset * (push * inverseSqrt(max(dist2, 1e-12)));
}

// Soft roost sphere: free inside, a spring that stiffens with the distance outside. Birds at the
// edge turn back first and their neighbors follow, which is what sends turning waves through
// the flock.
fn roostPull(p: vec3f) -> vec3f {
  let toCenter = P.roost.xyz - p;
  let dist = length(toCenter);
  let excess = max(dist / P.roost.w - 1.0, 0.0);
  return toCenter * (P.wRoost * excess * (1.0 + excess) / max(dist, 1e-6));
}

// Panic inside the fear radius, fading smoothly to zero at its edge. The escape direction is away
// from the hawk with its sideways part (perpendicular to the hawk's flight) amplified, so birds
// ahead of the hawk slip out of its path and the flock parts like water instead of being chased.
fn hawkEscape(p: vec3f) -> vec3f {
  let fear = P.hawkVel.w;
  let away = p - P.hawkPos.xyz;
  let dist = length(away);
  if (P.hawkPos.w < 0.5 || dist >= fear) {
    return vec3f(0.0);
  }
  let dir = select(vec3f(0.0, 1.0, 0.0), away / dist, dist > 1e-4);
  var flee = dir;
  let hawkSpeed = length(P.hawkVel.xyz);
  if (hawkSpeed > 1e-3) {
    let heading = P.hawkVel.xyz / hawkSpeed;
    flee = normalize(dir + HAWK_SIDESTEP * (dir - dot(dir, heading) * heading));
  }
  return flee * (P.wHawk * (1.0 - smoothstep(0.0, 1.0, dist / fear)));
}

fn limitLength(v: vec3f, limit: f32) -> vec3f {
  let len2 = dot(v, v);
  return select(v, v * (limit * inverseSqrt(len2)), len2 > limit * limit);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn integrate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= P.count) {
    return;
  }
  let own = posSorted[i];
  let ownVel = velSorted[i];
  let p = own.xyz;
  let v = ownVel.xyz;
  let sep2 = P.separationDist * P.separationDist;

  var separation = vec3f(0.0);
  var offsetSum = vec3f(0.0);
  var velocitySum = vec3f(0.0);
  beginSearch(i, p);
  for (var k = 0u; k < search.steps && !searchDone(); k++) {
    let range = openCell(k);
    for (var j = range.x; j < range.y && !searchDone(); j++) {
      if (!acceptCandidate(j)) {
        continue;
      }
      let offset = search.found.xyz - p;
      let dist2 = dot(offset, offset);
      offsetSum += offset;
      velocitySum += velSorted[j].xyz;
      if (dist2 < sep2) {
        separation += separationPush(offset, dist2, sep2);
      }
    }
  }

  var steer = P.wSeparation * separation;
  if (search.used > 0u) {
    let inv = 1.0 / f32(search.used);
    steer += P.wAlignment * (velocitySum * inv - v);
    // Normalized by perception so cohesion feels the same at every bird count.
    steer += P.wCohesion * (offsetSum * inv) / P.perception;
  }
  steer += roostPull(p);
  steer += hawkEscape(p);
  steer += (2.0 * random3(u32(ownVel.w), P.frame, NOISE_STREAM) - 1.0) * P.noise;
  steer.y -= P.verticalDamping * v.y;
  steer = limitLength(steer, P.maxForce);

  let accelerated = v + steer * P.dt;
  let speed = length(accelerated);
  let heading = select(vec3f(1.0, 0.0, 0.0), accelerated / speed, speed > 1e-6);
  let vNew = heading * clamp(speed, P.minSpeed, P.maxSpeed);

  posState[i] = vec4f(p + vNew * P.dt, own.w);
  velState[i] = vec4f(vNew, ownVel.w);
}
