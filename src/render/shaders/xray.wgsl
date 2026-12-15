// X-ray overlay: what the neighbour search did for one probe bird, read straight from the
// simulation's Probe buffer. Fixed vertex counts; slots with nothing to draw are culled in the
// vertex shader, so no readback or indirect draw is needed. Everything is additive (alpha 0).

const LATTICE_VERTS: u32 = 96u;   // 48 lines: the 4x4x4 lattice of the 3x3x3 cell block
const OWN_CELL_VERTS: u32 = 24u;  // 12 edges of the probe's own cell, drawn brighter on top

fn probeValid() -> bool {
  return probe.pos.w >= 0.5 && probe.index < u32(U.grid.w);
}

// Index of neighbour slot `i` in the state buffers, or NO_BIRD if the slot is unused.
fn neighbourIndex(i: u32) -> u32 {
  if (i >= probe.used) {
    return NO_BIRD;
  }
  let n = u32(probe.neighbors[i].w);
  return select(NO_BIRD, n, n < u32(U.grid.w));
}

// Lattice coordinates with q.x running along `axis`.
fn alongAxis(axis: u32, q: vec3f) -> vec3f {
  switch axis {
    case 0u: { return q; }
    case 1u: { return vec3f(q.y, q.x, q.z); }
    default: { return vec3f(q.y, q.z, q.x); }
  }
}

struct Line {
  @builtin(position) clip: vec4f,
  @location(0) color: vec3f,
}

@vertex
fn vs_lines(@builtin(vertex_index) vi: u32) -> Line {
  var out: Line;
  out.clip = CULLED;
  out.color = vec3f(0.0);
  if (!probeValid()) {
    return out;
  }
  let cs = probe.cell.w;
  let bird = xrayPosition(birdPos[probe.index].xyz);
  let end = f32(vi & 1u);
  var p: vec3f;
  var color: vec3f;
  if (vi < LATTICE_VERTS) {
    let line = vi >> 1u;
    let j = line % 16u;
    let q = alongAxis(line / 16u, vec3f(end * 3.0, f32(j % 4u), f32(j / 4u)));
    p = probe.cell.xyz + (q - 1.0) * cs;
    color = vec3f(0.10, 0.38, 0.62);
  } else if (vi < LATTICE_VERTS + OWN_CELL_VERTS) {
    let line = (vi - LATTICE_VERTS) >> 1u;
    let j = line % 4u;
    let q = alongAxis(line / 4u, vec3f(end, f32(j % 2u), f32(j / 2u)));
    p = probe.cell.xyz + q * cs;
    color = vec3f(0.35, 0.85, 1.0);
  } else {
    let n = neighbourIndex((vi - LATTICE_VERTS - OWN_CELL_VERTS) >> 1u);
    if (n == NO_BIRD) {
      return out;
    }
    p = select(bird, xrayPosition(birdPos[n].xyz), end > 0.5);
    color = vec3f(1.0, 0.80, 0.42) * mix(1.0, 0.5, end);
  }
  out.clip = U.viewProj * vec4f(p, 1.0);
  // Depth cue without a depth buffer: edges nearer than the probe brighten, farther ones dim.
  let probeW = (U.viewProj * vec4f(bird, 1.0)).w;
  let depth = clamp(1.0 + (probeW - out.clip.w) / (4.0 * cs), 0.45, 1.5);
  out.color = color * depth * U.look.y;
  return out;
}

@fragment
fn fs_lines(in: Line) -> @location(0) vec4f {
  return vec4f(in.color, 0.0);
}

struct Marker {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) kind: u32,
}

// Instance 0 is the probe bird's pulsing ring; instances 1.. mark the neighbours it used.
@vertex
fn vs_marker(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Marker {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  var out: Marker;
  out.clip = CULLED;
  out.uv = vec2f(0.0);
  out.kind = min(ii, 1u);
  if (!probeValid()) {
    return out;
  }
  var index = probe.index;
  // Sizes follow the viewport height so the overlay reads the same at any DPR.
  var radiusPx = 0.032 * U.viewport.y;
  if (ii > 0u) {
    index = neighbourIndex(ii - 1u);
    if (index == NO_BIRD) {
      return out;
    }
    radiusPx = 0.004 * U.viewport.y;
  }
  let corner = corners[vi];
  let c = U.viewProj * vec4f(xrayPosition(birdPos[index].xyz), 1.0);
  out.clip = c + vec4f(corner * radiusPx * 2.0 * U.viewport.zw * c.w, 0.0, 0.0);
  out.uv = corner;
  return out;
}

@fragment
fn fs_marker(in: Marker) -> @location(0) vec4f {
  let r = length(in.uv);
  var c: vec3f;
  if (in.kind == 0u) {
    // A crisp ring around the probe bird plus a slow sonar ping expanding out of it.
    let t = U.camPos.w;
    let ringR = 0.5 + 0.02 * sin(t * 4.0);
    let ring = exp(-pow((r - ringR) / 0.03, 2.0));
    let ping = fract(t * 0.6);
    let wave = exp(-pow((r - mix(ringR, 1.0, ping)) / 0.025, 2.0)) * (1.0 - ping) * 0.6;
    let halo = smoothstep(ringR, 0.0, r) * 0.08;
    c = vec3f(0.55, 0.95, 1.0) * (ring + wave + halo);
  } else {
    c = vec3f(1.0, 0.82, 0.45) * (1.0 - smoothstep(0.25, 1.0, r));
  }
  return vec4f(c * U.look.y * step(r, 1.0), 0.0);
}
