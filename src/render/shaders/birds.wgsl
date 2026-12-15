// Birds and hawk: silhouettes built in the vertex shader, pulled straight from the simulation's
// state buffers. Output is premultiplied: (rgb * a, a) blended with (one, one - src alpha).
// Dusk birds share one colour, which keeps "over" order-independent in practice (dark birds on
// sky), so they need no sorting and no depth test. X-ray birds are opaque, per-cell coloured
// and depth-tested instead (see vs_bird_xray).

// Below this projected wingspan a bird is grown around its centre and its alpha divided by the
// area ratio. Its ink (alpha x area) is unchanged, but its wings stay >= ~1 px thick, so it
// covers a stable set of pixel centres from frame to frame instead of flickering. This is the
// anti-aliasing for the flock: there is no MSAA.
const MIN_SPAN_PX: f32 = 6.0;
// Caps the growth so per-sample alpha stays >= 1/36: smaller alphas round away in an 8-bit
// target, and dense cores would plateau at grey instead of going dark.
const MAX_GROWTH: f32 = 6.0;

const SILHOUETTE: vec3f = vec3f(0.0070, 0.0052, 0.0080); // #141016, a dusk-warm near-black

// A million birds emit ~6M vertices, and a tile-based GPU writes every one of them to memory
// before rasterizing, so the per-bird colour travels as four halves instead of four floats.
struct Ink {
  @builtin(position) clip: vec4f,
  @location(0) @interpolate(flat) color: vec2u, // premultiplied rgba, pack2x16float
}

fn packInk(c: vec4f) -> vec2u {
  return vec2u(pack2x16float(c.xy), pack2x16float(c.zw));
}

struct Basis {
  right: vec3f,
  up: vec3f,
  fwd: vec3f,
}

// Heading from velocity, roll from world up (birds bank with the flock, not individually).
fn flightBasis(vel: vec3f) -> Basis {
  let speed = length(vel);
  let fwd = select(vec3f(0.0, 0.0, 1.0), vel / speed, speed > 1e-5);
  let r = cross(fwd, vec3f(0.0, 1.0, 0.0));
  let rl = length(r);
  let right = select(vec3f(1.0, 0.0, 0.0), r / rl, rl > 1e-4);
  return Basis(right, cross(right, fwd), fwd);
}

// Starling as a 2-triangle chevron, units of wingspan (x right, y up, z forward): each wing
// runs from the head along the body axis and sweeps back to a pointed tip, with a notch at the
// tail. At flock distances the wings carry the whole silhouette.
const STARLING = array<vec3f, 6>(
  vec3f(0.0, 0.0, 0.18), vec3f(0.0, 0.0, -0.02), vec3f(-0.50, 0.0, -0.14),
  vec3f(0.0, 0.0, 0.18), vec3f(0.0, 0.0, -0.02), vec3f(0.50, 0.0, -0.14),
);

fn starling(vi: u32, tip: f32) -> vec3f {
  return STARLING[vi] + vec3f(0.0, select(0.0, tip, vi == 2u || vi == 5u), 0.0);
}

// Peregrine-like raptor, 13 triangles: long pointed wings with a wrist bend, narrow tail,
// protruding head, and a deep keel so it still reads side-on. `wrist` and `tip` are the
// heights of the wing joints.
fn raptor(vi: u32, wrist: f32, tip: f32) -> vec3f {
  var points = array<vec3f, 18>(
    vec3f(0.0, 0.0, 0.30),                                          // 0 head
    vec3f(-0.06, 0.0, 0.13), vec3f(0.06, 0.0, 0.13),                // 1, 2 shoulders
    vec3f(-0.05, 0.0, -0.05), vec3f(0.05, 0.0, -0.05),              // 3, 4 wing roots (rear)
    vec3f(-0.24, wrist, 0.07), vec3f(0.24, wrist, 0.07),            // 5, 6 wrists
    vec3f(-0.50, tip, -0.17), vec3f(0.50, tip, -0.17),              // 7, 8 wingtips
    vec3f(-0.19, wrist * 0.9, -0.07), vec3f(0.19, wrist * 0.9, -0.07), // 9, 10 trailing edge
    vec3f(-0.035, 0.0, -0.10), vec3f(0.035, 0.0, -0.10),            // 11, 12 tail base
    vec3f(-0.07, 0.0, -0.40), vec3f(0.07, 0.0, -0.40),              // 13, 14 tail tip
    vec3f(0.0, 0.05, -0.02), vec3f(0.0, -0.06, 0.04),              // 15 back, 16 belly
    vec3f(0.0, 0.0, -0.16),                                         // 17 tail root
  );
  var index = array<u32, 39>(
    0u, 1u, 2u,   1u, 2u, 4u,   1u, 4u, 3u,                  // head, body
    1u, 5u, 9u,   1u, 9u, 3u,   5u, 7u, 9u,                  // left wing
    2u, 6u, 10u,  2u, 10u, 4u,  6u, 8u, 10u,                 // right wing
    11u, 12u, 14u, 11u, 14u, 13u,                            // tail
    0u, 15u, 17u, 0u, 16u, 17u,                              // keel
  );
  return points[index[vi]];
}

// Clip-space centre, the growth factor that enforces the minimum projected size, and the
// resulting coverage (true area / drawn area).
struct Footprint {
  centre: vec4f,
  growth: f32,
  coverage: f32,
}

fn footprint(p: vec3f, span: f32) -> Footprint {
  let centre = U.viewProj * vec4f(p, 1.0);
  let spanPx = span * U.camRight.w / max(centre.w, 1e-3);
  let growth = clamp(MIN_SPAN_PX / spanPx, 1.0, MAX_GROWTH);
  return Footprint(centre, growth, 1.0 / (growth * growth));
}

fn place(f: Footprint, b: Basis, local: vec3f) -> vec4f {
  let offset = b.right * local.x + b.up * local.y + b.fwd * local.z;
  return f.centre + U.viewProj * vec4f(offset, 0.0);
}

// Aerial perspective across the roost's depth, measured from the camera's distance to it, so a
// camera that pulls back (portrait screens) does not wash the flock out. Capped and toward a
// darkened sky so the flock always stays a silhouette.
fn aerial(p: vec3f, base: vec3f) -> vec3f {
  let to = p - U.camPos.xyz;
  let dist = length(to);
  let fog = saturate((dist - U.fog.x) * U.fog.y) * U.fog.z;
  return mix(base, skyGradient(skyFrame(to / dist)) * 0.75, fog);
}

fn premultiplied(rgb: vec3f, a: f32) -> vec2u {
  return packInk(vec4f(rgb * a, a));
}

// A small neon palette (display space) instead of the full hue wheel: every cell is bright and
// saturated, and no two hues are muddy neighbours.
const CELL_HUES = array<vec3f, 6>(
  vec3f(0.25, 0.85, 1.0), vec3f(1.0, 0.30, 0.75), vec3f(1.0, 0.72, 0.25),
  vec3f(0.55, 1.0, 0.35), vec3f(0.62, 0.45, 1.0), vec3f(1.0, 0.45, 0.35),
);

// Colour by grid cell; outside the probe's 27-cell neighbourhood the hues are muted so the
// search region reads at a glance.
fn cellColor(p: vec3f) -> vec3f {
  let c = gridCell(p);
  let dim = u32(U.grid.z);
  var gain = 1.0;
  if (probe.pos.w >= 0.5) {
    let probeCell = floor((probe.cell.xyz - U.grid.x) / U.grid.y + 0.5);
    gain = select(0.65, 1.0, all(abs(c - probeCell) <= vec3f(1.0)));
  }
  return CELL_HUES[pcg(u32(c.x) + dim * (u32(c.y) + dim * u32(c.z))) % 6u] * gain;
}

// One flapping starling, placed at `p`. Not instanced: one draw of 6 * count vertices. Small
// instances leave SIMD lanes idle on Apple GPUs; 1M instances of a 12-vertex mesh measured ~20%
// slower than the flat draw on an M1.
struct Flyer {
  clip: vec4f,
  coverage: f32,
}

fn flyer(index: u32, p: vec3f) -> Flyer {
  let bird = index / 6u;
  let vi = index - bird * 6u;
  let phase = birdPos[bird].w;
  let v = birdVel[bird].xyz;
  let span = U.look.x * (0.8 + 0.4 * fract(phase * 13.17));
  let f = footprint(p, span);

  // Two fixed-frequency wingbeats (~3 Hz, ~6.5 Hz) crossfaded by speed. Scaling a single
  // frequency by speed would make the phase f(speed) * t jump whenever the speed changes.
  let t = U.camPos.w;
  let ph = phase * TAU;
  let speed01 = saturate((length(v) - 8.0) / 10.0);
  let beat = mix(sin(t * 19.0 + ph), sin(t * 41.0 + ph * 3.0), speed01);
  let glide = smoothstep(-0.2, 0.6, sin(t * 0.8 + ph * 7.0));
  // Growth also enlarges the wingbeat; damping it keeps sub-pixel birds from twinkling.
  let tip = 0.05 + 0.30 * beat * max(glide, speed01) / f.growth;

  return Flyer(place(f, flightBasis(v), starling(vi, tip) * (span * f.growth)), f.coverage);
}

@vertex
fn vs_bird(@builtin(vertex_index) index: u32) -> Ink {
  let p = birdPos[index / 6u].xyz;
  let b = flyer(index, p);
  // Fades out as x-ray fades in; vs_bird_xray draws the other half of the crossfade.
  return Ink(b.clip, premultiplied(encode(aerial(p, SILHOUETTE)), b.coverage * (1.0 - U.look.y)));
}

// X-ray draws each bird as an opaque, camera-facing square this fraction of a cell wide, in its
// cell's colour, with depth test and write. A chevron's area is too small to fill anything;
// squares pulled toward their cell centre (xrayPosition) pack each cell's front into one solid
// block of colour, a voxel look, where blending would mix the cells behind into noise or,
// additively, white. Coverage alpha is unnecessary: a square flickering in or out is
// surrounded by squares of the same hue.
const XRAY_BIT: f32 = 0.22;
const QUAD = array<vec2f, 6>(
  vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
);

@vertex
fn vs_bird_xray(@builtin(vertex_index) index: u32) -> Ink {
  let bird = index / 6u;
  let p = xrayPosition(birdPos[bird].xyz);
  let centre = U.viewProj * vec4f(p, 1.0);
  // Half-size in pixels, kept >= 1 px so distant cells still read as solid.
  let half = max(0.5 * XRAY_BIT * U.grid.y * U.camRight.w / max(centre.w, 1e-3), 1.0);
  let corner = QUAD[index - bird * 6u] * half * 2.0 * U.viewport.zw * centre.w;
  // Nearer cells are brighter, so overlapping layers still separate in depth.
  let depth = saturate((distance(p, U.camPos.xyz) - U.fog.x) * U.fog.y);
  let rgb = cellColor(p) * mix(1.0, 0.55, depth);
  return Ink(centre + vec4f(corner, 0.0, 0.0), premultiplied(rgb, U.look.y));
}

@vertex
fn vs_hawk(@builtin(vertex_index) vi: u32) -> Ink {
  let p = U.hawkPos.xyz;
  let f = footprint(p, U.hawkPos.w);

  // Mostly gliding on raised wings (a shallow V), with short bursts of deep beats; the outer
  // wing lags the inner one.
  let t = U.camPos.w;
  let burst = smoothstep(0.45, 0.85, sin(t * 0.7 + 1.3));
  let wrist = 0.06 + 0.09 * sin(t * 18.0) * burst + 0.01 * sin(t * 1.9);
  let tip = 0.11 + 0.24 * sin(t * 18.0 - 0.6) * burst + 0.02 * sin(t * 1.9 - 0.4);

  // The camera sits almost level with the flock, where a level raptor is a sliver. Rolling
  // partway toward the viewer (on top of the turn bank) keeps its silhouette readable.
  let b = flightBasis(U.hawkVel.xyz);
  let toCam = normalize(U.camPos.xyz - p);
  let up = dot(toCam, b.up);
  let facing = atan2(dot(toCam, b.right), abs(up)) * select(-1.0, 1.0, up >= 0.0);
  let roll = U.hawkVel.w + clamp(0.4 * facing, -0.5, 0.5);
  let banked = Basis(
    b.right * cos(roll) - b.up * sin(roll),
    b.up * cos(roll) + b.right * sin(roll),
    b.fwd,
  );

  var out: Ink;
  out.clip = place(f, banked, raptor(vi, wrist, tip) * (U.hawkPos.w * f.growth));
  let x = U.look.y;
  out.color = premultiplied(mix(encode(SILHOUETTE * 0.6), vec3f(1.0, 0.34, 0.14), x), f.coverage);
  return out;
}

@fragment
fn fs_ink(in: Ink) -> @location(0) vec4f {
  return vec4f(unpack2x16float(in.color.x), unpack2x16float(in.color.y));
}
