// Render-side frame uniforms, bindings and the dusk sky model.
// Prepended (after sim/shaders/shared.wgsl) to every render shader.
// Field order and packing must match FrameLayout in src/render/renderer.ts.

struct Frame {
  viewProj: mat4x4f,
  skyBasis: mat3x3f, // world direction -> sky frame (see skyFrame)
  camPos: vec4f,     // xyz eye; w = time (s)
  camRight: vec4f,   // xyz = right * tan(fovX / 2); w = focal length (px)
  camUp: vec4f,      // xyz = up * tan(fovY / 2); w = angular size of one pixel (rad)
  camFwd: vec4f,     // xyz = forward; w = near-treeline parallax offset (rad)
  viewport: vec4f,   // width, height, 1 / width, 1 / height (px)
  grid: vec4f,       // origin (same on every axis), cellSize, dim, active bird count
  hawkPos: vec4f,    // xyz; w = hawk wingspan
  hawkVel: vec4f,    // xyz; w = bank angle (rad)
  look: vec4f,       // bird wingspan, x-ray mix, x-ray floor height, unused
  fog: vec4f,        // distance where aerial fog starts, 1 / fog depth, max fog, unused
}

@group(0) @binding(0) var<uniform> U: Frame;
@group(0) @binding(1) var<storage, read> birdPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> birdVel: array<vec4f>;
@group(0) @binding(3) var<storage, read> probe: Probe;
@group(0) @binding(4) var skyLut: texture_2d<f32>;
@group(0) @binding(5) var skyLutSampler: sampler;

const TAU: f32 = 6.28318530718;

// Points outside the clip volume (z < 0) so primitives using it are discarded before rasterization.
const CULLED: vec4f = vec4f(0.0, 0.0, -2.0, 1.0);

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn hash01(v: u32) -> f32 {
  return f32(pcg(v)) * (1.0 / 4294967296.0);
}

// Display encoding. The canvas is a plain unorm format, so shaders write sRGB-encoded values
// and blending happens in that space, the same as every other browser surface.
fn encode(linear: vec3f) -> vec3f {
  return pow(max(linear, vec3f(0.0)), vec3f(1.0 / 2.2));
}

// --- Dusk sky -------------------------------------------------------------------------------
// The orbit camera looks almost level, so a geometric horizon would cut the frame in half.
// The sky is instead evaluated in a frame tilted up about the camera's right axis (always
// horizontal; U.skyBasis): the horizon stays a straight line near the bottom of the frame,
// while the sun, the terrain and the gradient still slide with the camera's heading.
fn skyFrame(d: vec3f) -> vec3f {
  return U.skyBasis * d;
}

// Low in the sky frame and a little left of the opening view, so the first frames are backlit
// and the glow drifts across as the camera orbits.
const SUN_DIR: vec3f = vec3f(-0.24171, 0.042, -0.96945);
const SUN_FLAT: vec2f = vec2f(-0.24192, -0.97030);

// Sky radiance (linear) for a direction in the sky frame, without the sun's tight halo,
// terrain or haze. Birds sample it per vertex for aerial perspective, so it stays a LUT fetch.
fn skyGradient(v: vec3f) -> vec3f {
  let h = max(v.y, 0.0);
  let side = dot(normalize(v.xz + vec2f(1e-6, 0.0)), SUN_FLAT);
  let u = (min(h / SKY_LUT_RANGE, 1.0) * (SKY_LUT_WIDTH - 1.0) + 0.5) / SKY_LUT_WIDTH;
  let row = 0.25 + 0.5 * smoothstep(-0.7, 0.85, side);
  var c = textureSampleLevel(skyLut, skyLutSampler, vec2f(u, row), 0.0).rgb;

  // Forward (Mie) scattering, broad part: a warm bloom hugging the horizon toward the sun.
  let s = max(dot(v, SUN_DIR), 0.0);
  return c + vec3f(1.0, 0.42, 0.14) * ((s * s) * (s * s) * 0.30 * (1.0 - smoothstep(0.0, 0.3, h)));
}

// Full sky radiance: the gradient plus the tighter halos around the sun.
fn skyColor(v: vec3f) -> vec3f {
  let s = max(dot(v, SUN_DIR), 0.0);
  return skyGradient(v) + vec3f(1.0, 0.42, 0.14) * pow(s, 28.0) * 0.40 + vec3f(1.0, 0.62, 0.32) * pow(s, 400.0) * 0.6;
}

fn gridCell(p: vec3f) -> vec3f {
  return clamp(floor((p - U.grid.x) / U.grid.y), vec3f(0.0), vec3f(U.grid.z - 1.0));
}

// X-ray pulls every bird toward the centre of its grid cell: empty gutters open along the cell
// boundaries, and each cell's birds pack into one block of colour, so the binning is visible.
const XRAY_SHRINK: f32 = 0.6;

fn xrayPosition(p: vec3f) -> vec3f {
  let centre = U.grid.x + (gridCell(p) + 0.5) * U.grid.y;
  return centre + (p - centre) * mix(1.0, XRAY_SHRINK, smoothstep(0.0, 1.0, U.look.y));
}
