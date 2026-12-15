// Full-screen sky: dusk gradient, sun, high haze, three layers of horizon silhouette, and the
// x-ray backdrop it crossfades into. One fullscreen triangle; everything derives from the view ray.

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  return vec4f(p, 0.0, 1.0);
}

fn wrapCell(i: f32, cells: f32) -> u32 {
  return u32(i - cells * floor(i / cells));
}

// 1D value noise with a whole number of cells per turn, so it tiles around the horizon and a
// layer can be offset by any angle (parallax) without a seam.
fn ringNoise(u: f32, cells: f32, salt: u32) -> f32 {
  let x = u * (cells / TAU);
  let i = floor(x);
  let f = x - i;
  let a = hash01(wrapCell(i, cells) ^ salt);
  let b = hash01(wrapCell(i + 1.0, cells) ^ salt);
  return mix(a, b, f * f * (3.0 - 2.0 * f));
}

// One pcg round per lattice corner: plenty for soft haze, and a third of the cost of chaining.
fn hash3(c: vec3i) -> f32 {
  return hash01(bitcast<u32>((c.x * 73856093) ^ (c.y * 19349663) ^ (c.z * 83492791)));
}

fn valueNoise3(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let x00 = mix(hash3(i), hash3(i + vec3i(1, 0, 0)), u.x);
  let x10 = mix(hash3(i + vec3i(0, 1, 0)), hash3(i + vec3i(1, 1, 0)), u.x);
  let x01 = mix(hash3(i + vec3i(0, 0, 1)), hash3(i + vec3i(1, 0, 1)), u.x);
  let x11 = mix(hash3(i + vec3i(0, 1, 1)), hash3(i + vec3i(1, 1, 1)), u.x);
  return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// One crown per cell (mostly rounded, some conifers), max-combined with its neighbours so
// crowns overlap. Radii stay <= 1 cell, so three cells always cover a pixel.
fn crowns(u: f32, cells: f32, salt: u32) -> f32 {
  let x = u * (cells / TAU);
  let i = floor(x);
  var top = 0.0;
  for (var k = -1; k <= 1; k++) {
    let c = i + f32(k);
    let id = (wrapCell(c, cells) * 4u) ^ salt;
    let r0 = hash01(id);
    let r1 = hash01(id + 1u);
    let r2 = hash01(id + 2u);
    let r3 = hash01(id + 3u);
    let dx = (x - (c + 0.5 + (r0 - 0.5) * 0.5)) / (0.55 + 0.45 * r1);
    let dome = pow(max(1.0 - dx * dx, 0.0), 0.35 + 0.4 * r0);
    let spire = pow(max(1.0 - 3.2 * abs(dx), 0.0), 0.8) * 1.7;
    // A few emergent trees break the canopy line.
    let height = (0.35 + 0.65 * r2) * select(1.0, 1.6, r3 > 0.94);
    top = max(top, select(dome, spire, r3 < 0.09) * height);
  }
  return top;
}

// Silhouette heights (sines of elevation in the sky frame) for each layer, far to near.
// Each nearer layer is lower on average, so the ones behind show through the gaps.
fn farRange(u: f32) -> f32 {
  let broad = ringNoise(u, 19.0, 11u);
  let peaks = 1.0 - abs(2.0 * ringNoise(u, 53.0, 23u) - 1.0);
  return 0.014 + 0.028 * broad + 0.012 * peaks * (0.4 + 0.6 * broad) + 0.002 * ringNoise(u, 150.0, 37u);
}

fn midHills(u: f32) -> f32 {
  return 0.006 + 0.013 * ringNoise(u, 13.0, 41u) + 0.004 * ringNoise(u, 41.0, 47u);
}

fn treeline(u: f32) -> f32 {
  let hills = 0.006 * ringNoise(u, 9.0, 53u) + 0.002 * ringNoise(u, 37.0, 59u);
  // Woods alternate with open fields edged by hedges, so the silhouette has rhythm.
  let woods = max(smoothstep(0.30, 0.60, ringNoise(u, 31.0, 67u)), 0.16);
  let canopy = max(crowns(u, 420.0, 71u), 0.55 * crowns(u, 1100.0, 83u));
  return hills + 0.019 * woods * canopy;
}

const GROUND: vec3f = vec3f(0.0037, 0.0030, 0.0052); // #0c0a10

fn layer(c: vec3f, color: vec3f, h: f32, top: f32, px: f32) -> vec3f {
  return mix(c, color, smoothstep(px, -px, h - top));
}

fn duskSky(d: vec3f) -> vec3f {
  let v = skyFrame(d);
  var c = skyColor(v);
  let h = v.y;
  let sunDot = dot(v, SUN_DIR);

  // Soft-limbed sun disc, warm because it is seen through a lot of atmosphere.
  c += vec3f(1.0, 0.62, 0.30) * smoothstep(0.99990, 0.99996, sunDot) * 1.1;

  // Thin high haze: stretched 3D noise (no azimuth seam), lit warm toward the sun.
  if (h > 0.05 && h < 0.5) {
    let p = vec3f(v.x * 3.0, v.y * 34.0, v.z * 3.0);
    let n = valueNoise3(p) * 0.6 + valueNoise3(p * vec3f(2.3, 1.7, 2.3) + 13.0) * 0.4;
    let band = smoothstep(0.05, 0.14, h) * (1.0 - smoothstep(0.28, 0.5, h));
    let streak = smoothstep(0.55, 0.85, n) * band;
    let lit = mix(vec3f(0.26, 0.14, 0.24), vec3f(1.0, 0.50, 0.28), pow(max(sunDot, 0.0), 3.0));
    c = mix(c, c * 0.75 + lit * 0.3, streak * 0.45);
  }

  let px = U.camUp.w;
  if (h < -2.0 * px) {
    // Below the lowest silhouette: solid foreground, no terrain to evaluate.
    return GROUND;
  }
  if (h < 0.06) {
    let u = atan2(v.x, v.z);
    let horizon = skyColor(normalize(vec3f(v.x, 0.0, v.z)));
    // Each nearer layer is darker and less hazy; mist pools at the foot of the far ones.
    let far = farRange(u);
    let farMist = smoothstep(far, -0.004, h);
    let farCol = mix(mix(horizon, vec3f(0.10, 0.07, 0.16), 0.5), horizon * 0.9, farMist * 0.5);
    c = layer(c, farCol, h, far, px);
    let mid = midHills(u + 0.5 * U.camFwd.w);
    let midCol = mix(mix(horizon, vec3f(0.022, 0.016, 0.036), 0.7), horizon * 0.5, smoothstep(mid, -0.004, h) * 0.35);
    c = layer(c, midCol, h, mid, px);
    c = layer(c, GROUND, h, treeline(u + U.camFwd.w), px);
  }
  return c;
}

fn xraySky(d: vec3f, frag: vec2f) -> vec3f {
  var c = mix(vec3f(0.0012, 0.0024, 0.0103), vec3f(0.0030, 0.0091, 0.0395), frag.y * U.viewport.w);

  // A floor with lines every 4 simulation cells, aligned to the real grid.
  let t = (U.look.z - U.camPos.y) / min(d.y, -1e-4);
  let g = (U.camPos.xz + d.xz * t - U.grid.x) / (U.grid.y * 4.0);
  let fw = max(fwidth(g), vec2f(1e-5));
  let dist = abs(fract(g - 0.5) - 0.5) / fw;
  let line = 1.0 - min(min(dist.x, dist.y), 1.0);
  let fade = exp(-max(t, 0.0) * 0.005) * step(d.y, -0.01) * (1.0 - smoothstep(0.15, 0.6, max(fw.x, fw.y)));
  return c + vec3f(0.0130, 0.0723, 0.2542) * line * fade * 0.35;
}

// Triangular-PDF dither from interleaved gradient noise: breaks 8-bit banding in the slow
// gradients without the temporal crawl of per-frame noise.
fn dither(frag: vec2f) -> f32 {
  let a = fract(52.9829189 * fract(dot(frag, vec2f(0.06711056, 0.00583715))));
  let b = fract(52.9829189 * fract(dot(frag + vec2f(31.0, 17.0), vec2f(0.06711056, 0.00583715))));
  return (a + b - 1.0) / 255.0;
}

@fragment
fn fs_sky(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  let ndc = vec2f(frag.x * U.viewport.z * 2.0 - 1.0, 1.0 - frag.y * U.viewport.w * 2.0);
  let d = normalize(U.camFwd.xyz + U.camRight.xyz * ndc.x + U.camUp.xyz * ndc.y);
  // Branching on a uniform keeps the x-ray grid's derivatives in uniform control flow, and
  // skips whichever sky is fully faded out.
  let x = U.look.y;
  var linear = vec3f(0.0);
  if (x < 1.0) {
    linear = duskSky(d);
  }
  if (x > 0.0) {
    linear = mix(linear, xraySky(d, frag.xy), smoothstep(0.0, 1.0, x));
  }
  var c = encode(linear);
  // Soft shoulder instead of a hard clip around the sun.
  c = select(c, 0.85 + 0.15 * (1.0 - exp(-(c - 0.85) / 0.15)), c > vec3f(0.85));
  return vec4f(c + dither(frag.xy), 1.0);
}
