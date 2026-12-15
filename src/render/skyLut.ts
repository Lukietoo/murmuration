/**
 * The dusk sky gradient, authored as sRGB stops and baked once into a tiny linear-light
 * rgba16float texture. The sky pass and every bird vertex (aerial perspective) sample it,
 * which is far cheaper than re-evaluating a seven-stop smoothstep chain per pixel and per
 * vertex, and keeps the two in exact agreement.
 *
 * Row 0 is the sky opposite the sun (the Earth's shadow under the pink Belt of Venus), row 1
 * the sky toward it; shaders blend the rows by azimuth with the sampler's linear filter.
 * Columns span elevation (sine, in the remapped sky frame) from 0 to SKY_LUT_RANGE.
 */

export const SKY_LUT_WIDTH = 128;
export const SKY_LUT_RANGE = 0.72;

/** [sRGB hex, smoothstep start, smoothstep end]: each stop fades in over its elevation band. */
type Stop = readonly [number, number, number];

const ANTISUN: readonly Stop[] = [
  [0x5d5a7e, 0, 0], // earth shadow
  [0x7d6b8e, 0.0, 0.04],
  [0xc48a98, 0.03, 0.1], // belt of Venus
  [0x9a6e8e, 0.09, 0.18],
  [0x5f5288, 0.14, 0.32],
  [0x343a76, 0.22, 0.44],
  [0x141a48, 0.32, 0.66], // indigo zenith
];

const SUNWARD: readonly Stop[] = [
  [0xffc77f, 0, 0], // gold at the horizon
  [0xf7a35e, 0.0, 0.04], // orange
  [0xe07f68, 0.02, 0.1], // coral
  [0xb4677f, 0.06, 0.18], // dusty rose
  [0x6f5288, 0.12, 0.3], // mauve
  [0x3a3a78, 0.2, 0.42], // blue-violet
  [0x141a48, 0.32, 0.66], // indigo zenith
];

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function hexToLinear(hex: number): [number, number, number] {
  return [(hex >> 16) & 255, (hex >> 8) & 255, hex & 255].map((v) => srgbToLinear(v / 255)) as [number, number, number];
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

function gradient(stops: readonly Stop[], h: number): [number, number, number] {
  const c = hexToLinear(stops[0][0]);
  for (const [hex, lo, hi] of stops.slice(1)) {
    const s = hexToLinear(hex);
    const t = smoothstep(lo, hi, h);
    for (let i = 0; i < 3; i++) c[i] += (s[i] - c[i]) * t;
  }
  return c;
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** IEEE half from a non-negative float in the normal range (all this table needs); rounds to nearest. */
function toHalf(v: number): number {
  if (v < 6.1e-5) return 0;
  f32[0] = v;
  const bits = u32[0];
  const exponent = ((bits >>> 23) & 0xff) - 127 + 15;
  const mantissa = (bits >>> 13) & 0x3ff;
  const rounded = (exponent << 10) + mantissa + ((bits >>> 12) & 1);
  return Math.min(rounded, 0x7bff);
}

/** RGBA16F texels, SKY_LUT_WIDTH x 2, row-major (row 0 antisun, row 1 sunward). */
export function bakeSkyLut(): Uint16Array {
  const out = new Uint16Array(SKY_LUT_WIDTH * 2 * 4);
  [ANTISUN, SUNWARD].forEach((stops, row) => {
    for (let x = 0; x < SKY_LUT_WIDTH; x++) {
      const c = gradient(stops, (x / (SKY_LUT_WIDTH - 1)) * SKY_LUT_RANGE);
      out.set([toHalf(c[0]), toHalf(c[1]), toHalf(c[2]), toHalf(1)], (row * SKY_LUT_WIDTH + x) * 4);
    }
  });
  return out;
}
