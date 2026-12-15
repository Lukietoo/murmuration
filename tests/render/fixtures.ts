/**
 * Render test fixtures: a static, flock-shaped BirdSource with a valid probe, a fake canvas
 * context backed by a plain texture, pixel readback, and a dependency-free PNG encoder.
 */
import { deflateSync } from 'node:zlib';
import { Camera } from '../../src/camera';
import { birdSize, gridFor, perceptionRadius } from '../../src/config';
import { lookAt, multiply, perspective, type Vec3 } from '../../src/math';
import { PROBE_MAX_NEIGHBORS, PROBE_SIZE } from '../../src/sim/layout';
import type { BirdSource, FrameState } from '../../src/types';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand: () => number): number {
  return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
}

export interface FlockData {
  count: number;
  pos: Float32Array;
  vel: Float32Array;
  probe: ArrayBuffer;
  probeIndex: number;
}

/**
 * A murmuration-like snapshot: a folded, flattened sheet with density ripples and a trailing
 * lobe, swirling coherently about the vertical axis, centred near the camera target.
 */
export function makeFlock(count: number, seed = 7): FlockData {
  const rand = mulberry32(seed);
  const pos = new Float32Array(count * 4);
  const vel = new Float32Array(count * 4);
  const tilt = 0.35;
  for (let i = 0; i < count; i++) {
    let x: number, y: number, z: number, vx: number, vy: number, vz: number;
    if (rand() < 0.78) {
      let ux: number, uz: number;
      for (;;) {
        ux = rand() * 2 - 1;
        uz = rand() * 2 - 1;
        const r2 = ux * ux + uz * uz;
        if (r2 > 1) continue;
        const ripple = 0.5 + 0.5 * Math.sin(5.5 * ux + 3.1 * uz + 2 * Math.sin(2 * uz));
        if (rand() < (0.25 + 0.75 * ripple * ripple) * (1 - 0.5 * r2)) break;
      }
      const edge = 1 - (ux * ux + uz * uz);
      x = ux * 50;
      z = uz * 28;
      y = 10 * Math.sin(1.6 * ux + 0.7) + 6 * Math.cos(2.1 * uz + 1.2 * ux) + gaussian(rand) * (1.5 + 4 * edge);
      const slope = 16 * Math.cos(1.6 * ux + 0.7) / 50;
      vx = -z / 28;
      vz = x / 50;
      vy = slope * vx;
    } else {
      const r = Math.pow(rand(), 0.6);
      const th = rand() * 2 * Math.PI;
      const ph = Math.acos(rand() * 2 - 1);
      x = 38 + 15 * r * Math.sin(ph) * Math.cos(th);
      y = 12 + 6 * r * Math.cos(ph);
      z = -12 + 10 * r * Math.sin(ph) * Math.sin(th);
      vx = 0.6;
      vy = 0.15;
      vz = 0.8;
    }
    const c = Math.cos(tilt);
    const s = Math.sin(tilt);
    const jitter = 0.18;
    const v: Vec3 = [vx + gaussian(rand) * jitter, vy + gaussian(rand) * jitter * 0.5, vz + gaussian(rand) * jitter];
    const speed = (10 + 4 * rand()) / Math.hypot(...v);
    pos.set([c * x + s * z, y + 6, -s * x + c * z, rand()], i * 4);
    vel.set([(c * v[0] + s * v[2]) * speed, v[1] * speed, (-s * v[0] + c * v[2]) * speed, i], i * 4);
  }
  sortByCell(count, pos, vel);
  const { probe, probeIndex } = makeProbe(count, pos, [6, 10, 4]);
  return { count, pos, vel, probe, probeIndex };
}

/** The simulation keeps its state in grid-cell order (x fastest), which sets the draw order. */
function sortByCell(count: number, pos: Float32Array, vel: Float32Array): void {
  const { dim, cellSize, origin } = gridFor(count);
  const axis = (v: number) => Math.min(dim - 1, Math.max(0, Math.floor((v - origin) / cellSize)));
  const cell = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    cell[i] = axis(pos[i * 4]) + dim * (axis(pos[i * 4 + 1]) + dim * axis(pos[i * 4 + 2]));
  }
  const order = Uint32Array.from({ length: count }, (_, i) => i).sort((a, b) => cell[a] - cell[b]);
  const src = [pos.slice(), vel.slice()];
  order.forEach((from, to) => {
    pos.set(src[0].subarray(from * 4, from * 4 + 4), to * 4);
    vel.set(src[1].subarray(from * 4, from * 4 + 4), to * 4);
  });
}

/** Probe for the bird nearest `near`, filled the way the simulation's probe kernel does. */
function makeProbe(count: number, pos: Float32Array, near: Vec3): { probe: ArrayBuffer; probeIndex: number } {
  const dist2 = (i: number, p: Vec3) =>
    (pos[i * 4] - p[0]) ** 2 + (pos[i * 4 + 1] - p[1]) ** 2 + (pos[i * 4 + 2] - p[2]) ** 2;
  let best = 0;
  for (let i = 1; i < count; i++) if (dist2(i, near) < dist2(best, near)) best = i;
  const p: Vec3 = [pos[best * 4], pos[best * 4 + 1], pos[best * 4 + 2]];

  const grid = gridFor(count);
  const cell = p.map((c) => Math.floor((c - grid.origin) / grid.cellSize));
  const r2 = perceptionRadius(count) ** 2;
  let candidates = 0;
  const inRange: { i: number; d: number }[] = [];
  for (let i = 0; i < count; i++) {
    if (i === best) continue;
    const inBlock = [0, 1, 2].every(
      (a) => Math.abs(Math.floor((pos[i * 4 + a] - grid.origin) / grid.cellSize) - cell[a]) <= 1,
    );
    if (!inBlock) continue;
    candidates++;
    const d = dist2(i, p);
    if (d < r2) inRange.push({ i, d });
  }
  const used = inRange.sort((a, b) => a.d - b.d).slice(0, 16);

  const buf = new ArrayBuffer(PROBE_SIZE);
  const u = new Uint32Array(buf);
  const f = new Float32Array(buf);
  u.set([best, best, candidates, used.length], 0);
  f.set([...p, 1], 4);
  f.set([...cell.map((c) => grid.origin + c * grid.cellSize), grid.cellSize], 8);
  used.forEach(({ i }, k) => {
    if (k < PROBE_MAX_NEIGHBORS) f.set([pos[i * 4], pos[i * 4 + 1], pos[i * 4 + 2], i], 12 + k * 4);
  });
  return { probe: buf, probeIndex: best };
}

export class FakeBirdSource implements BirdSource {
  readonly capacity: number;
  readonly posBuffer: GPUBuffer;
  readonly velBuffer: GPUBuffer;
  readonly probeBuffer: GPUBuffer;
  readonly count: number;

  constructor(device: GPUDevice, flock: FlockData) {
    this.capacity = flock.count;
    this.count = flock.count;
    const make = (data: ArrayBuffer | Float32Array, usage: number) => {
      const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, data);
      return b;
    };
    this.posBuffer = make(flock.pos, GPUBufferUsage.STORAGE);
    this.velBuffer = make(flock.vel, GPUBufferUsage.STORAGE);
    this.probeBuffer = make(flock.probe, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  }

  destroy(): void {
    this.posBuffer.destroy();
    this.velBuffer.destroy();
    this.probeBuffer.destroy();
  }
}

/** Offscreen stand-in for a canvas: the renderer only ever calls getCurrentTexture(). */
export class OffscreenTarget {
  readonly texture: GPUTexture;
  readonly context: GPUCanvasContext;

  constructor(
    private readonly device: GPUDevice,
    readonly width: number,
    readonly height: number,
    readonly format: 'rgba8unorm' | 'bgra8unorm' = 'bgra8unorm',
  ) {
    this.texture = device.createTexture({
      size: [width, height],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const texture = this.texture;
    this.context = { getCurrentTexture: () => texture } as unknown as GPUCanvasContext;
  }

  /** Tightly packed RGBA8 pixels, top row first. */
  async read(): Promise<Uint8Array> {
    const bytesPerRow = Math.ceil((this.width * 4) / 256) * 256;
    const staging = this.device.createBuffer({
      size: bytesPerRow * this.height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.texture }, { buffer: staging, bytesPerRow }, [this.width, this.height]);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(staging.getMappedRange());
    const out = new Uint8Array(this.width * this.height * 4);
    const swap = this.format === 'bgra8unorm';
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        const s = y * bytesPerRow + x * 4;
        const d = (y * this.width + x) * 4;
        out[d] = src[s + (swap ? 2 : 0)];
        out[d + 1] = src[s + 1];
        out[d + 2] = src[s + (swap ? 0 : 2)];
        out[d + 3] = src[s + 3];
      }
    }
    staging.unmap();
    staging.destroy();
    return out;
  }

  destroy(): void {
    this.texture.destroy();
  }
}

/** Point the camera at `target` from `eye`, bypassing the orbit (close-ups). */
export function aimCamera(camera: Camera, eye: Vec3, target: Vec3): Camera {
  camera.position = eye;
  camera.target = target;
  camera.view = lookAt(eye, target, camera.up);
  camera.proj = perspective(camera.fovY, camera.aspect, camera.near, camera.far);
  camera.viewProj = multiply(camera.proj, camera.view);
  return camera;
}

export function orbitCamera(time: number, aspect: number): Camera {
  const camera = new Camera();
  camera.setAspect(aspect);
  camera.update(time);
  return camera;
}

/** Project a world point to pixel coordinates (x right, y down). */
export function toPixel(camera: Camera, p: Vec3, width: number, height: number): [number, number] {
  const m = camera.viewProj;
  const cx = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const cy = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const cw = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  return [((cx / cw) * 0.5 + 0.5) * width, (0.5 - (cy / cw) * 0.5) * height];
}

export function frameState(count: number, overrides: Partial<FrameState> = {}): FrameState {
  return {
    time: 0,
    dt: 1 / 60,
    count,
    birdSize: birdSize(count),
    xray: 0,
    hawk: { pos: [0, 0, 0], vel: [1, 0, 0], visible: false },
    roost: [0, 0, 0],
    ...overrides,
  };
}

/** Mean Rec. 709 luma (0..1) of a pixel rectangle. */
export function meanLuma(px: Uint8Array, width: number, x0: number, y0: number, x1: number, y1: number): number {
  let sum = 0;
  let n = 0;
  for (let y = Math.max(0, Math.floor(y0)); y < Math.floor(y1); y++) {
    for (let x = Math.max(0, Math.floor(x0)); x < Math.min(width, Math.floor(x1)); x++) {
      const i = (y * width + x) * 4;
      sum += 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
      n++;
    }
  }
  return n ? sum / n / 255 : 0;
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (const b of bytes) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  Buffer.from(data).copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}

/** RGBA8 (top row first) to an opaque 8-bit RGB PNG. */
export function encodePng(width: number, height: number, rgba: Uint8Array): Buffer {
  const raw = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++) {
    const row = y * (width * 3 + 1);
    for (let x = 0; x < width; x++) {
      const s = (y * width + x) * 4;
      raw[row + 1 + x * 3] = rgba[s];
      raw[row + 2 + x * 3] = rgba[s + 1];
      raw[row + 3 + x * 3] = rgba[s + 2];
    }
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', new Uint8Array(0)),
  ]);
}

/** Crop a pixel rectangle (for 1:1 inspection of detail). */
export function crop(px: Uint8Array, width: number, x0: number, y0: number, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(px.subarray(((y0 + y) * width + x0) * 4, ((y0 + y) * width + x0 + w) * 4), y * w * 4);
  return out;
}
