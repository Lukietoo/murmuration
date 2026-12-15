import type { Camera } from '../camera';
import { gridFor, ROOST_RADIUS } from '../config';
import { v3, type Vec3 } from '../math';
import { PROBE_MAX_NEIGHBORS, PROBE_SIZE } from '../sim/layout';
import sharedWgsl from '../sim/shaders/shared.wgsl?raw';
import type { BirdSource, FrameState, PassTimestamps } from '../types';
import birdsWgsl from './shaders/birds.wgsl?raw';
import commonWgsl from './shaders/common.wgsl?raw';
import skyWgsl from './shaders/sky.wgsl?raw';
import xrayWgsl from './shaders/xray.wgsl?raw';
import { bakeSkyLut, SKY_LUT_RANGE, SKY_LUT_WIDTH } from './skyLut';

const BIRD_VERTICES = 6;

/** Only x-ray birds test depth; 16 bits is plenty across the roost, and the pass discards it. */
const DEPTH_FORMAT: GPUTextureFormat = 'depth16unorm';
const HAWK_VERTICES = 39;
/** Lattice (96) + own cell (24) + one line per probe neighbour slot. */
const XRAY_LINE_VERTICES = 96 + 24 + 2 * PROBE_MAX_NEIGHBORS;
/** Probe ring + one dot per neighbour slot. */
const MARKER_INSTANCES = 1 + PROBE_MAX_NEIGHBORS;

/** Float offsets into the `Frame` uniform (src/render/shaders/common.wgsl). */
const FrameLayout = {
  viewProj: 0,
  skyBasis: 16, // mat3x3f: three vec3 columns, each padded to 4 floats
  camPos: 28,
  camRight: 32,
  camUp: 36,
  camFwd: 40,
  viewport: 44,
  grid: 48,
  hawkPos: 52,
  hawkVel: 56,
  look: 60,
  fog: 64,
  floats: 68,
} as const;

/**
 * How far the sky frame is tilted up about the camera's right axis: puts the horizon about
 * 12% above the bottom of the frame for the default orbit (see skyFrame in common.wgsl).
 */
const HORIZON_TILT = 0.43;

/** Fraction of the camera's orbit the near treeline follows (it sits between the flock and the far ridge). */
const TREELINE_PARALLAX = 0.35;

/** The x-ray floor grid sits just under the roost sphere. */
const XRAY_FLOOR_Y = -(ROOST_RADIUS + 12);

/** Aerial fog at the far side of the roost; the near side gets none. */
const MAX_FOG = 0.45;

const PREMULTIPLIED_OVER: GPUBlendState = {
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

/** Hawk wingspan: about 6 birds, but bounded so it never dominates a small flock or vanishes in a big one. */
function hawkSpan(birdSize: number): number {
  return Math.min(6.5, Math.max(4, 6 * birdSize));
}

function wrapAngle(a: number): number {
  return a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
}

/** Rodrigues rotation of `v` about the unit `axis` by `angle`. */
function rotate(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  return v3.add(v3.add(v3.scale(v, c), v3.scale(v3.cross(axis, v), Math.sin(angle))), v3.scale(axis, v3.dot(axis, v) * (1 - c)));
}

/**
 * Draws one frame in a single render pass straight into the canvas texture: sky, birds, hawk,
 * and (while x-ray is fading in) x-ray birds and the probe overlay. No MSAA: the birds
 * anti-alias themselves through their minimum size and coverage alpha (birds.wgsl), and at a
 * million birds the multisampled target cost more than the whole flock.
 */
export class Renderer {
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly birds: BirdSource;

  private readonly uniformBuffer: GPUBuffer;
  private readonly uniforms = new Float32Array(FrameLayout.floats);
  private readonly skyLut: GPUTexture;
  private readonly skyLutSampler: GPUSampler;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private bindGroup: GPUBindGroup | null = null;
  private boundBuffers: readonly GPUBuffer[] = [];
  private depth: GPUTexture | null = null;
  private depthView: GPUTextureView | null = null;

  private readonly skyPipeline: GPURenderPipeline;
  private readonly birdPipeline: GPURenderPipeline;
  private readonly xrayBirdPipeline: GPURenderPipeline;
  private readonly hawkPipeline: GPURenderPipeline;
  private readonly linePipeline: GPURenderPipeline;
  private readonly markerPipeline: GPURenderPipeline;

  // The treeline parallax needs the orbit angle unwrapped across frames, and the hawk's bank
  // needs its turn rate; both are derived here so callers only pass plain state.
  private orbitAngle = 0;
  private lastCameraAzimuth: number | null = null;
  private hawkBank = 0;
  private lastHawkHeading: number | null = null;

  constructor(device: GPUDevice, context: GPUCanvasContext, format: GPUTextureFormat, birds: BirdSource) {
    this.device = device;
    this.context = context;
    this.birds = birds;

    this.uniformBuffer = device.createBuffer({
      label: 'render frame uniforms',
      size: FrameLayout.floats * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.skyLut = device.createTexture({
      label: 'sky gradient lut',
      size: [SKY_LUT_WIDTH, 2],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: this.skyLut }, bakeSkyLut(), { bytesPerRow: SKY_LUT_WIDTH * 8 }, [
      SKY_LUT_WIDTH,
      2,
    ]);
    this.skyLutSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

    const vertexAndFragment = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'render',
      entries: [
        { binding: 0, visibility: vertexAndFragment, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        {
          binding: 3,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'read-only-storage', minBindingSize: PROBE_SIZE },
        },
        { binding: 4, visibility: vertexAndFragment, texture: { sampleType: 'float' } },
        { binding: 5, visibility: vertexAndFragment, sampler: { type: 'filtering' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });

    const constants = `const SKY_LUT_WIDTH: f32 = ${SKY_LUT_WIDTH.toFixed(1)};\nconst SKY_LUT_RANGE: f32 = ${SKY_LUT_RANGE};\n`;
    const prelude = `${sharedWgsl}\n${constants}${commonWgsl}\n`;
    const module = (label: string, body: string) => device.createShaderModule({ label, code: prelude + body });
    const sky = module('sky', skyWgsl);
    const birdsModule = module('birds', birdsWgsl);
    const xray = module('xray', xrayWgsl);

    const pipeline = (
      label: string,
      shader: GPUShaderModule,
      vertex: string,
      fragment: string,
      topology: GPUPrimitiveTopology,
      blend?: GPUBlendState,
      depthTest = false,
    ): GPURenderPipeline =>
      device.createRenderPipeline({
        label,
        layout,
        vertex: { module: shader, entryPoint: vertex },
        fragment: { module: shader, entryPoint: fragment, targets: [{ format, blend }] },
        primitive: { topology },
        depthStencil: {
          format: DEPTH_FORMAT,
          depthWriteEnabled: depthTest,
          depthCompare: depthTest ? 'less' : 'always',
        },
      });

    this.skyPipeline = pipeline('sky', sky, 'vs_sky', 'fs_sky', 'triangle-list');
    this.birdPipeline = pipeline('birds', birdsModule, 'vs_bird', 'fs_ink', 'triangle-list', PREMULTIPLIED_OVER);
    this.xrayBirdPipeline = pipeline(
      'xray birds',
      birdsModule,
      'vs_bird_xray',
      'fs_ink',
      'triangle-list',
      PREMULTIPLIED_OVER,
      true,
    );
    this.hawkPipeline = pipeline('hawk', birdsModule, 'vs_hawk', 'fs_ink', 'triangle-list', PREMULTIPLIED_OVER);
    this.linePipeline = pipeline('xray lines', xray, 'vs_lines', 'fs_lines', 'line-list', PREMULTIPLIED_OVER);
    this.markerPipeline = pipeline('xray markers', xray, 'vs_marker', 'fs_marker', 'triangle-list', PREMULTIPLIED_OVER);
  }

  /** Canvas backing size in device pixels changed (recreate the depth target). */
  resize(widthPx: number, heightPx: number): void {
    this.ensureDepth(Math.max(1, Math.floor(widthPx)), Math.max(1, Math.floor(heightPx)));
  }

  /** Encode all drawing for one frame into `encoder`, targeting context.getCurrentTexture(). */
  render(encoder: GPUCommandEncoder, camera: Camera, frame: FrameState, timestamps?: PassTimestamps): void {
    const target = this.context.getCurrentTexture();
    // The canvas texture is the source of truth: a resize that lands between frames must not
    // leave the depth target mismatched for even one frame.
    const depth = this.ensureDepth(target.width, target.height);
    this.writeUniforms(camera, frame, target.width, target.height);

    const pass = encoder.beginRenderPass({
      label: 'murmuration',
      colorAttachments: [
        {
          view: target.createView(),
          // The sky covers every pixel; clearing just lets a tile-based GPU skip loading it.
          loadOp: 'clear',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp: 'store',
        },
      ],
      // Depth lives only within the pass, so a tile-based GPU never writes it to memory.
      depthStencilAttachment: { view: depth, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      timestampWrites: timestamps && {
        querySet: timestamps.querySet,
        beginningOfPassWriteIndex: timestamps.beginIndex,
        endOfPassWriteIndex: timestamps.endIndex,
      },
    });
    pass.setBindGroup(0, this.currentBindGroup());

    pass.setPipeline(this.skyPipeline);
    pass.draw(3);

    // Both bird pipelines run only during the crossfade itself.
    const count = Math.min(frame.count, this.birds.capacity);
    const xray = frame.xray > 0.001 && count > 0;
    if (count > 0 && frame.xray < 0.999) {
      pass.setPipeline(this.birdPipeline);
      pass.draw(BIRD_VERTICES * count);
    }
    if (xray) {
      pass.setPipeline(this.xrayBirdPipeline);
      pass.draw(BIRD_VERTICES * count);
    }
    if (frame.hawk.visible) {
      pass.setPipeline(this.hawkPipeline);
      pass.draw(HAWK_VERTICES);
    }
    if (xray) {
      pass.setPipeline(this.linePipeline);
      pass.draw(XRAY_LINE_VERTICES);
      pass.setPipeline(this.markerPipeline);
      pass.draw(6, MARKER_INSTANCES);
    }
    pass.end();
  }

  destroy(): void {
    this.depth?.destroy();
    this.depth = null;
    this.depthView = null;
    this.skyLut.destroy();
    this.uniformBuffer.destroy();
  }

  private ensureDepth(width: number, height: number): GPUTextureView {
    if (!this.depth || !this.depthView || this.depth.width !== width || this.depth.height !== height) {
      this.depth?.destroy();
      this.depth = this.device.createTexture({
        label: 'xray depth',
        size: [width, height],
        format: DEPTH_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.depthView = this.depth.createView();
    }
    return this.depthView;
  }

  /** BirdSource exposes its buffers as properties; rebind if the simulation ever swaps them. */
  private currentBindGroup(): GPUBindGroup {
    const { posBuffer, velBuffer, probeBuffer } = this.birds;
    const b = this.boundBuffers;
    if (!this.bindGroup || b[0] !== posBuffer || b[1] !== velBuffer || b[2] !== probeBuffer) {
      this.bindGroup = this.device.createBindGroup({
        label: 'render',
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: posBuffer } },
          { binding: 2, resource: { buffer: velBuffer } },
          { binding: 3, resource: { buffer: probeBuffer } },
          { binding: 4, resource: this.skyLut.createView() },
          { binding: 5, resource: this.skyLutSampler },
        ],
      });
      this.boundBuffers = [posBuffer, velBuffer, probeBuffer];
    }
    return this.bindGroup;
  }

  private writeUniforms(camera: Camera, frame: FrameState, width: number, height: number): void {
    const u = this.uniforms;
    const L = FrameLayout;
    const tanY = Math.tan(camera.fovY / 2);
    const tanX = tanY * camera.aspect;
    const fwd = camera.forward();
    const right = v3.norm(v3.cross(fwd, camera.up));
    const up = v3.cross(right, fwd);

    const azimuth = Math.atan2(camera.position[0], camera.position[2]);
    this.orbitAngle =
      this.lastCameraAzimuth === null ? azimuth : this.orbitAngle + wrapAngle(azimuth - this.lastCameraAzimuth);
    this.lastCameraAzimuth = azimuth;
    this.updateHawkBank(frame);

    const grid = gridFor(Math.max(frame.count, 1));

    u.set(camera.viewProj, L.viewProj);
    const columns: Vec3[] = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    columns.forEach((axis, i) => u.set(rotate(axis, right, HORIZON_TILT), L.skyBasis + 4 * i));
    u.set([...camera.position, frame.time], L.camPos);
    u.set([...v3.scale(right, tanX), height / (2 * tanY)], L.camRight);
    u.set([...v3.scale(up, tanY), (2 * tanY) / height], L.camUp);
    u.set([...fwd, -TREELINE_PARALLAX * this.orbitAngle], L.camFwd);
    u.set([width, height, 1 / width, 1 / height], L.viewport);
    u.set([grid.origin, grid.cellSize, grid.dim, frame.count], L.grid);
    u.set([...frame.hawk.pos, hawkSpan(frame.birdSize)], L.hawkPos);
    u.set([...frame.hawk.vel, this.hawkBank], L.hawkVel);
    u.set([frame.birdSize, Math.min(1, Math.max(0, frame.xray)), XRAY_FLOOR_Y, 0], L.look);
    const roostDistance = v3.len(v3.sub(frame.roost, camera.position));
    u.set([roostDistance - ROOST_RADIUS, 1 / (2 * ROOST_RADIUS), MAX_FOG, 0], L.fog);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);
  }

  /** Bank into turns: roll follows the smoothed heading rate (left turn = left wing down). */
  private updateHawkBank(frame: FrameState): void {
    const [vx, , vz] = frame.hawk.vel;
    if (frame.dt <= 0 || Math.hypot(vx, vz) < 0.5) return;
    const heading = Math.atan2(vx, vz);
    if (this.lastHawkHeading !== null) {
      const turnRate = wrapAngle(heading - this.lastHawkHeading) / frame.dt;
      const target = Math.max(-0.9, Math.min(0.9, -0.45 * turnRate));
      this.hawkBank += (target - this.hawkBank) * (1 - Math.exp(-4 * frame.dt));
    }
    this.lastHawkHeading = heading;
  }
}
