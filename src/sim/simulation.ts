/**
 * GPU flocking: a counting sort into a uniform grid, then a topologically capped neighbor search
 * with boids-style forces. One step is a single compute pass; WebGPU makes each dispatch's storage
 * writes visible to the next, so no extra passes or barriers are needed.
 *
 *   spawnBirds       only when setCount grew the flock: newcomers are jittered copies of live birds
 *   preparePick      X-ray probe bookkeeping: random picks, and the size of the next two dispatches
 *   pickNearest      (indirect, 0 groups unless requestProbe) min dist^2 to the point via atomicMin
 *   resolvePick      (indirect, 0 groups unless requestProbe) smallest id at that distance
 *   clearCellCounts
 *   countBirds       cell of each bird + rank inside the cell (atomicAdd)
 *   ExclusiveScan    cellCounts -> cellStart, multi-level
 *   scatterBirds     state -> sorted buffers; notes where the probe bird landed
 *   recordProbe      replays the probe bird's neighbor search into the public Probe struct
 *   integrate        forces + semi-implicit Euler; reads sorted, writes state at the same index
 *
 * Invariant between steps: state entries [0, count) hold exactly the birds with ids [0, count),
 * in cell order. Shrinking drops ids >= count during the sort; growing spawns the new ids at
 * index == id before the sort.
 */
import {
  HAWK_FEAR_RADIUS,
  MAX_CANDIDATES,
  MAX_CAPACITY,
  MAX_GRID_DIM,
  MAX_NEIGHBORS,
  ROOST_RADIUS,
  ROOST_WANDER,
  SEPARATION_FRACTION,
  gridFor,
  perceptionRadius,
} from '../config';
import type { Vec3 } from '../math';
import type { BirdSource, PassTimestamps } from '../types';
import { BIRD_STRIDE, NO_BIRD, PROBE_SIZE, SIM_PARAMS_SIZE, WORKGROUP_SIZE, packSimParams, type SimParams } from './layout';
import clearWgsl from './shaders/clear.wgsl?raw';
import commonWgsl from './shaders/common.wgsl?raw';
import integrateWgsl from './shaders/integrate.wgsl?raw';
import neighborsWgsl from './shaders/neighbors.wgsl?raw';
import probeWgsl from './shaders/probe.wgsl?raw';
import scanWgsl from './shaders/scan.wgsl?raw';
import sharedWgsl from './shaders/shared.wgsl?raw';
import sortWgsl from './shaders/sort.wgsl?raw';
import spawnWgsl from './shaders/spawn.wgsl?raw';

/**
 * Flocking tuning, the one place to adjust how the murmuration behaves. Units: world units
 * (the roost radius is 46) and seconds. Lengths that must follow the bird count (perception,
 * separation, grid) are not here; setCount derives them from config.ts.
 *
 * The first block is uploaded through SimParams every step, so changing `sim.params` live works.
 * The rest is read once, at pipeline creation or when the flock is seeded.
 */
export const SIM_TUNING = {
  /** Speed band (units/s). Starlings cruise at roughly 10-20 m/s; panic pushes toward the top. */
  minSpeed: 10,
  maxSpeed: 20,
  /** Steering acceleration limit (units/s^2): sets the tightest turn, maxSpeed^2 / maxForce. */
  maxForce: 40,
  /** Separation push (units/s^2) per neighbor at half the separation distance is 3x this. */
  wSeparation: 6,
  /** Rate (1/s) at which a bird matches its neighbors' mean velocity. */
  wAlignment: 3,
  /** Pull (units/s^2) toward the neighbors' centroid when it sits a full perception radius away. */
  wCohesion: 12,
  /** Roost spring (units/s^2) at 1.5x the roost radius is 0.75x this; zero inside the sphere. */
  wRoost: 60,
  /** Hawk escape (units/s^2) at the hawk; falls smoothly to zero at the fear radius. */
  wHawk: 160,
  /** Fraction of vertical velocity removed per second: flattens the flock into sheets. */
  verticalDamping: 0.6,
  /** Random steering (units/s^2, per axis), fresh every frame. */
  noise: 4,

  /** Extra weight on fleeing perpendicular to the hawk's flight (0 = straight away from it). */
  hawkSidestep: 1,
  /** Cap on one neighbor's separation push, in units of wSeparation (keeps coincident birds finite). */
  crowdingLimit: 8,

  /** Seed flock: flattened ellipsoid with these semi-axes as fractions of the roost radius. */
  seedRadius: 0.75,
  seedThickness: 0.3,
  /** Seed flock: how much the shared heading bends into a swirl around the roost's vertical axis. */
  seedSwirl: 0.6,
} as const;

export interface SimulationOptions {
  /** Birds active at start (default: capacity). */
  initialCount?: number;
  /** Seed for the initial distribution (deterministic recordings/tests). */
  seed?: number;
}

const DEFAULT_SEED = 0x6d75726d; // "murm"
const MAX_CELLS = MAX_GRID_DIM ** 3;

/** Binding slots shared by every simulation shader (see common.wgsl). */
const SLOT = {
  params: 0,
  step: 1,
  posState: 2,
  velState: 3,
  posSorted: 4,
  velSorted: 5,
  birdCell: 6,
  cellCounts: 7,
  cellStart: 8,
  probeState: 9,
  pickArgs: 10,
  probe: 11,
} as const;
type Slot = keyof typeof SLOT;

interface Kernel {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
}

function run(pass: GPUComputePassEncoder, kernel: Kernel, workgroups: number): void {
  pass.setPipeline(kernel.pipeline);
  pass.setBindGroup(0, kernel.bindGroup);
  pass.dispatchWorkgroups(workgroups);
}

function birdGroups(birds: number): number {
  return Math.ceil(birds / WORKGROUP_SIZE);
}

interface ScanLevel {
  readonly uniform: GPUBuffer;
  readonly scan: GPUBindGroup;
  /** Adds the next level's scanned totals back in; absent on the top level of the chain. */
  readonly addBack?: GPUBindGroup;
  blocks: number;
}

/**
 * Exclusive prefix sum of u32 values, any length up to `maxLength`: scan blocks of BLOCK values,
 * scan the block totals the same way (recursively, until one block remains), then add the scanned
 * totals back down the chain. 2^21 values take three levels.
 *
 * `values` and `prefix` must be at least `ExclusiveScan.byteSize(maxLength)` bytes because the
 * kernels move whole vec4s; prefix entries past the current length may be overwritten.
 */
export class ExclusiveScan {
  /** Values per workgroup: 256 threads x one vec4 each. */
  static readonly BLOCK = 1024;

  static byteSize(maxLength: number): number {
    return Math.ceil(Math.max(1, maxLength) / ExclusiveScan.BLOCK) * ExclusiveScan.BLOCK * 4;
  }

  readonly maxLength: number;
  private readonly device: GPUDevice;
  private readonly scanPipeline: GPUComputePipeline;
  private readonly addPipeline: GPUComputePipeline;
  private readonly levels: ScanLevel[] = [];
  private readonly owned: GPUBuffer[] = [];
  private activeLevels = 0;

  constructor(device: GPUDevice, values: GPUBuffer, prefix: GPUBuffer, maxLength: number) {
    const needed = ExclusiveScan.byteSize(maxLength);
    if (values.size < needed || prefix.size < needed) {
      throw new RangeError(`ExclusiveScan: buffers must hold ${needed} bytes for ${maxLength} values`);
    }
    this.device = device;
    this.maxLength = maxLength;
    const module = device.createShaderModule({ label: 'scan', code: scanWgsl });
    this.scanPipeline = device.createComputePipeline({ label: 'scanBlocks', layout: 'auto', compute: { module, entryPoint: 'scanBlocks' } });
    this.addPipeline = device.createComputePipeline({ label: 'addBlockOffsets', layout: 'auto', compute: { module, entryPoint: 'addBlockOffsets' } });

    let input = values;
    let output = prefix;
    let length = maxLength;
    for (;;) {
      const blocks = Math.ceil(length / ExclusiveScan.BLOCK);
      const top = blocks === 1;
      // The top level's single block total is the grand total, which nobody needs.
      const totals = this.storage(top ? 16 : ExclusiveScan.byteSize(blocks));
      const uniform = this.own(device.createBuffer({ label: 'scan level', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
      const scan = this.bind(this.scanPipeline, [uniform, input, output, totals]);
      if (top) {
        this.levels.push({ uniform, scan, blocks });
        break;
      }
      const scannedTotals = this.storage(ExclusiveScan.byteSize(blocks));
      const addBack = this.bind(this.addPipeline, [uniform, undefined, output, undefined, scannedTotals]);
      this.levels.push({ uniform, scan, addBack, blocks });
      input = totals;
      output = scannedTotals;
      length = blocks;
    }
    this.setLength(maxLength);
  }

  /** Number of values the next `encode` scans (queued with writeBuffer). */
  setLength(length: number): void {
    if (!Number.isInteger(length) || length < 0 || length > this.maxLength) {
      throw new RangeError(`ExclusiveScan: length ${length} outside [0, ${this.maxLength}]`);
    }
    let n = length;
    let active = 0;
    for (const level of this.levels) {
      level.blocks = Math.max(1, Math.ceil(n / ExclusiveScan.BLOCK));
      this.device.queue.writeBuffer(level.uniform, 0, new Uint32Array([n]));
      active++;
      if (level.blocks === 1) break;
      n = level.blocks;
    }
    this.activeLevels = active;
  }

  encode(pass: GPUComputePassEncoder): void {
    pass.setPipeline(this.scanPipeline);
    for (let i = 0; i < this.activeLevels; i++) {
      pass.setBindGroup(0, this.levels[i].scan);
      pass.dispatchWorkgroups(this.levels[i].blocks);
    }
    pass.setPipeline(this.addPipeline);
    for (let i = this.activeLevels - 2; i >= 0; i--) {
      const { addBack, blocks } = this.levels[i];
      if (!addBack) throw new Error('ExclusiveScan: level chain is shorter than the active length needs');
      pass.setBindGroup(0, addBack);
      pass.dispatchWorkgroups(blocks);
    }
  }

  destroy(): void {
    for (const buffer of this.owned) buffer.destroy();
  }

  private own(buffer: GPUBuffer): GPUBuffer {
    this.owned.push(buffer);
    return buffer;
  }

  private storage(size: number): GPUBuffer {
    return this.own(this.device.createBuffer({ label: 'scan totals', size, usage: GPUBufferUsage.STORAGE }));
  }

  /** Bind group whose entry i is binding i; undefined entries are bindings the kernel does not use. */
  private bind(pipeline: GPUComputePipeline, buffers: (GPUBuffer | undefined)[]): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [];
    buffers.forEach((buffer, binding) => {
      if (buffer) entries.push({ binding, resource: { buffer } });
    });
    return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  }
}

/** Roost center at `time`: slow incommensurate sines, never farther than ROOST_WANDER from the origin. */
function roostCenterAt(time: number): Vec3 {
  // Per-axis amplitude sums (0.68, 0.17, 0.68) keep the norm below 0.98 * ROOST_WANDER.
  const w = ROOST_WANDER;
  return [
    w * (0.48 * Math.sin(0.05 * time) + 0.2 * Math.sin(0.127 * time + 1.3)),
    w * (0.12 * Math.sin(0.083 * time + 0.4) + 0.05 * Math.sin(0.191 * time + 2.1)),
    w * (0.48 * Math.cos(0.043 * time + 0.7) + 0.2 * Math.sin(0.111 * time + 2.9)),
  ];
}

/** mulberry32: tiny seeded PRNG, uniform in [0, 1). */
function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Initial flock: uniform in a flattened ellipsoid around the roost, all flying one shared heading
 * that bends into a swirl around the roost's vertical axis, so frame 0 already reads as a flock.
 */
function seedFlock(count: number, seed: number, center: Vec3): { pos: Float32Array; vel: Float32Array } {
  const random = seededRandom(seed);
  const pos = new Float32Array(count * 4);
  const vel = new Float32Array(count * 4);
  const radius = SIM_TUNING.seedRadius * ROOST_RADIUS;
  const thickness = SIM_TUNING.seedThickness * ROOST_RADIUS;
  const cruise = 0.5 * (SIM_TUNING.minSpeed + SIM_TUNING.maxSpeed);
  const heading = random() * 2 * Math.PI;
  const hx = Math.cos(heading);
  const hz = Math.sin(heading);
  for (let i = 0; i < count; i++) {
    let x: number, y: number, z: number;
    do {
      x = 2 * random() - 1;
      y = 2 * random() - 1;
      z = 2 * random() - 1;
    } while (x * x + y * y + z * z > 1);
    x *= radius;
    y *= thickness;
    z *= radius;
    pos.set([center[0] + x, center[1] + y, center[2] + z, random()], i * 4);

    const r = Math.hypot(x, z) || 1;
    const s = SIM_TUNING.seedSwirl;
    const dx = hx + (s * -z) / r;
    const dy = 0.1 * (2 * random() - 1);
    const dz = hz + (s * x) / r;
    const speed = cruise * (0.9 + 0.2 * random()) / (Math.hypot(dx, dy, dz) || 1);
    vel.set([dx * speed, dy * speed, dz * speed, i], i * 4);
  }
  return { pos, vel };
}

export class Simulation implements BirdSource {
  readonly capacity: number;
  readonly posBuffer: GPUBuffer;
  readonly velBuffer: GPUBuffer;
  readonly probeBuffer: GPUBuffer;
  /** Live tuning parameters; `step` uploads them every frame. Use setCount to change the count. */
  readonly params: SimParams;
  /**
   * Internal buffers, exposed for kernel tests and diagnostics. After a step, the sorted buffers
   * hold the birds in cell order as they were *before* integration.
   */
  readonly internals: {
    readonly posSorted: GPUBuffer;
    readonly velSorted: GPUBuffer;
    readonly cellCounts: GPUBuffer;
    readonly cellStart: GPUBuffer;
  };

  private readonly device: GPUDevice;
  private readonly buffers: Record<Slot, GPUBuffer>;
  private readonly scan: ExclusiveScan;
  private readonly kernels: Record<
    'spawn' | 'preparePick' | 'pickNearest' | 'resolvePick' | 'clear' | 'count' | 'scatter' | 'recordProbe' | 'integrate',
    Kernel
  >;
  private readonly paramsScratch = new ArrayBuffer(SIM_PARAMS_SIZE);
  private randomProbeRequested = false;
  private readonly stepScratch = new ArrayBuffer(16);
  /** Birds the state buffers hold after the last encoded step (`count` may since have changed). */
  private liveCount: number;

  constructor(device: GPUDevice, capacity: number, options: SimulationOptions = {}) {
    if (!Number.isInteger(capacity) || capacity < 1 || capacity > MAX_CAPACITY) {
      throw new RangeError(`Simulation: capacity ${capacity} outside [1, ${MAX_CAPACITY}]`);
    }
    if (birdGroups(capacity) > device.limits.maxComputeWorkgroupsPerDimension) {
      throw new RangeError(`Simulation: ${capacity} birds need more workgroups than this device dispatches`);
    }
    this.device = device;
    this.capacity = capacity;

    const birdBytes = capacity * BIRD_STRIDE;
    const cellBytes = ExclusiveScan.byteSize(MAX_CELLS);
    const { STORAGE, COPY_SRC, COPY_DST, UNIFORM, INDIRECT } = GPUBufferUsage;
    const buffer = (label: string, size: number, usage: number) => device.createBuffer({ label, size, usage });
    this.buffers = {
      params: buffer('sim params', SIM_PARAMS_SIZE, UNIFORM | COPY_DST),
      step: buffer('sim step info', 16, UNIFORM | COPY_DST),
      posState: buffer('bird pos', birdBytes, STORAGE | COPY_SRC | COPY_DST),
      velState: buffer('bird vel', birdBytes, STORAGE | COPY_SRC | COPY_DST),
      posSorted: buffer('bird pos sorted', birdBytes, STORAGE | COPY_SRC),
      velSorted: buffer('bird vel sorted', birdBytes, STORAGE | COPY_SRC),
      birdCell: buffer('bird cell+rank', capacity * 8, STORAGE),
      cellCounts: buffer('cell counts', cellBytes, STORAGE | COPY_SRC),
      cellStart: buffer('cell start', cellBytes, STORAGE | COPY_SRC),
      probeState: buffer('probe state', 16, STORAGE | COPY_DST),
      pickArgs: buffer('probe pick dispatch', 12, STORAGE | INDIRECT),
      probe: buffer('probe', PROBE_SIZE, STORAGE | COPY_SRC | COPY_DST),
    };
    const b = this.buffers;
    this.posBuffer = b.posState;
    this.velBuffer = b.velState;
    this.probeBuffer = b.probe;
    this.internals = { posSorted: b.posSorted, velSorted: b.velSorted, cellCounts: b.cellCounts, cellStart: b.cellStart };
    this.scan = new ExclusiveScan(device, b.cellCounts, b.cellStart, MAX_CELLS);

    const module = (label: string, ...parts: string[]) =>
      device.createShaderModule({ label, code: [sharedWgsl, commonWgsl, ...parts].join('\n') });
    const clear = module('clear', clearWgsl);
    const sort = module('sort', sortWgsl);
    const spawn = module('spawn', spawnWgsl);
    const probe = module('probe', neighborsWgsl, probeWgsl);
    const integrate = module('integrate', neighborsWgsl, integrateWgsl);
    this.kernels = {
      spawn: this.kernel(spawn, 'spawnBirds', ['params', 'step', 'posState', 'velState']),
      preparePick: this.kernel(probe, 'preparePick', ['params', 'step', 'probeState', 'pickArgs']),
      pickNearest: this.kernel(probe, 'pickNearest', ['params', 'step', 'posState', 'velState', 'probeState']),
      resolvePick: this.kernel(probe, 'resolvePick', ['params', 'step', 'posState', 'velState', 'probeState']),
      clear: this.kernel(clear, 'clearCellCounts', ['params', 'cellCounts']),
      count: this.kernel(sort, 'countBirds', ['params', 'step', 'posState', 'velState', 'birdCell', 'cellCounts']),
      scatter: this.kernel(sort, 'scatterBirds', ['step', 'posState', 'velState', 'posSorted', 'velSorted', 'birdCell', 'cellStart', 'probeState']),
      recordProbe: this.kernel(probe, 'recordProbe', ['params', 'posSorted', 'velSorted', 'cellCounts', 'cellStart', 'probeState', 'probe']),
      integrate: this.kernel(integrate, 'integrate', ['params', 'posState', 'velState', 'posSorted', 'velSorted', 'cellCounts', 'cellStart'], {
        HAWK_SIDESTEP: SIM_TUNING.hawkSidestep,
        CROWDING_LIMIT: SIM_TUNING.crowdingLimit,
      }),
    };

    const t = SIM_TUNING;
    this.params = {
      count: 1,
      gridDim: 1,
      cellCount: 1,
      maxNeighbors: MAX_NEIGHBORS,
      gridOrigin: [0, 0, 0],
      cellSize: 1,
      hawkPos: [0, 0, 0],
      hawkActive: false,
      hawkVel: [0, 0, 0],
      fearRadius: HAWK_FEAR_RADIUS,
      roostCenter: roostCenterAt(0),
      roostRadius: ROOST_RADIUS,
      probeTarget: [0, 0, 0],
      probeRepick: false,
      dt: 1 / 60,
      time: 0,
      perception: 1,
      separationDist: 1,
      wSeparation: t.wSeparation,
      wAlignment: t.wAlignment,
      wCohesion: t.wCohesion,
      wRoost: t.wRoost,
      wHawk: t.wHawk,
      minSpeed: t.minSpeed,
      maxSpeed: t.maxSpeed,
      maxForce: t.maxForce,
      verticalDamping: t.verticalDamping,
      noise: t.noise,
      maxCandidates: MAX_CANDIDATES,
      frame: 0,
    };
    this.setCount(options.initialCount ?? capacity);
    this.liveCount = this.params.count;

    const flock = seedFlock(this.liveCount, options.seed ?? DEFAULT_SEED, this.params.roostCenter);
    device.queue.writeBuffer(b.posState, 0, flock.pos);
    device.queue.writeBuffer(b.velState, 0, flock.vel);
    // NO_BIRD as the probe id makes the first step pick a random live bird.
    device.queue.writeBuffer(b.probeState, 0, new Uint32Array([NO_BIRD, 0, 0, 0]));
    device.queue.writeBuffer(b.probe, 0, new Uint32Array([NO_BIRD, 0, 0, 0]));
  }

  get count(): number {
    return this.params.count;
  }

  /** Change the active bird count (clamped to [1, capacity]); rescales perception + grid. */
  setCount(n: number): void {
    const p = this.params;
    p.count = Math.min(this.capacity, Math.max(1, Math.round(n)));
    p.perception = perceptionRadius(p.count);
    p.separationDist = SEPARATION_FRACTION * p.perception;
    const grid = gridFor(p.count);
    p.gridDim = grid.dim;
    p.cellCount = grid.cellCount;
    p.cellSize = grid.cellSize;
    p.gridOrigin = [grid.origin, grid.origin, grid.origin];
    this.scan.setLength(grid.cellCount);
  }

  /** Hawk position/velocity in world space; inactive = birds ignore it. */
  setHawk(pos: Vec3, vel: Vec3, active: boolean): void {
    this.params.hawkPos = [...pos];
    this.params.hawkVel = [...vel];
    this.params.hawkActive = active;
  }

  /** Current roost center (wanders slowly with time): the value the latest step used. */
  roostCenter(): Vec3 {
    return [...this.params.roostCenter];
  }

  /** Make the bird nearest `point` the X-ray probe, starting with the next step. */
  requestProbe(point: Vec3): void {
    this.params.probeTarget = [...point];
    this.params.probeRepick = true;
    this.randomProbeRequested = false;
  }

  /**
   * Make a uniformly random live bird the X-ray probe, starting with the next step. Random birds
   * sit in dense regions in proportion to their density, so the probe shows a typical search.
   */
  requestRandomProbe(): void {
    this.randomProbeRequested = true;
    this.params.probeRepick = false;
  }

  /**
   * Encode one simulation step (all compute work) into `encoder`.
   *
   * Uniforms go through queue.writeBuffer, which lands before the submit that carries this
   * encoder: encoding several steps before one submit would run them all with the last step's
   * parameters. One step per frame is the intended use; substeps would need a uniform per step.
   */
  step(encoder: GPUCommandEncoder, dt: number, time: number, timestamps?: PassTimestamps): void {
    const p = this.params;
    p.dt = dt;
    p.time = time;
    p.roostCenter = roostCenterAt(time);
    const source = this.liveCount;
    const stateCount = Math.max(source, p.count);

    const queue = this.device.queue;
    queue.writeBuffer(this.buffers.params, 0, packSimParams(p, this.paramsScratch));
    const info = this.stepScratch;
    new Uint32Array(info, 0, 2).set([stateCount, source]);
    // Newcomers spread over the old birds' spacing, so the flock thickens instead of clumping.
    new Float32Array(info, 8, 1)[0] = SEPARATION_FRACTION * perceptionRadius(source);
    new Uint32Array(info, 12, 1)[0] = this.randomProbeRequested ? 1 : 0;
    queue.writeBuffer(this.buffers.step, 0, info);

    const pass = encoder.beginComputePass({
      label: 'simulation',
      timestampWrites: timestamps && {
        querySet: timestamps.querySet,
        beginningOfPassWriteIndex: timestamps.beginIndex,
        endOfPassWriteIndex: timestamps.endIndex,
      },
    });
    const k = this.kernels;
    const groups = birdGroups(stateCount);
    if (p.count > source) run(pass, k.spawn, birdGroups(p.count - source));
    run(pass, k.preparePick, 1);
    for (const pick of [k.pickNearest, k.resolvePick]) {
      pass.setPipeline(pick.pipeline);
      pass.setBindGroup(0, pick.bindGroup);
      pass.dispatchWorkgroupsIndirect(this.buffers.pickArgs, 0);
    }
    run(pass, k.clear, Math.ceil(p.cellCount / (4 * WORKGROUP_SIZE)));
    run(pass, k.count, groups);
    this.scan.encode(pass);
    run(pass, k.scatter, groups);
    run(pass, k.recordProbe, 1);
    run(pass, k.integrate, birdGroups(p.count));
    pass.end();

    this.liveCount = p.count;
    p.frame = (p.frame + 1) >>> 0;
    p.probeRepick = false;
    this.randomProbeRequested = false;
  }

  destroy(): void {
    this.scan.destroy();
    for (const buffer of Object.values(this.buffers)) buffer.destroy();
  }

  private kernel(module: GPUShaderModule, entryPoint: string, slots: readonly Slot[], constants?: Record<string, number>): Kernel {
    const pipeline = this.device.createComputePipeline({
      label: entryPoint,
      layout: 'auto',
      compute: { module, entryPoint, constants },
    });
    const bindGroup = this.device.createBindGroup({
      label: entryPoint,
      layout: pipeline.getBindGroupLayout(0),
      entries: slots.map((slot) => ({ binding: SLOT[slot], resource: { buffer: this.buffers[slot] } })),
    });
    return { pipeline, bindGroup };
  }
}
