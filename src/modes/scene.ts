import { Camera } from '../camera';
import { birdSize, gridFor } from '../config';
import type { Gpu, Size } from '../gpu';
import { Hawk } from '../hawk';
import { v3, type Vec3 } from '../math';
import { GpuTimer } from '../perf/gpuTimer';
import { Renderer } from '../render/renderer';
import type { ProbeHeader } from '../sim/layout';
import { Simulation } from '../sim/simulation';
import type { FrameState } from '../types';
import { ProbeReadout } from '../ui/probeReadout';

/** Longest step the simulation takes: a slow frame plays the flock in slow motion instead of tearing it apart. */
export const MAX_DT = 1 / 30;

export interface SceneOptions {
  count: number;
  /** Seeds both the initial flock and the hawk's autopilot. */
  seed: number;
  /** Canvas backing size in pixels. */
  size: Size;
}

export interface FrameInput {
  /** Seconds to advance (ignored when not simulating). */
  dt: number;
  /** false = paused: flock, hawk and camera hold still, but the frame is still drawn. */
  simulate: boolean;
  /** 0..1 crossfade into the X-ray view. */
  xray: number;
  /** rAF time in ms; when given, the probe header is read back if its throttle allows. */
  probeAtMs?: number;
}

const STARTUP_SCOPES: GPUErrorFilter[] = ['validation', 'out-of-memory', 'internal'];

/** Seconds for the camera to glide in to the X-ray probe (and back out). */
const FOCUS_EASE_S = 1.4;
/** How fast (1/s) the close-up follows the probe bird between ~4 Hz position readbacks. */
const FOCUS_FOLLOW_RATE = 2.5;

/**
 * Close-up distance that makes the probe's 27-cell block fill about a fifth of the view height,
 * whatever the bird count (cells shrink as the flock grows).
 */
export function focusDistanceFor(count: number): number {
  const block = 3 * gridFor(count).cellSize;
  return Math.min(80, Math.max(18, block * 6));
}

/** Resolves with the next requestAnimationFrame timestamp. */
export function nextFrame(): Promise<number> {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

/**
 * Everything one frame needs (simulation, renderer, camera, hawk, GPU timing) and the one place
 * frames are encoded and submitted. The live page, ?bench and ?record all drive a Scene; they
 * differ only in how they pace frames and what they do with the results.
 */
export class Scene {
  readonly camera = new Camera();
  readonly sim: Simulation;
  readonly renderer: Renderer;
  readonly hawk: Hawk;
  readonly timer: GpuTimer;
  /** Simulated seconds. */
  time = 0;
  /** Hold the camera still (the benchmark measures every count from the same view). */
  freezeCamera = false;
  onProbe: ((probe: ProbeHeader) => void) | null = null;
  private readonly device: GPUDevice;
  private readonly probe: ProbeReadout;
  /** Linear 0..1 progress of the camera's glide toward the probe. */
  private focusMix = 0;
  private probePos: Vec3 | null = null;

  /**
   * Build the scene and draw its first frame inside GPU error scopes, so a shader that fails to
   * compile or an allocation that fails becomes an exception (and the fallback video) rather than
   * a black canvas.
   */
  static async create(gpu: Gpu, options: SceneOptions): Promise<Scene> {
    const { device } = gpu;
    for (const filter of STARTUP_SCOPES) device.pushErrorScope(filter);
    let scene: Scene | undefined;
    let failure: unknown;
    try {
      scene = new Scene(gpu, options);
      scene.frame({ dt: 1 / 60, simulate: true, xray: 0 });
    } catch (err) {
      failure = err;
    }
    // Pop even after an exception: a scope left open would silently swallow every later GPU error.
    const errors = await Promise.all(STARTUP_SCOPES.map(() => device.popErrorScope()));
    const gpuError = errors.find((e) => e !== null);
    if (scene && failure === undefined && !gpuError) return scene;
    scene?.destroy();
    throw failure ?? new Error(`GPU error during startup: ${gpuError?.message ?? 'unknown'}`);
  }

  private constructor(gpu: Gpu, options: SceneOptions) {
    this.device = gpu.device;
    this.sim = new Simulation(gpu.device, gpu.capacity, { initialCount: options.count, seed: options.seed });
    this.renderer = new Renderer(gpu.device, gpu.context, gpu.format, this.sim);
    this.hawk = new Hawk(options.seed, this.sim.roostCenter());
    this.timer = new GpuTimer(gpu.device, gpu.timestamps);
    this.probe = new ProbeReadout(gpu.device, this.sim.probeBuffer, (probe) => {
      if (probe.valid) this.probePos = probe.pos;
      this.onProbe?.(probe);
    });
    this.resize(...options.size);
  }

  get count(): number {
    return this.sim.count;
  }

  setCount(count: number): void {
    this.sim.setCount(count);
  }

  resize(width: number, height: number): void {
    this.renderer.resize(width, height);
    this.camera.setAspect(width / height);
  }

  frame({ dt, simulate, xray, probeAtMs }: FrameInput): void {
    if (simulate) this.time += dt;
    this.updateFocus(dt, xray);
    this.camera.update(this.freezeCamera ? 0 : this.time);
    const roost = this.sim.roostCenter();
    if (simulate) this.hawk.update(dt, this.camera, roost);
    const hawk = { pos: this.hawk.pos, vel: this.hawk.velocity, visible: true };
    this.sim.setHawk(hawk.pos, hawk.vel, true);

    const encoder = this.device.createCommandEncoder({ label: 'frame' });
    if (simulate) this.sim.step(encoder, dt, this.time, this.timer.simPass);
    const state: FrameState = {
      time: this.time,
      dt: simulate ? dt : 0,
      count: this.sim.count,
      birdSize: birdSize(this.sim.count),
      xray,
      hawk,
      roost,
    };
    this.renderer.render(encoder, this.camera, state, this.timer.renderPass);
    this.timer.resolve(encoder, simulate);
    if (probeAtMs !== undefined) this.probe.encode(encoder, probeAtMs);
    this.device.queue.submit([encoder.finish()]);
    this.timer.afterSubmit();
    this.probe.afterSubmit();
  }

  /** X-ray dollies the camera in on the probe bird so its neighbor search is legible. */
  private updateFocus(dt: number, xray: number): void {
    const step = dt / FOCUS_EASE_S;
    this.focusMix = xray > 0.5 ? Math.min(1, this.focusMix + step) : Math.max(0, this.focusMix - step);
    const cam = this.camera;
    cam.focus = this.focusMix * this.focusMix * (3 - 2 * this.focusMix);
    cam.focusDistance = focusDistanceFor(this.sim.count);
    if (this.probePos) cam.focusPoint = v3.lerp(cam.focusPoint, this.probePos, 1 - Math.exp(-dt * FOCUS_FOLLOW_RATE));
  }

  destroy(): void {
    this.sim.destroy();
    this.renderer.destroy();
    this.timer.destroy();
    this.probe.destroy();
  }
}
