// CONTRACT STUB: the sim agent replaces the body; the public surface below must not change
// without updating SPEC.md and every caller.
import type { Vec3 } from '../math';
import type { BirdSource, PassTimestamps } from '../types';
import type { SimParams } from './layout';

export interface SimulationOptions {
  /** Birds active at start (default: capacity). */
  initialCount?: number;
  /** Seed for the initial distribution (deterministic recordings/tests). */
  seed?: number;
}

export class Simulation implements BirdSource {
  readonly capacity: number;
  readonly posBuffer: GPUBuffer;
  readonly velBuffer: GPUBuffer;
  readonly probeBuffer: GPUBuffer;
  /** Live tuning parameters; `step` uploads them every frame. */
  readonly params: SimParams;

  constructor(device: GPUDevice, capacity: number, options: SimulationOptions = {}) {
    void device; void capacity; void options;
    throw new Error('Simulation: not implemented');
  }

  get count(): number {
    return this.params.count;
  }

  /** Change the active bird count (clamped to [1, capacity]); rescales perception + grid. */
  setCount(n: number): void {
    void n;
  }

  /** Hawk position/velocity in world space; inactive = birds ignore it. */
  setHawk(pos: Vec3, vel: Vec3, active: boolean): void {
    void pos; void vel; void active;
  }

  /** Current roost center (wanders slowly with time). */
  roostCenter(): Vec3 {
    return [0, 0, 0];
  }

  /** Make the bird nearest `point` the X-ray probe, starting with the next step. */
  requestProbe(point: Vec3): void {
    void point;
  }

  /** Encode one simulation step (all compute work) into `encoder`. */
  step(encoder: GPUCommandEncoder, dt: number, time: number, timestamps?: PassTimestamps): void {
    void encoder; void dt; void time; void timestamps;
  }

  destroy(): void {}
}
