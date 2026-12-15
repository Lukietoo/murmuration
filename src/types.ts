import type { Vec3 } from './math';

/** Where a pass should write its GPU timestamps (only when 'timestamp-query' is enabled). */
export interface PassTimestamps {
  querySet: GPUQuerySet;
  beginIndex: number;
  endIndex: number;
}

/** What the renderer needs from the simulation. Implemented by Simulation. */
export interface BirdSource {
  readonly capacity: number;
  /** array<vec4f>: xyz position, w phase in [0,1). STORAGE usage. */
  readonly posBuffer: GPUBuffer;
  /** array<vec4f>: xyz velocity, w f32(id). STORAGE usage. */
  readonly velBuffer: GPUBuffer;
  /** Probe struct (see shared.wgsl). STORAGE | COPY_SRC usage. */
  readonly probeBuffer: GPUBuffer;
  /** Active bird count. */
  readonly count: number;
}

/** Per-frame inputs to the renderer. */
export interface FrameState {
  time: number;
  dt: number;
  count: number;
  /** World-space wingspan for this bird count (config.birdSize). */
  birdSize: number;
  /** 0 = normal sunset view, 1 = full X-ray view; animate between for transitions. */
  xray: number;
  hawk: { pos: Vec3; vel: Vec3; visible: boolean };
  roost: Vec3;
}
