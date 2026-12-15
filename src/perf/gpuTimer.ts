import type { PassTimestamps } from '../types';

/** Exponential moving average with a time constant, so smoothing feels the same at 60 and 120 Hz. */
export class Ema {
  value: number | null = null;

  constructor(private readonly tauS: number) {}

  push(sample: number, dtS: number): void {
    if (this.value === null) {
      this.value = sample;
      return;
    }
    this.value += (sample - this.value) * (1 - Math.exp(-Math.max(dtS, 0) / this.tauS));
  }
}

const SMOOTH_TAU_S = 0.5;

/** Smoothed frame interval and FPS from requestAnimationFrame timestamps. */
export class FrameMeter {
  private readonly ms = new Ema(SMOOTH_TAU_S);

  tick(intervalS: number): void {
    // A hidden tab or a breakpoint produces one giant interval that says nothing about rendering.
    if (intervalS > 0 && intervalS < 1) this.ms.push(intervalS * 1000, intervalS);
  }

  get frameMs(): number | null {
    return this.ms.value;
  }

  get fps(): number | null {
    return this.ms.value === null ? null : 1000 / this.ms.value;
  }
}

// Query layout: [sim begin, sim end, render begin, render end].
const QUERY_COUNT = 4;
const RESULT_BYTES = QUERY_COUNT * 8;
/** Readbacks in flight: mapAsync usually resolves a frame or two later. */
const RING_SIZE = 3;

interface Readback {
  buffer: GPUBuffer;
  free: boolean;
  /** Whether the frame resolved into this buffer ran a simulation step (paused frames don't). */
  simulated: boolean;
}

/**
 * GPU pass times via 'timestamp-query'. Each frame resolves the four timestamps into the next free
 * buffer of a small ring and maps it after submit; a buffer is reused only once its map has
 * resolved, so nothing is ever mapped twice. If every buffer is still in flight that frame is
 * simply not measured. Without the feature this is inert and `supported` is false.
 */
export class GpuTimer {
  readonly simPass?: PassTimestamps;
  readonly renderPass?: PassTimestamps;
  readonly sim = new Ema(SMOOTH_TAU_S);
  readonly render = new Ema(SMOOTH_TAU_S);
  /** Raw per-frame samples in ms (sim is null for frames without a step), for the benchmark. */
  onSample: ((simMs: number | null, renderMs: number | null) => void) | null = null;

  private readonly querySet?: GPUQuerySet;
  private readonly resolveBuffer?: GPUBuffer;
  private readonly ring: Readback[] = [];
  private pending: Readback | null = null;
  private lastSampleMs = 0;

  constructor(device: GPUDevice, enabled: boolean) {
    if (!enabled) return;
    const querySet = device.createQuerySet({ label: 'pass timestamps', type: 'timestamp', count: QUERY_COUNT });
    this.querySet = querySet;
    this.resolveBuffer = device.createBuffer({
      label: 'timestamp resolve',
      size: RESULT_BYTES,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    for (let i = 0; i < RING_SIZE; i++) {
      this.ring.push({
        buffer: device.createBuffer({
          label: `timestamp readback ${i}`,
          size: RESULT_BYTES,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        }),
        free: true,
        simulated: false,
      });
    }
    this.simPass = { querySet, beginIndex: 0, endIndex: 1 };
    this.renderPass = { querySet, beginIndex: 2, endIndex: 3 };
  }

  get supported(): boolean {
    return this.querySet !== undefined;
  }

  /** Encode after the frame's last pass, before `encoder.finish()`. */
  resolve(encoder: GPUCommandEncoder, simulated: boolean): void {
    if (!this.querySet || !this.resolveBuffer) return;
    const slot = this.ring.find((r) => r.free);
    if (!slot) return;
    encoder.resolveQuerySet(this.querySet, 0, QUERY_COUNT, this.resolveBuffer, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer, 0, slot.buffer, 0, RESULT_BYTES);
    slot.free = false;
    slot.simulated = simulated;
    this.pending = slot;
  }

  /** Call right after `queue.submit` to start reading back what `resolve` encoded. */
  afterSubmit(): void {
    const slot = this.pending;
    if (!slot) return;
    this.pending = null;
    slot.buffer.mapAsync(GPUMapMode.READ).then(
      () => {
        const t = new BigUint64Array(slot.buffer.getMappedRange());
        const simMs = slot.simulated ? spanMs(t[0], t[1]) : null;
        const renderMs = spanMs(t[2], t[3]);
        slot.buffer.unmap();
        slot.free = true;
        this.record(simMs, renderMs);
      },
      // Rejected only when the device is lost or destroyed; the buffer goes with it.
      () => undefined,
    );
  }

  destroy(): void {
    this.querySet?.destroy();
    this.resolveBuffer?.destroy();
    for (const r of this.ring) r.buffer.destroy();
  }

  private record(simMs: number | null, renderMs: number | null): void {
    const now = performance.now();
    const dt = (now - this.lastSampleMs) / 1000;
    this.lastSampleMs = now;
    if (simMs !== null) this.sim.push(simMs, dt);
    if (renderMs !== null) this.render.push(renderMs, dt);
    this.onSample?.(simMs, renderMs);
  }
}

/** Nanosecond timestamps to ms; null when a pass didn't write them (or the values are nonsense). */
function spanMs(begin: bigint, end: bigint): number | null {
  if (end <= begin) return null;
  const ms = Number(end - begin) / 1e6;
  return ms < 1000 ? ms : null;
}
