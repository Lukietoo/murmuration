import { MAX_CAPACITY, MAX_GRID_DIM } from './config';
import { BIRD_STRIDE } from './sim/layout';

/** Bird capacity on touch devices and small screens: a quarter of desktop. */
export const COMPACT_CAPACITY = 1 << 18;
const MIN_CAPACITY = 1 << 14;
/** One u32 per cell (counts, then offsets) at the finest grid the simulation may use. */
const GRID_BYTES = MAX_GRID_DIM ** 3 * 4;

export interface AdapterSummary {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}

export interface Gpu {
  readonly device: GPUDevice;
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  /** Birds the state buffers are sized for. */
  readonly capacity: number;
  /** 'timestamp-query' is enabled, so GPU pass times can be measured. */
  readonly timestamps: boolean;
  readonly adapter: AdapterSummary;
}

/** The browser or machine can't run WebGPU at all (as opposed to something failing later). */
export class WebGpuUnsupportedError extends Error {
  override readonly name = 'WebGpuUnsupportedError';
}

export type BufferLimits = Pick<GPUSupportedLimits, 'maxStorageBufferBindingSize' | 'maxBufferSize'>;

/** Largest power-of-two capacity whose state arrays fit this adapter (and this kind of device). */
export function chooseCapacity(limits: BufferLimits, compact: boolean): number {
  const budget = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  if (budget < GRID_BYTES) {
    throw new Error(`GPU storage buffers max out at ${budget} bytes; the spatial grid needs ${GRID_BYTES}`);
  }
  let capacity = compact ? COMPACT_CAPACITY : MAX_CAPACITY;
  while (capacity > MIN_CAPACITY && capacity * BIRD_STRIDE > budget) capacity /= 2;
  return capacity;
}

/** Device limits to request: what `capacity` needs, never more than the adapter offers. */
export function requiredLimits(capacity: number, adapter: GPUSupportedLimits): Record<string, number> {
  const bytes = Math.max(capacity * BIRD_STRIDE, GRID_BYTES);
  return {
    maxStorageBufferBindingSize: Math.min(bytes, adapter.maxStorageBufferBindingSize),
    maxBufferSize: Math.min(bytes, adapter.maxBufferSize),
    // Simulation kernels bind many parallel state arrays at once; the adapter's maximum is free headroom.
    maxStorageBuffersPerShaderStage: adapter.maxStorageBuffersPerShaderStage,
  };
}

export type Size = [width: number, height: number];

/**
 * Canvas backing-store size for a CSS box. Prefers the exact device-pixel box (crisp, no rounding
 * drift) and caps the effective DPR: past ~2x, extra pixels cost fill rate that nobody can see.
 */
export function backingSize(css: Size, devicePx: Size | null, dpr: number, dprCap: number, maxDim: number): Size {
  const scale = Math.min(dpr, dprCap);
  const [w, h] =
    devicePx && dpr > 0 ? [(devicePx[0] * scale) / dpr, (devicePx[1] * scale) / dpr] : [css[0] * scale, css[1] * scale];
  const fit = (v: number) => Math.max(1, Math.min(maxDim, Math.round(v)));
  return [fit(w), fit(h)];
}

/**
 * Adapter, device and canvas context. Throws WebGpuUnsupportedError when WebGPU is unavailable;
 * any other error means it exists but didn't start. Either way the caller shows the fallback.
 */
export async function initGpu(canvas: HTMLCanvasElement, options: { compact: boolean }): Promise<Gpu> {
  if (!navigator.gpu) throw new WebGpuUnsupportedError('navigator.gpu is missing');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new WebGpuUnsupportedError('no WebGPU adapter available');

  const capacity = chooseCapacity(adapter.limits, options.compact);
  const timestamps = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    label: 'murmuration',
    requiredFeatures: timestamps ? ['timestamp-query'] : [],
    requiredLimits: requiredLimits(capacity, adapter.limits),
  });
  device.addEventListener('uncapturederror', (e) => console.error('[webgpu]', e.error.message));

  const context = canvas.getContext('webgpu');
  if (!context) {
    device.destroy();
    throw new WebGpuUnsupportedError('canvas has no webgpu context');
  }
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  // `info` is recent; older implementations only had the async requestAdapterInfo().
  const info: Partial<GPUAdapterInfo> = adapter.info ?? {};
  return {
    device,
    context,
    format,
    capacity,
    timestamps,
    adapter: {
      vendor: info.vendor ?? '',
      architecture: info.architecture ?? '',
      device: info.device ?? '',
      description: info.description ?? '',
    },
  };
}
