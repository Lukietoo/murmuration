import { describe, expect, it } from 'vitest';
import { MAX_GRID_DIM } from '../../src/config';
import { exclusiveScan } from '../../src/sim/reference';
import { ExclusiveScan } from '../../src/sim/simulation';
import { getDevice, readBuffer } from '../gpu/device';

const device = await getDevice();
const MAX_LENGTH = MAX_GRID_DIM ** 3; // 2,097,152: the largest grid the simulation scans

/** Deterministic xorshift values in [0, 16): totals stay far from u32 overflow. */
function randomCounts(length: number, seed: number): Uint32Array {
  const out = new Uint32Array(length);
  let s = seed >>> 0 || 1;
  for (let i = 0; i < length; i++) {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    out[i] = (s >>> 0) & 15;
  }
  return out;
}

describe.skipIf(!device)('ExclusiveScan', () => {
  it.each([1, 255, 256, 257, 1000, 65_543, MAX_LENGTH])('matches the CPU for %i values', async (length) => {
    const gpu = device!;
    const size = ExclusiveScan.byteSize(MAX_LENGTH);
    const values = gpu.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const prefix = gpu.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    gpu.pushErrorScope('validation');
    const scan = new ExclusiveScan(gpu, values, prefix, MAX_LENGTH);

    // Fill the whole buffer: values past `length` must be ignored, not summed.
    const all = randomCounts(MAX_LENGTH, length);
    gpu.queue.writeBuffer(values, 0, all);
    scan.setLength(length);
    const encoder = gpu.createCommandEncoder();
    const pass = encoder.beginComputePass();
    scan.encode(pass);
    pass.end();
    gpu.queue.submit([encoder.finish()]);
    expect(await gpu.popErrorScope()).toBeNull();

    const got = new Uint32Array(await readBuffer(gpu, prefix, length * 4));
    const want = exclusiveScan(all.subarray(0, length));
    let firstMismatch = -1;
    for (let i = 0; i < length && firstMismatch < 0; i++) if (got[i] !== want[i]) firstMismatch = i;
    expect(firstMismatch, `first mismatch at ${firstMismatch}: got ${got[firstMismatch]}, want ${want[firstMismatch]}`).toBe(-1);

    scan.destroy();
    values.destroy();
    prefix.destroy();
  });

  it('rejects buffers smaller than whole blocks', () => {
    const gpu = device!;
    const small = gpu.createBuffer({ size: 4 * 1000, usage: GPUBufferUsage.STORAGE });
    expect(() => new ExclusiveScan(gpu, small, small, 1000)).toThrow(RangeError);
    small.destroy();
  });
});
