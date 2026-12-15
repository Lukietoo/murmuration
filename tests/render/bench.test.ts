/**
 * Opt-in GPU timing of the render pass at the target resolution, via timestamp queries:
 *   MURMURATION_BENCH=1 npx vitest run tests/render/bench --silent=false
 * Needs its own device because the shared test device does not request 'timestamp-query'.
 */
import { it } from 'vitest';
import { create, globals } from 'webgpu';
import { Renderer } from '../../src/render/renderer';
import { FakeBirdSource, frameState, makeFlock, OffscreenTarget, orbitCamera } from './fixtures';

const enabled = process.env.MURMURATION_BENCH === '1' && process.env.MURMURATION_CI !== '1';
// Held at module scope so the Dawn instance outlives every device created from it.
const instance = enabled ? (Object.assign(globalThis, globals), create([])) : null;

it.skipIf(!instance)('render pass timings at 2560x1600', async () => {
  const adapter = await instance!.requestAdapter();
  if (!adapter?.features.has('timestamp-query')) return;
  const device = await adapter.requestDevice({
    requiredFeatures: ['timestamp-query'],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  const million = 1 << 20;
  const birds = new FakeBirdSource(device, makeFlock(million));
  const target = new OffscreenTarget(device, 2560, 1600);
  const renderer = new Renderer(device, target.context, target.format, birds);
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
  const resolved = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const camera = orbitCamera(0, 2560 / 1600);
  const cases = [
    ['1M birds', million, 0],
    ['sky only', 0, 0],
    ['1M birds x-ray', million, 1],
    ['262k birds', 262_144, 0],
  ] as const;
  for (const [label, count, xray] of cases) {
    const ms: number[] = [];
    for (let i = 0; i < 40; i++) {
      const enc = device.createCommandEncoder();
      renderer.render(enc, camera, frameState(count, { xray, time: i / 60 }), { querySet, beginIndex: 0, endIndex: 1 });
      enc.resolveQuerySet(querySet, 0, 2, resolved, 0);
      enc.copyBufferToBuffer(resolved, 0, readback, 0, 16);
      device.queue.submit([enc.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const [begin, end] = new BigUint64Array(readback.getMappedRange().slice(0));
      readback.unmap();
      // The first frames include pipeline warm-up and first-touch page faults.
      if (i >= 8) ms.push(Number(end - begin) / 1e6);
    }
    ms.sort((a, b) => a - b);
    console.log(`${label}: median ${ms[ms.length >> 1].toFixed(2)} ms, min ${ms[0].toFixed(2)} ms`);
  }
  renderer.destroy();
  target.destroy();
  birds.destroy();
  device.destroy();
});
