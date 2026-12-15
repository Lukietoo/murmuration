import { describe, expect, it } from 'vitest';
import { Simulation } from '../../src/sim/simulation';
import { getDevice } from '../gpu/device';

const device = await getDevice();
// CI runs on a software rasterizer, where timings are meaningless.
const skip = !device || process.env.MURMURATION_CI === '1';

/** Throughput, not a pass/fail gate: average wall ms per step with one submit per step, like frames. */
async function msPerStep(gpu: GPUDevice, count: number, steps = 100): Promise<number> {
  const sim = new Simulation(gpu, count, { initialCount: count });
  const dt = 1 / 60;
  const run = async (from: number, n: number) => {
    for (let s = from; s < from + n; s++) {
      const t = s * dt;
      sim.setHawk([30 * Math.cos(t), 0, 30 * Math.sin(t)], [-30 * Math.sin(t), 0, 30 * Math.cos(t)], true);
      const encoder = gpu.createCommandEncoder();
      sim.step(encoder, dt, t);
      gpu.queue.submit([encoder.finish()]);
    }
    await gpu.queue.onSubmittedWorkDone();
  };
  // Let the seed flock settle into its working density before timing.
  await run(0, 120);
  const start = performance.now();
  await run(120, steps);
  const ms = (performance.now() - start) / steps;
  sim.destroy();
  return ms;
}

describe.skipIf(skip)('simulation throughput', () => {
  it.each([262_144, 1_048_576])('%i birds', async (count) => {
    const ms = await msPerStep(device!, count);
    console.log(`[perf] ${count} birds: ${ms.toFixed(2)} ms/step`);
    expect(ms).toBeGreaterThan(0);
  });
});
