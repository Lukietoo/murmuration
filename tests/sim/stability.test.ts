import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../../src/math';
import { flockStats } from '../../src/sim/reference';
import { SIM_TUNING, Simulation } from '../../src/sim/simulation';
import { getDevice, readBuffer } from '../gpu/device';

const device = await getDevice();
// CI runs on a software Vulkan device: same checks on a smaller, shorter run.
const ci = process.env.MURMURATION_CI === '1';
const dt = 1 / 60;

function run(gpu: GPUDevice, sim: Simulation, from: number, steps: number, hawk: (t: number) => [Vec3, Vec3]): void {
  for (let s = from; s < from + steps; s++) {
    const t = s * dt;
    sim.setHawk(...hawk(t), true);
    const encoder = gpu.createCommandEncoder();
    sim.step(encoder, dt, t);
    gpu.queue.submit([encoder.finish()]);
  }
}

async function readState(gpu: GPUDevice, sim: Simulation): Promise<{ pos: Float32Array; vel: Float32Array }> {
  const bytes = sim.count * 16;
  return {
    pos: new Float32Array(await readBuffer(gpu, sim.posBuffer, bytes)),
    vel: new Float32Array(await readBuffer(gpu, sim.velBuffer, bytes)),
  };
}

// A hawk circling through the flock, so the run covers flash expansion as well as calm flight.
const circling = (t: number): [Vec3, Vec3] => [
  [30 * Math.cos(0.7 * t), 4 * Math.sin(0.3 * t), 30 * Math.sin(0.7 * t)],
  [-21 * Math.sin(0.7 * t), 1.2 * Math.cos(0.3 * t), 21 * Math.cos(0.7 * t)],
];

describe.skipIf(!device)('long-run stability', () => {
  it(`stays finite, within speed bounds and around the roost`, async () => {
    const gpu = device!;
    const n = ci ? 65_536 : 262_144;
    const steps = ci ? 200 : 600;
    const checkEvery = ci ? 100 : 200;
    const sim = new Simulation(gpu, n, { initialCount: n });
    gpu.pushErrorScope('validation');
    for (let s = 0; s < steps; s += checkEvery) {
      run(gpu, sim, s, checkEvery, circling);
      const { pos, vel } = await readState(gpu, sim);
      const stats = flockStats(sim.params, pos, vel, n);
      expect(stats.finite).toBe(true);
      expect(stats.minSpeed).toBeGreaterThanOrEqual(SIM_TUNING.minSpeed * (1 - 1e-4));
      expect(stats.maxSpeed).toBeLessThanOrEqual(SIM_TUNING.maxSpeed * (1 + 1e-4));
      expect(stats.withinRoost).toBeGreaterThan(0.85);
      // The persistent ids survive the per-step sort.
      const ids = new Uint8Array(n);
      for (let i = 0; i < n; i++) ids[vel[i * 4 + 3]] = 1;
      expect(ids.every((seen) => seen === 1)).toBe(true);
    }
    expect(await gpu.popErrorScope()).toBeNull();
    sim.destroy();
  }, 120_000);

  it('birds inside the fear radius fly away from the hawk', async () => {
    const gpu = device!;
    const n = 65_536;
    const far = (): [Vec3, Vec3] => [[0, 400, 0], [0, 0, 0]];
    // Two identical flocks; one gets a slow hawk dropped onto a bird, the other is the control.
    // Comparing the same birds removes the flock's own motion (and the bias of measuring whoever
    // happens to be inside the radius at the end: fleeing birds leave it).
    const [attacked, control] = [0, 1].map(() => new Simulation(gpu, n, { initialCount: n }));
    for (const sim of [attacked, control]) run(gpu, sim, 0, 120, far);
    const start = await readState(gpu, attacked);
    const middle = (n / 2) * 4;
    const hawk: Vec3 = [start.pos[middle], start.pos[middle + 1], start.pos[middle + 2]];
    const fleeing = new Set<number>();
    for (let i = 0; i < n; i++) {
      const r = Math.hypot(...[0, 1, 2].map((a) => start.pos[i * 4 + a] - hawk[a]));
      if (r < attacked.params.fearRadius) fleeing.add(start.vel[i * 4 + 3]);
    }
    run(gpu, attacked, 120, 20, () => [hawk, [1, 0, 0]]);
    run(gpu, control, 120, 20, far);

    const meanOutwardSpeed = async (sim: Simulation) => {
      const { pos, vel } = await readState(gpu, sim);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        if (!fleeing.has(vel[i * 4 + 3])) continue;
        const d = [0, 1, 2].map((a) => pos[i * 4 + a] - hawk[a]);
        sum += (d[0] * vel[i * 4] + d[1] * vel[i * 4 + 1] + d[2] * vel[i * 4 + 2]) / Math.hypot(...d);
      }
      return sum / fleeing.size;
    };
    expect(fleeing.size).toBeGreaterThan(100);
    const gain = (await meanOutwardSpeed(attacked)) - (await meanOutwardSpeed(control));
    // A third of a second of escape adds a clear fraction of cruising speed away from the hawk.
    expect(gain).toBeGreaterThan(0.2 * SIM_TUNING.minSpeed);
    for (const sim of [attacked, control]) sim.destroy();
  }, 60_000);
});
