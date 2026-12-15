import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../../src/math';
import { PROBE_MAX_NEIGHBORS, PROBE_SIZE, unpackProbeHeader } from '../../src/sim/layout';
import { RANDOM_PICK_STREAM, cellCoord, nearestBird, neighborSearch, pcg3d } from '../../src/sim/reference';
import { Simulation } from '../../src/sim/simulation';
import { getDevice, readBuffer } from '../gpu/device';

const device = await getDevice();

async function step(gpu: GPUDevice, sim: Simulation, time: number): Promise<void> {
  gpu.pushErrorScope('validation');
  const encoder = gpu.createCommandEncoder();
  sim.step(encoder, 1 / 60, time);
  gpu.queue.submit([encoder.finish()]);
  expect(await gpu.popErrorScope()).toBeNull();
}

async function readState(gpu: GPUDevice, sim: Simulation): Promise<{ pos: Float32Array; vel: Float32Array }> {
  const bytes = sim.count * 16;
  return {
    pos: new Float32Array(await readBuffer(gpu, sim.posBuffer, bytes)),
    vel: new Float32Array(await readBuffer(gpu, sim.velBuffer, bytes)),
  };
}

async function readProbe(gpu: GPUDevice, sim: Simulation) {
  const raw = await readBuffer(gpu, sim.probeBuffer, PROBE_SIZE);
  return { header: unpackProbeHeader(raw), cell: new Float32Array(raw, 32, 4), neighbors: new Float32Array(raw, 48, PROBE_MAX_NEIGHBORS * 4) };
}

/** The id a random pick chooses on the step that ran with `frame`. */
function randomPick(frame: number, count: number): number {
  return pcg3d(frame, count, RANDOM_PICK_STREAM)[0] % count;
}

describe.skipIf(!device)('X-ray probe', () => {
  it('replays the integrate search exactly, for random probes and both caps', async () => {
    const gpu = device!;
    const n = 50_000;
    const sim = new Simulation(gpu, n, { initialCount: n });
    const p = sim.params;
    for (let s = 0; s < 8; s++) {
      p.maxNeighbors = s % 2 ? PROBE_MAX_NEIGHBORS : 16;
      if (s > 0) sim.requestRandomProbe();
      await step(gpu, sim, s / 60);
      const used = { ...p, frame: p.frame - 1 };
      const { header, cell, neighbors } = await readProbe(gpu, sim);
      expect(header.valid).toBe(true);
      expect(header.id).toBe(randomPick(used.frame, n));

      const sortedPos = new Float32Array(await readBuffer(gpu, sim.internals.posSorted, n * 16));
      const sortedVel = new Float32Array(await readBuffer(gpu, sim.internals.velSorted, n * 16));
      const starts = new Uint32Array(await readBuffer(gpu, sim.internals.cellStart, p.cellCount * 4));
      const counts = new Uint32Array(await readBuffer(gpu, sim.internals.cellCounts, p.cellCount * 4));
      const state = await readState(gpu, sim);

      expect(sortedVel[header.index * 4 + 3]).toBe(header.id);
      expect(state.vel[header.index * 4 + 3]).toBe(header.id);
      expect(header.pos).toEqual(Array.from(sortedPos.subarray(header.index * 4, header.index * 4 + 3)));
      expect(cell[3]).toBe(Math.fround(p.cellSize));
      const own = cellCoord(p, ...header.pos);
      for (let a = 0; a < 3; a++) expect(cell[a]).toBeCloseTo(p.gridOrigin[a] + own[a] * p.cellSize, 4);

      const replay = neighborSearch(used, header.index, sortedPos, starts, counts);
      expect(header.used).toBeGreaterThan(0);
      expect(header.used).toBeLessThanOrEqual(p.maxNeighbors);
      expect(header.candidates).toBe(replay.candidates);
      expect(header.used).toBe(replay.used);
      for (let k = 0; k < header.used; k++) {
        const index = neighbors[k * 4 + 3];
        expect(index).toBe(replay.neighbors[k]);
        expect(Array.from(neighbors.subarray(k * 4, k * 4 + 3))).toEqual(Array.from(sortedPos.subarray(index * 4, index * 4 + 3)));
        const d = Math.hypot(...[0, 1, 2].map((a) => neighbors[k * 4 + a] - header.pos[a]));
        expect(d).toBeLessThan(p.perception);
        // The index addresses the post-step state buffers: same bird, one step later.
        expect(state.vel[index * 4 + 3]).toBe(sortedVel[index * 4 + 3]);
      }
    }
    sim.destroy();
  });

  it('keeps its bird across steps and picks the nearest on request, ties going to the smallest id', async () => {
    const gpu = device!;
    const n = 4000;
    const sim = new Simulation(gpu, n, { initialCount: n });
    await step(gpu, sim, 0);
    const first = (await readProbe(gpu, sim)).header.id;
    await step(gpu, sim, 1 / 60);
    expect((await readProbe(gpu, sim)).header.id).toBe(first);

    // Two birds exactly at the requested point: the smaller id must win.
    const target: Vec3 = [3.25, -1.5, 7.75];
    const state = await readState(gpu, sim);
    for (const id of [2871, 1312]) {
      const index = state.vel.findIndex((v, i) => i % 4 === 3 && v === id) >> 2;
      gpu.queue.writeBuffer(sim.posBuffer, index * 16, new Float32Array(target));
    }
    sim.requestProbe(target);
    await step(gpu, sim, 2 / 60);
    expect((await readProbe(gpu, sim)).header.id).toBe(1312);
    expect(sim.params.probeRepick).toBe(false);

    const before = await readState(gpu, sim);
    const point: Vec3 = [-12, 4, 20];
    sim.requestProbe(point);
    await step(gpu, sim, 3 / 60);
    expect((await readProbe(gpu, sim)).header.id).toBe(nearestBird(before.pos, before.vel, n, point));

    // The latest request wins.
    sim.requestProbe(point);
    sim.requestRandomProbe();
    await step(gpu, sim, 4 / 60);
    expect((await readProbe(gpu, sim)).header.id).toBe(randomPick(sim.params.frame - 1, n));
    sim.destroy();
  });

  it('re-picks a random live bird when setCount deactivates the probe bird', async () => {
    const gpu = device!;
    const n = 8000;
    const sim = new Simulation(gpu, n, { initialCount: n });
    await step(gpu, sim, 0);
    const state = await readState(gpu, sim);
    const high = state.vel.findIndex((v, i) => i % 4 === 3 && v === n - 1) >> 2;
    sim.requestProbe([state.pos[high * 4], state.pos[high * 4 + 1], state.pos[high * 4 + 2]]);
    await step(gpu, sim, 1 / 60);
    expect((await readProbe(gpu, sim)).header.id).toBe(n - 1);

    sim.setCount(1000);
    await step(gpu, sim, 2 / 60);
    const { header } = await readProbe(gpu, sim);
    expect(header.valid).toBe(true);
    expect(header.id).toBe(randomPick(sim.params.frame - 1, 1000));
    sim.destroy();
  });
});
