import { describe, expect, it } from 'vitest';
import { SEPARATION_FRACTION, perceptionRadius } from '../../src/config';
import { cellCoord, cellIndex, countCells, exclusiveScan } from '../../src/sim/reference';
import { Simulation } from '../../src/sim/simulation';
import { getDevice, readBuffer } from '../gpu/device';

const device = await getDevice();

function random(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

async function stepOnce(gpu: GPUDevice, sim: Simulation, time = 0): Promise<void> {
  gpu.pushErrorScope('validation');
  const encoder = gpu.createCommandEncoder();
  sim.step(encoder, 1 / 60, time);
  gpu.queue.submit([encoder.finish()]);
  expect(await gpu.popErrorScope()).toBeNull();
}

async function readVec4(gpu: GPUDevice, buffer: GPUBuffer, count: number): Promise<Float32Array> {
  return new Float32Array(await readBuffer(gpu, buffer, count * 16));
}

/** id -> index, failing if the ids in [0, count) are not a permutation of [0, count). */
function idIndex(vel: Float32Array, count: number): Int32Array {
  const index = new Int32Array(count).fill(-1);
  for (let i = 0; i < count; i++) {
    const id = vel[i * 4 + 3];
    expect(Number.isInteger(id) && id >= 0 && id < count, `entry ${i} has id ${id}`).toBe(true);
    expect(index[id], `id ${id} appears twice`).toBe(-1);
    index[id] = i;
  }
  return index;
}

describe.skipIf(!device)('counting sort (countBirds + scan + scatterBirds)', () => {
  it('produces a permutation sorted by cell with consistent cell tables', async () => {
    const gpu = device!;
    const n = 20_000;
    const sim = new Simulation(gpu, n, { initialCount: n });
    const p = sim.params;
    const rand = random(7);

    // Birds near cell centers (unambiguous cells), a few far outside the grid (clamped into edge
    // cells), and ids shuffled so that index != id.
    const ids = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [ids[i], ids[j]] = [ids[j], ids[i]];
    }
    const pos = new Float32Array(n * 4);
    const vel = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < 3; a++) {
        const cell = Math.floor(rand() * Math.min(p.gridDim, 6)) + Math.floor(p.gridDim / 2) - 3;
        pos[i * 4 + a] = p.gridOrigin[a] + (cell + 0.5 + 0.9 * (rand() - 0.5)) * p.cellSize;
        vel[i * 4 + a] = 10 * (rand() - 0.5);
      }
      if (i % 997 === 0) pos[i * 4] = i % 2 ? 500 : -500;
      pos[i * 4 + 3] = rand();
      vel[i * 4 + 3] = ids[i];
    }
    gpu.queue.writeBuffer(sim.posBuffer, 0, pos);
    gpu.queue.writeBuffer(sim.velBuffer, 0, vel);
    await stepOnce(gpu, sim);

    const sortedPos = await readVec4(gpu, sim.internals.posSorted, n);
    const sortedVel = await readVec4(gpu, sim.internals.velSorted, n);
    const counts = new Uint32Array(await readBuffer(gpu, sim.internals.cellCounts, p.cellCount * 4));
    const starts = new Uint32Array(await readBuffer(gpu, sim.internals.cellStart, p.cellCount * 4));

    const wantCounts = countCells(p, pos, n);
    expect(Array.from(counts)).toEqual(Array.from(wantCounts));
    expect(Array.from(starts)).toEqual(Array.from(exclusiveScan(wantCounts)));

    const inputIndex = idIndex(vel, n);
    idIndex(sortedVel, n);
    let previousCell = -1;
    for (let k = 0; k < n; k++) {
      const src = inputIndex[sortedVel[k * 4 + 3]];
      for (let c = 0; c < 4; c++) {
        expect(sortedPos[k * 4 + c]).toBe(pos[src * 4 + c]);
        expect(sortedVel[k * 4 + c]).toBe(vel[src * 4 + c]);
      }
      const cell = cellIndex(p, cellCoord(p, sortedPos[k * 4], sortedPos[k * 4 + 1], sortedPos[k * 4 + 2]));
      expect(cell).toBeGreaterThanOrEqual(previousCell);
      expect(k >= starts[cell] && k < starts[cell] + counts[cell], `entry ${k} outside its cell's range`).toBe(true);
      previousCell = cell;
    }
    sim.destroy();
  });

  it('compacts to ids [0, count) when the flock shrinks', async () => {
    const gpu = device!;
    const sim = new Simulation(gpu, 30_000, { initialCount: 30_000 });
    await stepOnce(gpu, sim);
    const before = await readVec4(gpu, sim.posBuffer, 30_000);
    const beforeVel = await readVec4(gpu, sim.velBuffer, 30_000);

    sim.setCount(12_345);
    await stepOnce(gpu, sim, 1 / 60);
    const sortedPos = await readVec4(gpu, sim.internals.posSorted, 12_345);
    const sortedVel = await readVec4(gpu, sim.internals.velSorted, 12_345);
    idIndex(sortedVel, 12_345);
    const previous = idIndex(beforeVel, 30_000);
    for (let k = 0; k < 12_345; k++) {
      const src = previous[sortedVel[k * 4 + 3]];
      expect(sortedPos[k * 4]).toBe(before[src * 4]);
    }
    sim.destroy();
  });

  it('spawns newly activated birds as jittered copies of live birds', async () => {
    const gpu = device!;
    const sim = new Simulation(gpu, 40_000, { initialCount: 10_000 });
    await stepOnce(gpu, sim);
    const livePos = await readVec4(gpu, sim.posBuffer, 10_000);
    const liveVel = await readVec4(gpu, sim.velBuffer, 10_000);

    sim.setCount(40_000);
    await stepOnce(gpu, sim, 1 / 60);
    const sortedPos = await readVec4(gpu, sim.internals.posSorted, 40_000);
    const sortedVel = await readVec4(gpu, sim.internals.velSorted, 40_000);
    const index = idIndex(sortedVel, 40_000);

    const radius = SEPARATION_FRACTION * perceptionRadius(10_000);
    for (let id = 10_000; id < 40_000; id++) {
      const k = index[id];
      const src = (id - 10_000) % 10_000;
      const d = Math.hypot(
        sortedPos[k * 4] - livePos[src * 4],
        sortedPos[k * 4 + 1] - livePos[src * 4 + 1],
        sortedPos[k * 4 + 2] - livePos[src * 4 + 2],
      );
      expect(d).toBeLessThanOrEqual(radius * 1.0001);
      expect(sortedVel[k * 4]).toBe(liveVel[src * 4]);
      expect(sortedPos[k * 4 + 3]).toBeGreaterThanOrEqual(0);
      expect(sortedPos[k * 4 + 3]).toBeLessThan(1);
    }
    sim.destroy();
  });
});
