import { describe, expect, it } from 'vitest';
import { ROOST_RADIUS } from '../../src/config';
import { integrateReference, random3 } from '../../src/sim/reference';
import { Simulation } from '../../src/sim/simulation';
import commonWgsl from '../../src/sim/shaders/common.wgsl?raw';
import sharedWgsl from '../../src/sim/shaders/shared.wgsl?raw';
import { compileMessages, getDevice, readBuffer } from '../gpu/device';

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

describe.skipIf(!device)('integrate', () => {
  it('hashes exactly like the CPU reference', async () => {
    const gpu = device!;
    const code = `${sharedWgsl}\n${commonWgsl}
@group(0) @binding(12) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u) {
  out[gid.x] = vec4f(random3(gid.x * 7919u, gid.x ^ 0xabcdu, 0x4e4f4953u), 0.0);
}`;
    expect(await compileMessages(gpu, code)).toEqual([]);
    const n = 256;
    const out = gpu.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const pipeline = gpu.createComputePipeline({ layout: 'auto', compute: { module: gpu.createShaderModule({ code }), entryPoint: 'main' } });
    const encoder = gpu.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, gpu.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 12, resource: { buffer: out } }] }));
    pass.dispatchWorkgroups(n / 64);
    pass.end();
    gpu.queue.submit([encoder.finish()]);
    const got = new Float32Array(await readBuffer(gpu, out));
    for (let i = 0; i < n; i++) {
      const want = random3((i * 7919) >>> 0, (i ^ 0xabcd) >>> 0, 0x4e4f4953);
      expect([got[i * 4], got[i * 4 + 1], got[i * 4 + 2]]).toEqual(want);
    }
    out.destroy();
  });

  it('matches the brute-force CPU reference when the caps cannot bind', async () => {
    const gpu = device!;
    const n = 3000;
    const sim = new Simulation(gpu, n, { initialCount: n });
    const p = sim.params;
    // Caps above any real neighbor count make the result independent of visiting order.
    p.maxNeighbors = 1 << 30;
    p.maxCandidates = 1 << 30;
    const rand = random(11);

    // Sparse enough that most birds have a few dozen neighbors and the force clamp rarely binds;
    // wide enough that some birds sit outside the roost; the hawk sits among them.
    const pos = new Float32Array(n * 4);
    const vel = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      let x: number, y: number, z: number;
      do {
        x = 2 * rand() - 1;
        y = 2 * rand() - 1;
        z = 2 * rand() - 1;
      } while (x * x + y * y + z * z > 1);
      const r = 1.25 * ROOST_RADIUS;
      pos.set([x * r, y * r * 0.6, z * r, rand()], i * 4);
      const speed = p.minSpeed + (p.maxSpeed - p.minSpeed) * rand();
      const heading = [1 + 0.6 * (rand() - 0.5), 0.6 * (rand() - 0.5), 0.6 * (rand() - 0.5)];
      const len = Math.hypot(...heading);
      vel.set([(heading[0] * speed) / len, (heading[1] * speed) / len, (heading[2] * speed) / len, n - 1 - i], i * 4);
    }
    // A coincident pair exercises the separation clamp.
    pos.set(pos.subarray(0, 3), 4);
    gpu.queue.writeBuffer(sim.posBuffer, 0, pos);
    gpu.queue.writeBuffer(sim.velBuffer, 0, vel);
    sim.setHawk([10, 0, -5], [-25, 5, 10], true);

    gpu.pushErrorScope('validation');
    const encoder = gpu.createCommandEncoder();
    sim.step(encoder, 1 / 60, 3.5);
    gpu.queue.submit([encoder.finish()]);
    expect(await gpu.popErrorScope()).toBeNull();
    const gotPos = new Float32Array(await readBuffer(gpu, sim.posBuffer, n * 16));
    const gotVel = new Float32Array(await readBuffer(gpu, sim.velBuffer, n * 16));

    const want = integrateReference({ ...p, frame: p.frame - 1 }, pos, vel, n);
    const byId = new Int32Array(n);
    for (let i = 0; i < n; i++) byId[gotVel[i * 4 + 3]] = i;

    let maxVelError = 0;
    let maxPosError = 0;
    let feared = 0;
    let outside = 0;
    for (let i = 0; i < n; i++) {
      const g = byId[vel[i * 4 + 3]];
      for (let a = 0; a < 3; a++) {
        maxVelError = Math.max(maxVelError, Math.abs(gotVel[g * 4 + a] - want.vel[i * 4 + a]));
        maxPosError = Math.max(maxPosError, Math.abs(gotPos[g * 4 + a] - want.pos[i * 4 + a]));
      }
      expect(gotPos[g * 4 + 3]).toBe(pos[i * 4 + 3]);
      const hawk = Math.hypot(pos[i * 4] - 10, pos[i * 4 + 1], pos[i * 4 + 2] + 5);
      if (hawk < p.fearRadius) feared++;
      const r = Math.hypot(pos[i * 4] - p.roostCenter[0], pos[i * 4 + 1] - p.roostCenter[1], pos[i * 4 + 2] - p.roostCenter[2]);
      if (r > p.roostRadius) outside++;
    }
    expect(feared).toBeGreaterThan(10);
    expect(outside).toBeGreaterThan(100);
    // f32 on the GPU vs f64 on the CPU over a few dozen neighbor terms.
    expect(maxVelError).toBeLessThan(1e-4 * p.maxSpeed);
    expect(maxPosError).toBeLessThan(1e-5);
    sim.destroy();
  });
});
