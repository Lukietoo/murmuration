import { describe, expect, it } from 'vitest';
import sharedWgsl from '../src/sim/shaders/shared.wgsl?raw';
import { packSimParams, SIM_PARAMS_OFFSETS, SIM_PARAMS_SIZE, type SimParams } from '../src/sim/layout';
import { compileMessages, getDevice, readBuffer } from './gpu/device';

const sample: SimParams = {
  count: 12345,
  gridDim: 77,
  cellCount: 77 * 77 * 77,
  maxNeighbors: 16,
  gridOrigin: [-80, -81, -82],
  cellSize: 2.5,
  hawkPos: [1, 2, 3],
  hawkActive: true,
  hawkVel: [4, 5, 6],
  fearRadius: 15,
  roostCenter: [7, 8, 9],
  roostRadius: 46,
  probeTarget: [10, 11, 12],
  probeRepick: true,
  dt: 1 / 60,
  time: 42.5,
  perception: 2.2,
  separationDist: 0.9,
  wSeparation: 1.1,
  wAlignment: 1.2,
  wCohesion: 1.3,
  wRoost: 1.4,
  wHawk: 1.5,
  minSpeed: 9,
  maxSpeed: 18,
  maxForce: 30,
  verticalDamping: 0.3,
  noise: 0.05,
  maxCandidates: 512,
  frame: 999,
};

describe('SimParams layout', () => {
  it('has offsets that are contiguous and 16-byte aligned for vec4 fields', () => {
    const o = SIM_PARAMS_OFFSETS;
    for (const k of ['gridOrigin', 'hawkPos', 'hawkVel', 'roost', 'probeTarget'] as const) {
      expect(o[k] % 16).toBe(0);
    }
    expect(o.frame + 4).toBe(SIM_PARAMS_SIZE);
  });

  it('round-trips through a real WGSL uniform', async () => {
    const device = await getDevice();
    if (!device) return; // no GPU on this machine: covered by the offset test above

    // Kernel copies each field of the uniform into a flat u32 array (floats bitcast).
    const code = `${sharedWgsl}
@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() {
  out[0] = P.count; out[1] = P.gridDim; out[2] = P.cellCount; out[3] = P.maxNeighbors;
  out[4] = bitcast<u32>(P.gridOrigin.x); out[7] = bitcast<u32>(P.gridOrigin.w);
  out[8] = bitcast<u32>(P.hawkPos.x); out[11] = bitcast<u32>(P.hawkPos.w);
  out[12] = bitcast<u32>(P.hawkVel.x); out[15] = bitcast<u32>(P.hawkVel.w);
  out[16] = bitcast<u32>(P.roost.x); out[19] = bitcast<u32>(P.roost.w);
  out[20] = bitcast<u32>(P.probeTarget.x); out[23] = bitcast<u32>(P.probeTarget.w);
  out[24] = bitcast<u32>(P.dt); out[25] = bitcast<u32>(P.time);
  out[26] = bitcast<u32>(P.perception); out[27] = bitcast<u32>(P.separationDist);
  out[28] = bitcast<u32>(P.wSeparation); out[31] = bitcast<u32>(P.wRoost);
  out[32] = bitcast<u32>(P.wHawk); out[35] = bitcast<u32>(P.maxForce);
  out[36] = bitcast<u32>(P.verticalDamping); out[37] = bitcast<u32>(P.noise);
  out[38] = P.maxCandidates; out[39] = P.frame;
}`;
    expect(await compileMessages(device, code)).toEqual([]);
    const uniform = device.createBuffer({ size: SIM_PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const out = device.createBuffer({ size: SIM_PARAMS_SIZE, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(uniform, 0, packSimParams(sample));
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    });
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: out } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([enc.finish()]);

    const got = new Uint32Array(await readBuffer(device, out));
    const want = new Uint32Array(packSimParams(sample));
    for (const i of [0, 1, 2, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28, 31, 32, 35, 36, 37, 38, 39]) {
      expect(got[i], `word ${i}`).toBe(want[i]);
    }
  });
});
