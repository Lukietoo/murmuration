/**
 * Renderer smoke test on a real GPU (skips cleanly without one): every pipeline builds and
 * validates, the sky is a gradient rather than a fill, and the flock darkens the sky where it
 * projects. Under MURMURATION_CI=1 (a software rasterizer) it renders small.
 */
import { describe, expect, it } from 'vitest';
import { Renderer } from '../../src/render/renderer';
import type { FrameState } from '../../src/types';
import { getDevice } from '../gpu/device';
import { FakeBirdSource, frameState, makeFlock, meanLuma, OffscreenTarget, orbitCamera, toPixel } from './fixtures';

const ci = process.env.MURMURATION_CI === '1';
const [width, height, count] = ci ? [320, 180, 20_000] : [960, 600, 100_000];
const device = await getDevice();

describe.skipIf(!device)('Renderer', () => {
  it('draws a dusk gradient, a dark flock, and the x-ray overlay without validation errors', async () => {
    const gpu = device!;
    const data = makeFlock(count);
    const birds = new FakeBirdSource(gpu, data);
    const target = new OffscreenTarget(gpu, width, height);
    const camera = orbitCamera(0, width / height);

    gpu.pushErrorScope('validation');
    const renderer = new Renderer(gpu, target.context, target.format, birds);
    renderer.resize(width, height);
    const draw = async (frame: Partial<FrameState>): Promise<Uint8Array> => {
      const encoder = gpu.createCommandEncoder();
      renderer.render(encoder, camera, frameState(count, frame));
      gpu.queue.submit([encoder.finish()]);
      return target.read();
    };
    const sky = await draw({ count: 0 });
    const flock = await draw({});
    // Mid-crossfade runs every pipeline: both bird styles, the hawk, and the probe overlay.
    await draw({ xray: 0.5, hawk: { pos: [-20, 4, 10], vel: [12, -2, -5], visible: true } });
    expect(await gpu.popErrorScope()).toBeNull();

    const zenith = meanLuma(sky, width, 0, 0, width, height * 0.05);
    const lowSky = meanLuma(sky, width, 0, height * 0.6, width, height * 0.65);
    expect(lowSky - zenith).toBeGreaterThan(0.1);

    // Around the probe bird, which sits in the dense part of the flock.
    const i = data.probeIndex * 4;
    const [x, y] = toPixel(camera, [data.pos[i], data.pos[i + 1], data.pos[i + 2]], width, height);
    const r = height * 0.04;
    const clear = meanLuma(sky, width, x - r, y - r, x + r, y + r);
    const covered = meanLuma(flock, width, x - r, y - r, x + r, y + r);
    expect(covered).toBeLessThan(clear * 0.97);

    renderer.destroy();
    target.destroy();
    birds.destroy();
  });
});
