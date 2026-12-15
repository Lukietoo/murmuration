/**
 * Opt-in visual gallery: renders the reference views to PNG for eyeballing the look.
 *   MURMURATION_GALLERY=/some/dir npx vitest run tests/render/gallery
 * Never runs in CI or by default (it is slow and writes files).
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterAll, describe, it } from 'vitest';
import { Camera } from '../../src/camera';
import { Renderer } from '../../src/render/renderer';
import type { FrameState } from '../../src/types';
import { getDevice } from '../gpu/device';
import {
  aimCamera,
  crop,
  encodePng,
  FakeBirdSource,
  frameState,
  makeFlock,
  OffscreenTarget,
  orbitCamera,
} from './fixtures';

const outDir = process.env.MURMURATION_GALLERY;
const device = outDir && process.env.MURMURATION_CI !== '1' ? await getDevice() : null;

describe.skipIf(!device)('render gallery', () => {
  const gpu = device!;
  const dir = outDir!;
  const flocks = new Map<number, FakeBirdSource>();
  const flock = (count: number) => {
    let f = flocks.get(count);
    if (!f) flocks.set(count, (f = new FakeBirdSource(gpu, makeFlock(count))));
    return f;
  };
  afterAll(() => flocks.forEach((f) => f.destroy()));

  async function shoot(
    name: string,
    width: number,
    height: number,
    count: number,
    camera: Camera,
    frame: Partial<FrameState>,
    crops: [number, number, number, number][] = [],
  ): Promise<void> {
    const target = new OffscreenTarget(gpu, width, height);
    const renderer = new Renderer(gpu, target.context, target.format, flock(count));
    renderer.resize(width, height);
    const enc = gpu.createCommandEncoder();
    renderer.render(enc, camera, frameState(count, frame));
    gpu.queue.submit([enc.finish()]);
    const px = await target.read();
    writeFileSync(join(dir, `${name}.png`), encodePng(width, height, px));
    crops.forEach(([x, y, w, h], i) => writeFileSync(join(dir, `${name}-crop${i}.png`), encodePng(w, h, crop(px, width, x, y, w, h))));
    renderer.destroy();
    target.destroy();
  }

  const hawk = { pos: [-34, 2, 22] as [number, number, number], vel: [14, -3, -6] as [number, number, number], visible: true };

  it('renders the reference views', async () => {
    mkdirSync(dir, { recursive: true });
    const wide = 2560 / 1600;
    await shoot('normal', 2560, 1600, 200_000, orbitCamera(0, wide), { time: 0, hawk }, [
      [1000, 500, 640, 400],
      [0, 1300, 900, 300],
    ]);
    await shoot('xray', 1600, 1000, 200_000, orbitCamera(0, 1.6), { time: 0, xray: 1, hawk });
    await shoot('crossfade', 1600, 1000, 200_000, orbitCamera(0, 1.6), { time: 0, xray: 0.5, hawk });
    await shoot('orbit-away-from-sun', 1600, 1000, 200_000, orbitCamera(85, 1.6), { time: 85 });
    await shoot('million', 1600, 1000, 1 << 20, orbitCamera(20, 1.6), { time: 20 });
    await shoot('small-1080p', 1920, 1080, 1 << 20, orbitCamera(0, 1920 / 1080), { time: 0 }, [[700, 300, 480, 300]]);

    const close = new Camera();
    close.setAspect(1.6);
    aimCamera(close, [-52, 8, 52], [-30, 4, 20]);
    await shoot('hawk-closeup', 1600, 1000, 200_000, close, { time: 3.2, hawk });
  });
});
