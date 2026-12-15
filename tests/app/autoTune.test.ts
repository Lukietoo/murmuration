import { describe, expect, it } from 'vitest';
import { AutoTune } from '../../src/modes/autoTune';

const MILLION = 1 << 20;

/**
 * Frame interval on a display refreshing at `hz` when each bird costs `nsPerBird` of GPU time:
 * the GPU's frame time rounded up to whole vsync intervals, like requestAnimationFrame delivers.
 */
function display(hz: number, nsPerBird: number) {
  const vsync = 1 / hz;
  return (count: number) => Math.max(1, Math.ceil((count * nsPerBird * 1e-9) / vsync - 1e-9)) * vsync;
}

/** Feed frames until the tuner settles; returns the final count and the simulated seconds it took. */
function run(tuner: AutoTune, frameS: (count: number, frame: number) => number) {
  let t = 0;
  for (let frame = 0; !tuner.done && t < 30; frame++) {
    const dt = frameS(tuner.count, frame);
    tuner.sample(dt);
    t += dt;
  }
  return { count: tuner.count, seconds: t, done: tuner.done };
}

describe('AutoTune', () => {
  it('starts at 262,144, or at the capacity when that is smaller', () => {
    expect(new AutoTune({ capacity: MILLION }).count).toBe(262_144);
    expect(new AutoTune({ capacity: 1 << 18 }).count).toBe(1 << 18);
    expect(new AutoTune({ capacity: 1 << 17 }).count).toBe(1 << 17);
  });

  it('climbs to the full capacity on a fast GPU', () => {
    const result = run(new AutoTune({ capacity: MILLION }), display(60, 8)); // 1M birds ≈ 8.4 ms
    expect(result).toMatchObject({ count: MILLION, done: true });
  });

  it('treats a 120 Hz display as headroom, not as a target', () => {
    // 1M birds take ~12.6 ms: under 120 Hz that's every other vsync (60 fps), which is still fine.
    expect(run(new AutoTune({ capacity: MILLION }), display(120, 12)).count).toBe(MILLION);
  });

  it('stops at the largest count that holds about 55+ fps', () => {
    // 262k ≈ 15.7 ms (60 fps), 524k ≈ 31 ms (30 fps).
    expect(run(new AutoTune({ capacity: MILLION }), display(60, 60)).count).toBe(262_144);
  });

  it('halves until frames keep up on a slow GPU', () => {
    // 262k ≈ 26 ms, 131k ≈ 13 ms.
    expect(run(new AutoTune({ capacity: MILLION }), display(60, 100)).count).toBe(131_072);
    // 262k ≈ 52 ms, 131k ≈ 26 ms, 65k ≈ 13 ms.
    expect(run(new AutoTune({ capacity: MILLION }), display(60, 200)).count).toBe(65_536);
  });

  it('never goes below the minimum count', () => {
    // 16k birds still take 33 ms; given time, it bottoms out rather than going lower.
    expect(run(new AutoTune({ capacity: MILLION, budgetS: 30 }), display(60, 2_000)).count).toBe(16_384);
  });

  it('recognizes a display that caps the frame rate (30 Hz low-power mode)', () => {
    // The GPU could draw a million birds in 8 ms, but rAF only ever fires at 30 Hz.
    const result = run(new AutoTune({ capacity: MILLION }), display(30, 8));
    expect(result.count).toBe(MILLION);
  });

  it('still finds the GPU limit behind a capped display', () => {
    // 30 Hz cap; 524k birds take ~42 ms, so they drop to 15 fps.
    expect(run(new AutoTune({ capacity: MILLION }), display(30, 80)).count).toBe(262_144);
  });

  it('is not swayed by an occasional hitch', () => {
    const fast = display(60, 8);
    const hitchy = (count: number, frame: number) => (frame % 30 === 29 ? 0.12 : fast(count));
    expect(run(new AutoTune({ capacity: MILLION }), hitchy).count).toBe(MILLION);
  });

  it('notices a steady 60/30 fps alternation that a median would miss', () => {
    const vsync = 1 / 60;
    const alternating = (count: number, frame: number) => (count > 262_144 && frame % 2 === 0 ? 2 * vsync : vsync);
    expect(run(new AutoTune({ capacity: MILLION }), alternating).count).toBe(262_144);
  });

  it('decides within its time budget', () => {
    for (const nsPerBird of [8, 60, 100, 200, 2_000]) {
      const { seconds, done } = run(new AutoTune({ capacity: MILLION }), display(60, nsPerBird));
      expect(done).toBe(true);
      expect(seconds).toBeLessThan(6.5);
    }
    expect(run(new AutoTune({ capacity: MILLION }), display(30, 8)).seconds).toBeLessThan(6.5);
  });

  it('never exceeds the capacity', () => {
    expect(run(new AutoTune({ capacity: 1 << 18 }), display(120, 1)).count).toBe(1 << 18);
  });

  it('hands control to the user immediately', () => {
    const tuner = new AutoTune({ capacity: MILLION });
    tuner.stop();
    expect(tuner.done).toBe(true);
    expect(tuner.sample(1 / 60)).toBeNull();
    expect(tuner.count).toBe(262_144);
  });

  it('only reports a count when it changes', () => {
    const tuner = new AutoTune({ capacity: MILLION });
    const changes: number[] = [];
    const frame = display(60, 8);
    while (!tuner.done) {
      const next = tuner.sample(frame(tuner.count));
      if (next !== null) changes.push(next);
    }
    expect(changes).toEqual([524_288, MILLION]);
  });

  it('throws away a measurement interrupted by a pause', () => {
    const tuner = new AutoTune({ capacity: MILLION, firstSettleS: 0, measureS: 1 });
    for (let i = 0; i < 7; i++) tuner.sample(1 / 15); // half a window of slow frames, then a pause
    tuner.resettle();
    expect(run(tuner, display(60, 8)).count).toBe(MILLION);
  });

  it('ignores intervals that cannot be frames', () => {
    const tuner = new AutoTune({ capacity: MILLION });
    expect(tuner.sample(0)).toBeNull();
    expect(tuner.sample(-1)).toBeNull();
    expect(tuner.sample(Number.NaN)).toBeNull();
    expect(tuner.sample(5)).toBeNull();
    expect(run(tuner, display(60, 8)).count).toBe(MILLION);
  });
});
