import { describe, expect, it } from 'vitest';
import { Ema, FrameMeter } from '../../src/perf/gpuTimer';

describe('Ema', () => {
  it('starts at the first sample', () => {
    const ema = new Ema(0.5);
    expect(ema.value).toBeNull();
    ema.push(3, 1 / 60);
    expect(ema.value).toBe(3);
  });

  it('converges at the same wall-clock pace at 60 and 120 Hz', () => {
    const at = (hz: number) => {
      const ema = new Ema(0.5);
      ema.push(0, 1 / hz);
      for (let i = 0; i < hz; i++) ema.push(10, 1 / hz); // one second of 10s
      return ema.value!;
    };
    expect(at(60)).toBeCloseTo(at(120), 6);
    expect(at(60)).toBeCloseTo(10 * (1 - Math.exp(-2)), 6);
  });
});

describe('FrameMeter', () => {
  it('reports smoothed fps from frame intervals', () => {
    const meter = new FrameMeter();
    expect(meter.fps).toBeNull();
    for (let i = 0; i < 120; i++) meter.tick(1 / 60);
    expect(meter.fps).toBeCloseTo(60, 6);
    expect(meter.frameMs).toBeCloseTo(1000 / 60, 6);
  });

  it('ignores intervals that say nothing about rendering', () => {
    const meter = new FrameMeter();
    for (let i = 0; i < 60; i++) meter.tick(1 / 60);
    meter.tick(12); // a tab that sat hidden for 12 s
    meter.tick(0);
    expect(meter.fps).toBeCloseTo(60, 6);
  });
});
