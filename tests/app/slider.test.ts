import { describe, expect, it } from 'vitest';
import { countStops, countToPosition, MIN_COUNT, nearestStop, positionToCount, stepStop } from '../../src/ui/slider';

const MILLION = 1 << 20;

describe('slider stops', () => {
  it('ends at the exact capacity instead of a nearby round number', () => {
    expect(countStops(MILLION)).toEqual([1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 25e4, 5e5, MILLION]);
    expect(countStops(1 << 18)).toEqual([1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 1 << 18]);
  });

  it('keeps round stops that are well below the capacity', () => {
    expect(countStops(1 << 19)).toEqual([1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 25e4, 1 << 19]);
  });
});

describe('log mapping', () => {
  it('maps the ends of the track to the ends of the range', () => {
    expect(countToPosition(MIN_COUNT, MILLION)).toBe(0);
    expect(countToPosition(MILLION, MILLION)).toBe(1);
    expect(positionToCount(0, MILLION)).toBeCloseTo(MIN_COUNT);
    expect(positionToCount(1, MILLION)).toBeCloseTo(MILLION);
  });

  it('is logarithmic: equal ratios take equal distances', () => {
    const a = countToPosition(2_000, MILLION) - countToPosition(1_000, MILLION);
    const b = countToPosition(200_000, MILLION) - countToPosition(100_000, MILLION);
    expect(a).toBeCloseTo(b, 10);
  });

  it('round-trips and clamps', () => {
    for (const n of [1_000, 5_000, 262_144, 999_999]) {
      expect(positionToCount(countToPosition(n, MILLION), MILLION)).toBeCloseTo(n, 6);
    }
    expect(countToPosition(10, MILLION)).toBe(0);
    expect(countToPosition(1e9, MILLION)).toBe(1);
    expect(positionToCount(-1, MILLION)).toBeCloseTo(MIN_COUNT);
  });
});

describe('snapping', () => {
  const stops = countStops(MILLION);

  it('snaps to the nearest stop on the log scale', () => {
    expect(nearestStop(1_300, stops)).toBe(1_000);
    expect(nearestStop(1_500, stops)).toBe(2_000); // geometric midpoint of 1k..2k is ~1,414
    expect(nearestStop(262_144, stops)).toBe(250_000);
    expect(nearestStop(800_000, stops)).toBe(MILLION);
    expect(nearestStop(1, stops)).toBe(1_000);
  });

  it('steps between stops, also from counts that sit between them', () => {
    expect(stepStop(250_000, stops, 1)).toBe(500_000);
    expect(stepStop(250_000, stops, -1)).toBe(100_000);
    expect(stepStop(262_144, stops, 1)).toBe(500_000);
    expect(stepStop(262_144, stops, -1)).toBe(250_000);
    expect(stepStop(1_000, stops, 3)).toBe(10_000);
  });

  it('stops at the ends', () => {
    expect(stepStop(MILLION, stops, 1)).toBe(MILLION);
    expect(stepStop(1_000, stops, -1)).toBe(1_000);
    expect(stepStop(500_000, stops, 5)).toBe(MILLION);
    expect(stepStop(2_000, stops, -3)).toBe(1_000);
  });
});
