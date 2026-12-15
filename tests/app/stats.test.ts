import { describe, expect, it } from 'vitest';
import { median, percentile, trimmedMean } from '../../src/modes/stats';

describe('frame statistics', () => {
  it('takes medians of odd and even samples without reordering the input', () => {
    const xs = [5, 1, 3];
    expect(median(xs)).toBe(3);
    expect(xs).toEqual([5, 1, 3]);
    expect(median([4, 1, 3, 2])).toBe(2.5);
  });

  it('interpolates percentiles', () => {
    const xs = Array.from({ length: 101 }, (_, i) => i);
    expect(percentile(xs, 95)).toBe(95);
    expect(percentile([10, 20], 95)).toBeCloseTo(19.5);
    expect(percentile([7], 95)).toBe(7);
    expect(percentile(xs, 150)).toBe(100);
  });

  it('drops only the slowest frames from the trimmed mean', () => {
    const frames = [...Array<number>(18).fill(16.7), 120, 200];
    expect(trimmedMean(frames, 0.1)).toBeCloseTo(16.7);
    expect(trimmedMean([1, 2, 3, 4], 0)).toBe(2.5);
  });

  it('gives NaN for no samples', () => {
    expect(median([])).toBeNaN();
    expect(percentile([], 95)).toBeNaN();
    expect(trimmedMean([], 0.1)).toBeNaN();
  });
});
