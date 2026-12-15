/** Small order statistics for frame-time samples. Empty input gives NaN (serialized as null in JSON). */

function sorted(xs: readonly number[]): number[] {
  return [...xs].sort((a, b) => a - b);
}

/** Linear-interpolated percentile, p in [0, 100]. */
export function percentile(xs: readonly number[], p: number): number {
  if (xs.length === 0) return NaN;
  const s = sorted(xs);
  const rank = ((s.length - 1) * Math.min(100, Math.max(0, p))) / 100;
  const lo = Math.floor(rank);
  const hi = Math.min(lo + 1, s.length - 1);
  return s[lo] + (s[hi] - s[lo]) * (rank - lo);
}

export function median(xs: readonly number[]): number {
  return percentile(xs, 50);
}

/**
 * Mean after dropping the slowest `trim` fraction. Unlike the median it still notices a steady
 * 16.7/33.3 ms alternation (a GPU just over budget), but one GC hitch can't swing it.
 */
export function trimmedMean(xs: readonly number[], trim: number): number {
  if (xs.length === 0) return NaN;
  const s = sorted(xs);
  const keep = Math.max(1, Math.ceil(s.length * (1 - trim)));
  let sum = 0;
  for (let i = 0; i < keep; i++) sum += s[i];
  return sum / keep;
}
