/**
 * Log-scale bird-count slider math. Position p in [0, 1] maps to counts between MIN_COUNT and the
 * device's capacity; user input snaps to round "stops" so the readout is always a friendly number.
 */

const NICE_STOPS = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 250_000, 500_000, 1_000_000];

export const MIN_COUNT = NICE_STOPS[0];

/** Round stops below the capacity, topped by the exact capacity (1,048,576 rather than "1M"). */
export function countStops(capacity: number): number[] {
  // A round stop within 10% of the capacity would sit on top of it, so the capacity replaces it.
  return [...NICE_STOPS.filter((s) => s < capacity * 0.9), capacity];
}

export function countToPosition(count: number, capacity: number): number {
  const lo = Math.log(MIN_COUNT);
  const hi = Math.log(capacity);
  return clamp01((Math.log(Math.max(count, 1)) - lo) / (hi - lo));
}

export function positionToCount(position: number, capacity: number): number {
  const lo = Math.log(MIN_COUNT);
  const hi = Math.log(capacity);
  return Math.exp(lo + (hi - lo) * clamp01(position));
}

/** The stop closest to `count` on the log scale (what the eye sees on the slider). */
export function nearestStop(count: number, stops: readonly number[]): number {
  const target = Math.log(Math.max(count, 1));
  let best = stops[0];
  for (const s of stops) {
    if (Math.abs(Math.log(s) - target) < Math.abs(Math.log(best) - target)) best = s;
  }
  return best;
}

/**
 * Keyboard stepping: `delta` stops up or down. A count between stops (the auto-tuner picks
 * powers of two) steps to the neighbouring stop in that direction rather than snapping first.
 */
export function stepStop(count: number, stops: readonly number[], delta: number): number {
  if (delta > 0) {
    const above = stops.filter((s) => s > count);
    return above.length ? above[Math.min(delta, above.length) - 1] : stops[stops.length - 1];
  }
  if (delta < 0) {
    const below = stops.filter((s) => s < count);
    return below.length ? below[Math.max(below.length + delta, 0)] : stops[0];
  }
  return count;
}

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x));
}
