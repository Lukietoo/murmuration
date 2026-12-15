import type { ProbeHeader } from '../sim/layout';

// Pinned to en-US so the HUD reads "1,048,576" everywhere, matching the screenshots and README.
const grouped = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

/** A bird always searches its own grid cell plus the 26 around it. */
export const NEIGHBOR_CELLS = 27;

export function formatCount(n: number): string {
  return grouped.format(Math.round(n));
}

/** "1k", "250k", "1M" for round slider stops; exact digits otherwise, so 262,144 never reads as "262k". */
export function formatCompact(n: number): string {
  if (n >= 1e6 && n % 1e6 === 0) return `${n / 1e6}M`;
  if (n >= 1e3 && n % 1e3 === 0) return `${n / 1e3}k`;
  return formatCount(n);
}

export function formatMs(ms: number): string {
  return ms < 100 ? ms.toFixed(1) : ms.toFixed(0);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1e3) return `${bytes} B`;
  if (bytes < 1e6) return `${Math.round(bytes / 1e3)} kB`;
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

const APPROX_UNITS: readonly (readonly [number, string])[] = [
  [1e12, 'trillion'],
  [1e9, 'billion'],
  [1e6, 'million'],
];

/** "~1.1 trillion": the magnitude of numbers too long to read digit by digit; exact below a million. */
export function formatApprox(n: number): string {
  for (const [i, [scale, name]] of APPROX_UNITS.entries()) {
    if (n < scale) continue;
    const v = n / scale;
    const rounded = Number(v.toFixed(v < 99.95 ? 1 : 0));
    // Rounding can carry into the next unit: 999.97 billion reads "~1 trillion", not "~1000 billion".
    if (rounded >= 1000 && i > 0) return `~1 ${APPROX_UNITS[i - 1][1]}`;
    return `~${rounded} ${name}`;
  }
  return formatCount(n);
}

export function taglineFor(capacity: number): string {
  const amount = capacity >= 1e6 ? 'a million' : formatCount(capacity);
  return `${amount} starlings, simulated on your GPU`;
}

export interface StatsView {
  count: number;
  paused: boolean;
  fps: number | null;
  frameMs: number | null;
  /** GPU pass times; null until the first timestamp readback (or always, without timestamp-query). */
  simMs: number | null;
  drawMs: number | null;
}

/** "1,048,576 birds · 60 fps · sim 3.2 ms · draw 2.1 ms", degrading gracefully as numbers are missing. */
export function formatStats(s: StatsView): string {
  const parts = [`${formatCount(s.count)} birds`];
  if (s.paused) {
    parts.push('paused');
  } else {
    if (s.fps !== null) parts.push(`${Math.round(s.fps)} fps`);
    if (s.simMs !== null || s.drawMs !== null) {
      if (s.simMs !== null) parts.push(`sim ${formatMs(s.simMs)} ms`);
      if (s.drawMs !== null) parts.push(`draw ${formatMs(s.drawMs)} ms`);
    } else if (s.frameMs !== null) {
      parts.push(`${formatMs(s.frameMs)} ms/frame`);
    }
  }
  return parts.join(' · ');
}

export interface XrayCaption {
  cells: string;
  candidates: string;
  used: string;
  bruteChecks: string;
  bruteTotal: string;
}

/** Numbers for the X-ray caption; the probe's own counts stay "…" until the GPU has reported them. */
export function xrayCaption(probe: ProbeHeader | null, count: number): XrayCaption {
  const others = Math.max(count - 1, 0);
  const live = probe !== null && probe.valid;
  return {
    cells: String(NEIGHBOR_CELLS),
    candidates: live ? formatCount(probe.candidates) : '…',
    used: live ? formatCount(probe.used) : '…',
    bruteChecks: formatCount(others),
    bruteTotal: formatApprox(count * others),
  };
}
