import { describe, expect, it } from 'vitest';
import type { ProbeHeader } from '../../src/sim/layout';
import {
  formatApprox,
  formatBytes,
  formatCompact,
  formatCount,
  formatMs,
  formatStats,
  taglineFor,
  xrayCaption,
} from '../../src/ui/format';

const probe = (over: Partial<ProbeHeader> = {}): ProbeHeader => ({
  id: 7,
  index: 3,
  candidates: 143,
  used: 16,
  pos: [0, 0, 0],
  valid: true,
  ...over,
});

describe('number formatting', () => {
  it('groups counts with commas regardless of locale', () => {
    expect(formatCount(1_048_576)).toBe('1,048,576');
    expect(formatCount(999)).toBe('999');
    expect(formatCount(262_143.6)).toBe('262,144');
  });

  it('abbreviates only round numbers', () => {
    expect(formatCompact(1_000)).toBe('1k');
    expect(formatCompact(250_000)).toBe('250k');
    expect(formatCompact(1_000_000)).toBe('1M');
    expect(formatCompact(262_144)).toBe('262,144');
    expect(formatCompact(1_048_576)).toBe('1,048,576');
  });

  it('prints milliseconds with one decimal until they get large', () => {
    expect(formatMs(3.21)).toBe('3.2');
    expect(formatMs(16.666)).toBe('16.7');
    expect(formatMs(123.4)).toBe('123');
  });

  it('approximates huge numbers by magnitude', () => {
    expect(formatApprox(1_048_576 * 1_048_575)).toBe('~1.1 trillion');
    expect(formatApprox(262_144 * 262_143)).toBe('~68.7 billion');
    expect(formatApprox(524_288 * 524_287)).toBe('~275 billion');
    expect(formatApprox(999_970_000_000)).toBe('~1 trillion');
    expect(formatApprox(2_500_000)).toBe('~2.5 million');
    expect(formatApprox(999_000)).toBe('999,000');
  });

  it('formats file sizes in SI units', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(310_400)).toBe('310 kB');
    expect(formatBytes(3_140_000)).toBe('3.1 MB');
  });
});

describe('HUD copy', () => {
  it('names the real capacity in the tagline', () => {
    expect(taglineFor(1_048_576)).toBe('a million starlings, simulated on your GPU');
    expect(taglineFor(262_144)).toBe('262,144 starlings, simulated on your GPU');
  });

  it('builds the stats line from whatever numbers exist', () => {
    const base = { count: 1_048_576, paused: false, fps: 59.6, frameMs: 16.8, simMs: 3.21, drawMs: 2.08 };
    expect(formatStats(base)).toBe('1,048,576 birds · 60 fps · sim 3.2 ms · draw 2.1 ms');
    expect(formatStats({ ...base, simMs: null, drawMs: null })).toBe('1,048,576 birds · 60 fps · 16.8 ms/frame');
    expect(formatStats({ ...base, fps: null, frameMs: null, simMs: null, drawMs: null })).toBe('1,048,576 birds');
    expect(formatStats({ ...base, paused: true })).toBe('1,048,576 birds · paused');
  });

  it('fills the X-ray caption from the probe and the live count', () => {
    expect(xrayCaption(probe(), 1_048_576)).toEqual({
      cells: '27',
      candidates: '143',
      used: '16',
      bruteChecks: '1,048,575',
      bruteTotal: '~1.1 trillion',
    });
  });

  it('shows placeholders until the GPU reports a valid probe', () => {
    for (const p of [null, probe({ valid: false })]) {
      const caption = xrayCaption(p, 1_000);
      expect(caption.candidates).toBe('…');
      expect(caption.used).toBe('…');
      expect(caption.bruteChecks).toBe('999');
      expect(caption.bruteTotal).toBe('999,000');
    }
  });
});
