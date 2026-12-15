import { describe, expect, it } from 'vitest';
import { parseRoute } from '../../src/modes/route';

describe('parseRoute', () => {
  it('defaults to the live page', () => {
    expect(parseRoute('')).toEqual({ kind: 'live', count: null });
    expect(parseRoute('?utm_source=cv')).toEqual({ kind: 'live', count: null });
  });

  it('recognizes the benchmark', () => {
    expect(parseRoute('?bench')).toEqual({ kind: 'bench' });
    expect(parseRoute('?bench=1&count=5')).toEqual({ kind: 'bench' });
  });

  it('recognizes each recording', () => {
    for (const record of ['fallback', 'gif', 'poster'] as const) {
      expect(parseRoute(`?record=${record}`)).toEqual({ kind: 'record', record, count: null });
    }
    expect(parseRoute('?record=gif&count=262144')).toEqual({ kind: 'record', record: 'gif', count: 262_144 });
  });

  it('ignores unknown recordings and bad counts', () => {
    expect(parseRoute('?record=toString')).toEqual({ kind: 'live', count: null });
    expect(parseRoute('?count=abc')).toEqual({ kind: 'live', count: null });
    expect(parseRoute('?count=-5')).toEqual({ kind: 'live', count: null });
    expect(parseRoute('?count=1.5')).toEqual({ kind: 'live', count: null });
    expect(parseRoute('?count=')).toEqual({ kind: 'live', count: null });
    expect(parseRoute('?count=50000')).toEqual({ kind: 'live', count: 50_000 });
  });
});
