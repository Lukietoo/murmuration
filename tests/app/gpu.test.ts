import { describe, expect, it } from 'vitest';
import { MAX_CAPACITY, MAX_GRID_DIM } from '../../src/config';
import { backingSize, chooseCapacity, COMPACT_CAPACITY, requiredLimits } from '../../src/gpu';

const MiB = 1 << 20;
// WebGPU's guaranteed minimums: every adapter offers at least these.
const DEFAULT_LIMITS = { maxStorageBufferBindingSize: 128 * MiB, maxBufferSize: 256 * MiB };

describe('chooseCapacity', () => {
  it('gives desktops a million birds and compact devices a quarter of that', () => {
    expect(chooseCapacity(DEFAULT_LIMITS, false)).toBe(MAX_CAPACITY);
    expect(chooseCapacity(DEFAULT_LIMITS, true)).toBe(COMPACT_CAPACITY);
  });

  it('shrinks to whatever the buffer limits allow', () => {
    // A million birds need 16 MiB per state array.
    expect(chooseCapacity({ maxStorageBufferBindingSize: 12 * MiB, maxBufferSize: 256 * MiB }, false)).toBe(1 << 19);
    expect(chooseCapacity({ maxStorageBufferBindingSize: 128 * MiB, maxBufferSize: 9 * MiB }, false)).toBe(1 << 19);
  });

  it('refuses an adapter that cannot even hold the grid', () => {
    expect(() => chooseCapacity({ maxStorageBufferBindingSize: 4 * MiB, maxBufferSize: 4 * MiB }, false)).toThrow(/grid/);
  });
});

describe('requiredLimits', () => {
  const adapter = { ...DEFAULT_LIMITS, maxStorageBuffersPerShaderStage: 16 } as GPUSupportedLimits;

  it('asks for what the state arrays and the grid need', () => {
    const limits = requiredLimits(MAX_CAPACITY, adapter);
    expect(limits.maxStorageBufferBindingSize).toBe(MAX_CAPACITY * 16);
    expect(limits.maxBufferSize).toBe(MAX_CAPACITY * 16);
    expect(requiredLimits(1 << 14, adapter).maxBufferSize).toBe(MAX_GRID_DIM ** 3 * 4);
  });

  it('never asks for more than the adapter has', () => {
    const small = { ...adapter, maxStorageBufferBindingSize: 8 * MiB, maxBufferSize: 8 * MiB };
    const limits = requiredLimits(MAX_CAPACITY, small);
    expect(limits.maxStorageBufferBindingSize).toBe(8 * MiB);
    expect(limits.maxBufferSize).toBe(8 * MiB);
    expect(limits.maxStorageBuffersPerShaderStage).toBe(16);
  });
});

describe('backingSize', () => {
  it('uses the exact device-pixel box when the browser reports one', () => {
    expect(backingSize([1440, 900], [2880, 1800], 2, 2, 8192)).toEqual([2880, 1800]);
    expect(backingSize([1001.5, 700.25], [2003, 1401], 2, 2, 8192)).toEqual([2003, 1401]);
  });

  it('caps the effective DPR', () => {
    expect(backingSize([1440, 900], [4320, 2700], 3, 2, 8192)).toEqual([2880, 1800]);
    expect(backingSize([390, 844], [1170, 2532], 3, 1.5, 8192)).toEqual([585, 1266]);
    expect(backingSize([390, 844], null, 3, 1.5, 8192)).toEqual([585, 1266]);
  });

  it('falls back to CSS size times DPR', () => {
    expect(backingSize([800, 600], null, 1.25, 2, 8192)).toEqual([1000, 750]);
  });

  it('stays within the texture limit and never collapses to zero', () => {
    expect(backingSize([5000, 3000], null, 2, 2, 8192)).toEqual([8192, 6000]);
    expect(backingSize([0, 0], null, 2, 2, 8192)).toEqual([1, 1]);
  });
});
