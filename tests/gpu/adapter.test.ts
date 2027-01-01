/**
 * Every kernel suite skips itself when no WebGPU adapter is found, which is right on a laptop
 * without Vulkan but would let CI go green while testing none of the GPU code. CI sets
 * MURMURATION_REQUIRE_GPU=1 so a missing adapter (e.g. lavapipe failing to install) fails the run.
 */
import { describe, expect, it } from 'vitest';
import { getDevice } from './device';

const required = process.env.MURMURATION_REQUIRE_GPU === '1';

describe.runIf(required)('WebGPU adapter', () => {
  it('is available, so the GPU suites actually run', async () => {
    const device = await getDevice();
    expect(device, 'MURMURATION_REQUIRE_GPU=1 but no WebGPU adapter: GPU suites would be skipped').not.toBeNull();
  });
});
