/**
 * Real WebGPU in Node (Dawn, via the `webgpu` package) for kernel tests.
 * On machines with no usable adapter, getDevice() resolves to null and GPU
 * suites skip themselves: `describe.skipIf(!(await getDevice()))`.
 */
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);

// Dawn's instance must outlive every device it created: if V8 collects it, the next
// mapAsync/onSubmittedWorkDone crashes the worker inside InstanceBase::ProcessEvents.
let gpuInstance: GPU | undefined;
let devicePromise: Promise<GPUDevice | null> | null = null;

export function getDevice(): Promise<GPUDevice | null> {
  if (!devicePromise) {
    devicePromise = (async () => {
      try {
        const gpu = (gpuInstance = create([]));
        const adapter = await gpu.requestAdapter();
        if (!adapter) return null;
        const device = await adapter.requestDevice({
          requiredLimits: {
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: adapter.limits.maxBufferSize,
          },
        });
        device.addEventListener('uncapturederror', (e) => {
          // Surface validation errors loudly in tests instead of silently continuing.
          console.error('[webgpu uncaptured error]', (e as GPUUncapturedErrorEvent).error.message);
        });
        return device;
      } catch (err) {
        console.warn('[webgpu] no device:', err);
        return null;
      }
    })();
  }
  return devicePromise;
}

/** The Dawn instance behind getDevice(), kept reachable for the life of the process. */
export function gpuInstanceForTests(): GPU | undefined {
  return gpuInstance;
}

/** Compile WGSL and return error/warning strings (empty array = clean). */
export async function compileMessages(device: GPUDevice, code: string): Promise<string[]> {
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  return info.messages
    .filter((m) => m.type !== 'info')
    .map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`);
}

/** Copy a GPU buffer region to the CPU. */
export async function readBuffer(device: GPUDevice, src: GPUBuffer, size = src.size, offset = 0): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, offset, staging, 0, size);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return copy;
}
