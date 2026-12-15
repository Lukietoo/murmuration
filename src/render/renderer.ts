// CONTRACT STUB: the render agent replaces the body; the public surface below must not change
// without updating SPEC.md and every caller.
import type { Camera } from '../camera';
import type { BirdSource, FrameState, PassTimestamps } from '../types';

export class Renderer {
  constructor(device: GPUDevice, context: GPUCanvasContext, format: GPUTextureFormat, birds: BirdSource) {
    void device; void context; void format; void birds;
    throw new Error('Renderer: not implemented');
  }

  /** Canvas backing size in device pixels changed (recreate MSAA/depth targets). */
  resize(widthPx: number, heightPx: number): void {
    void widthPx; void heightPx;
  }

  /** Encode all drawing for one frame into `encoder`, targeting context.getCurrentTexture(). */
  render(encoder: GPUCommandEncoder, camera: Camera, frame: FrameState, timestamps?: PassTimestamps): void {
    void encoder; void camera; void frame; void timestamps;
  }

  destroy(): void {}
}
