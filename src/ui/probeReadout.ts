import { unpackProbeHeader, type ProbeHeader } from '../sim/layout';

/** id, index, candidates, used, then pos: everything the caption needs, nothing it doesn't. */
const HEADER_BYTES = 32;

/**
 * Throttled CPU readback of the X-ray probe header for the HUD caption. The renderer draws the probe
 * straight from the GPU buffer; this only feeds the numbers, so a few updates a second is plenty
 * and a single staging buffer (never re-copied while its map is pending) keeps it cheap.
 */
export class ProbeReadout {
  private readonly staging: GPUBuffer;
  private busy = false;
  private copied = false;
  private lastMs = -Infinity;

  constructor(
    device: GPUDevice,
    private readonly source: GPUBuffer,
    private readonly onHeader: (header: ProbeHeader) => void,
    private readonly intervalMs = 250,
  ) {
    this.staging = device.createBuffer({
      label: 'probe header readback',
      size: HEADER_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  /** Encode a copy if one is due; call after the simulation step so it sees this frame's probe. */
  encode(encoder: GPUCommandEncoder, nowMs: number): void {
    if (this.busy || nowMs - this.lastMs < this.intervalMs) return;
    encoder.copyBufferToBuffer(this.source, 0, this.staging, 0, HEADER_BYTES);
    this.busy = true;
    this.copied = true;
    this.lastMs = nowMs;
  }

  afterSubmit(): void {
    if (!this.copied) return;
    this.copied = false;
    this.staging.mapAsync(GPUMapMode.READ).then(
      () => {
        const header = unpackProbeHeader(this.staging.getMappedRange().slice(0));
        this.staging.unmap();
        this.busy = false;
        this.onHeader(header);
      },
      // Rejected only when the device is lost or destroyed.
      () => undefined,
    );
  }

  destroy(): void {
    this.staging.destroy();
  }
}
