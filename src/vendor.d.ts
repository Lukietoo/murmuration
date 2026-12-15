// Types for the parts of gifenc (https://github.com/mattdesl/gifenc) that ?record=gif uses.
declare module 'gifenc' {
  /** RGB byte triplets, at most 256 of them. */
  export type Palette = number[][];
  export type PixelFormat = 'rgb565' | 'rgb444' | 'rgba4444';

  export function quantize(rgba: Uint8Array | Uint8ClampedArray, maxColors: number, options?: { format?: PixelFormat }): Palette;

  /** One palette index per pixel. */
  export function applyPalette(rgba: Uint8Array | Uint8ClampedArray, palette: Palette, format?: PixelFormat): Uint8Array;

  export interface FrameOptions {
    /** Required on the first frame, where it becomes the global color table. */
    palette?: Palette;
    /** How long this frame shows, in ms. */
    delay?: number;
    /** 0 loops forever (the default), -1 plays once. */
    repeat?: number;
  }

  export interface Encoder {
    writeFrame(index: Uint8Array, width: number, height: number, options?: FrameOptions): void;
    finish(): void;
    bytes(): Uint8Array<ArrayBuffer>;
  }

  export function GIFEncoder(options?: { auto?: boolean; initialCapacity?: number }): Encoder;
}
