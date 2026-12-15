import { formatBytes } from '../ui/format';
import { createStatus } from './overlay';
import type { RecordKind } from './route';
import { saveFile, type Saved } from './save';
import { nextFrame, type Scene } from './scene';

/** Recordings advance exactly one 60 Hz step per frame, however long a frame takes to produce. */
const FIXED_DT = 1 / 60;
/** Slow and fixed: a gentle, repeatable drift of the view. */
const ORBIT_SPEED = 0.02;
/** Sim frames before capture starts (8 s), so the seeded blob has unfolded into a murmuration. */
const WARMUP_FRAMES = 480;

const VIDEO_TYPES = ['video/mp4;codecs=avc1.640028', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];
const VIDEO_SECONDS = 12;
const VIDEO_BITS_PER_SECOND = 3_000_000;

const GIF_SECONDS = 6;
/** Keep every 3rd 60 Hz frame: 20 fps. */
const GIF_STRIDE = 3;
/** Frames, spread across the clip, that the global palette is quantized from. */
const GIF_PALETTE_SAMPLES = 6;
/** 4x4 Bayer matrix: ordered dither hides the sky's palette bands and, being regular, stays compressible. */
const BAYER_4X4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
/** Dither amplitude in 8-bit steps: about one palette step across the dusk gradient. */
const GIF_DITHER = 12;

/** ~4 s of simulation before the still is taken. */
const POSTER_FRAMES = 240;

type Say = (text: string) => void;
type Recorder = (scene: Scene, canvas: HTMLCanvasElement, say: Say) => Promise<{ saved: Saved[]; notes?: string[] }>;

const RECORDERS: Record<RecordKind, Recorder> = { fallback: recordVideo, gif: recordGif, poster: recordPoster };

/**
 * ?record=fallback|gif|poster: deterministic captures (seed 1, fixed step, fixed canvas size)
 * written into the repo through the dev server. No HUD; one status line reports the result.
 */
export async function runRecord(kind: RecordKind, scene: Scene, canvas: HTMLCanvasElement): Promise<void> {
  const say = createStatus();
  scene.camera.orbitSpeed = ORBIT_SPEED;
  try {
    const { saved, notes = [] } = await RECORDERS[kind](scene, canvas, say);
    say([`saved ${saved.map((s) => `${s.path} (${formatBytes(s.bytes)})`).join(', ')}`, ...notes].join(' · '));
  } catch (err) {
    console.error(err);
    say(`recording failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

function step(scene: Scene): void {
  scene.frame({ dt: FIXED_DT, simulate: true, xray: 0 });
}

/** Render `frames` fixed steps; `after(i)` runs in the same task as each frame's submit. */
async function advance(scene: Scene, frames: number, after?: (i: number) => void): Promise<void> {
  for (let i = 0; i < frames; i++) {
    await nextFrame();
    step(scene);
    after?.(i);
  }
}

async function recordVideo(scene: Scene, canvas: HTMLCanvasElement, say: Say) {
  const mimeType = VIDEO_TYPES.find((t) => MediaRecorder.isTypeSupported(t));
  if (!mimeType) throw new Error('MediaRecorder supports neither MP4 nor WebM in this browser');
  say('warming up…');
  await advance(scene, WARMUP_FRAMES);

  const recorder = new MediaRecorder(canvas.captureStream(60), { mimeType, videoBitsPerSecond: VIDEO_BITS_PER_SECOND });
  const chunks: Blob[] = [];
  recorder.addEventListener('dataavailable', (e) => {
    if (e.data.size > 0) chunks.push(e.data);
  });
  const stopped = new Promise((resolve) => recorder.addEventListener('stop', resolve, { once: true }));

  say(`recording ${VIDEO_SECONDS} s…`);
  const frames = VIDEO_SECONDS * 60;
  const start = await nextFrame();
  recorder.start(1000);
  for (let i = 0; i < frames; i++) {
    // MediaRecorder timestamps frames by the wall clock, so produce them on a real 60 Hz schedule
    // whatever the display rate (120 Hz, 144 Hz, ...), half a vsync early at most.
    const due = start + (i * 1000) / 60;
    let now = await nextFrame();
    while (now < due - 4) now = await nextFrame();
    step(scene);
  }
  const fps = frames / ((performance.now() - start) / 1000);
  recorder.stop();
  await stopped;

  const ext = mimeType.startsWith('video/mp4') ? 'mp4' : 'webm';
  const saved = await saveFile(`public/media/fallback.${ext}`, new Blob(chunks, { type: mimeType }));
  const notes: string[] = [];
  if (fps < 57) notes.push(`rendered at only ${Math.round(fps)} fps, so playback runs slow; try &count=262144`);
  if (ext !== 'mp4') notes.push('WebM only: convert it to fallback.mp4 for Safari');
  return { saved: [saved], notes };
}

async function recordGif(scene: Scene, canvas: HTMLCanvasElement, say: Say) {
  const { GIFEncoder, applyPalette, quantize } = await import('gifenc');
  const { width, height } = canvas;
  const grab = document.createElement('canvas');
  grab.width = width;
  grab.height = height;
  const ctx = grab.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('no 2D canvas available to capture frames');

  say('warming up…');
  await advance(scene, WARMUP_FRAMES);
  say(`capturing ${GIF_SECONDS} s…`);
  const frames: Uint8ClampedArray[] = [];
  await advance(scene, GIF_SECONDS * 60, (i) => {
    if (i % GIF_STRIDE !== 0) return;
    // Same task as the submit, so the WebGPU canvas still holds this frame's texture.
    ctx.drawImage(canvas, 0, 0);
    frames.push(ctx.getImageData(0, 0, width, height).data);
  });

  // One palette for the whole clip: no frame-to-frame color flicker, and a smaller file.
  const palette = quantize(samplePixels(frames, GIF_PALETTE_SAMPLES), 256);
  const gif = GIFEncoder();
  for (const [i, rgba] of frames.entries()) {
    ditherInPlace(rgba, width);
    gif.writeFrame(applyPalette(rgba, palette), width, height, {
      palette: i === 0 ? palette : undefined,
      delay: (GIF_STRIDE * 1000) / 60,
    });
    if (i % 10 === 0) {
      say(`encoding gif… ${i}/${frames.length}`);
      await nextFrame(); // let the status repaint during a few seconds of CPU work
    }
  }
  gif.finish();
  return { saved: [await saveFile('docs/demo.gif', new Blob([gif.bytes()], { type: 'image/gif' }))] };
}

async function recordPoster(scene: Scene, canvas: HTMLCanvasElement, say: Say) {
  say('simulating…');
  await advance(scene, POSTER_FRAMES - 1);
  await nextFrame();
  step(scene);
  // Both snapshots are taken synchronously here, before the browser presents and recycles the texture.
  const png = toBlob(canvas, 'image/png');
  const jpg = toBlob(canvas, 'image/jpeg', 0.9);
  return { saved: [await saveFile('docs/screenshot.png', await png), await saveFile('public/media/poster.jpg', await jpg)] };
}

/** A few frames spread across the clip, concatenated: a fair sample of every color the GIF needs. */
function samplePixels(frames: readonly Uint8ClampedArray[], samples: number): Uint8ClampedArray {
  const n = Math.min(samples, frames.length);
  const picks = Array.from({ length: n }, (_, k) => frames[Math.floor(((k + 0.5) * frames.length) / n)]);
  const out = new Uint8ClampedArray(picks.reduce((sum, f) => sum + f.length, 0));
  let offset = 0;
  for (const f of picks) {
    out.set(f, offset);
    offset += f.length;
  }
  return out;
}

/** Offset each pixel by its Bayer threshold so palette mapping trades bands for a fine, even pattern. */
function ditherInPlace(rgba: Uint8ClampedArray, width: number): void {
  for (let p = 0, i = 0; i < rgba.length; p++, i += 4) {
    const x = p % width;
    const y = (p - x) / width;
    const offset = (BAYER_4X4[(y & 3) * 4 + (x & 3)] / 16 - 0.47) * GIF_DITHER;
    rgba[i] += offset;
    rgba[i + 1] += offset;
    rgba[i + 2] += offset;
  }
}

function toBlob(canvas: HTMLCanvasElement, type: string, quality?: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error(`could not encode ${type}`))), type, quality);
  });
}
