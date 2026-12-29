import './ui/hud.css';
import { showDeviceLost, showFallback } from './fallback';
import { backingSize, initGpu, WebGpuUnsupportedError, type Gpu, type Size } from './gpu';
import { AUTO_TUNE_START, AutoTune } from './modes/autoTune';
import { parseRoute, RECORD_SIZES, type Route } from './modes/route';
import { MAX_DT, Scene } from './modes/scene';
import { FrameMeter } from './perf/gpuTimer';
import { Hud } from './ui/hud';
import { MIN_COUNT } from './ui/slider';

const DPR_CAP = 2;
const DPR_CAP_COMPACT = 1.5;
const XRAY_FADE_S = 0.35;
/** Recordings must be reproducible; every other visit gets a fresh flock and a fresh hunt. */
const RECORD_SEED = 1;

boot().catch((err: unknown) => console.error('[murmuration]', err));

async function boot(): Promise<void> {
  const canvas = document.querySelector<HTMLCanvasElement>('#flock');
  if (!canvas) throw new Error('index.html is missing <canvas id="flock">');
  const route = parseRoute(location.search);
  // Recordings always run at full desktop capacity; everything else sizes itself to the device.
  const compact = route.kind !== 'record' && isCompactDevice();
  const dprCap = compact ? DPR_CAP_COMPACT : DPR_CAP;

  let gpu: Gpu | null = null;
  let scene: Scene;
  try {
    gpu = await initGpu(canvas, { compact });
    const maxDim = gpu.device.limits.maxTextureDimension2D;
    const size = route.kind === 'record' ? fixCanvas(canvas, RECORD_SIZES[route.record]) : fitCanvas(canvas, dprCap, maxDim);
    scene = await Scene.create(gpu, {
      count: initialCount(route, gpu.capacity),
      seed: route.kind === 'record' ? RECORD_SEED : crypto.getRandomValues(new Uint32Array(1))[0],
      size,
    });
  } catch (err) {
    fallBack(canvas, gpu, err);
    return;
  }

  let stop = (): void => undefined;
  gpu.device.lost.then((info) => {
    if (info.reason === 'destroyed') return; // our own teardown on the way to the fallback
    console.error('[webgpu] device lost:', info.message);
    stop();
    showDeviceLost();
  });
  // Fade in once the GPU has actually finished the first frame, never onto a blank canvas.
  gpu.device.queue.onSubmittedWorkDone().then(() => canvas.classList.add('ready'));

  const maxDim = gpu.device.limits.maxTextureDimension2D;
  switch (route.kind) {
    case 'live': {
      const ready = gpu;
      stop = runLive(gpu, scene, canvas, { autoTune: route.count === null, dprCap, maxDim }, (err) => fallBack(canvas, ready, err));
      break;
    }
    case 'bench': {
      observeCanvas(canvas, dprCap, maxDim, (w, h) => scene.resize(w, h));
      const { runBench } = await import('./modes/bench');
      await runBench(scene, gpu, canvas);
      break;
    }
    case 'record': {
      const { runRecord } = await import('./modes/record');
      await runRecord(route.record, scene, canvas);
      break;
    }
  }
}

function initialCount(route: Route, capacity: number): number {
  if (route.kind !== 'bench' && route.count !== null) return Math.min(Math.max(route.count, MIN_COUNT), capacity);
  return route.kind === 'record' ? capacity : Math.min(capacity, AUTO_TUNE_START);
}

/** Phones, tablets and small screens: a smaller flock and a lower DPR cap. */
function isCompactDevice(): boolean {
  return matchMedia('(pointer: coarse)').matches || Math.min(screen.width, screen.height) < 600;
}

function fallBack(canvas: HTMLCanvasElement, gpu: Gpu | null, err: unknown): void {
  console.error('[murmuration] showing the recording instead:', err);
  gpu?.device.destroy();
  canvas.remove();
  showFallback(err instanceof WebGpuUnsupportedError ? 'unsupported' : 'failed');
}

/** Size the backing store from layout right away, so the very first frame is already sharp. */
function fitCanvas(canvas: HTMLCanvasElement, dprCap: number, maxDim: number): Size {
  const rect = canvas.getBoundingClientRect();
  const size = backingSize([rect.width, rect.height], null, devicePixelRatio, dprCap, maxDim);
  [canvas.width, canvas.height] = size;
  return size;
}

function fixCanvas(canvas: HTMLCanvasElement, [width, height]: readonly [number, number]): Size {
  canvas.width = width;
  canvas.height = height;
  canvas.classList.add('fixed');
  return [width, height];
}

/** Track the canvas's exact device-pixel size; returns a function that stops tracking. */
function observeCanvas(canvas: HTMLCanvasElement, dprCap: number, maxDim: number, onResize: (w: number, h: number) => void): () => void {
  const observer = new ResizeObserver(([entry]) => {
    const css = entry.contentBoxSize[0];
    const px = entry.devicePixelContentBoxSize?.[0];
    const [w, h] = backingSize(
      [css.inlineSize, css.blockSize],
      px ? [px.inlineSize, px.blockSize] : null,
      devicePixelRatio,
      dprCap,
      maxDim,
    );
    if (w === canvas.width && h === canvas.height) return;
    canvas.width = w;
    canvas.height = h;
    onResize(w, h);
  });
  try {
    observer.observe(canvas, { box: 'device-pixel-content-box' });
  } catch {
    // Safari rejects this box type; CSS size times DPR (what fitCanvas does) is the next best thing.
    observer.observe(canvas);
  }
  return () => observer.disconnect();
}

function approach(value: number, target: number, step: number): number {
  return value < target ? Math.min(target, value + step) : Math.max(target, value - step);
}

/** Ease in and out, so the X-ray crossfade starts and lands softly. */
function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}

interface LiveOptions {
  autoTune: boolean;
  dprCap: number;
  maxDim: number;
}

/**
 * The interactive page: HUD, keys, auto-tuning, and the frame loop. Returns a function that stops
 * everything (device loss); `onFatal` is called if a frame throws, after the loop has stopped.
 */
function runLive(gpu: Gpu, scene: Scene, canvas: HTMLCanvasElement, options: LiveOptions, onFatal: (err: unknown) => void): () => void {
  const touch = matchMedia('(pointer: coarse)').matches;
  const tuner = options.autoTune ? new AutoTune({ capacity: gpu.capacity, start: scene.count }) : null;
  const meter = new FrameMeter();
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let paused = motion.matches;
  let xrayOn = false;
  /** Linear 0..1 progress of the X-ray crossfade; eased when handed to the renderer. */
  let xrayMix = 0;
  let probePicked = false;

  const toggleXray = (): void => {
    xrayOn = !xrayOn;
    hud.setXray(xrayOn);
    canvas.classList.toggle('probing', xrayOn);
    // A uniformly random bird lands in dense regions in proportion to their density, so X-ray
    // opens in the thick of the flock, where the neighbor search has the most to show.
    if (xrayOn && !probePicked) {
      scene.sim.requestRandomProbe();
      probePicked = true;
    }
  };

  const setPaused = (next: boolean): void => {
    if (next === paused) return;
    paused = next;
    hud.setPaused(paused);
    if (!paused) tuner?.resettle();
  };
  const onMotion = (): void => {
    // Honor a new reduced-motion request without restarting deliberately paused visitors.
    if (motion.matches) setPaused(true);
  };
  const hud = new Hud(document.body, {
    capacity: gpu.capacity,
    touch,
    onCount: (count) => scene.setCount(count),
    onSliderTouched: () => tuner?.stop(),
    onXray: toggleXray,
    onPause: () => setPaused(!paused),
  });
  hud.setPaused(paused);
  hud.setCount(scene.count);
  hud.setProbe(null, scene.count);
  scene.onProbe = (probe) => hud.setProbe(probe, scene.count);
  scene.hawk.onFirstInput = () => hud.dismissHint();
  const stopSteering = scene.hawk.listen(canvas);
  const stopObserving = observeCanvas(canvas, options.dprCap, options.maxDim, (w, h) => scene.resize(w, h));

  const onClick = (e: MouseEvent): void => {
    if (!xrayOn) return;
    const r = canvas.getBoundingClientRect();
    const point = scene.camera.screenToPlane((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, scene.sim.roostCenter());
    scene.sim.requestProbe(point);
    probePicked = true;
  };

  const onKey = (e: KeyboardEvent): void => {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key.toLowerCase()) {
      case 'x':
        toggleXray();
        break;
      case 'h':
        hud.toggleHidden();
        break;
      case ' ':
        // Space on a focused button or link should press it, not pause the flock.
        if (e.target instanceof Element && e.target.closest('button, a')) return;
        e.preventDefault();
        setPaused(!paused);
        break;
    }
  };

  let raf = 0;
  let last: number | null = null;
  const tick = (now: number): void => {
    raf = requestAnimationFrame(tick);
    const interval = last === null ? 1 / 60 : (now - last) / 1000;
    last = now;
    meter.tick(interval);
    if (tuner && !paused) {
      const next = tuner.sample(interval);
      if (next !== null) {
        scene.setCount(next);
        hud.setCount(next);
      }
    }
    xrayMix = approach(xrayMix, xrayOn ? 1 : 0, interval / XRAY_FADE_S);
    try {
      scene.frame({
        dt: Math.min(interval, MAX_DT),
        simulate: !paused,
        xray: smoothstep(xrayMix),
        probeAtMs: xrayOn && !hud.hidden ? now : undefined,
      });
    } catch (err) {
      stop();
      onFatal(err);
      return;
    }
    hud.setStats(
      { count: scene.count, paused, fps: meter.fps, frameMs: meter.frameMs, simMs: scene.timer.sim.value, drawMs: scene.timer.render.value },
      now,
    );
  };

  const onVisibility = (): void => {
    if (document.hidden) {
      cancelAnimationFrame(raf);
      raf = 0;
    } else if (raf === 0) {
      // Coming back: no giant first interval, and no tuning decision based on it.
      last = null;
      tuner?.resettle();
      raf = requestAnimationFrame(tick);
    }
  };

  const stop = (): void => {
    cancelAnimationFrame(raf);
    stopSteering();
    stopObserving();
    canvas.removeEventListener('click', onClick);
    window.removeEventListener('keydown', onKey);
    document.removeEventListener('visibilitychange', onVisibility);
    motion.removeEventListener('change', onMotion);
    hud.destroy();
  };

  canvas.addEventListener('click', onClick);
  window.addEventListener('keydown', onKey);
  document.addEventListener('visibilitychange', onVisibility);
  motion.addEventListener('change', onMotion);
  raf = requestAnimationFrame(tick);
  return stop;
}
