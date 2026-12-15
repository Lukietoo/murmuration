import type { Gpu } from '../gpu';
import { h } from '../ui/dom';
import { formatCount, formatMs } from '../ui/format';
import { createStatus } from './overlay';
import { saveFile } from './save';
import { MAX_DT, nextFrame, type Scene } from './scene';
import { median, percentile } from './stats';

export const BENCH_COUNTS = [16_384, 65_536, 262_144, 524_288, 1_048_576];
const WARMUP_S = 2;
const MEASURE_S = 4;
const RESULTS_PATH = 'results/bench.json';

export interface BenchRow {
  count: number;
  frames: number;
  medianFrameMs: number | null;
  p95FrameMs: number | null;
  /** GPU timestamps; null without 'timestamp-query'. */
  medianSimMs: number | null;
  medianRenderMs: number | null;
}

/**
 * ?bench: frozen camera, autopilot hawk, each count warmed up for 2 s and then measured for 4 s.
 * Frame times are capped by vsync, so the GPU pass times (when the browser exposes them) are
 * the numbers that actually describe the cost of a million birds.
 */
export async function runBench(scene: Scene, gpu: Gpu, canvas: HTMLCanvasElement): Promise<void> {
  const say = createStatus();
  scene.freezeCamera = true;
  const counts = BENCH_COUNTS.filter((c) => c <= gpu.capacity);
  const rows: BenchRow[] = [];
  for (const [i, count] of counts.entries()) {
    say(`bench ${i + 1}/${counts.length} · ${formatCount(count)} birds · keep this tab in front`);
    scene.setCount(count);
    rows.push(await measure(scene, count));
  }

  const report = {
    date: new Date().toISOString(),
    userAgent: navigator.userAgent,
    adapter: gpu.adapter,
    canvas: { width: canvas.width, height: canvas.height },
    devicePixelRatio: window.devicePixelRatio,
    capacity: gpu.capacity,
    timestampQuery: gpu.timestamps,
    warmupS: WARMUP_S,
    measureS: MEASURE_S,
    rows,
  };
  const json = `${JSON.stringify(report, null, 2)}\n`;
  console.log(json);
  showResults(rows, gpu.timestamps);

  if (!import.meta.env.DEV) {
    say('bench done · JSON in the console');
    return;
  }
  try {
    const saved = await saveFile(RESULTS_PATH, json);
    say(`bench done · saved ${saved.path}`);
  } catch (err) {
    say(`bench done · not saved: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function measure(scene: Scene, count: number): Promise<BenchRow> {
  const frameMs: number[] = [];
  const simMs: number[] = [];
  const renderMs: number[] = [];
  let measuring = false;
  // Readbacks land a frame or two late; ones from warmup frames arrive while `measuring` is false.
  scene.timer.onSample = (sim, render) => {
    if (!measuring) return;
    if (sim !== null) simMs.push(sim);
    if (render !== null) renderMs.push(render);
  };

  let elapsed = 0;
  let last = await nextFrame();
  while (elapsed < WARMUP_S + MEASURE_S) {
    const now = await nextFrame();
    const interval = (now - last) / 1000;
    last = now;
    elapsed += interval;
    measuring = elapsed > WARMUP_S;
    if (measuring) frameMs.push(interval * 1000);
    scene.frame({ dt: Math.min(interval, MAX_DT), simulate: true, xray: 0 });
  }
  scene.timer.onSample = null;

  return {
    count,
    frames: frameMs.length,
    medianFrameMs: round(median(frameMs)),
    p95FrameMs: round(percentile(frameMs, 95)),
    medianSimMs: round(median(simMs)),
    medianRenderMs: round(median(renderMs)),
  };
}

/** Two decimals; no samples (NaN) becomes null so the JSON doesn't pretend. */
function round(x: number): number | null {
  return Number.isFinite(x) ? Math.round(x * 100) / 100 : null;
}

function showResults(rows: readonly BenchRow[], timestamps: boolean): void {
  const ms = (v: number | null) => h('td', {}, v === null ? '—' : formatMs(v));
  const fps = (frame: number | null) => h('td', {}, frame === null ? '—' : String(Math.round(1000 / frame)));
  const header = ['birds', 'fps', 'frame ms', 'p95 ms', 'sim ms', 'draw ms'].map((t) => h('th', { scope: 'col' }, t));
  const body = rows.map((r) =>
    h('tr', {}, h('td', {}, formatCount(r.count)), fps(r.medianFrameMs), ms(r.medianFrameMs), ms(r.p95FrameMs), ms(r.medianSimMs), ms(r.medianRenderMs)),
  );
  document.body.append(
    h(
      'section',
      { class: 'panel bench-results', 'aria-label': 'Benchmark results' },
      h('h2', {}, 'bench'),
      h('table', {}, h('thead', {}, h('tr', {}, ...header)), h('tbody', {}, ...body)),
      h('p', {}, `medians over ${MEASURE_S} s per count · ${timestamps ? 'sim and draw are GPU timestamps' : 'no GPU timestamps in this browser'}`),
    ),
  );
}
