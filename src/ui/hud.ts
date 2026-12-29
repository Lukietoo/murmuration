import type { ProbeHeader } from '../sim/layout';
import { githubLink, h, titleBlock } from './dom';
import { formatCompact, formatCount, formatStats, taglineFor, xrayCaption, type StatsView, type XrayCaption } from './format';
import { countStops, countToPosition, nearestStop, positionToCount, stepStop } from './slider';

export interface HudOptions {
  capacity: number;
  /** Touch-first device: finger wording, no keyboard hints. */
  touch: boolean;
  /** The user picked a count (already snapped to a stop). */
  onCount(count: number): void;
  /** Any slider interaction, even one that doesn't change the value (it ends auto-tuning). */
  onSliderTouched(): void;
  onXray(): void;
  onPause(): void;
}

/** Stats text changes at most this often; faster just reads as flicker. */
const STATS_INTERVAL_MS = 250;

/**
 * Corner HUD: wordmark and hint (top-left), X-ray caption (top-right), live stats (bottom-left),
 * count slider, X-ray toggle and GitHub link (bottom-right). On small screens hud.css folds the
 * same elements into one bar along the bottom edge, so the middle of the sky stays clear.
 */
export class Hud {
  readonly root: HTMLElement;
  private readonly slider: HTMLInputElement;
  private readonly readout: HTMLOutputElement;
  private readonly stats: HTMLElement;
  private readonly hint: HTMLElement;
  private readonly xrayButton: HTMLButtonElement;
  private readonly pauseButton: HTMLButtonElement;
  private readonly caption: HTMLElement;
  private readonly fields: Record<keyof XrayCaption, HTMLElement>;
  private readonly stops: number[];
  private count = 0;
  private lastStatsMs = -Infinity;
  private statsText = '';

  constructor(
    parent: HTMLElement,
    private readonly options: HudOptions,
  ) {
    const { capacity, touch } = options;
    this.stops = countStops(capacity);

    // The extra wrapper is what collapses (see .hint in hud.css), taking the paragraph's margin with it.
    this.hint = h(
      'div',
      { class: 'hint' },
      h('div', {}, h('p', {}, touch ? 'drag your finger — you’re the hawk' : 'move your cursor — you’re the hawk')),
    );

    const field = () => h('b');
    const f = (this.fields = {
      cells: field(),
      candidates: field(),
      used: field(),
      bruteChecks: field(),
      bruteTotal: field(),
    });
    this.caption = h(
      'section',
      { class: 'panel caption', 'aria-label': 'X-ray readout' },
      h('p', {}, 'this bird checked ', f.candidates, ' birds from its ', f.cells, '-cell block · used ', f.used, ' neighbors'),
      h('p', {}, 'brute force: ', f.bruteChecks, ' checks per bird, ', f.bruteTotal, ' per frame'),
      h('p', { class: 'aside' }, touch ? 'tap a bird to probe it' : 'click a bird to probe it'),
    );

    this.slider = h('input', { type: 'range', min: '0', max: '1', step: 'any', 'aria-label': 'Number of birds' });
    this.readout = h('output', { 'aria-hidden': 'true' });
    const ticks = h(
      'span',
      { class: 'ticks', 'aria-hidden': 'true' },
      ...this.stops.map((stop) => {
        const tick = h('i');
        tick.style.setProperty('--p', String(countToPosition(stop, capacity)));
        return tick;
      }),
    );

    this.xrayButton = h(
      'button',
      { class: 'toggle', type: 'button', 'aria-pressed': 'false', 'aria-label': 'X-ray view', 'aria-keyshortcuts': 'X' },
      'x-ray',
      ...(touch ? [] : [h('kbd', {}, 'X')]),
    );
    this.xrayButton.addEventListener('click', () => options.onXray());
    this.pauseButton = h('button', { class: 'toggle live-pause', type: 'button', 'aria-label': 'Pause flock', 'aria-keyshortcuts': 'Space' }, 'pause');
    this.pauseButton.addEventListener('click', () => options.onPause());

    this.stats = h('div', { class: 'panel stats' });

    this.root = h(
      'div',
      { class: 'hud' },
      titleBlock(taglineFor(capacity), this.hint),
      this.caption,
      this.stats,
      h(
        'div',
        { class: 'panel controls' },
        h('label', { class: 'count' }, h('span', { class: 'label' }, 'birds'), h('span', { class: 'track' }, this.slider, ticks), this.readout),
        this.pauseButton,
        this.xrayButton,
        githubLink(),
      ),
    );
    this.bindSlider();
    parent.append(this.root);
  }

  get hidden(): boolean {
    return this.root.hasAttribute('data-hidden');
  }

  toggleHidden(): void {
    const hidden = !this.hidden;
    this.root.toggleAttribute('data-hidden', hidden);
    // Hidden controls must not stay reachable by Tab.
    this.root.inert = hidden;
  }

  /** Programmatic count change (auto-tune): moves the thumb without counting as user input. */
  setCount(count: number): void {
    this.count = count;
    const p = countToPosition(count, this.options.capacity);
    this.slider.value = String(p);
    this.slider.style.setProperty('--fill', `${p * 100}%`);
    this.slider.setAttribute('aria-valuetext', `${formatCount(count)} birds`);
    this.readout.value = formatCompact(count);
  }

  setPaused(paused: boolean): void {
    this.pauseButton.textContent = paused ? 'play' : 'pause';
    this.pauseButton.setAttribute('aria-label', paused ? 'Play flock' : 'Pause flock');
  }

  setXray(on: boolean): void {
    this.xrayButton.setAttribute('aria-pressed', String(on));
    this.caption.toggleAttribute('data-on', on);
  }

  setProbe(probe: ProbeHeader | null, count: number): void {
    const caption = xrayCaption(probe, count);
    for (const key of Object.keys(caption) as (keyof XrayCaption)[]) {
      if (this.fields[key].textContent !== caption[key]) this.fields[key].textContent = caption[key];
    }
  }

  setStats(view: StatsView, nowMs: number): void {
    if (nowMs - this.lastStatsMs < STATS_INTERVAL_MS) return;
    this.lastStatsMs = nowMs;
    const text = formatStats(view);
    if (text === this.statsText) return;
    this.statsText = text;
    this.stats.textContent = text;
  }

  dismissHint(): void {
    this.hint.classList.add('gone');
  }

  destroy(): void {
    this.root.remove();
  }

  private bindSlider(): void {
    const touched = () => this.options.onSliderTouched();
    this.slider.addEventListener('pointerdown', touched);
    this.slider.addEventListener('input', () => {
      touched();
      this.pick(nearestStop(positionToCount(Number(this.slider.value), this.options.capacity), this.stops));
    });
    this.slider.addEventListener('keydown', (e) => {
      const target = this.keyTarget(e.key);
      if (target === null) return;
      // The native step would nudge the thumb a sliver and snap straight back to the same stop.
      e.preventDefault();
      touched();
      this.pick(target);
    });
  }

  private keyTarget(key: string): number | null {
    switch (key) {
      case 'ArrowRight':
      case 'ArrowUp':
        return stepStop(this.count, this.stops, 1);
      case 'ArrowLeft':
      case 'ArrowDown':
        return stepStop(this.count, this.stops, -1);
      case 'PageUp':
        return stepStop(this.count, this.stops, 3);
      case 'PageDown':
        return stepStop(this.count, this.stops, -3);
      case 'Home':
        return this.stops[0];
      case 'End':
        return this.stops[this.stops.length - 1];
      default:
        return null;
    }
  }

  private pick(count: number): void {
    const changed = count !== this.count;
    // Always rewrite the thumb, so a drag visibly snaps from stop to stop.
    this.setCount(count);
    if (changed) this.options.onCount(count);
  }
}
