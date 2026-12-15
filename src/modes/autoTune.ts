import { trimmedMean } from './stats';

/** Where tuning starts: a quarter of desktop capacity, two doublings from the full million. */
export const AUTO_TUNE_START = 262_144;

export interface AutoTuneOptions {
  capacity: number;
  /** First count tried; default min(capacity, AUTO_TUNE_START). */
  start?: number;
  minCount?: number;
  targetFps?: number;
  /** Seconds of (unpaused) frames after which the count is final. */
  budgetS?: number;
  /** Longer first settle: shader compilation and page-load work make the opening frames unrepresentative. */
  firstSettleS?: number;
  settleS?: number;
  measureS?: number;
}

const DEFAULTS = {
  minCount: 16_384,
  targetFps: 55,
  budgetS: 6,
  firstSettleS: 1,
  settleS: 0.35,
  measureS: 0.75,
};

/** Halving the flock must speed frames up by at least this much before we blame the GPU, not the display. */
const HALVING_GAIN = 0.85;
/** Once the display is the limit, frames within this factor of its own interval count as keeping up. */
const DISPLAY_SLACK = 1.1;
const TRIM = 0.1;
const MIN_SAMPLES = 4;

type Phase = 'settling' | 'measuring' | 'done';

/**
 * Picks this machine's bird count during the first few seconds: measure, double while frames hold
 * about 55+ fps, halve while they don't. It reads rAF frame intervals, so a 120 Hz display just shows
 * more headroom, and a display that caps rAF under 55 fps (30 Hz low-power modes, 50 Hz panels) is
 * recognized when halving the flock doesn't make frames any faster.
 *
 * Pure state machine: feed it frame intervals, apply the counts it returns.
 */
export class AutoTune {
  count: number;
  private phase: Phase = 'settling';
  private readonly o: Required<AutoTuneOptions>;
  private elapsed = 0;
  private phaseTime = 0;
  private settleFor: number;
  private window: number[] = [];
  /** Trimmed-mean frame interval (seconds) measured at each count tried. */
  private readonly measured = new Map<number, number>();
  /** Frame interval the display itself imposes, once we've caught it limiting us. */
  private displayFloor = 0;

  constructor(options: AutoTuneOptions) {
    this.o = { ...DEFAULTS, start: Math.min(options.capacity, AUTO_TUNE_START), ...options };
    this.count = Math.min(this.o.start, this.o.capacity);
    this.settleFor = this.o.firstSettleS;
  }

  get done(): boolean {
    return this.phase === 'done';
  }

  /** The user took over (touched the slider): keep whatever count is live. */
  stop(): void {
    this.phase = 'done';
  }

  /** Throw away the measurement in progress (after a pause or a hidden tab) and settle again. */
  resettle(): void {
    if (this.phase === 'done') return;
    this.enter('settling', this.o.settleS);
  }

  /** Feed one frame interval in seconds. Returns a new count to apply, or null. */
  sample(intervalS: number): number | null {
    if (this.phase === 'done' || !(intervalS > 0) || intervalS > 1) return null;
    this.elapsed += intervalS;
    this.phaseTime += intervalS;
    const late = this.elapsed >= this.o.budgetS;

    if (this.phase === 'settling') {
      // Out of time before measuring this count: fall back to the best one we know holds up.
      if (late) return this.finish(this.bestGood() ?? this.count);
      if (this.phaseTime >= this.settleFor) this.enter('measuring', 0);
      return null;
    }

    this.window.push(intervalS);
    const enough = this.phaseTime >= this.o.measureS && this.window.length >= MIN_SAMPLES;
    if (!enough && !late) return null;
    if (this.window.length < MIN_SAMPLES) return this.finish(this.bestGood() ?? this.count);
    this.measured.set(this.count, trimmedMean(this.window, TRIM));
    return this.decide(late);
  }

  private decide(late: boolean): number | null {
    const c = this.count;
    const above = this.measured.get(c * 2);
    if (!this.isGood(c) && above !== undefined && this.measured.get(c)! > above * HALVING_GAIN) {
      this.displayFloor = Math.max(this.measured.get(c)!, above);
    }

    const best = this.bestGood();
    if (best === null) {
      const down = c / 2;
      if (down < this.o.minCount) return this.finish(c);
      return late ? this.finish(down) : this.moveTo(down);
    }
    const up = best * 2;
    if (up <= this.o.capacity && !this.measured.has(up) && !late) return this.moveTo(up);
    return this.finish(best);
  }

  private isGood(count: number): boolean {
    const m = this.measured.get(count);
    const budget = Math.max(1 / this.o.targetFps, this.displayFloor * DISPLAY_SLACK);
    return m !== undefined && m <= budget;
  }

  private bestGood(): number | null {
    let best: number | null = null;
    for (const count of this.measured.keys()) {
      if (this.isGood(count) && (best === null || count > best)) best = count;
    }
    return best;
  }

  private moveTo(count: number): number {
    this.count = count;
    this.enter('settling', this.o.settleS);
    return count;
  }

  private finish(count: number): number | null {
    this.phase = 'done';
    if (count === this.count) return null;
    this.count = count;
    return count;
  }

  private enter(phase: Phase, settleFor: number): void {
    this.phase = phase;
    this.phaseTime = 0;
    this.settleFor = settleFor;
    this.window = [];
  }
}
