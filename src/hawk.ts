import type { Camera } from './camera';
import { ROOST_RADIUS } from './config';
import { v3, type Vec3 } from './math';

/** Seconds without pointer input before the autopilot takes the hawk back. */
export const IDLE_S = 3;
/** Following a pointer: tight enough to feel attached to the cursor, loose enough to read as flight. */
const POINTER_SMOOTH_S = 0.1;
const AUTOPILOT_SMOOTH_S = 0.06;
/** Reported speed range. Below the floor the hawk keeps its last heading instead of snapping to a
 *  default pose; above the cap a flicked mouse would read to the birds as a teleport, not a dive. */
const MIN_SPEED = 0.5;
const MAX_SPEED = 120;

const TAU = Math.PI * 2;
const R = ROOST_RADIUS;

/** Autopilot pass speed in world units/s: comfortably faster than the birds, so they scatter. */
const PASS_SPEED: readonly [number, number] = [30, 48];
const WOBBLE = 3;
const WOBBLE_HZ = 0.35;

/**
 * Critically damped spring toward `target` (Game Programming Gems 4, "Critically Damped Ease-In/Out
 * Smoothing"): no oscillation, stable at any dt, and it produces a velocity as a by-product.
 * Settles in roughly `smoothTime` seconds.
 */
export function smoothDamp(pos: Vec3, vel: Vec3, target: Vec3, smoothTime: number, dt: number): { pos: Vec3; vel: Vec3 } {
  const omega = 2 / smoothTime;
  const x = omega * dt;
  const decay = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x); // ≈ exp(-x)
  const outPos: Vec3 = [0, 0, 0];
  const outVel: Vec3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const change = pos[i] - target[i];
    const temp = (vel[i] + omega * change) * dt;
    outVel[i] = (vel[i] - omega * temp) * decay;
    outPos[i] = target[i] + (change + temp) * decay;
  }
  return { pos: outPos, vel: outVel };
}

/** Small, fast, seedable PRNG (mulberry32): recordings need the same "random" flight every run. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Integer lattice hash in [-1, 1] (murmur3 finalizer). */
function latticeGradient(seed: number, i: number): number {
  let h = Math.imul(i, 0x9e3779b1) ^ Math.imul(seed, 0x85ebca77);
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return ((h >>> 0) / 4294967295) * 2 - 1;
}

/** 1D gradient noise in [-1, 1]: smooth (C2), deterministic per seed, with no period to spot. */
export function noise1(seed: number, x: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const fade = f * f * f * (f * (f * 6 - 15) + 10);
  const a = latticeGradient(seed, i) * f;
  const b = latticeGradient(seed, i + 1) * (f - 1);
  return 2 * (a + (b - a) * fade);
}

function shellPoint(azimuth: number, elevation: number, radiusScale: number): Vec3 {
  const r = R * radiusScale;
  const flat = Math.cos(elevation) * r;
  return [Math.sin(azimuth) * flat, Math.sin(elevation) * r, Math.cos(azimuth) * flat];
}

/** Point on the time-parameterized Catmull-Rom spline through `p`, on the leg from i to i + 1. */
function splineAt(p: readonly Vec3[], t: readonly number[], i: number, time: number): Vec3 {
  const d = t[i + 1] - t[i];
  const u = (time - t[i]) / d;
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = 3 * u2 - 2 * u3;
  const h11 = u3 - u2;
  // Tangents are per second (then scaled to this leg), so legs of different lengths join without a
  // jolt in velocity; uniform Catmull-Rom would visibly speed up and brake at every waypoint.
  const m0 = v3.scale(v3.sub(p[i + 1], p[i - 1]), d / (t[i + 1] - t[i - 1]));
  const m1 = v3.scale(v3.sub(p[i + 2], p[i]), d / (t[i + 2] - t[i]));
  const out: Vec3 = [0, 0, 0];
  for (let k = 0; k < 3; k++) out[k] = h00 * p[i][k] + h10 * m0[k] + h01 * p[i + 1][k] + h11 * m1[k];
  return out;
}

type Leg = 'center' | 'exit' | 'turn';

/**
 * The idle hawk's flight plan: repeated hunting passes. Each pass enters from a shell around the
 * roost, cuts through a random spot in the body of the flock, leaves roughly opposite, then banks
 * around the outside to line up the next pass from a new direction. Some entries start high, which
 * turns the pass into a dive. Waypoints come from a seeded PRNG and are joined by a spline, with a
 * little smooth noise on top: deterministic per seed, yet nothing visibly repeats.
 * Positions are relative to the roost center, so the hunt follows the flock as it wanders.
 */
export class Autopilot {
  private readonly rng: () => number;
  private readonly noiseSeeds: readonly [number, number, number];
  private points: Vec3[] = [];
  private times: number[] = [];
  private nextLeg: Leg = 'center';
  /** Azimuth (around +y) of the latest waypoint on the outer shell. */
  private azimuth = 0;
  private passSpeed = 0;
  private diving = false;

  constructor(seed: number) {
    this.rng = mulberry32(seed);
    const int = () => Math.floor(this.rng() * 2 ** 31);
    this.noiseSeeds = [int(), int(), int()];
    // Open mid-dive at the edge of the flock, so the first frames already show it parting.
    const entry = shellPoint(this.rng() * TAU, this.between(0.35, 0.7), 0.85);
    this.restart(0, entry, v3.scale(v3.norm(entry), -this.between(...PASS_SPEED)));
  }

  /** Pick up from the hawk's current state (e.g. when the user lets go) and head into a new pass. */
  restart(t: number, from: Vec3, vel: Vec3): void {
    // Anchor net of the wobble, so offset(t) starts exactly at `from` and the handoff can't twitch.
    const anchor = v3.sub(from, this.wobble(t));
    // A phantom waypoint behind the hawk bends the start of the spline toward its current heading.
    const lead = 0.3;
    this.points = [v3.sub(anchor, v3.scale(vel, lead)), anchor];
    this.times = [t - lead, t];
    this.azimuth = Math.atan2(from[0], from[2]);
    this.diving = from[1] > 0.3 * R;
    this.passSpeed = this.between(...PASS_SPEED);
    this.nextLeg = 'center';
  }

  /** Position relative to the roost center at time `t` (non-decreasing between restarts). */
  offset(t: number): Vec3 {
    while (this.times.length < 4 || this.times[this.times.length - 2] <= t) this.extend();
    let i = 1;
    while (this.times[i + 1] <= t) i++;
    if (i > 1) {
      // The spline only needs one waypoint behind the current leg; forget the rest.
      this.points.splice(0, i - 1);
      this.times.splice(0, i - 1);
      i = 1;
    }
    return v3.add(splineAt(this.points, this.times, i, t), this.wobble(t));
  }

  private extend(): void {
    const from = this.points[this.points.length - 1];
    const [to, speed] = this.planLeg();
    const duration = Math.min(4, Math.max(0.5, v3.len(v3.sub(to, from)) / speed));
    this.points.push(to);
    this.times.push(this.times[this.times.length - 1] + duration);
  }

  private planLeg(): [Vec3, number] {
    switch (this.nextLeg) {
      case 'center': {
        // Through the body of the flattened flock, rarely along the same line twice.
        this.nextLeg = 'exit';
        const a = this.rng() * TAU;
        const r = 0.45 * R * Math.sqrt(this.rng());
        const point: Vec3 = [Math.sin(a) * r, this.between(-0.16, 0.16) * R, Math.cos(a) * r];
        return [point, this.passSpeed * (this.diving ? 1.25 : 1)];
      }
      case 'exit': {
        this.nextLeg = 'turn';
        this.azimuth += Math.PI + this.between(-1, 1);
        const elevation = this.diving ? this.between(-0.35, 0.05) : this.between(-0.2, 0.45);
        return [shellPoint(this.azimuth, elevation, this.between(1.1, 1.4)), this.passSpeed];
      }
      case 'turn': {
        // Bank around the outside to line up the next pass, slower through the turn.
        this.nextLeg = 'center';
        const turnSpeed = this.passSpeed * 0.75;
        this.azimuth += (this.rng() < 0.5 ? -1 : 1) * this.between(0.7, 1.5);
        const roll = this.rng();
        this.diving = roll < 0.4;
        const elevation = this.diving
          ? this.between(0.55, 0.95)
          : roll < 0.85
            ? this.between(-0.1, 0.35)
            : this.between(-0.45, -0.2);
        this.passSpeed = this.between(...PASS_SPEED);
        return [shellPoint(this.azimuth, elevation, this.between(1.1, 1.35)), turnSpeed];
      }
    }
  }

  private wobble(t: number): Vec3 {
    const x = t * WOBBLE_HZ;
    const [a, b, c] = this.noiseSeeds;
    return [noise1(a, x) * WOBBLE, noise1(b, x) * WOBBLE * 0.6, noise1(c, x) * WOBBLE];
  }

  private between(lo: number, hi: number): number {
    return lo + (hi - lo) * this.rng();
  }
}

/**
 * The hawk the flock flees from. It follows the pointer (or a dragging finger) while there is
 * input, and hands itself to the Autopilot after IDLE_S seconds without any. Both modes feed the
 * same critically damped follow, so switching between them never jumps.
 * Time comes only from update(dt), which keeps recordings deterministic and pauses idle detection
 * along with the simulation.
 */
export class Hawk {
  pos: Vec3;
  private vel: Vec3;
  private heading: Vec3;
  private clock = 0;
  private readonly autopilot: Autopilot;
  private piloted = true;
  private pointer: { x: number; y: number } | null = null;
  private readonly touches = new Set<number>();
  private lastInput = -Infinity;
  /** Called once, on the first pointer or touch input (the HUD fades its hint). */
  onFirstInput: (() => void) | null = null;

  constructor(seed: number, roost: Vec3) {
    this.autopilot = new Autopilot(seed);
    const p0 = this.autopilot.offset(0);
    const p1 = this.autopilot.offset(1 / 60);
    this.pos = v3.add(roost, p0);
    this.vel = v3.scale(v3.sub(p1, p0), 60);
    this.heading = v3.norm(this.vel);
  }

  /** True while the user, not the autopilot, is flying the hawk. */
  get steered(): boolean {
    return this.pointer !== null && (this.touches.size > 0 || this.clock - this.lastInput < IDLE_S);
  }

  /** World-space velocity for the simulation and renderer, kept within a believable speed range. */
  get velocity(): Vec3 {
    const speed = v3.len(this.vel);
    if (speed < MIN_SPEED) return v3.scale(this.heading, MIN_SPEED);
    return speed > MAX_SPEED ? v3.scale(this.vel, MAX_SPEED / speed) : this.vel;
  }

  /** Pointer position over the canvas, normalized to [0, 1] (0, 0 = top-left). */
  input(x01: number, y01: number): void {
    this.pointer = { x: x01, y: y01 };
    this.lastInput = this.clock;
    const first = this.onFirstInput;
    this.onFirstInput = null;
    first?.();
  }

  update(dt: number, camera: Camera, roost: Vec3): void {
    this.clock += dt;
    const pointer = this.steered ? this.pointer : null;
    let target: Vec3;
    if (pointer) {
      this.piloted = false;
      target = camera.screenToPlane(pointer.x, pointer.y, roost);
    } else {
      if (!this.piloted) {
        this.autopilot.restart(this.clock, v3.sub(this.pos, roost), this.vel);
        this.piloted = true;
      }
      target = v3.add(roost, this.autopilot.offset(this.clock));
    }
    const next = smoothDamp(this.pos, this.vel, target, pointer ? POINTER_SMOOTH_S : AUTOPILOT_SMOOTH_S, dt);
    this.pos = next.pos;
    this.vel = next.vel;
    const speed = v3.len(this.vel);
    if (speed >= MIN_SPEED) this.heading = v3.scale(this.vel, 1 / speed);
  }

  /**
   * Steer from pointer events on `surface`: mouse and pen on hover, touch while a finger is down.
   * Returns a function that removes the listeners.
   */
  listen(surface: HTMLElement): () => void {
    const at = (e: PointerEvent): void => {
      const r = surface.getBoundingClientRect();
      this.input((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    };
    const move = (e: PointerEvent): void => {
      if (e.pointerType !== 'touch' || this.touches.has(e.pointerId)) at(e);
    };
    const down = (e: PointerEvent): void => {
      if (e.pointerType === 'touch') this.touches.add(e.pointerId);
      at(e);
    };
    const up = (e: PointerEvent): void => {
      if (!this.touches.delete(e.pointerId)) return;
      this.lastInput = this.clock; // the idle countdown starts when the last finger lifts
    };
    // Switching apps or losing focus can swallow pointerup/cancel. Start
    // the normal idle handoff so a stale finger cannot hold the hawk forever.
    const releaseTouches = (): void => {
      if (!this.touches.size) return;
      this.touches.clear();
      this.lastInput = this.clock;
    };
    const doc = surface.ownerDocument;
    const onVisibility = (): void => {
      if (doc.hidden) releaseTouches();
    };
    // iOS Safari still pinch-zooms the page through gesture events; touch-action alone doesn't stop it.
    const noZoom = (e: Event): void => e.preventDefault();

    surface.addEventListener('pointermove', move);
    surface.addEventListener('pointerdown', down);
    surface.addEventListener('pointerup', up);
    surface.addEventListener('pointercancel', up);
    surface.addEventListener('lostpointercapture', up);
    doc.defaultView?.addEventListener('blur', releaseTouches);
    doc.addEventListener('visibilitychange', onVisibility);
    doc.addEventListener('gesturestart', noZoom);
    return () => {
      surface.removeEventListener('pointermove', move);
      surface.removeEventListener('pointerdown', down);
      surface.removeEventListener('pointerup', up);
      surface.removeEventListener('pointercancel', up);
      surface.removeEventListener('lostpointercapture', up);
      doc.defaultView?.removeEventListener('blur', releaseTouches);
      doc.removeEventListener('visibilitychange', onVisibility);
      doc.removeEventListener('gesturestart', noZoom);
      releaseTouches();
    };
  }
}
