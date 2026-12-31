import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/camera';
import { ROOST_RADIUS } from '../../src/config';
import { Autopilot, Hawk, IDLE_S, mulberry32, noise1, smoothDamp } from '../../src/hawk';
import { v3, type Vec3 } from '../../src/math';

const DT = 1 / 60;
const ORIGIN: Vec3 = [0, 0, 0];

describe('smoothDamp', () => {
  it('settles on the target from rest without overshooting', () => {
    let state = { pos: [0, 0, 0] as Vec3, vel: [0, 0, 0] as Vec3 };
    let peak = 0;
    for (let i = 0; i < 60; i++) {
      state = smoothDamp(state.pos, state.vel, [10, -4, 2], 0.2, DT);
      peak = Math.max(peak, state.pos[0]);
    }
    expect(peak).toBeLessThanOrEqual(10);
    expect(v3.len(v3.sub(state.pos, [10, -4, 2]))).toBeLessThan(0.01);
    expect(v3.len(state.vel)).toBeLessThan(0.1);
  });

  it('reports a velocity that matches its motion', () => {
    const a = smoothDamp([0, 0, 0], [0, 0, 0], [10, 0, 0], 0.2, DT);
    const b = smoothDamp(a.pos, a.vel, [10, 0, 0], 0.2, DT);
    expect(b.vel[0]).toBeGreaterThan(0);
    expect(b.vel[0]).toBeCloseTo((b.pos[0] - a.pos[0]) / DT, -1);
  });

  it('stays stable with long frames', () => {
    let state = { pos: [0, 0, 0] as Vec3, vel: [0, 0, 0] as Vec3 };
    for (let i = 0; i < 30; i++) state = smoothDamp(state.pos, state.vel, [100, 0, 0], 0.05, 1 / 10);
    expect(Math.abs(state.pos[0] - 100)).toBeLessThan(1e-3);
  });

  it('does not move what is already there', () => {
    expect(smoothDamp([1, 2, 3], [0, 0, 0], [1, 2, 3], 0.1, DT)).toEqual({ pos: [1, 2, 3], vel: [0, 0, 0] });
  });
});

describe('seeded randomness', () => {
  it('mulberry32 is deterministic and spread over [0, 1)', () => {
    const a = mulberry32(1);
    const b = mulberry32(1);
    const xs = Array.from({ length: 1000 }, () => a());
    expect(xs).toEqual(Array.from({ length: 1000 }, () => b()));
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    expect(xs.reduce((s, x) => s + x, 0) / xs.length).toBeCloseTo(0.5, 1);
    expect(mulberry32(2)()).not.toBe(mulberry32(1)());
  });

  it('noise1 is bounded, smooth and seed-dependent', () => {
    let prev = noise1(7, 0);
    for (let x = 0.01; x < 50; x += 0.01) {
      const n = noise1(7, x);
      expect(Math.abs(n)).toBeLessThanOrEqual(1);
      expect(Math.abs(n - prev)).toBeLessThan(0.05);
      prev = n;
    }
    expect(noise1(7, 3.3)).toBe(noise1(7, 3.3));
    expect(noise1(7, 3.3)).not.toBe(noise1(8, 3.3));
  });
});

function flight(seed: number, seconds: number): Vec3[] {
  const pilot = new Autopilot(seed);
  return Array.from({ length: Math.round(seconds / DT) }, (_, i) => pilot.offset(i * DT));
}

describe('Autopilot', () => {
  it('flies the same path for the same seed, and a different one otherwise', () => {
    expect(flight(1, 10)).toEqual(flight(1, 10));
    expect(flight(2, 10)[300]).not.toEqual(flight(1, 10)[300]);
  });

  it('moves smoothly at hawk speed', () => {
    const path = flight(1, 60);
    for (let i = 1; i < path.length; i++) {
      const speed = v3.len(v3.sub(path[i], path[i - 1])) / DT;
      expect(speed).toBeLessThan(110);
    }
  });

  it('stays around the roost', () => {
    for (const seed of [1, 2, 3, 4]) {
      for (const p of flight(seed, 60)) expect(v3.len(p)).toBeLessThan(2 * ROOST_RADIUS);
    }
  });

  it('keeps diving through the flock from different directions', () => {
    const path = flight(3, 90);
    const passes: Vec3[] = [];
    let inside = false;
    for (let i = 1; i < path.length; i++) {
      const near = v3.len(path[i]) < 0.6 * ROOST_RADIUS;
      if (near && !inside) passes.push(v3.norm(v3.sub(path[i], path[i - 1])));
      inside = near;
    }
    expect(passes.length).toBeGreaterThanOrEqual(10);
    // Headings into the flock vary: not one repeated line.
    const azimuths = passes.map((d) => Math.atan2(d[0], d[2]));
    const spread = Math.max(...azimuths) - Math.min(...azimuths);
    expect(spread).toBeGreaterThan(Math.PI);
    // And some passes come in steeply from above.
    expect(passes.some((d) => d[1] < -0.35)).toBe(true);
  });

  it('opens already heading into the flock', () => {
    const [p0, p1] = flight(1, 2 / 60);
    expect(v3.len(p1)).toBeLessThan(v3.len(p0));
  });

  it('continues from where it is told to restart', () => {
    const pilot = new Autopilot(5);
    pilot.offset(3);
    const from: Vec3 = [30, 5, -10];
    pilot.restart(4, from, [-20, 0, 5]);
    expect(v3.len(v3.sub(pilot.offset(4), from))).toBeLessThan(1e-9);
  });
});

describe('Hawk', () => {
  const camera = new Camera();

  it('follows the pointer onto the roost plane', () => {
    const hawk = new Hawk(1, ORIGIN);
    hawk.input(0.5, 0.5);
    for (let i = 0; i < 60; i++) hawk.update(DT, camera, ORIGIN);
    const target = camera.screenToPlane(0.5, 0.5, ORIGIN);
    expect(v3.len(v3.sub(hawk.pos, target))).toBeLessThan(0.5);
    expect(hawk.steered).toBe(true);
  });

  it('returns to the autopilot after the idle timeout', () => {
    const hawk = new Hawk(1, ORIGIN);
    hawk.input(0.2, 0.3);
    const frames = Math.ceil((IDLE_S + 1) / DT);
    for (let i = 0; i < frames; i++) hawk.update(DT, camera, ORIGIN);
    expect(hawk.steered).toBe(false);
    const parked = camera.screenToPlane(0.2, 0.3, ORIGIN);
    expect(v3.len(v3.sub(hawk.pos, parked))).toBeGreaterThan(5);
  });

  it('hands back to the autopilot without a jump', () => {
    const hawk = new Hawk(1, ORIGIN);
    hawk.input(0.7, 0.4);
    for (let i = 0; i < 60; i++) hawk.update(DT, camera, ORIGIN); // parked under the pointer
    let prev = hawk.pos;
    for (let i = 0; i < 60 * (IDLE_S + 2); i++) {
      hawk.update(DT, camera, ORIGIN);
      expect(v3.len(v3.sub(hawk.pos, prev))).toBeLessThan(2.5);
      prev = hawk.pos;
    }
    expect(hawk.steered).toBe(false);
  });

  it('accelerates toward a new pointer instead of teleporting', () => {
    const hawk = new Hawk(1, ORIGIN);
    const start = hawk.pos;
    hawk.input(0.95, 0.05);
    hawk.update(DT, camera, ORIGIN);
    const target = camera.screenToPlane(0.95, 0.05, ORIGIN);
    expect(v3.len(v3.sub(hawk.pos, start))).toBeLessThan(0.15 * v3.len(v3.sub(target, start)));
  });

  it('always reports a usable, bounded velocity', () => {
    const hawk = new Hawk(1, ORIGIN);
    hawk.input(0.5, 0.5);
    for (let i = 0; i < 240; i++) hawk.update(DT, camera, ORIGIN); // parked under a still pointer
    expect(v3.len(hawk.velocity)).toBeGreaterThan(0.1);
    hawk.input(0, 0);
    hawk.update(DT, camera, ORIGIN);
    hawk.input(1, 1);
    hawk.update(DT, camera, ORIGIN);
    expect(v3.len(hawk.velocity)).toBeLessThanOrEqual(120 + 1e-9);
  });

  it('tells the page about the first input exactly once', () => {
    const hawk = new Hawk(1, ORIGIN);
    let calls = 0;
    hawk.onFirstInput = () => calls++;
    hawk.input(0.1, 0.1);
    hawk.input(0.2, 0.2);
    expect(calls).toBe(1);
  });
});

describe('touch handoff to autopilot', () => {
  const camera = new Camera();

  function setup() {
    const view = new EventTarget();
    const doc = Object.assign(new EventTarget(), { defaultView: view, hidden: false });
    const surface = Object.assign(new EventTarget(), {
      ownerDocument: doc,
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 320, height: 180 }),
    });
    const hawk = new Hawk(1, ORIGIN);
    const stop = hawk.listen(surface as unknown as HTMLElement);
    function touch(type: string, pointerId = 1) {
      surface.dispatchEvent(Object.assign(new Event(type), { pointerId, pointerType: 'touch', clientX: 50, clientY: 40 }));
    }
    function idle() {
      for (let i = 0; i < (IDLE_S + 1) / DT; i++) hawk.update(DT, camera, ORIGIN);
    }
    return { hawk, view, doc, touch, idle, stop };
  }

  it.each(['blur', 'hidden', 'detach'])('releases a held touch after %s even without pointerup', (reason) => {
    const { hawk, view, doc, touch, idle, stop } = setup();
    touch('pointerdown');
    idle();
    expect(hawk.steered).toBe(true);
    if (reason === 'blur') view.dispatchEvent(new Event('blur'));
    if (reason === 'hidden') {
      doc.hidden = true;
      doc.dispatchEvent(new Event('visibilitychange'));
    }
    if (reason === 'detach') stop();
    idle();
    touch('pointermove');
    expect(hawk.steered).toBe(false);
    stop();
  });

  it('keeps other fingers in control until the last captured pointer is lost', () => {
    const { hawk, touch, idle, stop } = setup();
    touch('pointerdown', 1);
    touch('pointerdown', 2);
    touch('lostpointercapture', 1);
    idle();
    expect(hawk.steered).toBe(true);
    touch('lostpointercapture', 2);
    expect(hawk.steered).toBe(true);
    idle();
    expect(hawk.steered).toBe(false);
    stop();
  });
});
