import { CAMERA_DISTANCE, CAMERA_FAR, CAMERA_FOV_Y, CAMERA_NEAR } from './config';
import { lookAt, multiply, perspective, v3, type Mat4, type Vec3 } from './math';

const ORBIT_TARGET: Vec3 = [0, 4, 0];

/**
 * Slowly orbiting perspective camera looking at the roost.
 * `update(time)` advances the orbit; `screenRay` maps a pointer to a world ray.
 * `focus` blends the view from the whole flock to a close-up of `focusPoint` (the X-ray probe),
 * keeping the orbit's viewing direction so the move reads as a dolly, not a cut.
 */
export class Camera {
  position: Vec3 = [0, 0, CAMERA_DISTANCE];
  target: Vec3 = [...ORBIT_TARGET];
  readonly up: Vec3 = [0, 1, 0];
  fovY = CAMERA_FOV_Y;
  aspect = 16 / 9;
  near = CAMERA_NEAR;
  far = CAMERA_FAR;

  /** Radians per second of auto-orbit. 0 freezes the camera (used by recordings). */
  orbitSpeed = 0.035;

  /** 0 = frame the whole roost, 1 = close-up of `focusPoint`. The caller eases it. */
  focus = 0;
  focusPoint: Vec3 = [...ORBIT_TARGET];
  /** Camera-to-focusPoint distance at focus = 1. */
  focusDistance = 40;

  view: Mat4 = new Float32Array(16);
  proj: Mat4 = new Float32Array(16);
  viewProj: Mat4 = new Float32Array(16);

  constructor() {
    this.update(0);
  }

  setAspect(aspect: number): void {
    this.aspect = aspect;
  }

  update(time: number): void {
    // On narrow (portrait) screens pull back so the flock still fits horizontally.
    const portraitBoost = this.aspect < 1 ? Math.min(1.9, 1 / this.aspect) : 1;
    const dist = CAMERA_DISTANCE * portraitBoost;
    const a = time * this.orbitSpeed;
    const height = 18 + 6 * Math.sin(time * 0.05);
    const orbit: Vec3 = [Math.sin(a) * dist, height, Math.cos(a) * dist];
    if (this.focus > 0) {
      const away = v3.norm(v3.sub(orbit, ORBIT_TARGET));
      const close = v3.add(this.focusPoint, v3.scale(away, this.focusDistance * portraitBoost));
      this.position = v3.lerp(orbit, close, this.focus);
      this.target = v3.lerp(ORBIT_TARGET, this.focusPoint, this.focus);
    } else {
      this.position = orbit;
      this.target = [...ORBIT_TARGET];
    }
    this.view = lookAt(this.position, this.target, this.up);
    this.proj = perspective(this.fovY, this.aspect, this.near, this.far);
    this.viewProj = multiply(this.proj, this.view);
  }

  /** Unit vector the camera looks along. */
  forward(): Vec3 {
    return v3.norm(v3.sub(this.target, this.position));
  }

  /**
   * World-space ray through a point on screen.
   * @param x01 0 = left edge, 1 = right edge
   * @param y01 0 = top edge, 1 = bottom edge
   */
  screenRay(x01: number, y01: number): { origin: Vec3; dir: Vec3 } {
    const f = this.forward();
    const right = v3.norm(v3.cross(f, this.up));
    const up = v3.cross(right, f);
    const t = Math.tan(this.fovY / 2);
    const nx = (x01 * 2 - 1) * t * this.aspect;
    const ny = (1 - y01 * 2) * t;
    const dir = v3.norm(v3.add(f, v3.add(v3.scale(right, nx), v3.scale(up, ny))));
    return { origin: [...this.position] as Vec3, dir };
  }

  /** Intersect a screen ray with the plane through `point` facing the camera. */
  screenToPlane(x01: number, y01: number, point: Vec3): Vec3 {
    const { origin, dir } = this.screenRay(x01, y01);
    const n = this.forward();
    const denom = v3.dot(dir, n);
    const t = Math.abs(denom) < 1e-6 ? 0 : v3.dot(v3.sub(point, origin), n) / denom;
    return v3.add(origin, v3.scale(dir, t));
  }
}
