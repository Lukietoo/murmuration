/**
 * CPU reference implementations of the simulation kernels, for tests/sim.
 *
 * Arithmetic that decides *which* cells or birds take part (cell assignment, mirror side, culling,
 * the perception test) is rounded to f32 at every operation, as on the GPU, so discrete results
 * (counts, candidate and neighbor lists) can be compared exactly. Forces are computed in f64 and
 * compared with a tolerance.
 */
import type { Vec3 } from '../math';
import { NO_BIRD, type SimParams } from './layout';
import { SIM_TUNING } from './simulation';

const f32 = Math.fround;

/** Grid cell of a position (cellCoord in common.wgsl). */
export function cellCoord(p: SimParams, x: number, y: number, z: number): Vec3 {
  const axis = (v: number, origin: number) =>
    Math.min(p.gridDim - 1, Math.max(0, Math.floor(f32(f32(v - origin) / p.cellSize))));
  return [axis(x, p.gridOrigin[0]), axis(y, p.gridOrigin[1]), axis(z, p.gridOrigin[2])];
}

export function cellIndex(p: SimParams, c: Vec3): number {
  return c[0] + p.gridDim * (c[1] + p.gridDim * c[2]);
}

export function exclusiveScan(values: Uint32Array): Uint32Array {
  const out = new Uint32Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    out[i] = sum;
    sum = (sum + values[i]) >>> 0;
  }
  return out;
}

/** Birds per cell for the first `count` entries of an array<vec4f> of positions. */
export function countCells(p: SimParams, pos: Float32Array, count: number): Uint32Array {
  const counts = new Uint32Array(p.cellCount);
  for (let i = 0; i < count; i++) {
    counts[cellIndex(p, cellCoord(p, pos[i * 4], pos[i * 4 + 1], pos[i * 4 + 2]))]++;
  }
  return counts;
}

/** VISIT_ORDER and ORDER_STREAM in neighbors.wgsl. */
const VISIT_ORDER: readonly Vec3[] = [
  [0, 0, 0],
  [1, 0, 0], [0, 1, 0], [0, 0, 1],
  [1, 1, 0], [1, 0, 1], [0, 1, 1],
  [1, 1, 1],
  [-1, 0, 0], [0, -1, 0], [0, 0, -1],
  [1, -1, 0], [-1, 1, 0], [1, 0, -1], [-1, 0, 1], [0, 1, -1], [0, -1, 1],
  [1, 1, -1], [1, -1, 1], [-1, 1, 1],
  [-1, -1, 0], [-1, 0, -1], [0, -1, -1],
  [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
  [-1, -1, -1],
];
const ORDER_STREAM = 0x4f524452;

export interface NeighborSearchResult {
  candidates: number;
  used: number;
  /** Sorted indices of the neighbors, in the order the search found them. */
  neighbors: number[];
}

/**
 * Replays the GPU neighbor search (neighbors.wgsl) for the bird at sorted index `self`, using
 * `p.frame` for the per-step vertical shift, over sorted positions and the cell tables read back
 * from the GPU. Same anchor, order, culling and caps.
 */
export function neighborSearch(
  p: SimParams,
  self: number,
  sortedPos: Float32Array,
  cellStart: Uint32Array,
  cellCounts: Uint32Array,
): NeighborSearchResult {
  const size = p.cellSize;
  const pos: Vec3 = [sortedPos[self * 4], sortedPos[self * 4 + 1], sortedPos[self * 4 + 2]];
  const cell = cellCoord(p, ...pos);
  const shift = f32((random3(cellIndex(p, cell), p.frame, ORDER_STREAM)[1] - 0.5) * size);
  const shifted: Vec3 = [pos[0], f32(pos[1] + shift), pos[2]];
  const anchorCell = cellCoord(p, ...shifted);
  const anchor: number[] = [];
  const toward: number[] = [];
  const belowGap2: number[] = [];
  const aboveGap2: number[] = [];
  for (let a = 0; a < 3; a++) {
    const lo = f32(p.gridOrigin[a] + f32(cell[a] * size));
    const below = Math.max(f32(pos[a] - lo), 0);
    const above = Math.max(f32(f32(lo + size) - pos[a]), 0);
    belowGap2.push(f32(below * below));
    aboveGap2.push(f32(above * above));
    anchor.push(Math.min(1, Math.max(-1, anchorCell[a] - cell[a])));
    const anchorLo = f32(p.gridOrigin[a] + f32((cell[a] + anchor[a]) * size));
    toward.push(f32(f32(anchorLo + size) - shifted[a]) < f32(shifted[a] - anchorLo) ? 1 : -1);
  }
  const steps = anchor.every((d) => d === 0) ? 27 : 54;
  const radius2 = f32(p.perception * p.perception);
  const result: NeighborSearchResult = { candidates: 0, used: 0, neighbors: [] };
  const done = () => result.used >= p.maxNeighbors || result.candidates >= p.maxCandidates;

  for (let k = 0; k < steps && !done(); k++) {
    const step = VISIT_ORDER[k % 27];
    const offset = [0, 1, 2].map((a) => (k < 27 ? anchor[a] : 0) + step[a] * toward[a]);
    if (k < 27 ? offset.some((o) => Math.abs(o) > 1) : !offset.some((o, a) => anchor[a] !== 0 && o === -anchor[a])) continue;
    const coord = [0, 1, 2].map((a) => cell[a] + offset[a]) as Vec3;
    if (coord.some((c) => c < 0 || c >= p.gridDim)) continue;
    const gap = offset.map((o, a) => (o === 0 ? 0 : o > 0 ? aboveGap2[a] : belowGap2[a]));
    if (f32(f32(gap[0] + gap[1]) + gap[2]) >= radius2) continue;
    const c = cellIndex(p, coord);
    const end = cellStart[c] + cellCounts[c];
    for (let j = cellStart[c]; j < end && !done(); j++) {
      if (j === self) continue;
      result.candidates++;
      if (distance2(sortedPos, j, pos) < radius2) {
        result.used++;
        result.neighbors.push(j);
      }
    }
  }
  return result;
}

function distance2(pos: Float32Array, j: number, from: Vec3): number {
  const dx = f32(pos[j * 4] - from[0]);
  const dy = f32(pos[j * 4 + 1] - from[1]);
  const dz = f32(pos[j * 4 + 2] - from[2]);
  return f32(f32(f32(dx * dx) + f32(dy * dy)) + f32(dz * dz));
}

/** RANDOM_PICK_STREAM in probe.wgsl: random probe picks take pcg3d(frame, count, stream).x % count. */
export const RANDOM_PICK_STREAM = 0x50524f42;

/** pcg3d in common.wgsl. */
export function pcg3d(a: number, b: number, c: number): [number, number, number] {
  let x = (Math.imul(a, 1664525) + 1013904223) >>> 0;
  let y = (Math.imul(b, 1664525) + 1013904223) >>> 0;
  let z = (Math.imul(c, 1664525) + 1013904223) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  z = (z ^ (z >>> 16)) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  return [x, y, z];
}

/** random3 in common.wgsl: three uniforms in [0, 1). */
export function random3(id: number, frame: number, stream: number): Vec3 {
  const [x, y, z] = pcg3d(id, frame, stream);
  return [(x >>> 8) / 16777216, (y >>> 8) / 16777216, (z >>> 8) / 16777216];
}

/** NOISE_STREAM in integrate.wgsl. */
export const NOISE_STREAM = 0x4e4f4953;

/**
 * One integrate step for every bird, by brute force over all pairs: valid when the caps are
 * effectively disabled (maxNeighbors and maxCandidates above any real neighbor count), because
 * then the GPU's visiting order cannot change which neighbors are used. `pos` and `vel` are
 * array<vec4f> layouts with ids in vel.w; returns the new state in the same order.
 */
export function integrateReference(p: SimParams, pos: Float32Array, vel: Float32Array, count: number): { pos: Float32Array; vel: Float32Array } {
  const outPos = new Float32Array(count * 4);
  const outVel = new Float32Array(count * 4);
  const radius2 = f32(p.perception * p.perception);
  const sep2 = p.separationDist * p.separationDist;

  for (let i = 0; i < count; i++) {
    const own: Vec3 = [pos[i * 4], pos[i * 4 + 1], pos[i * 4 + 2]];
    const v: Vec3 = [vel[i * 4], vel[i * 4 + 1], vel[i * 4 + 2]];
    const separation: Vec3 = [0, 0, 0];
    const offsetSum: Vec3 = [0, 0, 0];
    const velocitySum: Vec3 = [0, 0, 0];
    let used = 0;
    for (let j = 0; j < count; j++) {
      if (j === i || distance2(pos, j, own) >= radius2) continue;
      used++;
      const offset: Vec3 = [pos[j * 4] - own[0], pos[j * 4 + 1] - own[1], pos[j * 4 + 2] - own[2]];
      const dist2 = offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2;
      for (let a = 0; a < 3; a++) {
        offsetSum[a] += offset[a];
        velocitySum[a] += vel[j * 4 + a];
      }
      if (dist2 < sep2) {
        const safe = Math.max(dist2, 1e-12);
        const push = Math.min(sep2 / safe - 1, SIM_TUNING.crowdingLimit) / Math.sqrt(safe);
        for (let a = 0; a < 3; a++) separation[a] -= offset[a] * push;
      }
    }

    const steer: Vec3 = [0, 0, 0];
    for (let a = 0; a < 3; a++) {
      steer[a] = p.wSeparation * separation[a];
      if (used > 0) {
        steer[a] += p.wAlignment * (velocitySum[a] / used - v[a]);
        steer[a] += (p.wCohesion * (offsetSum[a] / used)) / p.perception;
      }
    }
    addScaled(steer, roostPull(p, own), 1);
    addScaled(steer, hawkEscape(p, own), 1);
    const noise = random3(vel[i * 4 + 3], p.frame, NOISE_STREAM);
    for (let a = 0; a < 3; a++) steer[a] += (2 * noise[a] - 1) * p.noise;
    steer[1] -= p.verticalDamping * v[1];
    const force = Math.hypot(...steer);
    if (force > p.maxForce) addScaled(steer, steer, p.maxForce / force - 1);

    const next: Vec3 = [v[0] + steer[0] * p.dt, v[1] + steer[1] * p.dt, v[2] + steer[2] * p.dt];
    const speed = Math.hypot(...next);
    const heading: Vec3 = speed > 1e-6 ? [next[0] / speed, next[1] / speed, next[2] / speed] : [1, 0, 0];
    const clamped = Math.min(p.maxSpeed, Math.max(p.minSpeed, speed));
    for (let a = 0; a < 3; a++) {
      outVel[i * 4 + a] = heading[a] * clamped;
      outPos[i * 4 + a] = own[a] + heading[a] * clamped * p.dt;
    }
    outPos[i * 4 + 3] = pos[i * 4 + 3];
    outVel[i * 4 + 3] = vel[i * 4 + 3];
  }
  return { pos: outPos, vel: outVel };
}

function addScaled(target: Vec3, v: Vec3, s: number): void {
  target[0] += v[0] * s;
  target[1] += v[1] * s;
  target[2] += v[2] * s;
}

function roostPull(p: SimParams, at: Vec3): Vec3 {
  const to: Vec3 = [p.roostCenter[0] - at[0], p.roostCenter[1] - at[1], p.roostCenter[2] - at[2]];
  const dist = Math.hypot(...to);
  const excess = Math.max(dist / p.roostRadius - 1, 0);
  const s = (p.wRoost * excess * (1 + excess)) / Math.max(dist, 1e-6);
  return [to[0] * s, to[1] * s, to[2] * s];
}

function hawkEscape(p: SimParams, at: Vec3): Vec3 {
  const away: Vec3 = [at[0] - p.hawkPos[0], at[1] - p.hawkPos[1], at[2] - p.hawkPos[2]];
  const dist = Math.hypot(...away);
  if (!p.hawkActive || dist >= p.fearRadius) return [0, 0, 0];
  const dir: Vec3 = dist > 1e-4 ? [away[0] / dist, away[1] / dist, away[2] / dist] : [0, 1, 0];
  let flee = dir;
  const hawkSpeed = Math.hypot(...p.hawkVel);
  if (hawkSpeed > 1e-3) {
    const h: Vec3 = [p.hawkVel[0] / hawkSpeed, p.hawkVel[1] / hawkSpeed, p.hawkVel[2] / hawkSpeed];
    const along = dir[0] * h[0] + dir[1] * h[1] + dir[2] * h[2];
    const k = SIM_TUNING.hawkSidestep;
    const raw: Vec3 = [dir[0] + k * (dir[0] - along * h[0]), dir[1] + k * (dir[1] - along * h[1]), dir[2] + k * (dir[2] - along * h[2])];
    const len = Math.hypot(...raw);
    flee = [raw[0] / len, raw[1] / len, raw[2] / len];
  }
  const q = Math.min(Math.max(dist / p.fearRadius, 0), 1);
  const s = p.wHawk * (1 - q * q * (3 - 2 * q));
  return [flee[0] * s, flee[1] * s, flee[2] * s];
}

/** Nearest live bird to `target` by squared distance, ties to the smallest id (requestProbe). */
export function nearestBird(pos: Float32Array, vel: Float32Array, count: number, target: Vec3): number {
  let best = NO_BIRD;
  let bestD2 = Infinity;
  for (let i = 0; i < count; i++) {
    const id = vel[i * 4 + 3];
    const d2 = distance2(pos, i, target);
    if (d2 < bestD2 || (d2 === bestD2 && id < best)) {
      bestD2 = d2;
      best = id;
    }
  }
  return best;
}

/**
 * Summary statistics of a flock state used to sanity-check the tuning: polarization (|mean of unit
 * headings|, 1 = everyone flies the same way), the share of birds within `radiusFactor` roost radii,
 * speed range, and nearest-neighbor distance percentiles relative to separationDist.
 */
export interface FlockStats {
  polarization: number;
  withinRoost: number;
  minSpeed: number;
  maxSpeed: number;
  finite: boolean;
  nearestMedian: number;
  nearestP05: number;
  /** Extents of the flock along its principal axes, largest first (standard deviations). */
  spread: Vec3;
}

export function flockStats(p: SimParams, pos: Float32Array, vel: Float32Array, count: number, radiusFactor = 1.3): FlockStats {
  let hx = 0, hy = 0, hz = 0, inside = 0;
  let minSpeed = Infinity, maxSpeed = 0;
  let finite = true;
  let cx = 0, cy = 0, cz = 0;
  const limit = radiusFactor * p.roostRadius;
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    for (let a = 0; a < 3; a++) finite &&= Number.isFinite(pos[o + a]) && Number.isFinite(vel[o + a]);
    const speed = Math.hypot(vel[o], vel[o + 1], vel[o + 2]);
    minSpeed = Math.min(minSpeed, speed);
    maxSpeed = Math.max(maxSpeed, speed);
    if (speed > 0) {
      hx += vel[o] / speed;
      hy += vel[o + 1] / speed;
      hz += vel[o + 2] / speed;
    }
    const r = Math.hypot(pos[o] - p.roostCenter[0], pos[o + 1] - p.roostCenter[1], pos[o + 2] - p.roostCenter[2]);
    if (r <= limit) inside++;
    cx += pos[o];
    cy += pos[o + 1];
    cz += pos[o + 2];
  }
  cx /= count;
  cy /= count;
  cz /= count;

  // Covariance -> principal extents (eigenvalues of a symmetric 3x3, Jacobi iterations).
  const m = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < count; i++) {
    const d = [pos[i * 4] - cx, pos[i * 4 + 1] - cy, pos[i * 4 + 2] - cz];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) m[r * 3 + c] += (d[r] * d[c]) / count;
  }
  const spread = symmetricEigenvalues(m).map((e) => Math.sqrt(Math.max(e, 0))).sort((a, b) => b - a) as Vec3;

  const nearest = nearestNeighborDistances(pos, count, p.separationDist);
  nearest.sort((a, b) => a - b);
  const pick = (q: number) => nearest[Math.min(nearest.length - 1, Math.floor(q * nearest.length))] / p.separationDist;
  return {
    polarization: Math.hypot(hx, hy, hz) / count,
    withinRoost: inside / count,
    minSpeed,
    maxSpeed,
    finite,
    nearestMedian: pick(0.5),
    nearestP05: pick(0.05),
    spread,
  };
}

/** Nearest-neighbor distance per bird via a hash grid; distances beyond 4 * cell report as that bound. */
function nearestNeighborDistances(pos: Float32Array, count: number, cell: number): Float64Array {
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  const buckets = new Map<string, number[]>();
  const coord = (v: number) => Math.floor(v / cell);
  for (let i = 0; i < count; i++) {
    const k = key(coord(pos[i * 4]), coord(pos[i * 4 + 1]), coord(pos[i * 4 + 2]));
    const bucket = buckets.get(k);
    if (bucket) bucket.push(i);
    else buckets.set(k, [i]);
  }
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const x = pos[i * 4], y = pos[i * 4 + 1], z = pos[i * 4 + 2];
    const cx = coord(x), cy = coord(y), cz = coord(z);
    let best = Infinity;
    for (let ring = 1; ring <= 4 && !(best <= (ring - 1) * cell); ring++) {
      for (let dx = -ring; dx <= ring; dx++)
        for (let dy = -ring; dy <= ring; dy++)
          for (let dz = -ring; dz <= ring; dz++) {
            if (Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) !== ring && ring > 1) continue;
            for (const j of buckets.get(key(cx + dx, cy + dy, cz + dz)) ?? []) {
              if (j === i) continue;
              best = Math.min(best, Math.hypot(pos[j * 4] - x, pos[j * 4 + 1] - y, pos[j * 4 + 2] - z));
            }
          }
    }
    out[i] = Math.min(best, 4 * cell);
  }
  return out;
}

function symmetricEigenvalues(a: number[]): number[] {
  const m = a.slice();
  for (let sweep = 0; sweep < 32; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      const apq = m[p * 3 + q];
      if (Math.abs(apq) < 1e-12) continue;
      const theta = (m[q * 3 + q] - m[p * 3 + p]) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const mkp = m[k * 3 + p], mkq = m[k * 3 + q];
        m[k * 3 + p] = c * mkp - s * mkq;
        m[k * 3 + q] = s * mkp + c * mkq;
      }
      for (let k = 0; k < 3; k++) {
        const mpk = m[p * 3 + k], mqk = m[q * 3 + k];
        m[p * 3 + k] = c * mpk - s * mqk;
        m[q * 3 + k] = s * mpk + c * mqk;
      }
    }
  }
  return [m[0], m[4], m[8]];
}
