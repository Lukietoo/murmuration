/**
 * CPU mirror of the GPU layouts in ./shaders/shared.wgsl.
 * Keep the two in sync; tests/layout.test.ts checks offsets and, when a GPU
 * is available, round-trips a packed SimParams through a real shader.
 */

import type { Vec3 } from '../math';

export const WORKGROUP_SIZE = 256;

/** Bytes per bird per state array (one vec4f). */
export const BIRD_STRIDE = 16;

export const SIM_PARAMS_SIZE = 160;

export const PROBE_MAX_NEIGHBORS = 64;
export const PROBE_SIZE = 16 + 16 + 16 + PROBE_MAX_NEIGHBORS * 16; // 1072
export const NO_BIRD = 0xffffffff;

export interface SimParams {
  count: number;
  gridDim: number;
  cellCount: number;
  maxNeighbors: number;
  gridOrigin: Vec3;
  cellSize: number;
  hawkPos: Vec3;
  hawkActive: boolean;
  hawkVel: Vec3;
  fearRadius: number;
  roostCenter: Vec3;
  roostRadius: number;
  probeTarget: Vec3;
  probeRepick: boolean;
  dt: number;
  time: number;
  perception: number;
  separationDist: number;
  wSeparation: number;
  wAlignment: number;
  wCohesion: number;
  wRoost: number;
  wHawk: number;
  minSpeed: number;
  maxSpeed: number;
  maxForce: number;
  verticalDamping: number;
  noise: number;
  maxCandidates: number;
  frame: number;
}

/** Byte offsets of every SimParams field (matches WGSL uniform layout rules). */
export const SIM_PARAMS_OFFSETS = {
  count: 0,
  gridDim: 4,
  cellCount: 8,
  maxNeighbors: 12,
  gridOrigin: 16, // vec4f: xyz + cellSize
  hawkPos: 32, // vec4f: xyz + active
  hawkVel: 48, // vec4f: xyz + fearRadius
  roost: 64, // vec4f: xyz + radius
  probeTarget: 80, // vec4f: xyz + repick
  dt: 96,
  time: 100,
  perception: 104,
  separationDist: 108,
  wSeparation: 112,
  wAlignment: 116,
  wCohesion: 120,
  wRoost: 124,
  wHawk: 128,
  minSpeed: 132,
  maxSpeed: 136,
  maxForce: 140,
  verticalDamping: 144,
  noise: 148,
  maxCandidates: 152,
  frame: 156,
} as const;

/** Write `p` into `out` (>= SIM_PARAMS_SIZE bytes) using the WGSL layout. */
export function packSimParams(p: SimParams, out: ArrayBuffer = new ArrayBuffer(SIM_PARAMS_SIZE)): ArrayBuffer {
  const u = new Uint32Array(out);
  const f = new Float32Array(out);
  const o = SIM_PARAMS_OFFSETS;
  u[o.count / 4] = p.count;
  u[o.gridDim / 4] = p.gridDim;
  u[o.cellCount / 4] = p.cellCount;
  u[o.maxNeighbors / 4] = p.maxNeighbors;
  f.set([...p.gridOrigin, p.cellSize], o.gridOrigin / 4);
  f.set([...p.hawkPos, p.hawkActive ? 1 : 0], o.hawkPos / 4);
  f.set([...p.hawkVel, p.fearRadius], o.hawkVel / 4);
  f.set([...p.roostCenter, p.roostRadius], o.roost / 4);
  f.set([...p.probeTarget, p.probeRepick ? 1 : 0], o.probeTarget / 4);
  f[o.dt / 4] = p.dt;
  f[o.time / 4] = p.time;
  f[o.perception / 4] = p.perception;
  f[o.separationDist / 4] = p.separationDist;
  f[o.wSeparation / 4] = p.wSeparation;
  f[o.wAlignment / 4] = p.wAlignment;
  f[o.wCohesion / 4] = p.wCohesion;
  f[o.wRoost / 4] = p.wRoost;
  f[o.wHawk / 4] = p.wHawk;
  f[o.minSpeed / 4] = p.minSpeed;
  f[o.maxSpeed / 4] = p.maxSpeed;
  f[o.maxForce / 4] = p.maxForce;
  f[o.verticalDamping / 4] = p.verticalDamping;
  f[o.noise / 4] = p.noise;
  u[o.maxCandidates / 4] = p.maxCandidates;
  u[o.frame / 4] = p.frame;
  return out;
}

/** Header of the Probe struct, as read back on the CPU for the HUD. */
export interface ProbeHeader {
  id: number;
  index: number;
  candidates: number;
  used: number;
  pos: Vec3;
  valid: boolean;
}

export function unpackProbeHeader(buf: ArrayBuffer): ProbeHeader {
  const u = new Uint32Array(buf, 0, 4);
  const f = new Float32Array(buf, 16, 4);
  return {
    id: u[0],
    index: u[1],
    candidates: u[2],
    used: u[3],
    pos: [f[0], f[1], f[2]],
    valid: f[3] > 0.5 && u[0] !== NO_BIRD,
  };
}
