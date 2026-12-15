/**
 * World-scale constants shared by the simulation, renderer and app.
 *
 * Units are arbitrary "meters". The flock lives inside a soft roost sphere
 * near the origin; the spatial grid covers a cube of half-extent WORLD_HALF.
 *
 * Bird count scaling: to keep the flock looking the same from 1k to 1M birds,
 * the *local* length scale shrinks as N grows: perception radius, separation
 * distance and bird size all scale by lengthScale(n) = (n / REF_COUNT)^(-1/3).
 * Average neighbors per bird therefore stays roughly constant, and so does the
 * per-bird GPU cost. Speeds and the roost/hawk sizes do NOT scale.
 */

export const REPO_URL = 'https://github.com/Lukietoo/murmuration';

/** Birds per axis is irrelevant; this is the reference count for scaling. */
export const REF_COUNT = 262_144;

/** Hard upper bound on capacity (buffers are sized to the chosen capacity). */
export const MAX_CAPACITY = 1 << 20; // 1,048,576

/** Grid covers [-WORLD_HALF, WORLD_HALF]^3. Birds outside are clamped into edge cells. */
export const WORLD_HALF = 80;

/** Cap on grid cells per axis (memory/scan-cost guard). */
export const MAX_GRID_DIM = 128;

/** Soft sphere the flock is steered to stay inside. Its center wanders slowly. */
export const ROOST_RADIUS = 46;

/** How far (world units) the roost center may wander from the origin. */
export const ROOST_WANDER = 14;

/** Perception radius at REF_COUNT birds. */
export const BASE_PERCEPTION = 2.2;

/** Separation distance as a fraction of perception radius. */
export const SEPARATION_FRACTION = 0.42;

/** Bird wingspan (world units) at REF_COUNT birds. */
export const BASE_BIRD_SIZE = 0.55;

/** Radius around the hawk inside which birds panic (does not scale with N). */
export const HAWK_FEAR_RADIUS = 15;

/** Max interacting neighbors per bird ("topological" cap, see Ballerini et al. 2008). */
export const MAX_NEIGHBORS = 16;

/** Hard cap on how many candidate birds one bird may examine per step. */
export const MAX_CANDIDATES = 512;

export const CAMERA_DISTANCE = 150;
export const CAMERA_FOV_Y = (48 * Math.PI) / 180;
export const CAMERA_NEAR = 1;
export const CAMERA_FAR = 600;

export function lengthScale(n: number): number {
  return Math.pow(Math.max(n, 1) / REF_COUNT, -1 / 3);
}

export function perceptionRadius(n: number): number {
  return BASE_PERCEPTION * lengthScale(n);
}

export function birdSize(n: number): number {
  // Shrink a bit slower than the length scale so huge flocks stay visible.
  return BASE_BIRD_SIZE * Math.pow(lengthScale(n), 0.8);
}

/** Grid geometry for a given bird count. Cell size is >= perception radius. */
export function gridFor(n: number): { dim: number; cellSize: number; cellCount: number; origin: number } {
  const r = perceptionRadius(n);
  const dim = Math.max(1, Math.min(MAX_GRID_DIM, Math.floor((2 * WORLD_HALF) / r)));
  const cellSize = (2 * WORLD_HALF) / dim; // >= r because of the floor/cap
  return { dim, cellSize, cellCount: dim * dim * dim, origin: -WORLD_HALF };
}
