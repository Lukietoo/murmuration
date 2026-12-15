# murmuration — build spec

A browser page where up to **1,048,576 starlings** flock in real time on the GPU
(raw WebGPU + hand-written WGSL, no engine, no framework). You are the hawk: the
flock splits and flows around your cursor or finger. Audience: a recruiter who
gives it **60 seconds**. It must look stunning in the first 5 seconds with zero
instructions, and reward an engineer who opens the repo.

Live at `https://lukietoo.github.io/murmuration/`, repo `https://github.com/Lukietoo/murmuration`.

## Experience (first 60 seconds)

1. Page loads in about a second. No loading screen beyond a fade-in. The flock is already
   moving and an **autopilot hawk** is already diving through it, so the very first
   frame shows the effect even before any input.
2. Dusk sky: deep blue at the top, warm orange/pink at the horizon, a soft sun glow,
   a faint procedural treeline/hill silhouette at the bottom. Birds are **dark
   silhouettes** (that's how real murmurations look). Denser regions read darker,
   which is the smoky "cloud" look. Atmospheric fade: far birds blend toward the sky color.
3. Moving the pointer (or dragging a finger) takes control of the hawk. After ~3 s
   idle the autopilot resumes.
4. Corner HUD: bird-count slider (log scale, 1k → capacity), live FPS and GPU ms,
   an **X-ray** toggle, a GitHub link.
5. X-ray: birds recolor by grid cell (bright hues on a dark background), and one
   highlighted **probe bird** shows its 27 neighbor cells as wireframe boxes plus
   lines to the neighbors it actually used. A caption, live from the GPU:
   `27 cells · 143 candidates · 16 neighbors used — brute force would check 1,048,575`.
6. No WebGPU → a looping video of the sim (`public/media/fallback.mp4`) with a one-line
   note. Never a blank screen.

## Architecture

```
src/
  config.ts          world constants + count scaling (shared, done)
  math.ts camera.ts  mat4/vec3 + orbit camera with screen rays (shared, done)
  types.ts           BirdSource, FrameState, PassTimestamps (shared, done)
  sim/
    layout.ts        SimParams + Probe CPU layouts (shared, done, tested)
    shaders/shared.wgsl  SimParams + Probe WGSL structs (shared, done)
    simulation.ts    Simulation class               (SIM AGENT)
    shaders/*.wgsl   compute kernels                (SIM AGENT)
    reference.ts     CPU reference implementations  (SIM AGENT)
  render/
    renderer.ts      Renderer class                 (RENDER AGENT)
    shaders/*.wgsl   sky, birds, hawk, x-ray overlay (RENDER AGENT)
  main.ts            bootstrap + frame loop          (APP AGENT)
  gpu.ts             adapter/device/context setup    (APP AGENT)
  hawk.ts            pointer/touch -> hawk + autopilot (APP AGENT)
  fallback.ts        no-WebGPU path                  (APP AGENT)
  perf/gpuTimer.ts   timestamp queries + FPS         (APP AGENT)
  ui/hud.ts hud.css  corner HUD + x-ray caption      (APP AGENT)
  modes/bench.ts     ?bench  measured benchmark      (APP AGENT)
  modes/record.ts    ?record=fallback|gif|poster     (APP AGENT)
index.html, vite.config.ts (dev save middleware)    (APP AGENT)
tests/               vitest; tests/gpu/device.ts gives a real Dawn GPU in Node
```

### Data contract (do not change without updating everything)

* `pos[i] = vec4f(position.xyz, phase)`: phase is a persistent random value in [0,1)
  (wing-flap phase, size jitter). `vel[i] = vec4f(velocity.xyz, f32(id))`.
* Arrays are `capacity` long; entries `[0, count)` are live. Entries are **reordered
  by grid cell every step**, so the index is not the id. Anything persistent must ride in `.w`.
* `SimParams` uniform (160 bytes) and `Probe` storage struct (1072 bytes): see
  `src/sim/shaders/shared.wgsl` and `src/sim/layout.ts`. Prepend `shared.wgsl` to
  every shader that needs them (`import shared from './shaders/shared.wgsl?raw'`).
* `PassTimestamps`: if given, write `beginningOfPassWriteIndex` on your first pass and
  `endOfPassWriteIndex` on your last pass.

### Simulation (per step, ideally one compute pass with several dispatches)

1. **Clear** cell counts (`encoder.clearBuffer` or a kernel).
2. **Count**: cell = clamp(floor((p - origin) / cellSize), 0, dim-1); `rank = atomicAdd(&cellCount[cell], 1)`;
   store `birdCell[i]`, `birdRank[i]`.
3. **Exclusive prefix sum** over `cellCount` → `cellStart`. Multi-level work-efficient
   scan (workgroup scan in shared memory, block sums, add back). Must handle
   `cellCount` up to `MAX_GRID_DIM^3` (2,097,152).
4. **Scatter**: `dst = cellStart[birdCell[i]] + birdRank[i]`; copy pos/vel into sorted buffers.
5. **Probe** (only work for one bird): find the probe bird by id (and re-pick the
   nearest bird to `probeTarget` when `probeTarget.w == 1`, via an atomicMin
   reduction over `bitcast<u32>(dist²)`), then record its 27 cells, candidate count and
   used neighbors into `Probe`. Must reflect exactly what the integrate kernel does.
6. **Integrate** over sorted order: visit the own cell first, then the 26 neighbors;
   stop after `maxNeighbors` neighbors within `perception` (topological cap) or after
   `maxCandidates` examined. Forces: separation (inverse-square within `separationDist`),
   alignment, cohesion, a soft roost sphere (strength rising outside the radius), hawk
   avoidance (strong, smooth falloff inside the fear radius, flee away from hawk + its
   velocity), small noise, vertical damping. Clamp the force to `maxForce`, then clamp
   speed to [minSpeed, maxSpeed]. Write pos/vel back to the state buffers at the
   sorted index.
7. Roost center wanders smoothly with time (sum of slow sines, within `ROOST_WANDER`).

Scaling: `setCount(n)` updates `perception = perceptionRadius(n)`,
`separationDist = SEPARATION_FRACTION * perception`, and grid via `gridFor(n)`.
Buffers are sized once for `capacity` (and grid buffers for `MAX_GRID_DIM^3`).

Initial distribution: birds in a flattened ellipsoid around the roost with
coherent velocities (a slow swirl), so frame 0 already looks like a flock.

### Rendering

* Full-screen sky (gradient, sun glow, dithering against banding, procedural
  horizon silhouette).
* Birds: instanced, one small 3D mesh per bird (body + two wings, ~4 triangles)
  oriented along velocity, wings flapping by `phase` (faster flap when speeding).
  **Minimum projected size ~1 px with alpha = true coverage** so distant or tiny
  birds don't shimmer and dense regions get darker. One silhouette color, so
  over-blending stays order-independent; no depth write needed. 4x MSAA.
* Hawk: larger distinct silhouette at `frame.hawk.pos`, oriented by its velocity.
* X-ray (`frame.xray` 0→1 crossfade): dark background with a subtle grid hint, birds
  colored by a hash of their cell (additive glow), probe bird highlighted, 27 cell
  wireframes and neighbor lines read straight from `probeBuffer` in the vertex shader
  (no CPU readback needed for drawing).
* Must be cheap at 1M instances on an Apple M1 (keep per-vertex work tiny).

### App

* `gpu.ts`: request adapter (`powerPreference: 'high-performance'`), enable
  `timestamp-query` when available, raise `maxStorageBufferBindingSize`/`maxBufferSize`
  to what capacity needs. Capacity: 2^20 desktop, 2^18 on touch/small screens or if limits are lower.
  Handle device loss with a reload prompt.
* Frame loop: dt clamped to 1/30; `camera.update(t)`, hawk update, `sim.step`, `renderer.render`,
  one submit. DPR capped at 2 (1.5 on mobile).
* Auto-tune: start at `min(capacity, 262144)`, step up/down by 2x during the first ~5 s
  to the largest count holding about 55+ fps (stop once the user touches the slider).
* `hawk.ts`: pointer → `camera.screenToPlane(x, y, roost)`; smoothed follow; velocity
  from motion. Autopilot when idle: swooping passes and dives through the roost from
  varied directions, so it never looks scripted.
* HUD: small, elegant, out of the way. A lowercase serif wordmark "murmuration" + one-line
  tagline + hint ("move your cursor — you're the hawk" / "drag your finger…") that fades
  after first input. Stats line in monospace. Slider snaps to 1k/2k/5k/10k/…/1M labels.
  Keys: `X` x-ray, `H` hide UI, `Space` pause. Everything works on touch.
* X-ray caption numbers come from a throttled (~4 Hz) `mapAsync` readback of the probe header.
* `?bench`: fixed camera, autopilot on, counts [16k, 65k, 262k, 524k, 1M] (≤ capacity),
  2 s warmup + 4 s measure each; median frame ms, sim GPU ms, render GPU ms; shows a table,
  and in dev POSTs JSON to `/__save?path=results/bench.json`.
* `?record=fallback` (1280x720, 12 s, MediaRecorder MP4/H.264 if supported else WebM),
  `?record=gif` (≈720x405, ~6 s @ 20 fps via gifenc, global palette), `?record=poster`
  (1600x900 PNG). Deterministic seed + frozen camera. POST to `/__save?path=...` (dev only).
* `vite.config.ts`: dev-only middleware `POST /__save?path=<rel>` that writes the body
  to the project, allowed only under `public/media/`, `docs/`, `results/`.
* `index.html`: title, meta description, Open Graph/Twitter card using
  `media/poster.jpg`, a theme color, no external requests (no web fonts, no analytics).

## Quality bar

* TypeScript strict, `npm run typecheck` clean, `npm test` green.
* GPU kernels have tests that run on a real GPU in Node (`tests/gpu/device.ts`) and
  compare against CPU references (scan, counting sort, neighbor forces); they skip cleanly
  when no adapter exists.
* No new runtime dependencies. No network requests at runtime.
* Comments explain *why*, not what. No dead code, no TODOs left behind.
