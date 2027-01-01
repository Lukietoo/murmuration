# murmuration

**A million starlings flocking in real time on your GPU. You're the hawk.**

[**▶ Open the live demo**](https://lukietoo.github.io/murmuration/) · raw WebGPU + hand-written WGSL · no engine, no framework · about 40 KB gzipped

![A million starlings folding over a dusk sky while a hawk dives through them](docs/demo.gif)

Move your cursor (or drag a finger) and the flock parts around you. Leave it alone for three
seconds and an autopilot hawk takes over. Drag the slider from 1,000 to 1,048,576 birds, and press
**X** to see how the neighbor search works.

Needs a browser with WebGPU: Chrome or Edge, Safari 26+, or Firefox where it ships WebGPU. Anything
else gets a recording of the simulation instead of a blank page. Both live and recorded views have
a pause/play control and start paused when the device requests reduced motion; Space also toggles
playback in the live view.

## What you're looking at

Every bird steers by its own neighbors: it keeps its distance, matches their heading and drifts
toward their center ([Reynolds 1987](#references)). Nothing is scripted. The folding sheets,
tendrils and waves that sweep through the flock emerge from a million birds following those rules
at once, plus a soft pull back toward the roost and panic near the hawk.

**X-ray** recolors every bird by the grid cell it sits in, then glides the camera in on one bird
and draws the 27 cells its search covers and a line to each neighbor it actually used. The
caption is read back from the GPU about four times a second, e.g.
*"checked 16 birds from its 27-cell block · used 16 neighbors — brute force: 1,048,575 checks per
bird, ~1.1 trillion per frame"*.

## Performance

Measured with the built-in benchmark (`?bench`: frozen camera, autopilot hawk, 2 s warm-up, then
medians over 4 s per count, GPU time from timestamp queries) in Chrome on an **Apple M1 (8-core
GPU)**, canvas **2560 × 1600**:

| birds | simulate (GPU) | draw (GPU) | frame rate |
|---:|---:|---:|---:|
| 16,384 | 0.5 ms | 3.7 ms | 60 fps |
| 65,536 | 1.4 ms | 3.9 ms | 60 fps |
| 262,144 | 2.3 ms | 4.3 ms | 60 fps |
| 524,288 | 3.4 ms | 3.9 ms | 60 fps |
| **1,048,576** | **7.7 ms** | **5.5 ms** | **60 fps** (p95 frame 16.7 ms) |

Frame times are capped by vsync at 16.7 ms; at a million birds the GPU is busy 13.2 ms of each
frame. Below ~250k birds the draw time is mostly the full-screen sky. At 1920 × 1080 a million
birds draw in 4.7 ms. Raw results: [`results/`](results/).

On load, the page auto-tunes the count: it doubles or halves the flock for a few seconds until it
finds the largest count your GPU holds at about 55+ fps, and stops as soon as you touch the slider.

## How it works

Each frame is one compute pass and one render pass. The CPU never reads the flock back (X-ray
reads a 32-byte summary of one bird).

```mermaid
flowchart LR
  A["count<br/>cell of each bird,<br/>rank via atomicAdd"] --> B["scan<br/>exclusive prefix sum<br/>over up to 128³ cells"]
  B --> C["scatter<br/>birds into<br/>cell order"]
  C --> D["integrate<br/>27-cell search,<br/>≤ 16 neighbors"]
  D --> E["render<br/>6 vertices per bird,<br/>pulled from the buffers"]
```

**A uniform grid built by counting sort.** Comparing every bird with every other is O(N²): about
a trillion checks per frame at a million birds. Instead, every step sorts the birds by grid cell
(cell size ≥ perception radius) so each bird only looks at the 27 cells around it. The sort is a
counting sort: an `atomicAdd` gives each bird its rank inside its cell, a multi-level
work-efficient scan turns cell counts into cell start offsets, and a scatter writes the birds out
in cell order. Integrate then writes each bird back at its sorted index, so neighbors sit next to
each other in memory and the next frame starts almost sorted.

**The scan** is three levels deep at 2 million cells: each 256-thread workgroup scans a block of
1,024 values with coalesced 16-byte loads and a Blelloch up-sweep/down-sweep in shared memory,
block totals are scanned the same way, and the offsets are added back down the chain.

**A topological neighbor cap.** Real starlings react to roughly their seven nearest neighbors, not
to every bird within some distance ([Ballerini et al. 2008](#references)). Each bird stops after
16 neighbors (or 512 candidates), which also keeps the cost per bird flat in the densest knots of
the flock.

**Same flock at every size.** The perception radius, separation distance and bird size scale with
N^(-1/3), so 10,000 and 1,000,000 birds have the same number of neighbors each and look like the
same flock at different resolutions. The grid resolution follows.

**A bias that looked like a rendering bug.** With a neighbor cap, the cells you search first
supply most of the neighbors, so "own cell first" pulls every bird toward the middle of its cell.
Horizontal motion averages that out, but vertical damping (which flattens the flock into sheets)
let it accumulate, and the flock showed faint horizontal stripes along grid planes. The fix
anchors each step's search on the bird's position jittered vertically by up to half a cell, so the
bias averages to zero. On a test flock, the stripe metric (deviation from uniform height within
cells) dropped from 0.36–0.47 to 0.03, the same as the horizontal axes.

**Hawk escape.** Birds inside the fear radius flee away from the hawk with the sideways component
(across the hawk's flight path) amplified, so the flock parts around the hawk like water instead
of being chased.

**Rendering a million sub-pixel birds.** Each bird is a two-triangle chevron built in the vertex
shader straight from the simulation's storage buffers, oriented by velocity, wings flapping on a
per-bird phase. At a million birds most of them are a few pixels wide, so a bird below ~6 px is
grown and its alpha divided by the area ratio: it puts down the same amount of ink but never
flickers, and dense regions darken into the smoky look real murmurations have. All birds share
one silhouette color, so premultiplied blending is order-independent and needs no sorting or
depth test. There is no MSAA: at this bird count the multisampled target cost more than the whole
flock. The sky (dusk gradient, sun glow, haze, a far ridge and a parallaxing treeline) is one
full-screen pass, dithered against 8-bit banding.

**X-ray replays the real search.** The probe kernel runs the exact same search code as integrate
for one bird, so the cells, candidate count and neighbor lines on screen are what actually moved
that bird this frame.

## Tests

`npm test` runs ~100 tests. The GPU kernels run on a **real WebGPU implementation in Node**
([Dawn](https://dawn.googlesource.com/dawn), via the `webgpu` package) and are checked against
CPU reference implementations in [`src/sim/reference.ts`](src/sim/reference.ts):

- the scan, for lengths from 1 to 2,097,152
- the counting sort: output is a permutation, in cell order, with consistent cell offsets
- flocking forces vs. the CPU on a small flock (neighbor caps lifted so order doesn't matter)
- the X-ray probe vs. a CPU recount of the same bird's search
- 600 steps at 262,144 birds: no NaN, speeds in range, the flock stays near the roost, birds near
  the hawk move away from it
- the shared uniform layout, round-tripped through a WGSL shader byte for byte

CI runs the same suite on a GPU-less runner using lavapipe (Mesa's software Vulkan driver), with
the heavy cases scaled down, and with `MURMURATION_REQUIRE_GPU=1` so a missing adapter fails the
run instead of quietly skipping every GPU suite. The app's pure logic (auto-tune, slider mapping, hawk autopilot,
formatting, the dev server's path guard) has unit tests too.

## Run it locally

```bash
npm install
npm run dev
```

Open the printed URL in a WebGPU browser. Other scripts: `npm test`, `npm run typecheck`,
`npm run build`.

URL options: `?count=262144` pins the bird count, `?bench` runs the benchmark, and
`?record=gif|poster|fallback` regenerates the media in this README (dev server only; files are
saved into the repo).

## Layout

```
src/
  sim/        simulation.ts + compute shaders (count, scan, scatter, probe, integrate),
              reference.ts (CPU references), layout.ts + shared.wgsl (GPU data contract)
  render/     renderer.ts + shaders (sky, birds, hawk, x-ray overlay)
  modes/      scene (the one frame loop), auto-tune, bench, record
  ui/         HUD, slider, probe readback
  hawk.ts     pointer/touch steering and the autopilot
  camera.ts   orbit camera, X-ray dolly, screen-to-world rays
tests/        sim/, render/, app/ and tests/gpu/device.ts (Dawn device for Node)
```

## References

- C. W. Reynolds, *Flocks, herds and schools: a distributed behavioral model*, SIGGRAPH 1987.
- M. Ballerini et al., *Interaction ruling animal collective behavior depends on topological
  rather than metric distance*, PNAS 105(4), 2008.
- S. Green, *Particle Simulation using CUDA*, NVIDIA, 2010 (grid construction by sorting).
- M. Harris, S. Sengupta, J. D. Owens, *Parallel Prefix Sum (Scan) with CUDA*, GPU Gems 3, 2007.

## License

[MIT](LICENSE)
