// One level of a multi-level, work-efficient exclusive prefix sum over u32 (see ExclusiveScan in
// simulation.ts for how levels chain). Standalone: it does not need SimParams.
//
// scanBlocks: each workgroup scans one block of SCAN_BLOCK values. Every thread owns one vec4, so
// loads and stores are single coalesced 16-byte accesses; the 256 per-thread totals are scanned in
// shared memory with Blelloch's up-sweep/down-sweep. The block total goes to blockTotals, which
// the next level scans.
// addBlockOffsets: adds each block's scanned total (the sum of all earlier blocks) back in.
//
// Buffers are padded to whole blocks, so the vec4 at the tail never leaves the allocation.
// Values at indices >= length are read as zero; prefix entries past length may be overwritten.

const SCAN_THREADS: u32 = 256u;

struct ScanLevel {
  length: u32,
}

@group(0) @binding(0) var<uniform> level: ScanLevel;
@group(0) @binding(1) var<storage, read> values: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> prefix: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> blockTotals: array<u32>;
@group(0) @binding(4) var<storage, read> blockOffsets: array<u32>;

var<workgroup> partial: array<u32, SCAN_THREADS>;

@compute @workgroup_size(SCAN_THREADS)
fn scanBlocks(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = block.x * SCAN_THREADS + t;
  let lanes = vec4u(i * 4u) + vec4u(0u, 1u, 2u, 3u);
  let v = select(vec4u(0u), values[i], lanes < vec4u(level.length));

  // Inclusive sums within the thread's vec4; the thread total feeds the workgroup scan.
  let s1 = v.x + v.y;
  let s2 = s1 + v.z;
  partial[t] = s2 + v.w;

  // Up-sweep: build partial sums in place; afterwards partial[last] is the block total.
  var stride = 1u;
  for (var width = SCAN_THREADS / 2u; width > 0u; width /= 2u) {
    workgroupBarrier();
    if (t < width) {
      let hi = stride * (2u * t + 2u) - 1u;
      partial[hi] += partial[hi - stride];
    }
    stride *= 2u;
  }
  workgroupBarrier();
  if (t == 0u) {
    blockTotals[block.x] = partial[SCAN_THREADS - 1u];
    partial[SCAN_THREADS - 1u] = 0u;
  }

  // Down-sweep: turns the tree of partial sums into an exclusive scan of thread totals.
  for (var width = 1u; width < SCAN_THREADS; width *= 2u) {
    stride /= 2u;
    workgroupBarrier();
    if (t < width) {
      let hi = stride * (2u * t + 2u) - 1u;
      let lo = hi - stride;
      let left = partial[lo];
      partial[lo] = partial[hi];
      partial[hi] += left;
    }
  }
  workgroupBarrier();

  if (lanes.x < level.length) {
    let base = partial[t];
    prefix[i] = vec4u(base, base + v.x, base + s1, base + s2);
  }
}

@compute @workgroup_size(SCAN_THREADS)
fn addBlockOffsets(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = block.x * SCAN_THREADS + t;
  if (i * 4u < level.length) {
    prefix[i] += vec4u(blockOffsets[block.x]);
  }
}
