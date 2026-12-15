// Grid neighbor search, shared by integrate and recordProbe so the X-ray probe replays exactly the
// search that moved the bird. Both kernels run the same nested loops (one loop iterating cells,
// one over a cell's birds; much faster on GPUs than a per-neighbor iterator):
//
//   beginSearch(index, pos);
//   for (var k = 0u; k < search.steps && !searchDone(); k++) {
//     let range = openCell(k);
//     for (var j = range.x; j < range.y && !searchDone(); j++) {
//       if (acceptCandidate(j)) { ... search.found ... }
//     }
//   }
//
// Searched cells: the bird's own cell and its 26 neighbors (search.cell + {-1,0,1}^3).
//
// Visiting order. With a topological cap the first cells visited supply most of the neighbors, so
// the order is a force bias: "own cell first" pulls every bird toward the middle of its cell. Birds
// cross cells horizontally several times a second, which averages that pull out, but vertical
// damping keeps their height nearly fixed, so vertically it accumulates and stacks the flock on
// horizontal grid planes. The search is therefore anchored at the cell containing the bird's
// position shifted vertically by U(-cs/2, cs/2), drawn fresh each step: which layer comes first is
// then a box kernel centered on the bird wherever it sits in its cell, and the vertical bias
// averages to zero. Horizontally the anchor is the own cell, which three birds in four keep as
// their first cell anyway. The shift is drawn per cell rather than per bird so birds of one cell
// walk the same cells in lockstep (SIMD lanes stay coherent).
// From the anchor: its cell, the cells across the three faces nearest the shifted point, the edge
// and corner cells between them, then the far side (VISIT_ORDER in "near space"). When the anchor
// is a vertical neighbor, a second phase visits the bird's layer of cells on the other side, so no
// neighbor is ever unreachable.
//
// Culling. A cell whose nearest face is at least the perception radius away cannot hold a neighbor
// and is skipped without reading its birds.

@group(0) @binding(4) var<storage, read> posSorted: array<vec4f>;
@group(0) @binding(5) var<storage, read> velSorted: array<vec4f>;
@group(0) @binding(7) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(8) var<storage, read> cellStart: array<u32>;

const ORDER_STREAM: u32 = 0x4f524452u;

// Offsets in "near space": +1 steps across the face the shifted point is closer to on that axis.
const VISIT_ORDER = array<vec3i, 27>(
  vec3i(0, 0, 0),
  vec3i(1, 0, 0), vec3i(0, 1, 0), vec3i(0, 0, 1),
  vec3i(1, 1, 0), vec3i(1, 0, 1), vec3i(0, 1, 1),
  vec3i(1, 1, 1),
  vec3i(-1, 0, 0), vec3i(0, -1, 0), vec3i(0, 0, -1),
  vec3i(1, -1, 0), vec3i(-1, 1, 0), vec3i(1, 0, -1), vec3i(-1, 0, 1), vec3i(0, 1, -1), vec3i(0, -1, 1),
  vec3i(1, 1, -1), vec3i(1, -1, 1), vec3i(-1, 1, 1),
  vec3i(-1, -1, 0), vec3i(-1, 0, -1), vec3i(0, -1, -1),
  vec3i(1, -1, -1), vec3i(-1, 1, -1), vec3i(-1, -1, 1),
  vec3i(-1, -1, -1),
);

struct NeighborSearch {
  selfIndex: u32,
  pos: vec3f,
  radius2: f32,
  cell: vec3i,      // the bird's own cell
  anchor: vec3i,    // anchor cell minus own cell: (0, -1 | 0 | 1, 0)
  toward: vec3i,    // per axis, +1 or -1: the face of the anchor cell nearer the shifted point
  steps: u32,       // 27 around the anchor, plus 27 leftover checks when the anchor is not the own cell
  belowGap2: vec3f, // per axis, squared distance from the bird to its cell's lower face
  aboveGap2: vec3f, // per axis, squared distance from the bird to its cell's upper face
  candidates: u32,  // birds examined so far (the bird itself is not counted)
  used: u32,        // neighbors accepted so far
  found: vec4f,     // posSorted entry of the neighbor just accepted
}

var<private> search: NeighborSearch;

fn beginSearch(selfIndex: u32, pos: vec3f) {
  let size = P.gridOrigin.w;
  let cell = cellCoord(pos);
  let lo = P.gridOrigin.xyz + vec3f(cell) * size;
  // Clamped to zero so birds outside the grid (clamped into an edge cell) still get valid bounds.
  let below = max(pos - lo, vec3f(0.0));
  let above = max(lo + size - pos, vec3f(0.0));

  let shift = (random3(cellIndex(cell), P.frame, ORDER_STREAM).y - 0.5) * size;
  let shifted = vec3f(pos.x, pos.y + shift, pos.z);
  let anchor = clamp(cellCoord(shifted) - cell, vec3i(-1), vec3i(1));
  let anchorLo = P.gridOrigin.xyz + vec3f(cell + anchor) * size;
  let upper = (anchorLo + size - shifted) < (shifted - anchorLo);

  search.selfIndex = selfIndex;
  search.pos = pos;
  search.radius2 = P.perception * P.perception;
  search.cell = cell;
  search.anchor = anchor;
  search.toward = select(vec3i(-1), vec3i(1), upper);
  search.steps = select(54u, 27u, all(anchor == vec3i(0)));
  search.belowGap2 = below * below;
  search.aboveGap2 = above * above;
  search.candidates = 0u;
  search.used = 0u;
  search.found = vec4f(0.0);
}

fn searchDone() -> bool {
  return search.used >= P.maxNeighbors || search.candidates >= P.maxCandidates;
}

// Sorted-index range [x, y) of the k-th cell to visit; empty when that step is skipped.
fn openCell(k: u32) -> vec2u {
  var offset: vec3i;
  if (k < 27u) {
    offset = search.anchor + VISIT_ORDER[k] * search.toward;
    if (any(abs(offset) > vec3i(1))) {
      return vec2u(0u);
    }
  } else {
    offset = VISIT_ORDER[k - 27u] * search.toward;
    // Only the layer the anchor's neighborhood did not reach.
    if (!any((search.anchor != vec3i(0)) & (offset == -search.anchor))) {
      return vec2u(0u);
    }
  }
  let coord = search.cell + offset;
  if (any(coord < vec3i(0)) || any(coord >= vec3i(i32(P.gridDim)))) {
    return vec2u(0u);
  }
  let gap2 = select(vec3f(0.0), select(search.belowGap2, search.aboveGap2, offset > vec3i(0)), offset != vec3i(0));
  if (gap2.x + gap2.y + gap2.z >= search.radius2) {
    return vec2u(0u);
  }
  let cell = cellIndex(coord);
  let start = cellStart[cell];
  return vec2u(start, start + cellCounts[cell]);
}

// Examines sorted entry j; true (with search.found set) when it is a neighbor within perception.
fn acceptCandidate(j: u32) -> bool {
  if (j == search.selfIndex) {
    return false;
  }
  search.candidates += 1u;
  let other = posSorted[j];
  let d = other.xyz - search.pos;
  if (dot(d, d) >= search.radius2) {
    return false;
  }
  search.used += 1u;
  search.found = other;
  return true;
}
