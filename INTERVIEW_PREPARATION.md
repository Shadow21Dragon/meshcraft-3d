# Interview Preparation — MeshCraft 3D (QEM Mesh Simplifier)

## Two-minute explanation
"I implemented Quadric Error Metric mesh simplification from scratch. Every
face defines a plane; each vertex accumulates a 4×4 quadric — the sum of
p·pᵀ over incident face planes — so for any candidate point x, xᵀQx is the
sum of squared distances to those planes, i.e. how much error moving the
vertex there would cause. Collapsing an edge merges the two quadrics and
places the new vertex at the minimiser of that quadratic, found by solving a
3×3 linear system, with endpoint/midpoint fallbacks when it's singular. All
candidate edges sit in a min-heap keyed by collapse cost; after each collapse
only the affected neighbourhood's quadrics and costs change, so I bump their
version counters and push fresh entries — stale heap entries are skipped
lazily on pop. Two guards keep the output valid: the link condition for
topology and a normal-flip check, so watertight inputs provably stay
watertight, which my tests assert. I benchmarked it: a 1280-face sphere at
90% reduction keeps Hausdorff deviation around 0.089, and a 9216-face torus
at 75% stays near 0.014 — the quality-compression trade-off, measured."

## Resume-ready bullets
- Implemented QEM edge-collapse simplification from scratch in NumPy
  (vertex quadrics from face planes, optimal collapse positions via 3×3
  solves, lazy-deletion priority queue, link-condition + flip guards).
- Built hand-written OBJ/STL (ASCII+binary) parsers/exporters with vertex
  welding, and a mesh health module (topology validity, area, bbox, triangle
  quality, labelled sampling-approximate Hausdorff/RMS/normal deviation).
- Benchmark harness (CSV/JSON, method-noted timings) across reduction ratios
  on procedural watertight meshes; Streamlit UI, CLI, Docker, GitHub Actions
  CI; 15 pytest tests asserting manifold preservation and determinism.

**Skills:** computational geometry, QEM, edge collapse, priority queues &
lazy deletion, mesh topology (link condition, manifoldness), NumPy profiling,
OBJ/STL formats, pytest/ruff, Docker, Streamlit.

## Architecture & components
`mesh.py` (Mesh + IO) → `qem.py` (quadrics/heap/collapse) → `quality.py`
(exact health metrics + labelled deviation approximations) → `benchmark.py`
(CSV/JSON) / `visualize.py` (matplotlib) / `cli.py` / Streamlit `app.py`.
`generate.py` makes watertight procedural meshes so validity is testable.

## Algorithms & math
- Face plane p = [n, d], n unit normal, d = −n·v₀. Face quadric Kp = ppᵀ.
- Vertex quadric Qv = Σ Kp over incident faces. Error at x: xᵀQx (homogeneous
  [x,y,z,1]) = Σ (signed distances)².
- Collapse: Q = Qu + Qv. Optimal x solves A x = −b with A = Q[:3,:3],
  b = Q[:3,3] (gradient of the quadratic = 0). Singular A ⇒ try endpoints +
  midpoint, take min error. (Implemented err(p) = pᵀAp + 2bᵀp + c after
  profiling showed vector-append overhead.)
- Heap: binary min-heap, O(log E) push/pop; version counters per vertex give
  lazy deletion — each stale entry is popped once, so total pushes =
  O(E + collapses × valence²) worst-case-ish, amortised fine in practice.
- Link condition: N(u)∩N(v) == vertices opposite faces containing edge uv.
  Necessary & sufficient for edge collapse to preserve topology (for manifold
  meshes). Flip guard: reject if any touched face's normal reverses or
  degenerates (zero area).
- Triangle quality q = 4√3·A/P² ∈ (0,1], 1 = equilateral.

## Complexity
Build quadrics O(F). Initial heap O(E log E) (E ≈ 3F/2 closed mesh). Each
collapse O(valence) topology work + O(valence) re-pushes at O(log E) each.
Overall roughly O(F log F) for fixed valence — measured: 9216-face torus,
75% reduction ≈ 7.5 s in pure Python (profiled hot spots were np.cross on
single triangles and per-collapse face-count sums; both fixed).

## Trade-offs & limitations
Pure-Python speed vs C++ production tools; flip/link guards occasionally
stall above target (reported in stats); deviation metrics are sampling
approximations (labelled); no crease/UV/boundary-feature preservation;
STL weld tolerance 1e-6.

## Debugging challenges (real ones from this build)
- STL round-trip broke after welding: `np.unique(return_inverse)` shape
  semantics changed in NumPy 2 → replaced with explicit dict welding.
- Benchmark used pre-optimisation timings; re-ran after fixes rather than
  publishing stale numbers (torus 75%: 77 s → 7.5 s after removing
  `face_alive.sum()` per collapse and `np.cross`/`np.append` overhead).
- Silent over-counting risk: counting faces via `sum()` each iteration was
  replaced by an incrementally maintained counter (and tested equal).

## 30 technical questions
1. **What is QEM?** Garland–Heckbert: error of simplifying measured against
   quadrics built from the original face planes; collapse cheapest-first.
2. **Why a quadric per vertex?** xᵀQx = Σ squared distances to incident
   planes — a single matrix summarises "how wrong is this vertex if moved".
3. **Optimal collapse position?** Minimise xᵀQx over merged Q: solve
   A x = −b; fallbacks endpoints/midpoint if A singular.
4. **Why a priority queue?** Cheapest-first order is the algorithm's core;
   a heap gives O(log E) extraction of the minimum vs O(E) linear scans.
5. **How are stale heap entries handled?** Lazy deletion: version counters
   bump on any neighbour change; entries whose versions mismatch (or whose
   endpoints died, or whose edge vanished) are skipped when popped. No
   decrease-key needed.
6. **What updates after a collapse?** Retained vertex gets Q_u += Q_v and the
   new position; faces that contained both endpoints die; v-only faces
   reattach to u; neighbours' versions bump and their edges to u re-push.
7. **Link condition?** Common neighbours of u,v must equal opposite vertices
   of edge-faces. Violating it changes genus/genus-equivalent topology or
   creates non-manifold structure — collapse rejected.
8. **Flip check?** If moving the vertex reverses any adjacent face normal
   (dot ≤ 0) the surface folds through itself — reject.
9. **Degenerate faces?** Zero-area triangles poison normals/quadrics; both
   rejected at collapse time and counted in the health report.
10. **Manifold/boundary/non-manifold edges?** Edge used by 2 faces = manifold;
    1 = boundary; >2 = non-manifold. Counted exactly in quality_report.
11. **Euler characteristic?** V − E + F = 2 − 2g for closed genus-g surfaces.
    Link-condition collapses preserve it; a useful invariant to assert.
12. **Why does collapsing remove exactly 2 faces (closed mesh)?** The edge is
    shared by 2 faces; those degenerate and vanish, others persist.
13. **Cost of collapsing to an endpoint vs optimal point?** Optimal ≤ endpoint
    error by construction (it's the constrained minimiser over candidates
    including endpoints). Singular cases fall back gracefully.
14. **Hausdorff distance?** sup over points on A of inf distance to B,
    symmetrised. Exact = O(V·T) naive; we sample vertices → labelled approx.
15. **RMS deviation?** sqrt(mean squared sampled distances) — average error,
    complementing Hausdorff's worst-case.
16. **Normal deviation?** Angle between vertex normals and nearest-face
    normals; catches shading damage distances miss.
17. **Triangle quality/aspect ratio?** q = 4√3A/P²; slivers (q→0) break
    rendering, FEM, physics. Tracked mean/min.
18. **Numerical stability?** Normalising face normals before quadrics (scale
    invariance); det threshold relative to ‖A‖³ for singularity; error
    clamped ≥ 0 (quadrics are PSD up to float noise).
19. **Why normalise planes?** Unnormalised planes weight big faces more;
    unit planes make xᵀQx true squared-distance sums.
20. **Boundary vertices?** Quadrics from boundary planes under-constrain
    movement along the boundary — production adds boundary constraint
    quadrics; here documented as a limitation (test meshes are closed).
21. **Sharp features/creases?** Plain QEM rounds them; fixes: weight faces
    near creases, or add feature quadrics (Garland's later work).
22. **Vertex clustering vs edge collapse?** Clustering snaps regions to grid
    points (fast, low quality); edge collapse preserves topology better.
23. **Progressive meshes?** Record collapses as a hierarchy for LOD streaming;
    same engine, extra bookkeeping (future work).
24. **OBJ vs STL trade-offs?** OBJ: indexed, text, extensions (vt/vn).
    STL: triangle soup, binary compact, no sharing/topology — hence welding.
25. **Welding tolerance risk?** Rounding to 1e-6 can merge distinct nearby
    vertices on fine meshes; tolerance is a documented knob.
26. **Testing a geometry algorithm?** Watertight procedural meshes give
    assertable invariants (0 boundary/non-manifold, Euler characteristic,
    determinism, deviation monotonic in reduction aggressiveness).
27. **Determinism?** Heap ties broken by insertion counter; dict/set
    iteration avoided in cost paths — same input ⇒ same output (tested).
28. **Memory?** O(V + F) quadrics (V×4×4 floats) + adjacency sets + heap
    entries (with stale growth bounded by pushes). tracemalloc peaks reported.
29. **When does it stall above target?** Flip/link rejections can exhaust
    valid candidates before target; stats expose counts instead of faking it.
30. **Production path?** Same QEM in C++ (libigl/fast-simplification style),
    or call a compiled QEM behind this API; add crease weights, exact
    Hausdorff via spatial index (BVH), self-intersection checks.

## 10 challenging follow-ups
1. **Optimal position lands far outside the edge — allow it?** Unconstrained
   minimiser can leave the local surface patch; that's where flip guards and
   candidate restriction (endpoints/midpoint) matter. Some implementations
   restrict to the edge segment for safety at slight error cost.
2. **Two collapses have equal cost — order matter?** Yes, affects quality
   slightly; tie-break deterministically (insertion counter) for reproducibility.
3. **Prove watertightness is preserved.** Link condition + deleting exactly
   the edge's faces preserves each edge's face-incidence count (2→2, 1→…
   for interior edges); tests assert boundary/non-manifold counts stay 0.
4. **Non-manifold input mesh?** Algorithm assumes manifold for guards;
   health report flags it first. Repair (edge splitting) is pre-processing
   future work — garbage-in is reported, not hidden.
5. **Huge mesh (10M faces)?** Python reference won't cut it: compiled QEM,
   spatial hashing, or out-of-core. Complexity is O(F log F) but constants
   matter — state this honestly (measured 9k faces ≈ 7.5 s).
6. **Texture seams/UVs?** Vertices must match in (position, UV, normal)
   space; collapsing across a seam tears texturing. Needs per-attribute
   quadrics or seam-locked vertices.
7. **Volume preservation?** QEM minimises surface deviation, not volume;
   thin shells can collapse through themselves — flip guard mitigates but
   doesn't guarantee volume. Specialised metrics exist.
8. **Exact Hausdorff fast?** BVH/kd-tree over triangles bounds search;
   sampling approximation is the pragmatic portfolio choice, labelled.
9. **Why did flip rejections spike (816 on torus run)?** Aggressive collapse
   ordering moves vertices across neighbours on thin torus tube regions;
   rejecting preserves validity at the cost of stalls — a quality/speed knob
   (`--no-flip-check` exists to demonstrate the difference).
10. **LOD streaming design?** Progressive mesh: store collapse sequence +
    vertex splits; client refines by budget. Same QEM core, serialised ops.

## Study checklist
Garland–Heckbert paper (quadric derivation) · link condition proof intuition ·
Euler characteristic · heap amortised analysis · point-triangle distance
(Ericson) · BVH acceleration · progressive meshes · libigl QEM ecosystem
(read, don't copy) · numerical conditioning of 3×3 solves.
