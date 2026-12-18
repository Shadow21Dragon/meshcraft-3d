# MeshCraft 3D

A from-scratch **Quadric Error Metrics (QEM) mesh simplifier** with a mesh
health-check/quality-report module, benchmarking pipeline, CLI, and Streamlit
UI. No library `simplify()` is called anywhere — the edge-collapse engine
(quadrics, optimal collapse positions, priority queue, topology guards) is
implemented in [`src/meshcraft/qem.py`](src/meshcraft/qem.py) and every line
is tied to the Garland–Heckbert formulation.

![Before/after: 1280-face sphere simplified to 128 faces](docs/demo-before-after.png)

*Genuine output of this code (`scripts/render_compare.py`, reduction 0.9).
Hausdorff values in this project are labelled sampling approximations — see
Quality metrics.*

## Problem

Games, AR/VR, 3D printing, and web delivery all need the same thing: far
fewer polygons with the shape intact. Naive decimation (random vertex
deletion, uniform grid snapping) destroys silhouettes and creates invalid
geometry. QEM edge collapse is the classic principled answer: collapse the
cheapest edge first, where "cheap" is a mathematically grounded error
measure, and never break the mesh's topology.

## Architecture

```mermaid
flowchart LR
    IN["OBJ / STL<br/>(own parsers)"] --> M["Mesh<br/>vertices + faces"]
    M --> Q["Vertex quadrics<br/>Q = Σ p·pᵀ per face plane"]
    Q --> H["Priority queue<br/>edge costs, lazy deletion<br/>via version counters"]
    H --> COL["Edge collapse<br/>optimal position from Q<br/>link-condition + flip guards"]
    COL -->|"update quadrics,<br/>re-push neighbours"| H
    COL --> OUT["Simplified mesh<br/>OBJ / STL export"]
    M --> QC["Quality report<br/>topology, area, bbox,<br/>triangle quality"]
    OUT --> DEV["Deviation report<br/>Hausdorff/RMS/normal<br/>(labelled approximations)"]
    QC --> REP["JSON/CSV reports<br/>+ before/after renders"]
    DEV --> REP
```

## Features

- **QEM from scratch**: per-vertex quadrics from face planes, optimal collapse
  position by solving the 3×3 system (endpoint/midpoint fallback when
  singular), min-heap of edge costs with version-counter lazy deletion
- **Topology safety**: link-condition check + normal-flip/degeneracy rejection
  — watertight inputs stay watertight (asserted in tests, not just claimed)
- Stop by target face count **or** reduction ratio; collapse/rejection stats
- OBJ (incl. negative indices, polygon fan triangulation) and STL (ASCII +
  binary, vertex welding) loading; OBJ/binary-STL export — all hand-written
- **Quality module**: counts, reduction %, edges, degenerate/boundary/
  non-manifold edges, connected components, surface area, bbox, triangle
  quality/aspect stats — plus Hausdorff/RMS/normal deviation explicitly
  labelled as sampling approximations with the method stated in every report
- **Benchmark pipeline**: multiple meshes × reduction ratios → CSV + JSON
  (time, tracemalloc peak, deviation, validity)
- Streamlit UI (`app.py`): upload → preview → reduction slider → simplify →
  compare reports → download mesh/report
- Procedural watertight test meshes (icosphere, torus, noisy sphere) — no
  external assets required

## Tech stack

Python ≥3.10 · NumPy (core) · matplotlib (visualisation, optional) ·
Streamlit (UI, optional) · pytest · ruff

## Installation

```bash
git clone https://github.com/shadow21dragon/meshcraft-3d.git
cd meshcraft-3d
python -m venv .venv
# Windows: .venv\Scripts\activate    Unix/macOS: source .venv/bin/activate
pip install -e ".[dev]"        # core + tests + rendering
pip install -e ".[ui]"         # + Streamlit UI
```

## Usage

```bash
python scripts/make_test_meshes.py examples/generated   # sphere/torus/noisy sphere

# Health report
meshcraft report examples/generated/sphere.obj

# Simplify by ratio or absolute target, with a JSON quality report
meshcraft simplify examples/generated/sphere.obj -o out/sphere_small.obj --reduction 0.75 --report out/report.json
meshcraft simplify examples/generated/torus.obj  -o out/torus_small.stl  --target-faces 2000

# Benchmark (writes bench/benchmark.csv + .json + environment/method notes)
meshcraft benchmark --meshes examples/generated/sphere.obj examples/generated/noisy_sphere.obj \
    --reductions 0.25,0.5,0.75,0.9 --output-dir bench

# Before/after render
python scripts/render_compare.py examples/generated/sphere.obj --reduction 0.9 -o docs/demo.png

# UI
streamlit run app.py
```

Library use: `from meshcraft import load_mesh, simplify, quality_report`.

## Benchmark (measured on this machine)

Method: `meshcraft benchmark` above; time is `perf_counter` around simplify
only; memory is `tracemalloc` peak (Python allocations — indicative, labelled
in the JSON). Machine: Intel Core i5-1035G1, 12 GB RAM, Windows, Python 3.11.
This is a readable pure Python/NumPy implementation — correct and inspectable
first, fast second (see Limitations).

| Mesh | Faces | Reduction | Output faces | Time | Hausdorff (approx) | RMS (approx) | Boundary/non-manifold/degenerate |
|---|---|---|---|---|---|---|---|
| sphere | 1280 | 25% | 960 | 1.50 s | 0.0083 | 0.0028 | 0 / 0 / 0 |
| sphere | 1280 | 50% | 640 | 2.63 s | 0.0134 | 0.0054 | 0 / 0 / 0 |
| sphere | 1280 | 75% | 320 | 3.91 s | 0.0343 | 0.0117 | 0 / 0 / 0 |
| sphere | 1280 | 90% | 128 | 4.33 s | 0.0891 | 0.0296 | 0 / 0 / 0 |
| noisy sphere | 1280 | 90% | 128 | 5.36 s | 0.2037 | 0.0527 | 0 / 0 / 0 |
| torus | 9216 | 75% | 2304 | 7.49 s | 0.0136 | — | 0 / 0 / 0 |

Read the trade-off in the numbers: aggressive reduction costs deviation
(sphere 90%: Hausdorff ≈ 0.089 on a radius-1 sphere) and noise amplifies it
(noisy sphere: 0.204). Torus at 75% keeps deviation tiny because its samples
are dense along the surface. Quality-vs-compression is always measured here,
never asserted.

## Quality metrics: exact vs approximation

- **Exact** (whole mesh): vertex/face/edge counts, degenerate faces, boundary
  and non-manifold edges, connected components, surface area, bounding box,
  triangle quality `q = 4√3·A/P² ∈ (0,1]` and aspect-ratio statistics.
- **Approximation** (labelled `"APPROXIMATION…"` in every JSON report):
  Hausdorff/RMS deviation from capped, even-stride vertex samples to the
  triangle surface (both directions), and normal deviation via nearest-face
  normals. Exact Hausdorff is O(V·T); the approximation is the pragmatic
  choice at portfolio scale and is never presented as exact.

## Tests

```bash
pytest -q    # 15 tests: IO round-trips (OBJ/STL ascii+binary), watertightness
             # preserved under simplification, reduction monotonicity vs
             # deviation, determinism, benchmark rows, error handling
ruff check src tests scripts app.py && ruff format --check src tests scripts app.py
```

The Streamlit UI is syntax-checked (`py_compile`) but not exercised headlessly
in CI — run `streamlit run app.py` locally. Docker builds were not tested in
the development environment (no Docker available); the `Dockerfile` is a
standard CPU CLI image.

## Project structure

```
src/meshcraft/
  mesh.py       Mesh type + hand-written OBJ/STL parsers & exporters
  qem.py        QEM simplifier: quadrics, optimal positions, heap, guards
  quality.py    health report + labelled deviation approximations
  generate.py   procedural icosphere/torus/noisy-sphere test meshes
  benchmark.py  multi-ratio benchmark -> CSV/JSON (+ method notes)
  visualize.py  matplotlib before/after rendering
  cli.py        `meshcraft report|simplify|benchmark`
app.py          Streamlit UI      scripts/  mesh generation, rendering
tests/          docs/ renders     examples/ generated meshes (regenerable)
```

## Limitations & future work

- **Performance**: pure Python/NumPy reference implementation. A 9k-face torus
  at 75% reduction takes ~7.5 s; production would want C++ (e.g. via a compiled
  extension) or an existing optimised QEM with the same guards.
- Link-condition + flip guards can *stall* above the target on pathological
  meshes (output faces > requested); stats report rejection counts honestly.
- No boundary-preservation weighting, feature/crease preservation, UV/texture
  seams, or volume preservation — sharp-feature meshes will round off.
- Deviation metrics are sampling approximations (see above); no exact
  Hausdorff, no self-intersection detection beyond flip checks.
- STL welding rounds to 1e-6 — meshes with finer detail could weld incorrectly.

## Acknowledgments

- Algorithm: Garland & Heckbert, *Surface Simplification Using Quadric Error
  Metrics*, SIGGRAPH 1997 (idea and math; implementation original to this repo).
- 3D-vision learning references from
  [ashishpatel26/500-AI-…-Projects](https://github.com/ashishpatel26/500-AI-Machine-learning-Deep-learning-Computer-vision-NLP-Projects-with-code)
  item 94 informed the topic choice. Source repos carry no SPDX license, so no
  code or assets were reused; test meshes are procedurally generated here.

MIT License — see [LICENSE](LICENSE).
