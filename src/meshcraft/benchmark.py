"""Benchmark pipeline: simplify at several reduction ratios, report honestly.

Memory: peak Python allocations via `tracemalloc` (labelled as such — it does
not count NumPy buffers allocated outside the Python allocator in all cases,
but the big arrays here go through NumPy and show up approximately; treat the
number as indicative, not exact RSS).
"""

from __future__ import annotations

import csv
import json
import logging
import platform
import time
import tracemalloc
from pathlib import Path

from .mesh import Mesh, load_mesh
from .qem import simplify
from .quality import compare_reports, quality_report

logger = logging.getLogger(__name__)


def benchmark_mesh(mesh: Mesh, name: str, reductions: list[float]) -> list[dict]:
    rows: list[dict] = []
    base = quality_report(mesh)
    for red in reductions:
        tracemalloc.start()
        t0 = time.perf_counter()
        simplified, stats = simplify(mesh, reduction=red)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        report = compare_reports(mesh, simplified, elapsed)
        rows.append(
            {
                "mesh": name,
                "reduction_requested": red,
                "original_faces": base["face_count"],
                "simplified_faces": stats.final_faces,
                "face_reduction_pct": report["face_reduction_pct"],
                "original_vertices": base["vertex_count"],
                "simplified_vertices": simplified.vertex_count,
                "processing_time_s": round(elapsed, 6),
                "peak_memory_mb_tracemalloc": round(peak / 1e6, 3),
                "collapses": stats.collapses,
                "hausdorff_approx": round(report["deviation"]["hausdorff_approx"], 8),
                "rms_deviation_approx": round(report["deviation"]["rms_deviation_approx"], 8),
                "valid_boundary_edges": report["simplified"]["boundary_edges"],
                "valid_nonmanifold_edges": report["simplified"]["nonmanifold_edges"],
                "degenerate_faces_simplified": report["simplified"]["degenerate_faces"],
            }
        )
        logger.info("%s reduction=%.2f -> %d faces in %.3fs", name, red, stats.final_faces, elapsed)
    return rows


def run_benchmark(
    mesh_paths: list[str | Path], reductions: list[float], output_dir: str | Path
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for path in mesh_paths:
        mesh = load_mesh(path)
        all_rows.extend(benchmark_mesh(mesh, Path(path).name, reductions))

    csv_path = out / "benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()) if all_rows else [])
        writer.writeheader()
        writer.writerows(all_rows)

    payload = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "method_notes": "time=perf_counter around simplify only; memory=tracemalloc peak (Python allocations)",
        },
        "results": all_rows,
    }
    (out / "benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
