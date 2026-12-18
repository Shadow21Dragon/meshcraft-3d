"""MeshCraft CLI.

Examples:
  meshcraft report examples/sphere.obj
  meshcraft simplify examples/sphere.obj -o out/sphere_50.obj --reduction 0.5 --report out/report.json
  meshcraft simplify examples/sphere.obj -o out/sphere.stl --target-faces 200
  meshcraft benchmark --meshes examples/generated --output-dir bench
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .benchmark import run_benchmark
from .logging_config import setup_logging
from .mesh import load_mesh, save_mesh
from .qem import simplify
from .quality import compare_reports, quality_report

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="meshcraft", description="QEM mesh simplification toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    rep = sub.add_parser("report", help="Print a mesh health report")
    rep.add_argument("input")

    sim = sub.add_parser("simplify", help="Simplify a mesh with QEM edge collapse")
    sim.add_argument("input")
    sim.add_argument("-o", "--output", required=True)
    sim.add_argument("--reduction", type=float, default=None, help="fraction to remove, e.g. 0.5")
    sim.add_argument("--target-faces", type=int, default=None)
    sim.add_argument("--report", default=None, help="write JSON comparison report here")
    sim.add_argument("--no-flip-check", action="store_true", help="disable normal-flip rejection")

    ben = sub.add_parser("benchmark", help="Benchmark reductions over mesh files/dirs")
    ben.add_argument("--meshes", nargs="+", required=True, help="mesh files or directories")
    ben.add_argument(
        "--reductions", default="0.25,0.5,0.75,0.9", help="comma-separated reduction fractions"
    )
    ben.add_argument("--output-dir", default="bench")
    return p


def _collect_meshes(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out += sorted(p.glob("*.obj")) + sorted(p.glob("*.stl"))
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(f"No such mesh or directory: {raw}")
    if not out:
        raise ValueError("No .obj/.stl meshes found")
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    if args.command == "report":
        print(json.dumps(quality_report(load_mesh(args.input)), indent=2))
        return 0
    if args.command == "simplify":
        mesh = load_mesh(args.input)
        t0 = time.perf_counter()
        simplified, stats = simplify(
            mesh,
            target_faces=args.target_faces,
            reduction=args.reduction,
            check_flip=not args.no_flip_check,
        )
        elapsed = time.perf_counter() - t0
        save_mesh(simplified, args.output)
        print(
            json.dumps(
                {
                    "input_faces": stats.original_faces,
                    "output_faces": stats.final_faces,
                    "collapses": stats.collapses,
                    "rejected_link_condition": stats.rejected_link_condition,
                    "rejected_flip_or_degenerate": stats.rejected_flip_or_degenerate,
                    "elapsed_s": round(elapsed, 6),
                    "output": str(args.output),
                },
                indent=2,
            )
        )
        if args.report:
            report = compare_reports(mesh, simplified, elapsed)
            report["simplify_stats"] = stats.__dict__
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0
    if args.command == "benchmark":
        reductions = [float(x) for x in args.reductions.split(",") if x.strip()]
        payload = run_benchmark(_collect_meshes(args.meshes), reductions, args.output_dir)
        print(
            f"Wrote {args.output_dir}/benchmark.csv and benchmark.json "
            f"({len(payload['results'])} runs)"
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
