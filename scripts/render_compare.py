"""Render a genuine before/after comparison PNG for a mesh at a reduction.

Usage: python scripts/render_compare.py examples/generated/sphere.obj --reduction 0.9 -o docs/demo.png
Requires: pip install -e '.[viz]'
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meshcraft.mesh import load_mesh
from meshcraft.qem import simplify
from meshcraft.quality import deviation_report
from meshcraft.visualize import render_comparison


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--reduction", type=float, default=0.9)
    ap.add_argument("-o", "--output", default="docs/demo-before-after.png")
    args = ap.parse_args()
    mesh = load_mesh(args.input)
    simplified, _ = simplify(mesh, reduction=args.reduction)
    dev = deviation_report(mesh, simplified)
    out = render_comparison(mesh, simplified, args.output, dev["hausdorff_approx"])
    print(
        f"{mesh.face_count} -> {simplified.face_count} faces; Hausdorff(approx)={dev['hausdorff_approx']:.4f}; wrote {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
