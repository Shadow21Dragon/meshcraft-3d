"""Generate procedural test meshes (sphere, torus, noisy sphere) as OBJ+STL."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meshcraft.generate import icosphere, torus
from meshcraft.mesh import save_mesh


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/generated")
    out.mkdir(parents=True, exist_ok=True)
    meshes = {
        "sphere": icosphere(radius=1.0, subdivisions=3),  # 1280 faces
        "torus": torus(nu=96, nv=48),  # 9216 faces
        "noisy_sphere": icosphere(radius=1.0, subdivisions=3, noise=0.03, seed=7),
    }
    for name, mesh in meshes.items():
        save_mesh(mesh, out / f"{name}.obj")
        save_mesh(mesh, out / f"{name}.stl")
        print(f"{name}: {mesh.vertex_count} vertices, {mesh.face_count} faces -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
