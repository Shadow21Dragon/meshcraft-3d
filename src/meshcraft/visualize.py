"""Before/after rendering with matplotlib (optional `viz` extra)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh import Mesh


def _draw(ax, mesh: Mesh, title: str, max_faces: int = 6000) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces = mesh.faces
    if len(faces) > max_faces:
        faces = faces[np.linspace(0, len(faces) - 1, max_faces).astype(int)]
        title += f"\n({max_faces} of {mesh.face_count} faces shown)"
    tris = mesh.vertices[faces]
    poly = Poly3DCollection(tris, alpha=0.85, linewidths=0.05)
    poly.set_facecolor("#7fb3d5")
    poly.set_edgecolor("#2e4053")
    ax.add_collection3d(poly)
    lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-9)))
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def render_comparison(
    original: Mesh, simplified: Mesh, output: str | Path, hausdorff_approx: float | None = None
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    _draw(
        ax1, original, f"Original\n{original.vertex_count} vertices · {original.face_count} faces"
    )
    title = f"Simplified\n{simplified.vertex_count} vertices · {simplified.face_count} faces"
    if hausdorff_approx is not None:
        title += f"\nHausdorff (approx) {hausdorff_approx:.4f}"
    _draw(ax2, simplified, title)
    fig.suptitle("MeshCraft 3D — before / after QEM simplification")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_mesh(mesh: Mesh, output: str | Path, title: str = "Mesh") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    _draw(ax, mesh, title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
