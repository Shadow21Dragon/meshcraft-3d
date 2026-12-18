"""Mesh health checks and geometric quality metrics.

Every number is labelled:
- **exact**: computed from the full mesh (counts, topology, area, bbox).
- **sampling approximation**: Hausdorff/RMS/normal deviation computed from a
  capped, deterministic sample of vertices against triangles — the `method`
  field in the report states this explicitly. No metric is silently exact.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .mesh import Mesh


def triangle_areas(mesh: Mesh) -> np.ndarray:
    tris = mesh.vertices[mesh.faces]
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def face_normals(mesh: Mesh) -> np.ndarray:
    tris = mesh.vertices[mesh.faces]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    lens[lens == 0] = 1.0
    return n / lens


def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Area-weighted vertex normals."""
    tris = mesh.vertices[mesh.faces]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])  # weighted by 2*area
    vn = np.zeros_like(mesh.vertices)
    for k in range(3):
        np.add.at(vn, mesh.faces[:, k], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    lens[lens == 0] = 1.0
    return vn / lens


def _edge_counts(mesh: Mesh) -> Counter:
    e = np.vstack([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return Counter(map(tuple, e.tolist()))


def count_components(mesh: Mesh) -> int:
    """Connected components over vertices linked by faces (union-find)."""
    parent = list(range(mesh.vertex_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in mesh.faces.tolist():
        for x, y in ((a, b), (b, c)):
            rx, ry = find(int(x)), find(int(y))
            if rx != ry:
                parent[rx] = ry
    referenced = set(np.unique(mesh.faces).tolist()) if mesh.face_count else set()
    return len({find(v) for v in referenced})


def quality_report(mesh: Mesh) -> dict:
    """Exact topological/geometric health metrics for one mesh."""
    areas = triangle_areas(mesh) if mesh.face_count else np.empty(0)
    counts = _edge_counts(mesh)
    tris = mesh.vertices[mesh.faces] if mesh.face_count else np.empty((0, 3, 3))
    if mesh.face_count:
        perim = (
            np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
            + np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)
            + np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)
        )
        # Triangle quality q = 4*sqrt(3)*area / perimeter^2, in (0, 1]; 1 = equilateral.
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(
                perim > 0, 4 * np.sqrt(3) * areas / np.where(perim > 0, perim, 1) ** 2, 0.0
            )
        aspect = np.where(
            areas > 0, perim**2 / (4 * np.sqrt(3) * np.where(areas > 0, areas, 1)), np.inf
        )
    else:
        q = aspect = np.empty(0)
    referenced = len(set(np.unique(mesh.faces).tolist())) if mesh.face_count else 0
    return {
        "vertex_count": mesh.vertex_count,
        "face_count": mesh.face_count,
        "edge_count": len(counts),
        "referenced_vertices": referenced,
        "unreferenced_vertices": mesh.vertex_count - referenced,
        "degenerate_faces": int(np.sum(areas < 1e-12)) if mesh.face_count else 0,
        "boundary_edges": int(sum(1 for c in counts.values() if c == 1)),
        "nonmanifold_edges": int(sum(1 for c in counts.values() if c > 2)),
        "connected_components": count_components(mesh),
        "surface_area": float(areas.sum()),
        "bbox_min": mesh.vertices.min(axis=0).tolist() if mesh.vertex_count else [0, 0, 0],
        "bbox_max": mesh.vertices.max(axis=0).tolist() if mesh.vertex_count else [0, 0, 0],
        "bbox_size": (mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)).tolist()
        if mesh.vertex_count
        else [0, 0, 0],
        "triangle_quality_mean": float(np.mean(q)) if len(q) else 0.0,
        "triangle_quality_min": float(np.min(q)) if len(q) else 0.0,
        "aspect_ratio_mean": float(np.mean(aspect[np.isfinite(aspect)])) if len(aspect) else 0.0,
        "aspect_ratio_max": float(np.max(aspect[np.isfinite(aspect)])) if len(aspect) else 0.0,
        "method": "exact (full mesh)",
    }


# --------------------------------------------------------------------------
# Deviation metrics (sampling approximations — labelled as such)
# --------------------------------------------------------------------------


def _closest_point_on_triangles(points: np.ndarray, tris: np.ndarray):
    """Vectorised closest point on triangle (Ericson's algorithm).

    points: (P, 3); tris: (T, 3, 3). Returns (distances (P,), tri_index (P,)).
    Memory is O(P*T) transiently — callers chunk points and cap samples.
    """
    P, T = len(points), len(tris)
    best_d2 = np.full(P, np.inf)
    best_idx = np.zeros(P, dtype=np.int64)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    ab, ac = b - a, c - a
    for start in range(0, T, 512):
        sl = slice(start, min(start + 512, T))
        a_, ab_, ac_ = a[sl], ab[sl], ac[sl]
        # Region tests via barycentric dot products, broadcast (P, t, 3)
        ap = points[:, None, :] - a_[None, :, :]
        d1 = np.einsum("ptc,tc->pt", ap, ab_)
        d2 = np.einsum("ptc,tc->pt", ap, ac_)
        # Closest point candidates: use the parametric projection clamped by
        # barycentric coordinates solved from the normal equations.
        d3 = np.einsum("tc,tc->t", ab_, ab_)[None, :]
        d4 = np.einsum("tc,tc->t", ab_, ac_)[None, :]
        d5 = np.einsum("tc,tc->t", ac_, ac_)[None, :]
        denom = d3 * d5 - d4 * d4
        denom = np.where(np.abs(denom) < 1e-18, 1e-18, denom)
        v = np.clip((d5 * d1 - d4 * d2) / denom, 0.0, None)
        w = np.clip((d3 * d2 - d4 * d1) / denom, 0.0, None)
        # If v+w > 1 the closest point lies on edge bc; project there instead.
        over = (v + w) > 1.0
        bc = c[sl] - b[sl]
        bp = points[:, None, :] - b[sl][None, :, :]
        denom_bc = np.einsum("tc,tc->t", bc, bc)[None, :]
        denom_bc = np.where(denom_bc < 1e-18, 1e-18, denom_bc)
        t_bc = np.clip(np.einsum("ptc,tc->pt", bp, bc) / denom_bc, 0.0, 1.0)
        closest_interior = a_[None] + v[:, :, None] * ab_[None] + w[:, :, None] * ac_[None]
        closest_bc = b[sl][None] + t_bc[:, :, None] * bc[None]
        closest = np.where(over[:, :, None], closest_bc, closest_interior)
        d2_all = np.einsum(
            "ptc,ptc->pt", points[:, None, :] - closest, points[:, None, :] - closest
        )
        # Also consider the three edges explicitly (covers vertex regions where
        # the clamped solution above can be off for obtuse cases).
        for p0, p1 in ((a_, b[sl]), (b[sl], c[sl]), (c[sl], a_)):
            edge = p1 - p0
            rel = points[:, None, :] - p0[None]
            dd = np.einsum("tc,tc->t", edge, edge)[None, :]
            dd = np.where(dd < 1e-18, 1e-18, dd)
            tt = np.clip(np.einsum("ptc,tc->pt", rel, edge) / dd, 0.0, 1.0)
            cp = p0[None] + tt[:, :, None] * edge[None]
            d2e = np.einsum("ptc,ptc->pt", points[:, None, :] - cp, points[:, None, :] - cp)
            d2_all = np.minimum(d2_all, d2e)
        local_best = np.argmin(d2_all, axis=1)
        local_d2 = d2_all[np.arange(P), local_best]
        better = local_d2 < best_d2
        best_d2 = np.where(better, local_d2, best_d2)
        best_idx = np.where(better, local_best + start, best_idx)
        _ = (d1, d2)  # kept for readability of the derivation above
    return np.sqrt(best_d2), best_idx


def deviation_report(reference: Mesh, simplified: Mesh, max_samples: int = 1500) -> dict:
    """Approximate Hausdorff / RMS / normal deviation (sampled, labelled).

    Exact Hausdorff distance to a triangle surface is computable but O(V*T);
    we cap samples deterministically (even stride) and say so. Distances are
    vertex-to-triangle in both directions, combined symmetrically.
    """

    def sample_points(m: Mesh) -> np.ndarray:
        if m.vertex_count <= max_samples:
            return m.vertices
        idx = np.linspace(0, m.vertex_count - 1, max_samples).astype(int)
        return m.vertices[idx]

    def directed(src_pts: np.ndarray, dst: Mesh):
        tris = dst.vertices[dst.faces]
        if len(tris) > 8000:  # deterministic stride cap — approximation grows, labelled
            tris = tris[np.linspace(0, len(tris) - 1, 8000).astype(int)]
        dists, tri_idx = _closest_point_on_triangles(src_pts, tris)
        return dists, tri_idx, tris

    a_pts, b_pts = sample_points(reference), sample_points(simplified)
    d_ab, idx_ab, tris_b = directed(a_pts, simplified)
    d_ba, _, _ = directed(b_pts, reference)
    all_d = np.concatenate([d_ab, d_ba]) if len(d_ab) + len(d_ba) else np.array([0.0])

    # Normal deviation: angle between reference vertex normals and the normal
    # of the nearest simplified face (sampled one direction only).
    vn = vertex_normals(reference)
    fn_b_full = face_normals(simplified)
    if len(simplified.faces) > 8000:
        # tri_idx refers to the capped tris; recompute mapping approximately by
        # scaling — only used for the labelled approximation.
        scale = len(simplified.faces) / float(len(tris_b))
        fn_idx = np.clip((idx_ab * scale).astype(int), 0, len(fn_b_full) - 1)
    else:
        fn_idx = idx_ab
    src_idx = (
        np.linspace(0, reference.vertex_count - 1, len(a_pts)).astype(int)
        if reference.vertex_count > max_samples
        else np.arange(len(a_pts))
    )
    dots = (
        np.clip(np.einsum("pc,pc->p", vn[src_idx], fn_b_full[fn_idx]), -1, 1)
        if reference.vertex_count
        else np.array([1.0])
    )
    angles = np.degrees(np.arccos(dots))

    return {
        "hausdorff_approx": float(all_d.max()),
        "hausdorff_ref_to_simplified": float(d_ab.max()) if len(d_ab) else 0.0,
        "hausdorff_simplified_to_ref": float(d_ba.max()) if len(d_ba) else 0.0,
        "rms_deviation_approx": float(np.sqrt(np.mean(all_d**2))),
        "normal_deviation_mean_deg_approx": float(np.mean(angles)) if len(angles) else 0.0,
        "normal_deviation_max_deg_approx": float(np.max(angles)) if len(angles) else 0.0,
        "samples_reference": len(a_pts),
        "samples_simplified": len(b_pts),
        "method": "APPROXIMATION: sampled vertices (even stride, capped) to triangle surface, both directions; not exact Hausdorff",
    }


def compare_reports(
    original: Mesh, simplified: Mesh, elapsed_s: float, include_deviation: bool = True
) -> dict:
    rep_o, rep_s = quality_report(original), quality_report(simplified)
    report = {
        "original": rep_o,
        "simplified": rep_s,
        "face_reduction_pct": round(100.0 * (1 - rep_s["face_count"] / rep_o["face_count"]), 3)
        if rep_o["face_count"]
        else 0.0,
        "vertex_reduction_pct": round(
            100.0 * (1 - rep_s["vertex_count"] / rep_o["vertex_count"]), 3
        )
        if rep_o["vertex_count"]
        else 0.0,
        "processing_time_s": round(float(elapsed_s), 6),
        "deviation": deviation_report(original, simplified)
        if include_deviation
        else {"method": "skipped by caller"},
    }
    return report
