"""Quadric Error Metric (QEM) edge-collapse simplification — from scratch.

Reference idea: Garland & Heckbert, "Surface Simplification Using Quadric
Error Metrics", SIGGRAPH 1997. Everything below is an original
implementation of that published algorithm (no library simplify calls).

Idea in one paragraph
---------------------
Each face defines a plane. For a vertex v, its **quadric** Q_v is the sum
over incident faces of Kp = p p^T, where p = [n, d] is the plane equation
(n·x + d = 0). For any candidate point x, x^T Q_v x = sum of squared
distances from x to those planes — the error of moving v to x. Collapsing
edge (u, v) to a new point x merges the quadrics (Q = Q_u + Q_v) and picks
the x minimising x^T Q x: solve the 3x3 system from Q's top-left block
(falling back to endpoints/midpoint when singular). Edges are collapsed
cheapest-first from a priority queue; after each collapse the affected
quadrics/topology change, so neighbouring edge costs are recomputed and
re-pushed (lazy deletion via per-vertex version counters — stale heap
entries are skipped when popped).

Topology safety: a collapse is rejected if it violates the **link
condition** (common neighbours of u/v must be exactly the vertices opposite
the faces containing edge uv) or would flip/degenerate a neighbouring face.
This preserves manifoldness instead of producing the self-intersecting
soups naive cheapest-first collapsing creates.

Complexity: building quadrics is O(F). Each collapse costs O(valence) work;
with a binary heap, removing the minimum is O(log E) amortised (each stale
entry is pushed/popped once, so total pushes are O(E + collapses·valence)).
Memory O(V + F + heap entries).
"""

from __future__ import annotations

import heapq
import itertools
import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .mesh import Mesh, load_mesh  # noqa: F401  (load_mesh re-exported for convenience)

logger = logging.getLogger(__name__)


@dataclass
class SimplifyStats:
    original_faces: int
    final_faces: int
    collapses: int = 0
    rejected_link_condition: int = 0
    rejected_flip_or_degenerate: int = 0
    stale_heap_entries_skipped: int = 0
    elapsed_s: float = 0.0


@dataclass
class QEMSimplifier:
    mesh: Mesh
    check_flip: bool = True
    boundary_weight: float = (
        1.0  # reserved: extra quadrics on boundary edges (0=off semantics: weight multiplies)
    )

    # working state (built in __post_init__)
    positions: np.ndarray = field(init=False)
    faces: list[list[int]] = field(init=False)
    face_alive: np.ndarray = field(init=False)
    alive: np.ndarray = field(init=False)
    quadrics: np.ndarray = field(init=False)  # (n, 4, 4)
    vertex_faces: list[set[int]] = field(init=False)
    version: np.ndarray = field(init=False)
    _heap: list = field(default_factory=list, init=False)
    _tie: itertools.count = field(default_factory=itertools.count, init=False)
    _alive_faces: int = field(default=0, init=False)  # counter, not sum() per collapse
    stats: SimplifyStats = field(init=False)

    def __post_init__(self) -> None:
        m = self.mesh
        self.positions = m.vertices.astype(np.float64).copy()
        self.faces = m.faces.tolist()
        self.face_alive = np.ones(m.face_count, dtype=bool)
        self._alive_faces = m.face_count
        self.alive = np.ones(m.vertex_count, dtype=bool)
        self.quadrics = np.zeros((m.vertex_count, 4, 4))
        self.vertex_faces = [set() for _ in range(m.vertex_count)]
        self.version = np.zeros(m.vertex_count, dtype=np.int64)
        self.stats = SimplifyStats(m.face_count, m.face_count)
        self._build_quadrics()
        for fi, f in enumerate(self.faces):
            for v in f:
                self.vertex_faces[v].add(fi)
        self._push_all_edges()

    # -- quadrics ------------------------------------------------------------
    def _build_quadrics(self) -> None:
        tris = self.positions[np.array(self.faces)] if self.faces else np.empty((0, 3, 3))
        if len(tris) == 0:
            return
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        lens = np.linalg.norm(normals, axis=1)
        ok = lens > 1e-14
        normals = np.where(ok[:, None], normals / np.where(lens == 0, 1, lens)[:, None], 0.0)
        d = -np.einsum("fc,fc->f", normals, tris[:, 0])
        planes = np.hstack([normals, d[:, None]])  # (F, 4)
        face_q = planes[:, :, None] * planes[:, None, :]  # (F, 4, 4)
        for fi, f in enumerate(self.faces):
            if not ok[fi]:
                continue
            for v in f:
                self.quadrics[v] += face_q[fi]

    def _optimal_position(self, u: int, v: int) -> tuple[np.ndarray, float]:
        Q = self.quadrics[u] + self.quadrics[v]
        candidates = [
            self.positions[u],
            self.positions[v],
            0.5 * (self.positions[u] + self.positions[v]),
        ]
        A = Q[:3, :3]
        try:
            det = float(np.linalg.det(A))
            scale = float(np.max(np.abs(A))) if A.size else 0.0
            if abs(det) > 1e-12 * (scale**3 + 1e-30):
                sol = np.linalg.solve(A, -Q[:3, 3])
                if np.all(np.isfinite(sol)):
                    candidates.append(sol)
        except np.linalg.LinAlgError:
            pass
        # Error without building [x,y,z,1] vectors: err(p) = p^T A p + 2 b^T p + c
        # where Q = [[A, b], [b^T, c]]. (Profiling showed np.append + 4x4 matvec
        # per candidate dominated _optimal_position's runtime.)
        A, bvec, c = Q[:3, :3], Q[:3, 3], float(Q[3, 3])
        best_pos, best_err = candidates[0], np.inf
        for cand in candidates:
            p = np.asarray(cand, dtype=np.float64)
            err = float(p @ A @ p + 2.0 * (bvec @ p) + c)
            if err < best_err:
                best_pos, best_err = p, err
        return best_pos, max(best_err, 0.0)

    # -- topology helpers ------------------------------------------------------
    def _neighbors(self, v: int) -> set[int]:
        out: set[int] = set()
        for fi in self.vertex_faces[v]:
            if self.face_alive[fi]:
                out.update(self.faces[fi])
        out.discard(v)
        return out

    def _edge_faces(self, u: int, v: int) -> list[int]:
        return [fi for fi in self.vertex_faces[u] if self.face_alive[fi] and v in self.faces[fi]]

    def _link_condition_ok(self, u: int, v: int) -> bool:
        common = self._neighbors(u) & self._neighbors(v)
        opposite: set[int] = set()
        for fi in self._edge_faces(u, v):
            opposite.update(x for x in self.faces[fi] if x not in (u, v))
        return common == opposite

    @staticmethod
    def _normal(tri_pts: np.ndarray) -> np.ndarray:
        # Manual cross product: np.cross on single triangles carries heavy
        # axis-normalisation overhead (top profiler hotspot).
        a = tri_pts[1] - tri_pts[0]
        b = tri_pts[2] - tri_pts[0]
        return np.array(
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        )

    def _flip_or_degenerate(self, u: int, v: int, new_pos: np.ndarray) -> bool:
        """True if moving v->u at new_pos flips or degenerates any touching face."""
        affected = self.vertex_faces[u] | self.vertex_faces[v]
        for fi in affected:
            if not self.face_alive[fi]:
                continue
            f = self.faces[fi]
            if u in f and v in f:
                continue  # this face is deleted by the collapse
            old_pts = self.positions[f]
            new_pts = np.array([new_pos if x in (u, v) else self.positions[x] for x in f])
            n_old, n_new = self._normal(old_pts), self._normal(new_pts)
            if np.linalg.norm(n_new) < 1e-14:
                return True
            if self.check_flip and float(n_old @ n_new) <= 0:
                return True
        return False

    # -- heap --------------------------------------------------------------------
    def _push_edge(self, u: int, v: int) -> None:
        if u == v or not (self.alive[u] and self.alive[v]):
            return
        _, cost = self._optimal_position(u, v)
        heapq.heappush(
            self._heap, (cost, next(self._tie), u, v, int(self.version[u]), int(self.version[v]))
        )

    def _push_all_edges(self) -> None:
        seen: set[tuple[int, int]] = set()
        for a, b, c in self.faces:
            for x, y in ((a, b), (b, c), (c, a)):
                key = (min(x, y), max(x, y))
                if key not in seen:
                    seen.add(key)
                    self._push_edge(*key)

    # -- collapse ------------------------------------------------------------------
    def _collapse(self, u: int, v: int, new_pos: np.ndarray) -> None:
        both = set(self._edge_faces(u, v))
        for fi in both:  # faces containing the edge degenerate and are removed
            self.face_alive[fi] = False
            self._alive_faces -= 1
            for x in self.faces[fi]:
                self.vertex_faces[x].discard(fi)
        for fi in list(self.vertex_faces[v]):  # reattach v-only faces to u
            f = self.faces[fi]
            self.faces[fi] = [u if x == v else x for x in f]
            self.vertex_faces[v].discard(fi)
            self.vertex_faces[u].add(fi)
        self.quadrics[u] += self.quadrics[v]
        self.positions[u] = new_pos
        self.alive[v] = False
        self.vertex_faces[v] = set()
        self.version[u] += 1
        self.version[v] += 1
        affected = self._neighbors(u) | {u}
        for w in affected:
            if w != u:
                self.version[w] += 1
        for w in affected:
            if w == u:
                for nb in self._neighbors(u):
                    self._push_edge(u, nb)
            else:
                self._push_edge(u, w)
        self.stats.collapses += 1

    # -- main loop -------------------------------------------------------------------
    def simplify(self, target_faces: int) -> Mesh:
        if target_faces < 4:
            raise ValueError("target_faces must be >= 4")
        t0 = time.perf_counter()
        alive_faces = self._alive_faces
        while alive_faces > target_faces and self._heap:
            cost, _, u, v, vu, vv = heapq.heappop(self._heap)
            if not (self.alive[u] and self.alive[v]):
                self.stats.stale_heap_entries_skipped += 1
                continue
            if int(self.version[u]) != vu or int(self.version[v]) != vv:
                self.stats.stale_heap_entries_skipped += 1
                continue
            if v not in self._neighbors(u):
                self.stats.stale_heap_entries_skipped += 1
                continue
            new_pos, true_cost = self._optimal_position(u, v)
            if abs(true_cost - cost) > 1e-9 * (1.0 + abs(true_cost)):
                self._push_edge(u, v)  # cost drifted — reinsert with fresh cost
                continue
            if not self._link_condition_ok(u, v):
                self.stats.rejected_link_condition += 1
                continue  # version-gated: retried only after neighbours change
            if self._flip_or_degenerate(u, v, new_pos):
                self.stats.rejected_flip_or_degenerate += 1
                continue
            before = alive_faces
            self._collapse(u, v, new_pos)
            alive_faces = self._alive_faces
            logger.debug(
                "collapse %d->%d cost=%.6g faces %d->%d", u, v, true_cost, before, alive_faces
            )
        self.stats.final_faces = alive_faces
        self.stats.elapsed_s = time.perf_counter() - t0
        return self._compact()

    def _compact(self) -> Mesh:
        remap = -np.ones(self.mesh.vertex_count, dtype=np.int64)
        alive_idx = np.where(self.alive)[0]
        remap[alive_idx] = np.arange(len(alive_idx))
        faces = np.array(
            [self.faces[fi] for fi in range(len(self.faces)) if self.face_alive[fi]], dtype=np.int64
        ).reshape(-1, 3)
        faces = remap[faces] if len(faces) else faces
        return Mesh(self.positions[alive_idx].copy(), faces)


def simplify(
    mesh: Mesh,
    target_faces: int | None = None,
    reduction: float | None = None,
    check_flip: bool = True,
) -> tuple[Mesh, SimplifyStats]:
    """Simplify `mesh` to `target_faces` faces or by `reduction` fraction in [0, 1).

    Exactly one stopping criterion must be given. Returns (mesh, stats).
    """
    if (target_faces is None) == (reduction is None):
        raise ValueError("Provide exactly one of target_faces or reduction")
    if reduction is not None:
        if not 0.0 <= reduction < 1.0:
            raise ValueError("reduction must be in [0, 1)")
        target_faces = max(4, round(mesh.face_count * (1.0 - reduction)))
    if target_faces >= mesh.face_count:
        stats = SimplifyStats(mesh.face_count, mesh.face_count)
        return mesh.copy(), stats
    simplifier = QEMSimplifier(mesh, check_flip=check_flip)
    result = simplifier.simplify(int(target_faces))
    return result, simplifier.stats
