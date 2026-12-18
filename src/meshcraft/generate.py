"""Procedural closed test meshes (no external assets needed).

These give the benchmark and tests real manifold geometry: an icosphere
(geodesic sphere), a torus, and a noise-displaced icosphere. All are
watertight, which makes validity checks (boundary/non-manifold counts)
meaningful assertions rather than eyeballing.
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh


def icosphere(
    radius: float = 1.0, subdivisions: int = 2, noise: float = 0.0, seed: int = 0
) -> Mesh:
    t = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            (-1, t, 0),
            (1, t, 0),
            (-1, -t, 0),
            (1, -t, 0),
            (0, -1, t),
            (0, 1, t),
            (0, -1, -t),
            (0, 1, -t),
            (t, 0, -1),
            (t, 0, 1),
            (-t, 0, -1),
            (-t, 0, 1),
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ],
        dtype=np.int64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    for _ in range(subdivisions):
        verts, faces = _subdivide(verts, faces)
    verts = verts * radius
    if noise:
        rng = np.random.default_rng(seed)
        dirs = verts / np.linalg.norm(verts, axis=1, keepdims=True)
        verts = verts + dirs * rng.normal(0.0, noise, size=(len(verts), 1))
    return Mesh(verts, faces)


def _subdivide(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = verts.tolist()
    cache: dict[tuple[int, int], int] = {}

    def midpoint(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in cache:
            va, vb = np.array(verts[a]), np.array(verts[b])
            m = 0.5 * (va + vb)
            m = m / np.linalg.norm(m)
            verts.append(m.tolist())
            cache[key] = len(verts) - 1
        return cache[key]

    new_faces = []
    for a, b, c in faces.tolist():
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(verts), np.array(new_faces, dtype=np.int64)


def torus(
    major_radius: float = 1.0, minor_radius: float = 0.35, nu: int = 48, nv: int = 24
) -> Mesh:
    verts = []
    for i in range(nu):
        u = 2 * np.pi * i / nu
        for j in range(nv):
            v = 2 * np.pi * j / nv
            x = (major_radius + minor_radius * np.cos(v)) * np.cos(u)
            y = (major_radius + minor_radius * np.cos(v)) * np.sin(u)
            z = minor_radius * np.sin(v)
            verts.append((x, y, z))
    faces = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            faces.append((a, b, d))
            faces.append((b, c, d))
    return Mesh(np.array(verts), np.array(faces, dtype=np.int64))
