"""Mesh data structure and OBJ/STL I/O (implemented here, no mesh library).

The QEM simplifier in :mod:`meshcraft.qem` is the point of this project, so
loading/export is also implemented directly: OBJ text parsing and STL
ASCII/binary parsing are small, well-specified formats, and owning them keeps
the whole pipeline inspectable.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3) float64
    faces: np.ndarray  # (m, 3) int64, 0-based indices

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        if len(self.vertices) and (self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("Face index out of range for vertex array")

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def edges(self) -> np.ndarray:
        """Unique undirected edges as an (e, 2) sorted int array."""
        if self.face_count == 0:
            return np.empty((0, 2), dtype=np.int64)
        e = np.vstack([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        e = np.sort(e, axis=1)
        return np.unique(e, axis=0)

    def copy(self) -> Mesh:
        return Mesh(self.vertices.copy(), self.faces.copy())


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_mesh(source: str | Path | bytes, filename: str | None = None) -> Mesh:
    """Load from a path, raw bytes, or bytes + filename hint (for uploads)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = path.read_bytes()
        suffix = path.suffix.lower()
    else:
        data = bytes(source)
        suffix = Path(filename or "").suffix.lower()
        if not suffix:  # sniff content
            suffix = ".stl" if _looks_binary_stl(data) or data[:5].lower() == b"solid" else ".obj"
    if suffix == ".obj":
        return _parse_obj(data)
    if suffix == ".stl":
        return _parse_stl(data)
    raise ValueError(f"Unsupported mesh format {suffix!r}; expected .obj or .stl")


def _parse_obj(data: bytes) -> Mesh:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f" and len(parts) >= 4:
            # Face tokens may be "v", "v/vt", "v//vn" or "v/vt/vn"; negatives
            # are relative (OBJ spec) — support them.
            idx: list[int] = []
            for tok in parts[1:]:
                raw = tok.split("/")[0]
                i = int(raw)
                idx.append(i - 1 if i > 0 else len(vertices) + i)
            for k in range(1, len(idx) - 1):  # fan-triangulate polygons
                faces.append((idx[0], idx[k], idx[k + 1]))
    if not vertices or not faces:
        raise ValueError("OBJ file contains no vertices/faces")
    return Mesh(np.array(vertices), np.array(faces))


def _looks_binary_stl(data: bytes) -> bool:
    if len(data) < 84:
        return False
    (count,) = struct.unpack_from("<I", data, 80)
    return len(data) == 84 + 50 * count


def _parse_stl(data: bytes) -> Mesh:
    if _looks_binary_stl(data):
        (count,) = struct.unpack_from("<I", data, 80)
        verts = np.empty((count * 3, 3), dtype=np.float64)
        faces = np.empty((count, 3), dtype=np.int64)
        off = 84
        for i in range(count):
            rec = struct.unpack_from("<12fH", data, off)
            off += 50
            verts[3 * i : 3 * i + 3] = np.array(rec[3:12]).reshape(3, 3)
            faces[i] = (3 * i, 3 * i + 1, 3 * i + 2)
        return _weld(verts, faces)
    # ASCII STL
    tris: list[tuple[float, ...]] = []
    current: list[tuple[float, float, float]] = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) == 4 and p[0] == "vertex":
            current.append((float(p[1]), float(p[2]), float(p[3])))
            if len(current) == 3:
                tris.append(current[0] + current[1] + current[2])
                current = []
    if not tris:
        raise ValueError("STL file contains no triangles")
    verts = np.array(tris, dtype=np.float64).reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    return _weld(verts, faces)


def _weld(vertices: np.ndarray, faces: np.ndarray) -> Mesh:
    """Merge duplicate vertices (STL stores soup triangles) by rounding.

    Implemented with an explicit dict (first-appearance order) rather than
    np.unique(return_inverse=...), whose inverse-shape semantics changed
    across NumPy versions.
    """
    index_of: dict[tuple[float, float, float], int] = {}
    remap = np.empty(len(vertices), dtype=np.int64)
    welded: list[np.ndarray] = []
    for i, v in enumerate(vertices):
        key = tuple(np.round(v, decimals=6).tolist())
        if key not in index_of:
            index_of[key] = len(welded)
            welded.append(v)
        remap[i] = index_of[key]
    welded_faces = remap[faces]
    keep = np.array([len(set(f.tolist())) == 3 for f in welded_faces])
    return Mesh(np.array(welded), welded_faces[keep])


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------


def save_mesh(mesh: Mesh, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".obj":
        p.write_text(_to_obj(mesh), encoding="utf-8")
    elif p.suffix.lower() == ".stl":
        p.write_bytes(_to_stl_binary(mesh))
    else:
        raise ValueError(f"Unsupported output format {p.suffix!r}; use .obj or .stl")
    return p


def mesh_to_bytes(mesh: Mesh, fmt: str = ".stl") -> bytes:
    return _to_stl_binary(mesh) if fmt == ".stl" else _to_obj(mesh).encode()


def _to_obj(mesh: Mesh) -> str:
    lines = [f"# Written by meshcraft-3d: {mesh.vertex_count} vertices, {mesh.face_count} faces"]
    lines += [f"v {x:.8g} {y:.8g} {z:.8g}" for x, y, z in mesh.vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces]
    return "\n".join(lines) + "\n"


def _to_stl_binary(mesh: Mesh) -> bytes:
    tris = mesh.vertices[mesh.faces]  # (m, 3, 3)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    lens[lens == 0] = 1.0
    normals = normals / lens
    out = bytearray(b"meshcraft-3d binary STL".ljust(80, b"\0"))
    out += struct.pack("<I", len(tris))
    for n, tri in zip(normals, tris):
        out += struct.pack("<12fH", n[0], n[1], n[2], *tri.ravel(), 0)
    return bytes(out)
