"""QEM / IO / quality tests on procedural watertight meshes.

The meshes are generated in-test (icosphere/torus are closed manifolds), so
assertions like "0 boundary edges after simplification" are real checks —
open/non-manifold output would fail loudly here.
"""

import io

import numpy as np
import pytest

from meshcraft.benchmark import benchmark_mesh
from meshcraft.generate import icosphere, torus
from meshcraft.mesh import Mesh, load_mesh, save_mesh
from meshcraft.qem import simplify
from meshcraft.quality import compare_reports, deviation_report, quality_report

# -- generation sanity ---------------------------------------------------------


def test_icosphere_is_watertight_manifold():
    m = icosphere(subdivisions=2)
    assert m.face_count == 320
    rep = quality_report(m)
    assert rep["boundary_edges"] == 0 and rep["nonmanifold_edges"] == 0
    assert rep["connected_components"] == 1 and rep["degenerate_faces"] == 0


def test_torus_is_watertight():
    rep = quality_report(torus(nu=24, nv=12))
    assert rep["boundary_edges"] == 0 and rep["nonmanifold_edges"] == 0
    assert rep["connected_components"] == 1


# -- IO --------------------------------------------------------------------------


def test_obj_roundtrip(tmp_path):
    m = icosphere(subdivisions=1)
    p = save_mesh(m, tmp_path / "s.obj")
    back = load_mesh(p)
    assert back.vertex_count == m.vertex_count and back.face_count == m.face_count
    assert np.allclose(np.sort(back.vertices[:, 0]), np.sort(m.vertices[:, 0]))


def test_stl_binary_roundtrip_and_ascii(tmp_path):
    m = torus(nu=16, nv=8)
    p = save_mesh(m, tmp_path / "t.stl")
    back = load_mesh(p)
    assert back.face_count == m.face_count
    assert quality_report(back)["boundary_edges"] == 0  # welding worked

    ascii_stl = (
        b"solid t\n facet normal 0 0 1\n  outer loop\n"
        b"   vertex 0 0 0\n   vertex 1 0 0\n   vertex 0 1 0\n  endloop\n endfacet\nendsolid t\n"
    )
    tri = load_mesh(io.BytesIO(ascii_stl).read() if False else ascii_stl, "t.stl")
    assert tri.face_count == 1 and tri.vertex_count == 3


def test_obj_negative_indices_and_polygons():
    obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n"
    m = load_mesh(obj, "quad.obj")
    assert m.face_count == 2  # quad fan-triangulated


def test_invalid_mesh_rejected():
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 3)), np.array([[0, 1, 9]]))
    with pytest.raises(ValueError):
        load_mesh(b"nonsense", "x.xyz")


# -- quality metrics --------------------------------------------------------------


def test_quality_known_values():
    # Unit right triangle extruded conceptually: single triangle area 0.5
    m = Mesh(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    rep = quality_report(m)
    assert rep["surface_area"] == pytest.approx(0.5)
    assert rep["boundary_edges"] == 3
    assert rep["bbox_size"] == [1.0, 1.0, 0.0]


def test_deviation_zero_for_identical_meshes():
    m = icosphere(subdivisions=1)
    dev = deviation_report(m, m)
    assert dev["hausdorff_approx"] == pytest.approx(0.0, abs=1e-9)
    assert dev["rms_deviation_approx"] == pytest.approx(0.0, abs=1e-9)
    assert "APPROXIMATION" in dev["method"]


# -- QEM ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make,kwargs",
    [
        (icosphere, {"subdivisions": 3}),
        (torus, {"nu": 48, "nv": 24}),
    ],
)
def test_qem_reduces_faces_and_stays_valid(make, kwargs):
    m = make(**kwargs)
    out, stats = simplify(m, reduction=0.5)
    assert out.face_count < m.face_count * 0.55  # reached ~(target) with flip/link guards
    assert out.face_count >= 4
    assert stats.collapses > 0
    rep = quality_report(out)
    assert rep["degenerate_faces"] == 0, rep
    assert rep["boundary_edges"] == 0, rep  # watertight in -> watertight out
    assert rep["nonmanifold_edges"] == 0, rep
    assert rep["connected_components"] == 1


def test_qem_target_faces_and_stopping():
    m = icosphere(subdivisions=3)  # 1280 faces
    out, _ = simplify(m, target_faces=200)
    assert (
        out.face_count <= 260
    )  # guards may leave a few extra; must be near target, not near original
    assert out.face_count < 400
    same, stats = simplify(m, target_faces=m.face_count)
    assert same.face_count == m.face_count and stats.collapses == 0


def test_qem_aggressive_reduction_deviates_more_than_mild():
    m = icosphere(subdivisions=3)
    mild, _ = simplify(m, reduction=0.25)
    strong, _ = simplify(m, reduction=0.9)
    d_mild = deviation_report(m, mild)["hausdorff_approx"]
    d_strong = deviation_report(m, strong)["hausdorff_approx"]
    assert d_strong > d_mild >= 0


def test_qem_validation_errors():
    m = icosphere(subdivisions=1)
    with pytest.raises(ValueError):
        simplify(m)  # neither criterion
    with pytest.raises(ValueError):
        simplify(m, reduction=0.5, target_faces=10)  # both
    with pytest.raises(ValueError):
        simplify(m, reduction=1.5)
    with pytest.raises(ValueError):
        simplify(m, target_faces=2)


def test_qem_deterministic():
    m = torus(nu=24, nv=12)
    a, _ = simplify(m, reduction=0.5)
    b, _ = simplify(m, reduction=0.5)
    assert a.face_count == b.face_count
    assert np.allclose(a.vertices, b.vertices)


def test_compare_report_and_benchmark(tmp_path):
    m = icosphere(subdivisions=2)
    out, _ = simplify(m, reduction=0.5)
    report = compare_reports(m, out, elapsed_s=0.01)
    assert report["face_reduction_pct"] == pytest.approx(50.0, abs=2.0)
    assert report["deviation"]["method"].startswith("APPROXIMATION")
    rows = benchmark_mesh(m, "sphere.obj", [0.5, 0.9])
    assert [r["simplified_faces"] for r in rows] == sorted(
        [r["simplified_faces"] for r in rows], reverse=True
    )
    assert all(r["valid_nonmanifold_edges"] == 0 for r in rows)
