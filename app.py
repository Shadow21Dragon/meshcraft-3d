"""Streamlit UI for MeshCraft 3D.

Run:  pip install -e '.[ui]' && streamlit run app.py
Upload OBJ/STL -> preview -> pick reduction -> simplify (from-scratch QEM) ->
compare quality reports -> download simplified mesh + JSON report.
Preview renders are face-capped for responsiveness and labelled as such.
"""

from __future__ import annotations

import json
import time

import streamlit as st

from meshcraft.mesh import load_mesh, mesh_to_bytes
from meshcraft.qem import simplify
from meshcraft.quality import compare_reports, quality_report
from meshcraft.visualize import render_mesh

st.set_page_config(page_title="MeshCraft 3D — QEM Mesh Simplifier", layout="wide")
st.title("MeshCraft 3D — Quadric Error Metrics Mesh Simplifier")
st.caption(
    "From-scratch QEM edge-collapse (Garland & Heckbert, 1997). "
    "Hausdorff values in this UI are labelled sampling approximations."
)

uploaded = st.file_uploader("Upload a mesh (.obj or .stl)", type=["obj", "stl"])
if uploaded is None:
    st.info(
        "Upload an OBJ/STL file to begin. Procedural examples: "
        "`python scripts/make_test_meshes.py examples/generated`."
    )
    st.stop()

try:
    mesh = load_mesh(uploaded.getvalue(), uploaded.name)
except Exception as exc:  # noqa: BLE001 - surface a readable error to the user
    st.error(f"Could not load mesh: {exc}")
    st.stop()

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Original")
    st.dataframe(quality_report(mesh), use_container_width=True)
    fig_path = "/tmp/meshcraft_original.png"
    render_mesh(mesh, fig_path, f"Original: {mesh.vertex_count}v / {mesh.face_count}f")
    st.image(fig_path)

reduction = st.slider("Target face reduction", min_value=0.05, max_value=0.95, value=0.5, step=0.05)
if st.button("Simplify (QEM)", type="primary"):
    t0 = time.perf_counter()
    simplified, stats = simplify(mesh, reduction=float(reduction))
    elapsed = time.perf_counter() - t0
    st.session_state["simplified"] = simplified
    st.session_state["report"] = compare_reports(mesh, simplified, elapsed)
    st.session_state["stats"] = stats.__dict__

if "simplified" in st.session_state:
    simplified = st.session_state["simplified"]
    report = st.session_state["report"]
    with col_b:
        st.subheader("Simplified")
        render_mesh(
            simplified,
            "/tmp/meshcraft_simplified.png",
            f"Simplified: {simplified.vertex_count}v / {simplified.face_count}f",
        )
        st.image("/tmp/meshcraft_simplified.png")
    st.metric("Face reduction", f"{report['face_reduction_pct']:.1f}%")
    st.metric(
        "Hausdorff deviation (approximation)", f"{report['deviation']['hausdorff_approx']:.5f}"
    )
    st.metric(
        "Boundary / non-manifold edges (simplified)",
        f"{report['simplified']['boundary_edges']} / {report['simplified']['nonmanifold_edges']}",
    )
    st.json(report)
    st.download_button(
        "Download simplified mesh (.stl)",
        data=mesh_to_bytes(simplified, ".stl"),
        file_name="simplified.stl",
    )
    st.download_button(
        "Download quality report (.json)",
        data=json.dumps(report, indent=2).encode(),
        file_name="quality_report.json",
    )
