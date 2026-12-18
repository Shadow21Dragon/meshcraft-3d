"""MeshCraft 3D — from-scratch QEM mesh simplification with quality reports."""

from .mesh import Mesh, load_mesh, save_mesh
from .qem import QEMSimplifier, simplify
from .quality import compare_reports, quality_report

__version__ = "1.0.0"
__all__ = [
    "Mesh",
    "QEMSimplifier",
    "compare_reports",
    "load_mesh",
    "quality_report",
    "save_mesh",
    "simplify",
]
