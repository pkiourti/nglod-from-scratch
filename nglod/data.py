"""Mesh loading and SDF sample generation.

NGLOD trains on (point, signed distance) pairs drawn from three distributions:
uniform in the bounding cube, points jittered around the surface, and points
exactly on the surface. Distances come from a KD-tree over a dense set of
surface samples. The sign is the side of the nearest sample's face normal.
This is fast and accurate for clean meshes. Thin or self-intersecting
geometry can flip signs locally.
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def make_test_shape(name: str) -> trimesh.Trimesh:
    if name == "torus":
        return trimesh.creation.torus(major_radius=0.6, minor_radius=0.25,
                                      major_sections=128, minor_sections=64)
    if name == "sphere":
        return trimesh.creation.icosphere(subdivisions=5)
    if name == "capsule":
        return trimesh.creation.capsule(height=1.0, radius=0.35, count=[64, 64])
    raise ValueError(f"unknown test shape {name!r}")


def load_mesh(path: str | None = None, shape: str = "torus", fill: float = 0.9) -> trimesh.Trimesh:
    """Load a mesh (or a built-in test shape) normalized to fit in [-fill, fill]^3."""
    mesh = trimesh.load(path, force="mesh") if path else make_test_shape(shape)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    center = (v.max(0) + v.min(0)) / 2
    scale = np.abs(v - center).max()
    mesh.vertices = (v - center) / scale * fill
    return mesh


class SDFSampler:
    def __init__(self, mesh: trimesh.Trimesh, num_surface: int = 2_000_000, seed: int = 0):
        self.mesh = mesh
        self.rng = np.random.default_rng(seed)
        pts, fidx = trimesh.sample.sample_surface(mesh, num_surface, seed=seed)
        self.surface = pts.astype(np.float32)
        self.normals = mesh.face_normals[fidx].astype(np.float32)
        self.tree = cKDTree(self.surface)

    def sdf(self, q: np.ndarray) -> np.ndarray:
        d, i = self.tree.query(q, workers=-1)
        side = ((q - self.surface[i]) * self.normals[i]).sum(-1)
        sign = np.where(side < 0, -1.0, 1.0)
        return (d * sign).astype(np.float32)

    def sample(self, n: int, near_std: float = 0.01, fractions=(0.2, 0.4, 0.4)):
        """Return (points [n,3], sdf [n]) as float32 numpy arrays.

        fractions = (uniform, near-surface, on-surface), as in NGLOD's
        ['rand', 'near', 'near', 'trace', 'trace'] sampling mix.
        """
        n_uni = int(n * fractions[0])
        n_near = int(n * fractions[1])
        n_surf = n - n_uni - n_near

        uni = self.rng.uniform(-1, 1, size=(n_uni, 3)).astype(np.float32)

        idx = self.rng.integers(0, len(self.surface), size=n_near)
        near = self.surface[idx] + self.rng.normal(0, near_std, size=(n_near, 3)).astype(np.float32)
        near = np.clip(near, -1, 1)

        idx = self.rng.integers(0, len(self.surface), size=n_surf)
        surf = self.surface[idx]

        pts = np.concatenate([uni, near]).astype(np.float32)
        d = self.sdf(pts)
        pts = np.concatenate([pts, surf])
        d = np.concatenate([d, np.zeros(n_surf, dtype=np.float32)])
        return pts, d
