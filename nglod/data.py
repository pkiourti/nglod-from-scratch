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


def close_holes(mesh: trimesh.Trimesh) -> int:
    """Cap every boundary loop with a fan of triangles from its centroid (in place).

    Scans are often open where they were cut. Without a cap, the normal-based
    sign leaks "inside" out through the hole to the edge of the cube.
    Returns the number of loops closed.
    """
    e = mesh.edges                                        # directed, one per face corner
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = e[cnt[inv.ravel()] == 1]
    nxt = {int(a): int(b) for a, b in boundary}
    verts, faces, loops = list(mesh.vertices), list(mesh.faces), 0
    while nxt:
        start = next(iter(nxt))
        loop, v = [start], nxt.pop(start)
        while v != start and v in nxt:
            loop.append(v)
            v = nxt.pop(v)
        if v != start or len(loop) < 3:                   # non-manifold rim; skip it
            continue
        c = len(verts)
        verts.append(mesh.vertices[loop].mean(0))
        # Boundary edge a->b belongs to an existing face, so the cap uses b->a.
        faces += [[b, a, c] for a, b in zip(loop, loop[1:] + loop[:1])]
        loops += 1
    if loops:
        mesh.vertices, mesh.faces = np.asarray(verts), np.asarray(faces)
    return loops


def load_mesh(path: str | list[str] | None = None, shape: str = "torus", fill: float = 0.9,
              cap_holes: bool = True, min_piece: float = 0.005) -> trimesh.Trimesh:
    """Load one or more meshes (or a test shape) as one mesh normalized to [-fill, fill]^3.

    Texture seams are welded (vertices merged by position), disconnected pieces
    with fewer than `min_piece` of the faces are dropped as scan debris, and
    each remaining piece's holes are capped. Pieces may overlap: SDFSampler
    treats the result as the union of the pieces' solids.
    """
    if path:
        paths = [path] if isinstance(path, str) else list(path)
        meshes = [trimesh.load(p, force="mesh") for p in paths]
        meshes = [trimesh.Trimesh(m.vertices, m.faces) for m in meshes]  # drop UVs/normals
    else:
        meshes = [make_test_shape(shape)]
    pieces = []
    for m in meshes:
        m.merge_vertices()
        pieces += m.split(only_watertight=False)
    total = sum(len(p.faces) for p in pieces)
    kept = [p for p in pieces if len(p.faces) >= min_piece * total]
    if len(kept) < len(pieces):
        print(f"dropped {len(pieces) - len(kept)} tiny piece(s) "
              f"({total - sum(len(p.faces) for p in kept)} faces)")
    if cap_holes:
        for p in kept:
            if not p.is_watertight:
                n = close_holes(p)
                print(f"closed {n} hole(s) in a {len(p.faces)}-face piece; watertight now: {p.is_watertight}")
    mesh = trimesh.util.concatenate(kept)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    center = (v.max(0) + v.min(0)) / 2
    scale = np.abs(v - center).max()
    mesh.vertices = (v - center) / scale * fill
    return mesh


class SDFSampler:
    """Signed distance to the union of the mesh's connected pieces.

    Each piece gets its own KD-tree over dense surface samples. Its signed
    distance uses the nearest sample's face normal, and the union is the
    minimum over pieces. Surface samples buried inside another piece are not
    on the union's surface, so they are excluded from surface/near sampling.
    """

    def __init__(self, mesh: trimesh.Trimesh, num_surface: int = 2_000_000, seed: int = 0):
        self.mesh = mesh
        self.rng = np.random.default_rng(seed)
        pts, fidx = trimesh.sample.sample_surface(mesh, num_surface, seed=seed)
        pts = pts.astype(np.float32)
        normals = mesh.face_normals[fidx].astype(np.float32)
        labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, len(mesh.faces))[fidx]
        self.pieces = []
        for c in np.unique(labels):
            sel = labels == c
            self.pieces.append((cKDTree(pts[sel]), pts[sel], normals[sel]))
        exposed = np.ones(len(pts), bool)
        if len(self.pieces) > 1:
            for c, (_, _, _) in zip(np.unique(labels), self.pieces):
                others = [k for k, cc in enumerate(np.unique(labels)) if cc != c]
                sel = labels == c
                d_other = np.min([self._piece_sdf(k, pts[sel]) for k in others], 0)
                exposed[np.flatnonzero(sel)[d_other < 0]] = False
            print(f"{len(self.pieces)} pieces; {100 * (1 - exposed.mean()):.1f}% of surface samples "
                  "are buried inside another piece")
        self.surface = pts[exposed]
        self.all_surface = pts     # used for octree occupancy

    def _piece_sdf(self, k: int, q: np.ndarray) -> np.ndarray:
        tree, surf, nrm = self.pieces[k]
        d, i = tree.query(q, workers=-1)
        side = ((q - surf[i]) * nrm[i]).sum(-1)
        return np.where(side < 0, -d, d)

    def sdf(self, q: np.ndarray) -> np.ndarray:
        return np.min([self._piece_sdf(k, q) for k in range(len(self.pieces))], 0).astype(np.float32)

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
