"""Sparse voxel octree occupancy plus two feature-grid backends.

Both backends store a learnable feature vector at every corner of every
occupied voxel at each level of detail (LOD). They trilinearly interpolate
those features for a query point, as described in NGLOD (Takikawa et al.,
CVPR 2021).

* TorchOctreeGrid: pure PyTorch, runs on CPU / MPS / CUDA. It stores sorted
  linear voxel and corner keys and finds them with torch.searchsorted.
* KaolinOctreeGrid: NVIDIA Kaolin's structured point cloud (SPC) CUDA ops,
  the same machinery Kaolin Wisp's NGLOD uses. NVIDIA GPU only.

Both are built from the same finest-level occupancy, so a checkpoint trained
with one can be reloaded with the other (features are re-indexed).
"""
import numpy as np
import torch
import torch.nn as nn

# The 8 corner offsets of a voxel, in (x, y, z) order.
CORNER_OFFSETS = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                              dtype=torch.long)


def quantize(x, level: int):
    """Map points in [-1, 1]^3 to integer voxel coords at `level` (2^level per axis)."""
    res = 2 ** level
    if isinstance(x, np.ndarray):
        return np.clip(np.floor((x + 1) * 0.5 * res), 0, res - 1).astype(np.int64)
    return ((x + 1) * 0.5 * res).floor().long().clamp(0, res - 1)


def build_occupancy(surface_pts: np.ndarray, max_level: int, base_level: int,
                    dilate: int = 1) -> torch.Tensor:
    """Occupied voxels at the finest level, as an [M, 3] int64 tensor.

    * Every voxel that contains surface samples, dilated by `dilate` voxels
      so that near-surface training points land inside the octree.
    * One finest voxel inside every base-level cell. This makes the base
      level dense, so every point in the cube gets at least a coarse feature
      (NGLOD trains on uniform samples far from the surface, too).
    Coarser levels are implied: a voxel's parent is coords >> 1.
    """
    res = 2 ** max_level
    vox = np.unique(quantize(surface_pts, max_level), axis=0)
    r = np.arange(-dilate, dilate + 1)
    offs = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    vox = (vox[:, None, :] + offs[None]).reshape(-1, 3)
    vox = vox[((vox >= 0) & (vox < res)).all(1)]

    base_res = 2 ** base_level
    b = np.arange(base_res)
    base = np.stack(np.meshgrid(b, b, b, indexing="ij"), -1).reshape(-1, 3)
    base = base << (max_level - base_level)

    vox = np.unique(np.concatenate([vox, base]), axis=0)
    return torch.from_numpy(vox)


def _linear(c: torch.Tensor, n: int) -> torch.Tensor:
    return (c[..., 0] * n + c[..., 1]) * n + c[..., 2]


def _lookup(sorted_keys: torch.Tensor, q: torch.Tensor):
    idx = torch.searchsorted(sorted_keys, q.contiguous()).clamp(max=len(sorted_keys) - 1)
    return idx, sorted_keys[idx] == q


class TorchOctreeGrid(nn.Module):
    def __init__(self, finest_vox: torch.Tensor, max_level: int, levels: list[int],
                 feature_dim: int = 32, init_std: float = 0.01):
        super().__init__()
        self.levels = list(levels)
        self.feature_dim = feature_dim
        self.features = nn.ParameterList()
        for i, lvl in enumerate(self.levels):
            vox = torch.unique(finest_vox >> (max_level - lvl), dim=0)
            res = 2 ** lvl
            vkeys = torch.sort(_linear(vox, res)).values
            corners = (vox[:, None, :] + CORNER_OFFSETS[None]).reshape(-1, 3)
            ckeys = torch.unique(_linear(corners, res + 1))  # sorted
            self.register_buffer(f"vkeys_{i}", vkeys)
            self.register_buffer(f"ckeys_{i}", ckeys)
            self.features.append(nn.Parameter(torch.randn(len(ckeys), feature_dim) * init_std))

    def num_voxels(self, i: int) -> int:
        return len(getattr(self, f"vkeys_{i}"))

    def corner_coords(self, i: int) -> torch.Tensor:
        """Integer corner coordinates of the features at LOD index i (row order = features)."""
        n = 2 ** self.levels[i] + 1
        k = getattr(self, f"ckeys_{i}")
        return torch.stack([k // (n * n), (k // n) % n, k % n], -1)

    def interpolate(self, x: torch.Tensor, i: int) -> torch.Tensor:
        """Trilinearly interpolated features at LOD index i. x: [N,3] in [-1,1]."""
        res = 2 ** self.levels[i]
        u = (x + 1) * 0.5 * res
        i0 = u.floor().long().clamp(0, res - 1)
        f = (u - i0).clamp(0, 1)                                  # [N,3]
        _, occupied = _lookup(getattr(self, f"vkeys_{i}"), _linear(i0, res))

        offs = CORNER_OFFSETS.to(x.device)
        cidx, _ = _lookup(getattr(self, f"ckeys_{i}"), _linear(i0[:, None] + offs, res + 1))  # [N,8]
        w = torch.where(offs.bool(), f[:, None], 1 - f[:, None]).prod(-1)                     # [N,8]
        feat = (self.features[i][cidx] * w[..., None]).sum(1)
        return feat * occupied[:, None]


class KaolinOctreeGrid(nn.Module):
    """Same octree, but using Kaolin's SPC CUDA kernels (like Kaolin Wisp's OctreeGrid)."""

    def __init__(self, finest_vox: torch.Tensor, max_level: int, levels: list[int],
                 feature_dim: int = 32, init_std: float = 0.01):
        super().__init__()
        import kaolin.ops.spc as spc_ops  # noqa: F401  (fail early if missing)

        assert torch.cuda.is_available(), "the kaolin backend needs an NVIDIA GPU"
        self.levels = list(levels)
        self.feature_dim = feature_dim
        self.max_level = max_level
        dev = torch.device("cuda")

        octree = spc_ops.unbatched_points_to_octree(finest_vox.to(dev).short(), max_level, sorted=False)
        lengths = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramids, exsum = spc_ops.scan_octrees(octree, lengths)
        points = spc_ops.generate_points(octree, pyramids, exsum)
        pyramid = pyramids[0]
        points_dual, pyramid_dual = spc_ops.unbatched_make_dual(points, pyramid)
        trinkets, _ = spc_ops.unbatched_make_trinkets(points, pyramid, points_dual, pyramid_dual)

        self.register_buffer("octree", octree)
        self.register_buffer("exsum", exsum)
        self.register_buffer("points", points)
        self.register_buffer("pyramid", pyramid)
        self.register_buffer("points_dual", points_dual)
        self.register_buffer("pyramid_dual", pyramid_dual)
        self.register_buffer("trinkets", trinkets.int())

        # One feature per dual point (= voxel corner) at each LOD.
        self.features = nn.ParameterList([
            nn.Parameter(torch.randn(int(pyramid_dual[0, lvl]), feature_dim, device=dev) * init_std)
            for lvl in self.levels
        ])

    def num_voxels(self, i: int) -> int:
        return int(self.pyramid[0, self.levels[i]])

    def interpolate(self, x: torch.Tensor, i: int) -> torch.Tensor:
        import kaolin.ops.spc as spc_ops
        from kaolin.render.spc import unbatched_query

        lvl = self.levels[i]
        pidx = unbatched_query(self.octree, self.exsum, x, lvl, with_parents=False)
        hit = pidx > -1
        out = x.new_zeros(len(x), self.feature_dim)
        if hit.any():
            # Kaolin's trilinear kernel is half precision in most releases (Wisp casts the same way).
            feat = spc_ops.unbatched_interpolate_trilinear(
                x[hit][:, None], pidx[hit].int(), self.points, self.trinkets,
                self.features[i].half(), lvl)[:, 0].float()
            out[hit] = feat
        return out

    # --- conversion helpers so torch <-> kaolin checkpoints are interchangeable ---
    def corner_coords(self, i: int) -> torch.Tensor:
        """Integer corner coordinates of the features at LOD index i (row order = features)."""
        lvl = self.levels[i]
        start = int(self.pyramid_dual[1, lvl])
        return self.points_dual[start:start + int(self.pyramid_dual[0, lvl])].long()


def export_features(grid: nn.Module):
    """Backend-neutral features: per LOD, (corner coords [K,3], features [K,F]) on CPU."""
    return [(grid.corner_coords(i).cpu(), grid.features[i].detach().float().cpu())
            for i in range(len(grid.levels))]


@torch.no_grad()
def import_features(grid: nn.Module, exported):
    """Load export_features() output into any backend built from the same occupancy."""
    for i, (coords, feats) in enumerate(exported):
        n = 2 ** grid.levels[i] + 1
        sk = _linear(coords, n)
        order = torch.argsort(sk)
        idx, found = _lookup(sk[order], _linear(grid.corner_coords(i).cpu(), n))
        assert bool(found.all()), "grid was built from a different occupancy"
        grid.features[i].copy_(feats[order[idx]].to(grid.features[i]))


def make_grid(backend: str, finest_vox, max_level, levels, feature_dim, init_std=0.01):
    cls = {"torch": TorchOctreeGrid, "kaolin": KaolinOctreeGrid}[backend]
    return cls(finest_vox, max_level, levels, feature_dim, init_std)
