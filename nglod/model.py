"""NGLOD signed distance field: sparse octree features + a tiny MLP per LOD.

f_L(x) = D_L( sum_{l <= L} interp_l(x) )

Features are summed from the coarsest LOD up to the requested one, and each
LOD has its own decoder (1 hidden layer, 128 units, as in the paper).
Training sums the L2 loss over all LODs, so every prefix of the octree is a
valid SDF: render a cheap coarse LOD or the full fine one from one model.
"""
import torch
import torch.nn as nn

from .octree import export_features, import_features, make_grid


class NGLOD(nn.Module):
    def __init__(self, finest_vox: torch.Tensor, base_lod: int = 2, num_lods: int = 5,
                 feature_dim: int = 32, hidden_dim: int = 128, concat_xyz: bool = False,
                 backend: str = "torch"):
        super().__init__()
        self.config = dict(base_lod=base_lod, num_lods=num_lods, feature_dim=feature_dim,
                           hidden_dim=hidden_dim, concat_xyz=concat_xyz)
        self.levels = list(range(base_lod, base_lod + num_lods))
        self.max_level = self.levels[-1]
        self.concat_xyz = concat_xyz
        self.finest_vox = finest_vox.cpu()
        self.grid = make_grid(backend, finest_vox, self.max_level, self.levels, feature_dim)
        in_dim = feature_dim + (3 if concat_xyz else 0)
        self.decoders = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
            for _ in self.levels
        ])

    @property
    def num_lods(self):
        return len(self.levels)

    def forward(self, x: torch.Tensor, lod: int = -1, all_lods: bool = False) -> torch.Tensor:
        """SDF at x [N,3]. Returns [N] for one LOD, or [N, lod+1] with all_lods=True."""
        lod = lod % self.num_lods
        feat, outs = 0, []
        for i in range(lod + 1):
            feat = feat + self.grid.interpolate(x, i)
            if all_lods or i == lod:
                inp = torch.cat([feat, x], -1) if self.concat_xyz else feat
                outs.append(self.decoders[i](inp)[:, 0])
        return torch.stack(outs, -1) if all_lods else outs[0]

    # ---------------- checkpoints (backend-neutral) ----------------
    def save(self, path: str, **extra):
        torch.save({"config": self.config, "finest_vox": self.finest_vox,
                    "decoders": self.decoders.state_dict(),
                    "features": export_features(self.grid), **extra}, path)

    @classmethod
    def load(cls, path: str, backend: str = "torch", device="cpu"):
        """Load a checkpoint into either backend, whichever one trained it."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(ckpt["finest_vox"], backend=backend, **ckpt["config"])
        model.decoders.load_state_dict(ckpt["decoders"])
        import_features(model.grid, ckpt["features"])
        return model.to(device), ckpt
