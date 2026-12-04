"""Train an NGLOD SDF on a mesh.

    python train.py --mesh bunny.obj                      # pure PyTorch (CPU / MPS / CUDA)
    python train.py --mesh bunny.obj --backend kaolin     # Kaolin SPC CUDA ops (NVIDIA GPU)
    python train.py --shape torus --epochs 20             # built-in test shape
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from nglod.data import SDFSampler, load_mesh
from nglod.model import NGLOD
from nglod.octree import build_occupancy
from nglod.render import extract_mesh, pick_device, render_lods


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mesh", nargs="+", help="mesh file(s) (.obj/.ply/.stl/...), unioned; omit to use --shape")
    p.add_argument("--shape", default="torus", choices=["torus", "sphere", "capsule"])
    p.add_argument("--backend", default="torch", choices=["torch", "kaolin"])
    p.add_argument("--device", default="auto")
    # architecture (paper defaults)
    p.add_argument("--base-lod", type=int, default=2)
    p.add_argument("--num-lods", type=int, default=5)
    p.add_argument("--feature-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--concat-xyz", action="store_true", help="also feed the position to the decoders")
    # optimisation
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--samples-per-epoch", type=int, default=500_000)
    p.add_argument("--resample-every", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-3, help="decoder learning rate")
    p.add_argument("--grid-lr", type=float, default=1e-2, help="octree feature learning rate")
    p.add_argument("--out", default="runs/default")
    p.add_argument("--render-res", type=int, default=256)
    p.add_argument("--mesh-res", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, pts, sdf, device, bs=65536):
    errs = []
    for s in range(0, len(pts), bs):
        pred = model(pts[s:s + bs].to(device), all_lods=True)
        errs.append((pred - sdf[s:s + bs, None].to(device)).abs().cpu())
    return torch.cat(errs).mean(0).tolist()   # mean |error| per LOD


def main():
    a = parse()
    torch.manual_seed(a.seed)
    device = torch.device("cuda") if a.backend == "kaolin" else pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    print(f"device={device} backend={a.backend}")

    t0 = time.time()
    mesh = load_mesh(a.mesh, a.shape)
    sampler = SDFSampler(mesh, seed=a.seed)
    max_level = a.base_lod + a.num_lods - 1
    vox = build_occupancy(sampler.all_surface, max_level, a.base_lod)
    print(f"mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces "
          f"| finest octree level {max_level}: {len(vox)} voxels | {time.time() - t0:.1f}s")

    model = NGLOD(vox, a.base_lod, a.num_lods, a.feature_dim, a.hidden_dim,
                  a.concat_xyz, backend=a.backend).to(device)
    for i, lvl in enumerate(model.levels):
        print(f"  LOD {i} (level {lvl}, {2**lvl}^3): {model.grid.num_voxels(i):>8} voxels, "
              f"{len(model.grid.features[i]):>8} corner features")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.2f}M")

    opt = torch.optim.Adam([
        {"params": model.grid.parameters(), "lr": a.grid_lr},
        {"params": model.decoders.parameters(), "lr": a.lr},
    ])
    # Cosine decay of both learning rates to 1% of their start: removes late-training jitter.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * e / a.epochs)))

    val_pts, val_sdf = map(torch.from_numpy, sampler.sample(100_000))
    log = []
    for epoch in range(a.epochs):
        if epoch % a.resample_every == 0:
            pts, sdf = map(torch.from_numpy, sampler.sample(a.samples_per_epoch))
            pts, sdf = pts.to(device), sdf.to(device)
        perm = torch.randperm(len(pts), device=device)
        tot, te = 0.0, time.time()
        model.train()
        for s in range(0, len(perm), a.batch_size):
            idx = perm[s:s + a.batch_size]
            pred = model(pts[idx], all_lods=True)                  # [B, num_lods]
            loss = ((pred - sdf[idx, None]) ** 2).sum(-1).mean()   # L2 summed over LODs
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        if epoch % 5 == 0 or epoch == a.epochs - 1:
            model.eval()
            err = evaluate(model, val_pts, val_sdf, device)
            log.append({"epoch": epoch, "loss": tot / len(perm), "mae_per_lod": err})
            print(f"epoch {epoch:4d} | loss {tot / len(perm):.3e} | {time.time() - te:5.1f}s | "
                  "val |err| per LOD: " + " ".join(f"{e:.4f}" for e in err))

    ckpt = os.path.join(a.out, "model.pt")
    model.save(ckpt, args=vars(a))
    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f, indent=1)
    model.eval()
    img = render_lods(model, os.path.join(a.out, "lods.png"), a.render_res, device=device)
    out_mesh = os.path.join(a.out, f"lod{a.num_lods - 1}.obj")
    extract_mesh(model, -1, a.mesh_res, device=device).export(out_mesh)
    print(f"saved {ckpt}, {img}, {out_mesh}")


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
