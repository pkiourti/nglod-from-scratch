"""Sphere tracing and marching cubes for a trained NGLOD SDF."""
import math

import numpy as np
import torch
from PIL import Image


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def look_at_rays(res: int, azimuth: float, elevation: float, radius: float = 3.4,
                 fov_deg: float = 40.0, device="cpu"):
    az, el = math.radians(azimuth), math.radians(elevation)
    eye = torch.tensor([radius * math.cos(el) * math.sin(az), radius * math.sin(el),
                        radius * math.cos(el) * math.cos(az)], device=device)
    fwd = -eye / eye.norm()
    right = torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=device))
    right = right / right.norm()
    up = torch.linalg.cross(right, fwd)
    s = math.tan(math.radians(fov_deg) / 2)
    t = torch.linspace(-s, s, res, device=device)
    yy, xx = torch.meshgrid(-t, t, indexing="ij")
    d = fwd + xx[..., None] * right + yy[..., None] * up
    d = (d / d.norm(dim=-1, keepdim=True)).reshape(-1, 3)
    return eye.expand_as(d), d


def _box_hit(o, d, b=1.0):
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t0, t1 = (-b - o) * inv, (b - o) * inv
    tn = torch.minimum(t0, t1).amax(-1).clamp(min=0)
    tf = torch.maximum(t0, t1).amin(-1)
    return tn, tf


@torch.no_grad()
def sphere_trace(sdf, o, d, steps: int = 128, eps: float = 1e-3, chunk: int = 1 << 16):
    """Returns hit mask [N] and hit points [N,3]."""
    hits, pts = [], []
    for s in range(0, len(o), chunk):
        oc, dc = o[s:s + chunk], d[s:s + chunk]
        tn, tf = _box_hit(oc, dc)
        t = tn.clone()
        alive = tn < tf
        hit = torch.zeros_like(alive)
        for _ in range(steps):
            if not alive.any():
                break
            idx = alive.nonzero()[:, 0]
            p = (oc[idx] + t[idx, None] * dc[idx]).clamp(-1, 1)
            dist = sdf(p)
            t[idx] = t[idx] + dist
            done = dist.abs() < eps
            hit[idx[done]] = True
            alive[idx[done | (t[idx] > tf[idx])]] = False
        hits.append(hit)
        pts.append(oc + t[:, None] * dc)
    return torch.cat(hits), torch.cat(pts)


def sdf_normals(sdf, p, eps: float = 1e-3):
    offs = torch.eye(3, device=p.device) * eps
    g = torch.stack([sdf((p + offs[i]).clamp(-1, 1)) - sdf((p - offs[i]).clamp(-1, 1))
                     for i in range(3)], -1)
    return g / (g.norm(dim=-1, keepdim=True) + 1e-12)


@torch.no_grad()
def render_image(model, lod: int, res: int = 256, azimuth: float = 30, elevation: float = 25,
                 device="cpu") -> np.ndarray:
    sdf = lambda p: model(p, lod=lod)  # noqa: E731
    o, d = look_at_rays(res, azimuth, elevation, device=device)
    hit, p = sphere_trace(sdf, o, d)
    img = torch.ones(len(o), 3, device=device)
    if hit.any():
        n = sdf_normals(sdf, p[hit])
        light = torch.tensor([0.4, 0.8, 0.6], device=device)
        light = light / light.norm()
        diffuse = (n @ light).clamp(min=0)[:, None]
        albedo = n * 0.5 + 0.5                                 # normal-map colouring
        img[hit] = (0.25 + 0.75 * diffuse) * albedo
    return (img.reshape(res, res, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def render_lods(model, path: str, res: int = 256, device="cpu", **view):
    """One image per LOD, side by side (coarse -> fine)."""
    tiles = [render_image(model, lod, res, device=device, **view) for lod in range(model.num_lods)]
    Image.fromarray(np.concatenate(tiles, 1)).save(path)
    return path


@torch.no_grad()
def extract_mesh(model, lod: int = -1, res: int = 256, device="cpu", chunk: int = 1 << 18):
    import trimesh
    from skimage.measure import marching_cubes

    lin = torch.linspace(-1, 1, res)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3)
    vals = torch.cat([model(grid[s:s + chunk].to(device), lod=lod).cpu()
                      for s in range(0, len(grid), chunk)]).reshape(res, res, res).numpy()
    if not (vals.min() < 0 < vals.max()):
        raise RuntimeError("SDF has no zero crossing; is the model trained?")
    v, f, _, _ = marching_cubes(vals, level=0.0, spacing=(2 / (res - 1),) * 3)
    return trimesh.Trimesh(v - 1, f)
