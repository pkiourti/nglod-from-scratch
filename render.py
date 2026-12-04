"""Render a trained NGLOD checkpoint and/or export a mesh at any LOD.

    python render.py runs/default/model.pt --azimuth 120 --res 512
    python render.py runs/default/model.pt --mesh-lod 2 --mesh-res 256
    python render.py runs/default/model.pt --backend kaolin    # on an NVIDIA GPU
"""
import argparse
import os

from nglod.model import NGLOD
from nglod.render import extract_mesh, pick_device, render_lods

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--backend", default="torch", choices=["torch", "kaolin"])
p.add_argument("--device", default="auto")
p.add_argument("--res", type=int, default=256)
p.add_argument("--azimuth", type=float, default=30)
p.add_argument("--elevation", type=float, default=25)
p.add_argument("--mesh-lod", type=int, help="also export a marching-cubes mesh at this LOD (-1 = finest)")
p.add_argument("--mesh-res", type=int, default=256)
a = p.parse_args()

device = pick_device("cuda" if a.backend == "kaolin" else a.device)
model, _ = NGLOD.load(a.ckpt, backend=a.backend, device=device)
model.eval()
out = os.path.dirname(a.ckpt)
img = render_lods(model, os.path.join(out, f"lods_az{a.azimuth:g}.png"), a.res, device=device,
                  azimuth=a.azimuth, elevation=a.elevation)
print("saved", img)
if a.mesh_lod is not None:
    path = os.path.join(out, f"lod{a.mesh_lod % model.num_lods}.obj")
    extract_mesh(model, a.mesh_lod, a.mesh_res, device=device).export(path)
    print("saved", path)
