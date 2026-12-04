"""Export a trained NGLOD checkpoint for the in-browser WebGL viewer (web/).

    python export_web.py runs/ewer/model.pt web/models/ewer --title "Ritual wine ewer"

Writes <out>/model.json (layout + metadata) and <out>/model.bin.gz (gzip of):
  * per LOD, a uint32 index grid of (2^L + 1)^3 corners, z fastest:
      low 31 bits = global corner index + 1 (0 = no feature at this corner)
      bit 31      = the voxel whose lowest corner is here is occupied
  * all corner features, int8 (scale per LOD and channel, in model.json), 8 RGBA texels per corner
  * per LOD decoder: W1 [H, F], b1 [H], W2 [H], b2, float32
"""
import argparse
import gzip
import json
import os

import numpy as np
import torch

from nglod.model import NGLOD
from nglod.octree import _linear

FEAT_TEX_WIDTH = 4096   # texels; each corner uses 8 (32 features as RGBA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--title", default="")
    p.add_argument("--credit", default="")
    p.add_argument("--color", default="0.62,0.48,0.30", help="base colour r,g,b in 0..1")
    a = p.parse_args()

    model, _ = NGLOD.load(a.ckpt, backend="torch", device="cpu")
    model.eval()
    g = model.grid
    F, H = model.config["feature_dim"], model.config["hidden_dim"]
    assert F == 32 and not model.concat_xyz, "the viewer assumes 32-d features without xyz input"
    assert H * F // 4 <= 1024, "decoder W1 must fit one 16 KB uniform block"

    blobs, levels, offset, corner_base = [], [], 0, 0
    feats, scales = [], []
    for i, lvl in enumerate(model.levels):
        res = 2 ** lvl
        n = res + 1
        coords = g.corner_coords(i)
        grid = np.zeros(n ** 3, np.uint32)
        grid[_linear(coords, n).numpy()] = corner_base + np.arange(len(coords), dtype=np.uint32) + 1
        vk = getattr(g, f"vkeys_{i}")
        vox = torch.stack([vk // (res * res), (vk // res) % res, vk % res], -1)
        grid[_linear(vox, n).numpy()] |= np.uint32(0x80000000)
        blobs.append(grid.tobytes())
        levels.append({"level": lvl, "res": res, "corners": len(coords), "voxels": len(vk),
                       "grid_offset": offset, "grid_bytes": grid.nbytes})
        offset += grid.nbytes
        f = g.features[i].detach().numpy()
        sc = np.maximum(np.abs(f).max(0), 1e-8)                   # per-channel scale
        feats.append(np.clip(np.round(f / sc * 127), -127, 127).astype(np.int8))
        scales.append(sc.astype(float).tolist())
        corner_base += len(coords)

    feats = np.concatenate(feats)                                # [C, 32] int8
    per_row = FEAT_TEX_WIDTH // 8
    rows = -(-len(feats) // per_row)
    padded = np.zeros((rows * per_row, F), np.int8)
    padded[:len(feats)] = feats
    fb = padded.tobytes()
    feat_info = {"offset": offset, "bytes": len(fb), "width": FEAT_TEX_WIDTH, "height": rows,
                 "format": "snorm8", "scales": scales}
    blobs.append(fb)
    offset += len(fb)

    decoders = []
    for dec in model.decoders:
        W1 = dec[0].weight.detach().numpy().astype(np.float32)   # [H, F]
        b1 = dec[0].bias.detach().numpy().astype(np.float32)
        W2 = dec[2].weight.detach().numpy().astype(np.float32)[0]
        b2 = dec[2].bias.detach().numpy().astype(np.float32)
        b = np.concatenate([W1.ravel(), b1, W2, b2, np.zeros(3, np.float32)]).tobytes()
        decoders.append({"offset": offset, "bytes": len(b)})
        blobs.append(b)
        offset += len(b)

    os.makedirs(a.out, exist_ok=True)
    raw = b"".join(blobs)
    with gzip.open(os.path.join(a.out, "model.bin.gz"), "wb", compresslevel=9) as f:
        f.write(raw)
    meta = {"title": a.title, "credit": a.credit, "color": [float(c) for c in a.color.split(",")],
            "feature_dim": F, "hidden_dim": H, "levels": levels, "features": feat_info,
            "decoders": decoders, "total_corners": int(corner_base), "raw_bytes": len(raw)}
    with open(os.path.join(a.out, "model.json"), "w") as f:
        json.dump(meta, f, indent=1)
    gz = os.path.getsize(os.path.join(a.out, "model.bin.gz"))
    print(f"wrote {a.out}: {len(raw) / 1e6:.1f} MB raw, {gz / 1e6:.1f} MB gzipped, "
          f"{corner_base} corners, {len(levels)} LODs")


if __name__ == "__main__":
    main()
