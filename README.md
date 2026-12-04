# NGLOD from scratch

A reimplementation of *Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes*
(Takikawa et al., CVPR 2021). It has two interchangeable octree feature backends:

| backend | where it runs | how |
|---|---|---|
| `torch` (default) | CPU, Apple MPS, CUDA | Sparse octree as sorted voxel/corner keys + `torch.searchsorted`, manual trilinear interpolation |
| `kaolin` | NVIDIA GPU only | Kaolin SPC CUDA ops (`unbatched_points_to_octree`, `unbatched_make_dual/trinkets`, `unbatched_query`, `unbatched_interpolate_trilinear`), as in Kaolin Wisp's `OctreeGrid` |

Both backends build the same octree from the same occupancy. Checkpoints store the features by corner
coordinate, not by backend layout, so you can train on a GPU with `kaolin` and render on the Mac with `torch`,
or the other way around.

## Model
- Sparse voxel octree with levels `base_lod … base_lod+num_lods-1` (default 2…6, i.e. 4³ … 64³). Voxels are
  the ones touched by the surface, dilated by 1. The base level is dense.
- A 32-d feature at every voxel corner of every level. A query trilinearly interpolates the features at each
  level and **sums them across levels** up to the target LOD.
- A separate decoder for each LOD: `Linear(32→128) → ReLU → Linear(128→1)`.
- Loss: L2 between predicted and true SDF, **summed over all LODs**.
- Samples: 20 % uniform in the cube, 40 % near the surface (σ = 0.01), 40 % on the surface.
- Texture seams are welded, scan debris (pieces with < 0.5 % of the faces) is dropped, and several input
  files or pieces are combined as a union of solids (minimum of each piece's SDF).
- Open meshes (scans cut at the base) are made watertight first: each boundary loop is capped with a fan of
  triangles from its centroid. Without this, "inside" leaks through the hole to the edge of the cube.
- Adam with learning rates 1e-2 for the octree features and 1e-3 for the decoders. Both decay on a cosine
  schedule to 1 % of the start.

## Data
The meshes are not in this repo. To get the Stanford bunny
([Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)):
```bash
mkdir -p data/bunny && curl -L https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz | tar -xz -C data/bunny --strip-components=2 bunny/reconstruction/bun_zipper.ply
```

## Usage
```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train.py --shape torus --epochs 30            # built-in test shape
.venv/bin/python train.py --mesh data/bunny/bun_zipper.ply --out runs/bunny
.venv/bin/python train.py --mesh lid.obj body.obj --num-lods 6 --out runs/vase   # several files are unioned
.venv/bin/python render.py runs/bunny/model.pt --azimuth 120 --mesh-lod 2
```
On an NVIDIA machine, install Kaolin for your torch/CUDA version and add `--backend kaolin`.

Outputs in `--out`: `model.pt`, `log.json` (validation |error| per LOD), `lods.png` (sphere-traced, coarse → fine),
`lod<N>.obj` (marching cubes of the finest LOD).

## Live in the browser
[`web/`](web/) is a WebGL2 viewer that renders a trained model live, with **no mesh**: one fragment shader
does the octree lookup, feature interpolation, the per-LOD MLP and sphere tracing. It has a level-of-detail
slider, shaded/normals/step-count views, and an `?embed=1` mode for iframes.
[Try it on pkiourti.github.io](https://pkiourti.github.io/projects/9_nglod_from_scratch/).

```bash
.venv/bin/python export_web.py runs/bunny/model.pt web/models/bunny --title "Stanford bunny"
.venv/bin/python -m http.server 8123 --directory web    # then open http://localhost:8123/?model=bunny
```
- **Format:** per LOD, a `uint32` 3D texture of the (2^L+1)³ voxel corners holds each corner's feature
  index, with the top bit marking an occupied voxel. Features are 8-bit (`RGBA8_SNORM`) with a scale per LOD
  and channel, and the decoder weights go in uniform buffers. Everything is gzipped and unpacked with
  `DecompressionStream`.
- **Exactness:** with the same 8-bit features, the shader matches PyTorch to < 3e-7. 8-bit features
  raise the SDF error by about 2% compared with float32.
- **Speed:** below 16³ the march steps with a coarse LOD and switches to the full LOD near the surface.
  A 1880×1106 frame of the 6-LOD ewer takes about 0.2 s on an Apple-silicon laptop.

## Results
All results below were trained with the `torch` backend on an Apple Silicon Mac (MPS), except the
Washington bust, which was trained on an NVIDIA GPU (CUDA).

### Stanford bunny
100 epochs, 5 LODs (4³ → 64³), 1.8M parameters, about 3 s per epoch. Rendered by sphere tracing each LOD,
coarse → fine:

![Stanford bunny, LOD 0 to 4](assets/bunny_lods.png)
![Stanford bunny from behind, LOD 0 to 4](assets/bunny_lods_back.png)

| LOD | grid | voxels in use | mean \|SDF error\| (cube = 2 units) |
|---|---|---|---|
| 0 | 4³ | 64 | 0.0037 |
| 1 | 8³ | 239 | 0.0020 |
| 2 | 16³ | 1,069 | 0.0013 |
| 3 | 32³ | 5,555 | 0.0010 |
| 4 | 64³ | 33,415 | 0.0010 |

The octree holds 33k of the 262k voxels at 64³, about 13 %.

### George Washington bust
[Smithsonian 3D](https://3d.si.edu/object/3d/george-washington:ff28cb3a-ad00-43b3-a928-fa61ab0a288f) scan
(National Portrait Gallery, CC0), 150k faces. 100 epochs, 5 LODs (4³ → 64³), 1.34M parameters, trained with
the `torch` backend (`--device cuda`) on an NVIDIA GeForce RTX 4060 Laptop GPU: **2 min 56 s** total
(~0.3–0.4 s per epoch after an initial slower epoch), vs. ~3 s per epoch for the bunny above on MPS.
Rendered by sphere tracing each LOD, coarse → fine:

![George Washington bust, LOD 0 to 4](assets/washington_lods.png)

| LOD | grid | voxels in use | mean \|SDF error\| (cube = 2 units) |
|---|---|---|---|
| 0 | 4³ | 64 | 0.0045 |
| 1 | 8³ | 198 | 0.0031 |
| 2 | 16³ | 774 | 0.0020 |
| 3 | 32³ | 4,086 | 0.0013 |
| 4 | 64³ | 25,134 | 0.0011 |

The octree holds 25k of the 262k voxels at 64³, about 9.6 %.

### Dental scan (Teeth3DS+), text only
I also trained on an upper-jaw intraoral scan from the Teeth3DS+ sample: 120k vertices, 77 mm across,
6 LODs up to 128³. The dataset is licensed CC BY-NC-ND 4.0, so no renders or meshes of it are included here.

- The first run looked wrong: a flat slab grew from the cut base out to the edge of the bounding cube.
  The scan had one 150-edge hole where it was trimmed, and the normal-based sign leaked "inside" through it.
  The network was fine; its sign matched the (wrong) training targets on more than 99.4 % of each
  cross-section. Capping the hole fixed the targets (now 13 % of the cube is inside instead of 29 %).
- The validation error also bounced between epochs. A cosine learning-rate decay fixed that.
- After both fixes, the mean |SDF error| per LOD went from 0.0071 / 0.0075 / 0.0060 / 0.0051 / 0.0044 / 0.0059
  to **0.0031 / 0.0020 / 0.0014 / 0.0013 / 0.0012 / 0.0012**, about 0.05 mm at the finest level.
  Individual teeth appear at LOD 2 (16³), and LODs 3–5 resolve the cusps.

Teeth3DS+: Ben-Hamadou et al., [arXiv:2210.06094](https://arxiv.org/abs/2210.06094);
3DTeethSeg'22: Ben-Hamadou et al., [arXiv:2305.18277](https://arxiv.org/abs/2305.18277).

## Notes / differences from the paper
- The SDF sign comes from the nearest surface sample's face normal. That is fast, but not winding-number exact.
- Rendering uses plain sphere tracing inside the bounding cube, not the paper's sparse ray-octree traversal.
- The `kaolin` backend follows Wisp's API usage but has not been run on this Mac, which has no CUDA.
  Expect small API fixes depending on your Kaolin version.
