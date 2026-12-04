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

## Usage
```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train.py --shape torus --epochs 30            # built-in test shape
.venv/bin/python train.py --mesh path/to/bunny.obj --out runs/bunny
.venv/bin/python render.py runs/bunny/model.pt --azimuth 120 --mesh-lod 2
```
On an NVIDIA machine, install Kaolin for your torch/CUDA version and add `--backend kaolin`.

Outputs in `--out`: `model.pt`, `log.json` (validation |error| per LOD), `lods.png` (sphere-traced, coarse → fine),
`lod4.obj` (marching cubes).

## Notes / differences from the paper
- The SDF sign comes from the nearest surface sample's face normal. That is fast, but not winding-number exact.
- Rendering uses plain sphere tracing inside the bounding cube, not the paper's sparse ray-octree traversal.
- The `kaolin` backend follows Wisp's API usage but has not been run on this Mac, which has no CUDA.
  Expect small API fixes depending on your Kaolin version.
