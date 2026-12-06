# Spike: Gaussian splats in Blender Cycles

**Question.** Cycles has no native Gaussian splat support. Can a captured splat scene be a real
part of a Cycles shot, next to ordinary 3D objects?

**Answer.** Yes. Each Gaussian becomes one instanced proxy whose material evaluates the Gaussian
along the ray and mixes Emission with Transparent. Cycles' own ray traversal then composites the
splats in depth order. A real 4.3 million splat capture renders correctly, and CG objects placed in
it reflect the capture and are lit by it.

![Garden: reference rasteriser, ellipsoid proxy, disc proxy](results/garden_reference_ellipsoid_disc.png)

*The garden capture (4.33 M splats). Left: standard splat rasteriser. Middle: Cycles, ellipsoid
proxy. Right: Cycles, disc proxy.*

![Chrome ball in the garden capture](results/garden_chrome_ball.png)

*A chrome ball dropped into the capture reflects the grass and paving around it.*

![Splats with CG objects](results/local_hero_30k.png)

*Synthetic splats with a chrome ball and a matte cube. The cube is lit only by the splats, and the
shot has real depth of field.*

## How it works

- `cycles_splat.py` loads splats as a point mesh with per-point scale, rotation, colour and opacity,
  and instances one proxy per point with geometry nodes.
- The material reads those values per instance, computes the Gaussian's falloff in the proxy's own
  space, and uses it as the mix between a Transparent and an Emission shader.
- Two proxies:
  - **ellipsoid**: a 3 sigma shell. Exact for any Gaussian shape (peak response along the ray, as in
    3D Gaussian ray tracing). Two surface hits per Gaussian.
  - **disc**: a flat disc in the Gaussian's two widest axes. One hit, and it lies where the Gaussian
    is, so overlapping splats sort by true depth. It ignores the thinnest axis.
- `splatlib.py` is a Blender-free numpy library: `.ply` / `.splat` IO, a synthetic scene and a
  reference rasteriser (the standard image-space method) used to score the Cycles output.

## Results

PSNR is against the numpy reference rasteriser from the same camera. Higher is closer.

| Test | Proxy | Machine | Time per frame | PSNR |
| --- | --- | --- | --- | --- |
| 36 isolated splats, 384², 32 spp | ellipsoid | 4 cores | seconds | 44.7 dB |
| Synthetic 20 k, 384², 16 spp | ellipsoid | 4 cores | 74 s | 26.2 dB |
| Synthetic 20 k, 384², 16 spp | disc | 4 cores | 17 s | 25.3 dB |
| Synthetic 200 k, 768², 16 spp | ellipsoid | 32 vCPU (c7i.8xlarge) | 1667 s | 19.3 dB |
| Garden 4.33 M, 640², 8 spp | ellipsoid | 32 vCPU (c7i.8xlarge) | 102 to 119 s | 24.8 dB |
| Garden 4.33 M, 640², 8 spp | disc | 4 cores | 274 s | 27.2 dB |
| Garden + chrome ball, 640², 8 spp | ellipsoid | 32 vCPU (c7i.8xlarge) | 99 to 103 s | n/a |
| Synthetic 30 k + CG, 800x450, 20 spp, depth of field | ellipsoid | 4 cores | 297 s | n/a |

All runs are CPU only. The account's EC2 GPU quota was 0 at the time, so GPU (OptiX) speed is
untested.

## Findings

1. **The maths is right.** Isolated splats match the reference at 44.7 dB.
2. **Use the disc proxy.** On the real capture it is closer to the reference (27.2 dB against
   24.8 dB) and cheaper: 274 s on 4 cores against about 110 s on 32 vCPUs, roughly three times less
   CPU time per frame. The ellipsoid leaves dark smudges where large splats overlap.
3. **Overlap order differs from the rasteriser.** Cycles composites by where the ray actually meets
   each splat; the rasteriser sorts whole splats by centre depth. Scenes are trained under the
   rasteriser's rule, so heavy overlap of large splats shows differences. The synthetic floor
   (random coplanar splats) is the worst case: 19 to 26 dB.
4. **Cost follows overlap, not splat count.** The 4.33 M garden rendered 15 times faster than the
   200 k synthetic scene, whose rays cross many more semi-transparent layers.
5. **Memory.** 4.33 M splats needed about 14 GB of RAM. A second render in the same process ran out
   at 15 GB. GPU rendering will need a card with comparable memory.
6. **Colour.** Two modes. `linear` converts splat colours to scene-linear so they sit correctly next
   to CG objects. `raw` passes them through for the exact splat look in a splat-only pass.

## Limits of this approach

- Base colour only. View-dependent colour (spherical harmonics above degree 0) is not evaluated.
- Splats emit light; they are not relit. CG objects receive light and soft shadows from splats, but
  cannot cast shadows onto them without a shadow-catcher proxy mesh.
- Slower than a splat rasteriser by orders of magnitude. Use it for final frames where CG and
  capture must interact, and a rasteriser for previews and blocking.

## Next

- Rerun on GPU once the quota arrives (`--gpu` is wired up but untested).
- Add a shadow-catcher mesh so CG objects can shadow the capture.
- Evaluate degree 1 spherical harmonics in the shader.

## Run it

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python bpy numpy pillow
```

```bash
.venv/bin/python run_compare.py --n 20000 --res 384 --proxy disc --out out/compare
```

```bash
.venv/bin/python run_real.py garden.splat --proxy disc --views 2 --out out/real
```

```bash
.venv/bin/python run_hero.py --n 30000 --res 800x450 --out out/hero
```

The garden capture is at `s3://mediastudio-artifacts-572396339554-us-east-1/spikes/splat-cycles/data/garden.splat`
(originally from `huggingface.co/cakewalk/splat-data`), with the raw AWS run output beside it under
`run-2026-12-05/`.

`aws/spike-stack.yaml` launches one self-terminating render machine plus a results bucket. The
machine shuts down when `aws/run_on_instance.sh` exits, so do not kill that script to start
something else: it ends the machine.
