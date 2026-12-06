# Spike: one shot, two kinds of set

Shot `sh_001_010` of *The Lamp Keeper* (extreme wide, high angle, 24 mm, the headland and lighthouse
at dusk) rendered in Cycles on two versions of the same set:

- **A. Modelled geometry**: 278 k triangles with materials, built in `lamp_keeper_set.py`.
- **B. Splat set**: 1.02 M Gaussians. There is no real capture of this location, so the splat set is
  derived from A: the dusk lighting is baked into the model and surface-aligned Gaussians are
  scattered over it. Like a real capture, its lighting is frozen in.

The actors (grey stand-ins) and Mara's oil lamp are ordinary CG objects in both versions.

![Four frames](results/compare_grid.jpg)

![Close-ups of the lantern gallery](results/compare_crops.jpg)

## What differs

| | A. Modelled geometry | B. Splat set |
| --- | --- | --- |
| Lighting | Live. Dusk to night is a lighting change. | Frozen at capture time. Night is a colour grade over dusk lighting. |
| New lights (the oil lamp) | Light the set: warm glow on the gallery deck. | Light only the CG actors, never the set. |
| Shadows | Tower casts a moon shadow at night; actors shadow the ground. | Dusk shadows stay; nothing new can shadow the set. |
| Reflections | The sea reflects the current sky. | The sea keeps a baked, mottled copy of the dusk sky. |
| Edges and detail | Clean at any distance. | Soft and grainy up close; fine ironwork fuzzes. |
| Editing | Move the gate, repaint the tower, change the weather. | Fixed. Changes mean a new capture or hand-editing splats. |
| Render (1280x720, 4 CPU cores) | 55 s at 128 samples | 116 s at 16 samples |
| Where it comes from | Must be modelled, by hand or by agents. | A phone or drone walk-through of a real place. |

The grain in B is partly this spike's doing (random scatter, a noisy bake). A real capture looks
photographic, as the garden scene in `../splat-cycles` shows; what it shares with B is everything in
the table above the last two rows.

## Run it

```bash
../../.venv-blender/bin/python compare_sets.py --res 1280x720 --out out
```

Needs a Python 3.11 environment with `bpy`, `numpy` and `pillow` (see `../splat-cycles/README.md`).
