import sys, numpy as np
from mediastudio.breakdown.schema import Breakdown
from mediastudio.sets.schema import SetSpec
from mediastudio.sets import blender as B
spec = SetSpec.model_validate_json(open("samples/sets/loc_saltmarsh_headland.set.json").read())
bd = Breakdown.model_validate_json(open("samples/the_lamp_keeper.breakdown.json").read())
scene, ground, meshes, table = B.build(spec, bd)
row = next(r for r in table if r["shot_id"] == "sh_001_010")
setup = next(s for s in spec.shots if s.shot_id == "sh_001_010")
c = setup.camera
eye = np.array([c.position[0], c.position[1], ground.at(c.position[0], c.position[1]) + c.position[2]])
tgt = np.array([c.look_at[0], c.look_at[1], ground.at(c.look_at[0], c.look_at[1]) + c.look_at[2]])
B.set_lighting(scene, row["time_of_day"], False)
for k, f in enumerate((0.0, 0.4)):
    scene.camera = B.add_camera(f"k{k}", eye + (tgt - eye) * f, tgt, c.lens_mm)
    B.render(scene, f"{sys.argv[1]}/key{k}.png", (1280, 720), 24)
