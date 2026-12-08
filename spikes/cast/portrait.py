"""Spike: a reference portrait per character, painted over the previs close-up with
control-structure (Bedrock's text-to-image Stability models are Legacy for this account)."""
import sys
from pathlib import Path
from mediastudio.film.look import Looker

keys, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
CAST = {
 "mara": ("sh_002_100", "A 67-year-old woman with deep wrinkles and weathered, wind-reddened skin, long iron-grey hair in a single thick braid over her shoulder, pale grey eyes, a narrow face with high cheekbones, wearing a dark green waxed oilskin jacket buttoned to the throat"),
 "tobin": ("sh_002_090", "A 24-year-old man with short dark-brown hair parted on the side, clean-shaven, a long narrow face, brown eyes, wearing a charcoal wool overcoat with the collar turned up over a white shirt and thin dark tie"),
}
lk = Looker()
for name, (shot, p) in CAST.items():
    for seed in (11, 22, 33):
        f = out / f"{name}_{seed}.jpg"
        f.write_bytes(lk.structure(keys / f"{shot}_0.png", p + ", head-and-shoulders portrait, soft overcast light, plain dark background, photorealistic film still, 85mm lens", seed, avoid="city, street"))
        print(f)
