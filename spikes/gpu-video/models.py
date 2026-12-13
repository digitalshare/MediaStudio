"""Runs on the GPU lab machine: download model sets from Hugging Face into ComfyUI's folders.

    /opt/comfy/venv/bin/python models.py wan_vace qwen_edit seedvr2
    /opt/comfy/venv/bin/python models.py --list Comfy-Org/Qwen-Image   # what a repo holds

Files land in /opt/comfy/hf (the download cache) and are linked into ComfyUI/models/<kind>/.
Only ungated repos work without a token; LTX-2.5 needs HF_TOKEN from an account that accepted
the LTX-2 community licence.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

MODELS = Path("/opt/comfy/ComfyUI/models")
CACHE = Path("/opt/comfy/hf")

W22 = "Comfy-Org/Wan-2.2"
W22R = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
H15 = "Comfy-Org/HunyuanVideo_1.5_repackaged"
SETS: dict[str, list[tuple[str, str, str]]] = {
    # Wan 2.2 VACE-Fun A14B (Apache 2.0): control video (depth, pose...) + reference images +
    # first frame. Two experts (high noise, then low noise), fp8; 4-step distill LoRAs.
    "wan_vace": [
        (
            W22,
            "split_files/diffusion_models/wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors",
            "diffusion_models",
        ),
        (
            W22,
            "split_files/diffusion_models/wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors",
            "diffusion_models",
        ),
        (W22, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
        (W22, "split_files/vae/wan_2.1_vae.safetensors", "vae"),
        (
            W22,
            "split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
            "loras",
        ),
        (
            W22,
            "split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
            "loras",
        ),
    ],
    # Wan 2.2 I2V A14B: first and last frame to video, the open counterpart of Luma's keyframes.
    "wan_i2v": [
        (
            W22,
            "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            "diffusion_models",
        ),
        (
            W22,
            "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            "diffusion_models",
        ),
        (
            W22,
            "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "loras",
        ),
        (
            W22,
            "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "loras",
        ),
    ],
    # Qwen-Image-Edit-2511 (Apache 2.0): several input images (layout + portraits) to one still.
    "qwen_edit": [
        (
            "Comfy-Org/Qwen-Image-Edit",
            "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors",
            "diffusion_models",
        ),
        (
            "Comfy-Org/Qwen-Image",
            "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "text_encoders",
        ),
        ("Comfy-Org/Qwen-Image", "split_files/vae/qwen_image_vae.safetensors", "vae"),
        (
            "lightx2v/Qwen-Image-Edit-2511-Lightning",
            "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
            "loras",
        ),
    ],
    # SeedVR2 (Apache 2.0): video restoration and upscaling, 720p to 1080p.
    "seedvr2": [
        (
            "Comfy-Org/SeedVR2",
            "diffusion_models/seedvr2_7b_sharp_fp8_e4m3fn.safetensors",
            "diffusion_models",
        ),
        ("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae"),
    ],
    # Wan 2.2 Fun Control A14B (Apache 2.0): a control video (pose, depth, canny) and an
    # optional first frame; the other Wan control model, to compare with VACE.
    "wan_fun_control": [
        (
            W22R,
            f"split_files/diffusion_models/wan2.2_fun_control_{n}_noise_14B_fp8_scaled.safetensors",
            "diffusion_models",
        )
        for n in ("high", "low")
    ],
    # Wan 2.2 Animate 14B (Apache 2.0): a character image driven by a pose video, put into a
    # background video; made for acting.
    "wan_animate": [
        (
            W22R,
            "split_files/diffusion_models/wan2.2_animate_14B_int8_convrot.safetensors",
            "diffusion_models",
        ),
        (W22R, "split_files/loras/wan2.2_animate_14B_relight_lora_bf16.safetensors", "loras"),
        (
            "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "split_files/clip_vision/clip_vision_h.safetensors",
            "clip_vision",
        ),
    ],
    # HunyuanVideo 1.5 (Tencent community licence): 720p image-to-video, then 1080p super-res.
    "hunyuan15": [
        (
            H15,
            "split_files/diffusion_models/hunyuanvideo1.5_720p_i2v_cfg_distilled_fp8_scaled.safetensors",
            "diffusion_models",
        ),
        (
            H15,
            "split_files/diffusion_models/hunyuanvideo1.5_1080p_sr_distilled_fp8_scaled.safetensors",
            "diffusion_models",
        ),
        (
            H15,
            "split_files/latent_upscale_models/hunyuanvideo15_latent_upsampler_1080p.safetensors",
            "latent_upscale_models",
        ),
        (H15, "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"),
        (H15, "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors", "text_encoders"),
        (H15, "split_files/vae/hunyuanvideo15_vae_fp16.safetensors", "vae"),
        ("Comfy-Org/sigclip_vision_384", "sigclip_vision_patch14_384.safetensors", "clip_vision"),
    ],
    # LTX-2.5 22B with the Layout-To-Render IC-LoRA (gated: needs HF_TOKEN).
    "ltx": [
        (
            "Lightricks/LTX-2.5",
            "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
            "diffusion_models",
        ),
        (
            "Lightricks/LTX-2.5",
            "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
            "text_encoders",
        ),
        ("Lightricks/LTX-2.5", "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"),
        ("Lightricks/LTX-2.5", "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"),
        (
            "Lightricks/LTX-2.5",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "latent_upscale_models",
        ),
    ],
    # The IC-LoRAs: each repo is gated on its own (accept each licence on Hugging Face).
    "ltx_layout": [
        (
            "Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render",
            "ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors",
            "loras",
        ),
        (
            "Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render",
            "LTX-2.5_ICLoRA_Layout_To_Render_Two_Stage_Distilled.json",
            "../workflows",
        ),
        ("Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render", "examples/blocking.mp4", "../examples"),
    ],
    # Ingredients: reference images (a face, an outfit) that the clip keeps
    "ltx_ingredients": [
        (
            "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients",
            "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors",
            "loras",
        ),
        ("Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", "README.md", "../docs/ingredients"),
        (
            "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients",
            "examples/ingredients_lora_1.mp4",
            "../docs/ingredients",
        ),
    ],
}


def hf_token() -> str | None:
    """The token for gated repos, resolved at run time on the machine from Secrets Manager
    (mediastudio/gpu-lab/hf-token, readable by the machine's role only); never printed."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    import json
    import subprocess

    out = subprocess.run(
        [
            "aws",
            "secretsmanager",
            "get-secret-value",
            "--region",
            "us-east-1",
            "--secret-id",
            "mediastudio/gpu-lab/hf-token",
            "--query",
            "SecretString",
            "--output",
            "text",
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        print("no HF token: gated repos will fail", file=sys.stderr)
        return None
    return json.loads(out.stdout)["token"]


TOKEN = hf_token()


def fetch(repo: str, path: str, kind: str) -> Path:
    local = Path(hf_hub_download(repo, path, local_dir=CACHE / repo, token=TOKEN))
    dest = MODELS / kind / Path(path).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(local)
    print(f"{dest}  {local.stat().st_size / 1e9:.1f} GB", flush=True)
    return dest


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        for s in HfApi(token=TOKEN).model_info(sys.argv[2], files_metadata=True).siblings:
            print(f"{s.rfilename}  {(s.size or 0) / 1e9:.1f} GB")
        sys.exit(0)
    failed = []
    for name in sys.argv[1:]:
        for repo, path, kind in SETS[name]:
            try:
                fetch(repo, path, kind)
            except Exception as exc:  # keep going: one gated repo must not stop the rest
                print(f"FAILED {repo}/{path}: {type(exc).__name__}", flush=True)
                failed.append(path)
    sys.exit(1 if failed else 0)
