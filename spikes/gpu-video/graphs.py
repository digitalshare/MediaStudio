"""ComfyUI API graphs for the bake-off, and a way to run them on the GPU lab machine.

Each builder returns a graph dict; ``run_job`` uploads it with its input files, runs it on the
machine (``run_graph.py``) and downloads the outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lab  # noqa: E402

JOBS = "gpu-lab/jobs"

WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走, "
    "cartoon, 3d render, grey clay, mannequin, plastic skin, text, watermark"
)


class Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}

    def add(self, cls: str, **inputs) -> str:
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    @staticmethod
    def out(nid: str, slot: int = 0) -> list:
        return [nid, slot]


def qwen_edit_still(
    images: list[str], prompt: str, seed: int, steps: int = 8, lora: str | None = None
) -> dict:
    """Qwen-Image-Edit-2511: image 1 (the layout) sets the size and framing; images 2 and 3 are
    people to put in it. Lightning LoRA, cfg 1."""
    g, o = Graph(), Graph.out
    model = g.add(
        "UNETLoader", unet_name="qwen_image_edit_2511_fp8mixed.safetensors", weight_dtype="default"
    )
    if lora:
        model = g.add("LoraLoaderModelOnly", model=o(model), lora_name=lora, strength_model=1.0)
    model = g.add("ModelSamplingAuraFlow", model=o(model), shift=3.1)
    model = g.add("CFGNorm", model=o(model), strength=1.0)
    clip = g.add(
        "CLIPLoader",
        clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors",
        type="qwen_image",
        device="default",
    )
    vae = g.add("VAELoader", vae_name="qwen_image_vae.safetensors")
    loaded = [g.add("LoadImage", image=name) for name in images]
    first = g.add("FluxKontextImageScale", image=o(loaded[0]))
    refs = {f"image{k + 1}": o(first if k == 0 else n) for k, n in enumerate(loaded[:3])}
    pos = g.add("TextEncodeQwenImageEditPlus", clip=o(clip), prompt=prompt, vae=o(vae), **refs)
    neg = g.add("TextEncodeQwenImageEditPlus", clip=o(clip), prompt="", vae=o(vae), **refs)
    pos = g.add(
        "FluxKontextMultiReferenceLatentMethod",
        conditioning=o(pos),
        reference_latents_method="index_timestep_zero",
    )
    neg = g.add(
        "FluxKontextMultiReferenceLatentMethod",
        conditioning=o(neg),
        reference_latents_method="index_timestep_zero",
    )
    latent = g.add("VAEEncode", pixels=o(first), vae=o(vae))
    sample = g.add(
        "KSampler",
        model=o(model),
        seed=seed,
        steps=steps,
        cfg=1.0 if lora else 4.0,
        sampler_name="euler",
        scheduler="simple",
        positive=o(pos),
        negative=o(neg),
        latent_image=o(latent),
        denoise=1.0,
    )
    img = g.add("VAEDecode", samples=o(sample), vae=o(vae))
    g.add("SaveImage", images=o(img), filename_prefix="still")
    return g.nodes


def wan_vace(
    control: str,
    masks: str | None,
    reference: str | None,
    prompt: str,
    seed: int,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    fps: int = 16,
    steps: int = 4,
    switch: int = 2,
    strength: float = 1.0,
) -> dict:
    """Wan 2.2 VACE-Fun A14B, the two experts in turn (high noise for the first ``switch``
    steps, then low noise), 4-step lightx2v LoRAs, cfg 1.

    ``control`` is a video of control frames (the first may be the still to keep, with its mask
    black); ``masks`` a video, white where the model must generate; ``reference`` an image of
    the cast to copy."""
    g, o = Graph(), Graph.out
    clip = g.add(
        "CLIPLoader",
        clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        type="wan",
        device="default",
    )
    vae = g.add("VAELoader", vae_name="wan_2.1_vae.safetensors")
    pos = g.add("CLIPTextEncode", clip=o(clip), text=prompt)
    neg = g.add("CLIPTextEncode", clip=o(clip), text=WAN_NEGATIVE)
    frames = load_video(g, control)
    extra = {"control_video": o(frames, 0)}
    if masks:
        mf = load_video(g, masks)
        extra["control_masks"] = o(g.add("ImageToMask", image=o(mf, 0), channel="red"))
    if reference:
        extra["reference_image"] = o(g.add("LoadImage", image=reference))
    vace = g.add(
        "WanVaceToVideo",
        positive=o(pos),
        negative=o(neg),
        vae=o(vae),
        width=width,
        height=height,
        length=length,
        batch_size=1,
        strength=strength,
        **extra,
    )
    s2 = two_experts(
        g,
        "wan2.2_fun_vace_{}_noise_14B_fp8_scaled.safetensors",
        "wan2.2_t2v_lightx2v_4steps_lora_v1.1_{}_noise.safetensors",
        o(vace, 0),
        o(vace, 1),
        o(vace, 2),
        seed,
        steps,
        switch,
    )
    trim = g.add("TrimVideoLatent", samples=o(s2), trim_amount=o(vace, 3))
    img = g.add("VAEDecode", samples=o(trim), vae=o(vae))
    save_video(g, img, fps)
    return g.nodes


def two_experts(g, unet, lora, pos, neg, latent, seed, steps, switch) -> str:
    """Wan 2.2 A14B: the high-noise expert for the first ``switch`` steps, then the low-noise one.
    ``unet`` and ``lora`` are file names with ``{}`` for high/low."""
    o = Graph.out
    models = []
    for name in ("high", "low"):
        m = g.add("UNETLoader", unet_name=unet.format(name), weight_dtype="default")
        m = g.add(
            "LoraLoaderModelOnly", model=o(m), lora_name=lora.format(name), strength_model=1.0
        )
        models.append(g.add("ModelSamplingSD3", model=o(m), shift=8.0))
    common = dict(cfg=1.0, sampler_name="euler", scheduler="simple", positive=pos, negative=neg)
    s1 = g.add(
        "KSamplerAdvanced",
        model=o(models[0]),
        add_noise="enable",
        noise_seed=seed,
        steps=steps,
        latent_image=latent,
        start_at_step=0,
        end_at_step=switch,
        return_with_leftover_noise="enable",
        **common,
    )
    return g.add(
        "KSamplerAdvanced",
        model=o(models[1]),
        add_noise="disable",
        noise_seed=seed,
        steps=steps,
        latent_image=o(s1),
        start_at_step=switch,
        end_at_step=10000,
        return_with_leftover_noise="disable",
        **common,
    )


def wan_flf2v(
    first: str,
    last: str | None,
    prompt: str,
    seed: int,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    fps: int = 16,
    steps: int = 4,
    switch: int = 2,
) -> dict:
    """Wan 2.2 I2V A14B from a first frame (and a last frame, if given): the same inputs Luma
    gets, so it is the like-for-like baseline. 4-step lightx2v I2V LoRAs, cfg 1."""
    g, o = Graph(), Graph.out
    clip = g.add(
        "CLIPLoader",
        clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        type="wan",
        device="default",
    )
    vae = g.add("VAELoader", vae_name="wan_2.1_vae.safetensors")
    pos = g.add("CLIPTextEncode", clip=o(clip), text=prompt)
    neg = g.add("CLIPTextEncode", clip=o(clip), text=WAN_NEGATIVE)
    extra = {"start_image": o(g.add("LoadImage", image=first))}
    if last:
        extra["end_image"] = o(g.add("LoadImage", image=last))
    cond = g.add(
        "WanFirstLastFrameToVideo",
        positive=o(pos),
        negative=o(neg),
        vae=o(vae),
        width=width,
        height=height,
        length=length,
        batch_size=1,
        **extra,
    )
    s2 = two_experts(
        g,
        "wan2.2_i2v_{}_noise_14B_fp8_scaled.safetensors",
        "wan2.2_i2v_lightx2v_4steps_lora_v1_{}_noise.safetensors",
        o(cond, 0),
        o(cond, 1),
        o(cond, 2),
        seed,
        steps,
        switch,
    )
    img = g.add("VAEDecode", samples=o(s2), vae=o(vae))
    save_video(g, img, fps)
    return g.nodes


def finish(
    clip: str,
    seed: int = 42,
    resolution: int = 1080,
    multiplier: int = 3,
    fps_in: float = 16,
    dit: str = "seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors",
    batch: int = 21,
) -> dict:
    """Finishing: SeedVR2 restores and upscales the clip (short edge ``resolution``), then RIFE
    interpolates ``multiplier`` times. 16 fps x 3 = 48 fps, which plays as 24 fps by taking every
    other frame (done with ffmpeg after download)."""
    g, o = Graph(), Graph.out
    frames = load_video(g, clip)
    d = g.add(
        "SeedVR2LoadDiTModel",
        model=dit,
        device="cuda:0",
        blocks_to_swap=0,
        offload_device="cpu",
        cache_model=False,
    )
    v = g.add(
        "SeedVR2LoadVAEModel",
        model="ema_vae_fp16.safetensors",
        device="cuda:0",
        encode_tiled=True,
        encode_tile_size=1024,
        encode_tile_overlap=128,
        decode_tiled=True,
        decode_tile_size=1024,
        decode_tile_overlap=128,
        offload_device="cpu",
        cache_model=False,
    )
    up = g.add(
        "SeedVR2VideoUpscaler",
        image=o(frames),
        dit=o(d),
        vae=o(v),
        seed=seed,
        resolution=resolution,
        max_resolution=0,
        batch_size=batch,
        uniform_batch_size=True,
        color_correction="lab",
    )
    if multiplier > 1:
        up = g.add(
            "RIFE VFI",
            ckpt_name="rife49.pth",
            frames=o(up),
            clear_cache_after_n_frames=10,
            multiplier=multiplier,
            fast_mode=False,
            ensemble=True,
            scale_factor=0.5,
            dtype="float16",
            torch_compile=False,
            batch_size=1,
        )
    save_video(g, up, fps_in * multiplier, "finish")
    return g.nodes


def load_video(g: Graph, name: str) -> str:
    return g.add(
        "VHS_LoadVideo",
        video=name,
        force_rate=0,
        custom_width=0,
        custom_height=0,
        frame_load_cap=0,
        skip_first_frames=0,
        select_every_nth=1,
        format="None",
    )


def save_video(g: Graph, images: str, fps: float, prefix: str = "clip") -> str:
    return g.add(
        "VHS_VideoCombine",
        images=Graph.out(images),
        frame_rate=float(fps),
        loop_count=0,
        filename_prefix=prefix,
        format="video/h264-mp4",
        pingpong=False,
        save_output=True,
        pix_fmt="yuv420p",
        crf=16,
        save_metadata=False,
        trim_to_audio=False,
    )


def run_job(name: str, graph: dict, inputs: list[Path], dest: Path, timeout_s: int = 3600) -> dict:
    """Upload, run on the machine, download outputs to ``dest``. Returns result.json."""
    prefix = f"{JOBS}/{name}"
    for f in inputs:
        lab.put(str(f), f"{prefix}/in/{f.name}")
    tmp = dest / f"{name}.graph.json"
    dest.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(graph, indent=1))
    lab.put(str(tmp), f"{prefix}/graph.json")
    code, out, err = lab.run(
        f"/opt/comfy/venv/bin/python /opt/run_graph.py s3://{lab.BUCKET}/{prefix}",
        timeout_s,
        quiet=True,
    )
    if code != 0:
        raise RuntimeError(f"{name} failed:\n{out[-3000:]}\n{err[-2000:]}")
    result = json.loads(out.strip().splitlines()[-1])
    for f in result["files"]:
        lab.get(f"{prefix}/out/{f}", str(dest / f"{name}__{f}"))
    return result
