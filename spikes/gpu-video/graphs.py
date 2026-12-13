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


def wan_fun_control(
    control: str,
    first: str | None,
    prompt: str,
    seed: int,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    fps: float = 16,
    steps: int = 4,
    switch: int = 2,
) -> dict:
    """Wan 2.2 Fun Control A14B (video_wan2_2_14B_fun_control): a control video (here depth with
    pose skeletons) plus an optional first frame (``ref_image``). The template runs 20 steps at
    cfg 3.5; this uses the 4-step lightx2v LoRAs at cfg 1 like the VACE runs, for a fair race."""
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
    extra = {"control_video": o(load_video(g, control), 0)}
    if first:
        extra["ref_image"] = o(g.add("LoadImage", image=first))
    cond = g.add(
        "Wan22FunControlToVideo",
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
        "wan2.2_fun_control_{}_noise_14B_fp8_scaled.safetensors",
        "wan2.2_t2v_lightx2v_4steps_lora_v1.1_{}_noise.safetensors",
        o(cond, 0),
        o(cond, 1),
        o(cond, 2),
        seed,
        steps,
        switch,
    )
    save_video(g, g.add("VAEDecode", samples=o(s2), vae=o(vae)), fps)
    return g.nodes


def hunyuan15_i2v(
    first: str,
    prompt: str,
    seed: int,
    width: int = 1280,
    height: int = 720,
    length: int = 121,
    fps: int = 24,
    steps: int = 20,
) -> dict:
    """HunyuanVideo 1.5 720p image to video (video_hunyuan_video_1.5_720p_i2v), with the
    cfg-distilled fp8 model, so cfg 1 instead of the template's 6."""
    g, o = Graph(), Graph.out
    clip = g.add(
        "DualCLIPLoader",
        clip_name1="qwen_2.5_vl_7b_fp8_scaled.safetensors",
        clip_name2="byt5_small_glyphxl_fp16.safetensors",
        type="hunyuan_video_15",
        device="default",
    )
    vae = g.add("VAELoader", vae_name="hunyuanvideo15_vae_fp16.safetensors")
    unet = g.add(
        "UNETLoader",
        unet_name="hunyuanvideo1.5_720p_i2v_cfg_distilled_fp8_scaled.safetensors",
        weight_dtype="default",
    )
    img = g.add("LoadImage", image=first)
    vision = g.add(
        "CLIPVisionEncode",
        clip_vision=o(
            g.add("CLIPVisionLoader", clip_name="sigclip_vision_patch14_384.safetensors")
        ),
        image=o(img),
        crop="center",
    )
    pos = g.add("CLIPTextEncode", clip=o(clip), text=prompt)
    neg = g.add("CLIPTextEncode", clip=o(clip), text="")
    cond = g.add(
        "HunyuanVideo15ImageToVideo",
        positive=o(pos),
        negative=o(neg),
        vae=o(vae),
        width=width,
        height=height,
        length=length,
        batch_size=1,
        start_image=o(img),
        clip_vision_output=o(vision),
    )
    model = g.add("ModelSamplingSD3", model=o(unet), shift=7.0)
    out = g.add(
        "SamplerCustomAdvanced",
        noise=o(g.add("RandomNoise", noise_seed=seed)),
        guider=o(
            g.add("CFGGuider", model=o(model), positive=o(cond, 0), negative=o(cond, 1), cfg=1.0)
        ),
        sampler=o(g.add("KSamplerSelect", sampler_name="euler")),
        sigmas=o(
            g.add("BasicScheduler", model=o(model), scheduler="simple", steps=steps, denoise=1.0)
        ),
        latent_image=o(cond, 2),
    )
    dec = g.add(
        "VAEDecodeTiled",
        samples=o(out, 0),
        vae=o(vae),
        tile_size=512,
        overlap=64,
        temporal_size=64,
        temporal_overlap=8,
    )
    save_video(g, dec, fps)
    return g.nodes


LTX_NEGATIVE = (
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive "
    "noise, flickering, distorted proportions, unnatural skin tones, deformed facial features, "
    "extra people, duplicate person, cartoon, video game, 3d render, grey clay, mannequin, text"
)
LTX_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_STAGE2 = "0.85, 0.7250, 0.4219, 0.0"


def ltx(
    first: str,
    prompt: str,
    seed: int,
    width: int = 1280,
    height: int = 704,
    frames: int = 121,
    fps: int = 24,
    control: str | None = None,
    lora: str | list[str | tuple[str, float]] | None = None,
    lora_strength: float = 1.0,
    control_strength: float = 1.0,
    first_strength: float | None = None,
    reference: str | None = None,
) -> dict:
    """LTX-2.5 22B distilled (int8) with its audio branch, as ComfyUI's own templates wire it.

    Without ``control``: image to video, two stages (video_ltx2_5_i2v): half size with 8 sigmas,
    the latent upscaled x2, then 3 refining sigmas, the first frame re-injected each time.
    With ``control`` (a video of guide frames) and an IC-LoRA (``lora``, e.g. Layout-To-Render):
    the guide frames go in with LTXVAddGuide and the IC-LoRA's parameters, one stage at full size
    (video_ltx2_3_ic_lora), then the guides are cropped off. ``frames`` must be 8n+1 and the size a
    multiple of 32; ``first`` must already be width x height. ``reference`` (an image, width x
    height) is the Ingredients path, alone or with ``control`` (both LoRAs in ``lora``): the
    image is encoded and pinned one latent frame before the clip (LTXVAddLatentGuide,
    latent_idx -1), so it is seen as a reference and not played as the opening frames."""
    g, o = Graph(), Graph.out
    unet = g.add(
        "UNETLoader",
        unet_name="ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        weight_dtype="default",
    )
    model = unet
    for item in [lora] if isinstance(lora, str) else lora or []:
        name, weight = item if isinstance(item, tuple) else (item, lora_strength)
        model = g.add("LoraLoaderModelOnly", model=o(model), lora_name=name, strength_model=weight)
    clip = g.add(
        "CLIPLoader",
        clip_name="gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        type="ltxv",
        device="default",
    )
    vae = g.add("VAELoader", vae_name="ltx-2.5-video-vae-bf16.safetensors")
    avae = g.add("VAELoader", vae_name="ltx-2.5-audio-vae-bf16.safetensors")
    pos = g.add("CLIPTextEncode", clip=o(clip), text=prompt)
    neg = g.add("CLIPTextEncode", clip=o(clip), text=LTX_NEGATIVE)
    cond = g.add("LTXVConditioning", positive=o(pos), negative=o(neg), frame_rate=float(fps))
    img = g.add("LTXVPreprocess", image=o(g.add("LoadImage", image=first)), img_compression=18)
    audio = g.add(
        "LTXVEmptyLatentAudio",
        frames_number=frames,
        frame_rate=fps,
        batch_size=1,
        audio_vae=o(avae),
    )
    sampler = g.add("KSamplerSelect", sampler_name="euler_ancestral")

    def sample(latent_av, sigmas: str, noise_seed: int, positive, negative) -> str:
        guider = g.add(
            "LTXVDualCFGGuider",
            model=o(model),
            positive=positive,
            negative=negative,
            video_cfg=1.0,
            audio_cfg=1.0,
        )
        return g.add(
            "SamplerCustomAdvanced",
            noise=o(g.add("RandomNoise", noise_seed=noise_seed)),
            guider=o(guider),
            sampler=o(sampler),
            sigmas=o(g.add("ManualSigmas", sigmas=sigmas)),
            latent_image=latent_av,
        )

    if control or reference:
        empty = g.add(
            "EmptyLTXVLatentVideo", width=width, height=height, length=frames, batch_size=1
        )
        lat = g.add(
            "LTXVImgToVideoInplace",
            vae=o(vae),
            image=o(img),
            latent=o(empty),
            strength=first_strength if first_strength is not None else 1.0,
            bypass=False,
        )
        pos_c, neg_c, lat_c = o(cond, 0), o(cond, 1), o(lat)
        if control:
            guide = g.add(
                "LTXVAddGuide",
                positive=pos_c,
                negative=neg_c,
                vae=o(vae),
                latent=lat_c,
                image=o(load_video(g, control), 0),
                frame_idx=0,
                strength=control_strength,
                iclora_parameters=o(g.add("GetICLoRAParameters", iclora_model=o(model))),
            )
            pos_c, neg_c, lat_c = o(guide, 0), o(guide, 1), o(guide, 2)
        if reference:
            ref = g.add("VAEEncode", pixels=o(g.add("LoadImage", image=reference)), vae=o(vae))
            guide = g.add(
                "LTXVAddLatentGuide",
                positive=pos_c,
                negative=neg_c,
                vae=o(vae),
                latent=lat_c,
                guiding_latent=o(ref),
                latent_idx=-1,
                strength=min(control_strength, 1.0),
            )
        av = g.add("LTXVConcatAVLatent", video_latent=o(guide, 2), audio_latent=o(audio))
        out = g.add(
            "KSampler",
            model=o(model),
            seed=seed,
            steps=8,
            cfg=1.0,
            sampler_name="euler_ancestral",
            scheduler="linear_quadratic",
            positive=o(guide, 0),
            negative=o(guide, 1),
            latent_image=o(av),
            denoise=1.0,
        )
        sep = g.add("LTXVSeparateAVLatent", av_latent=o(out))
        crop = g.add("LTXVCropGuides", positive=o(guide, 0), negative=o(guide, 1), latent=o(sep, 0))
        video = o(crop, 2)
    else:
        empty = g.add(
            "EmptyLTXVLatentVideo",
            width=width // 2,
            height=height // 2,
            length=frames,
            batch_size=1,
        )
        lat = g.add(
            "LTXVImgToVideoInplace",
            vae=o(vae),
            image=o(img),
            latent=o(empty),
            strength=first_strength if first_strength is not None else 0.7,
            bypass=False,
        )
        av = g.add("LTXVConcatAVLatent", video_latent=o(lat), audio_latent=o(audio))
        s1 = g.add(
            "LTXVSeparateAVLatent",
            av_latent=o(sample(o(av), LTX_STAGE1, seed, o(cond, 0), o(cond, 1))),
        )
        up = g.add(
            "LTXVLatentUpsampler",
            samples=o(s1, 0),
            upscale_model=o(
                g.add(
                    "LatentUpscaleModelLoader",
                    model_name="ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
                )
            ),
            vae=o(vae),
        )
        lat2 = g.add(
            "LTXVImgToVideoInplace",
            vae=o(vae),
            image=o(img),
            latent=o(up),
            strength=1.0,
            bypass=False,
        )
        av2 = g.add("LTXVConcatAVLatent", video_latent=o(lat2), audio_latent=o(s1, 1))
        s2 = g.add(
            "LTXVSeparateAVLatent",
            av_latent=o(sample(o(av2), LTX_STAGE2, 42, o(cond, 0), o(cond, 1))),
        )
        video = o(s2, 0)
    dec = g.add(
        "VAEDecodeTiled",
        samples=video,
        vae=o(vae),
        tile_size=512,
        overlap=64,
        temporal_size=64,
        temporal_overlap=16,
    )
    save_video(g, dec, fps)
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
