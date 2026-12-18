"""A local ComfyUI as an image-edit service: Qwen-Image-Edit-2511 (GGUF Q4_K_M with the Lightning 4-step LoRA) run on
the GPU through its HTTP API (SVRESTYLE_COMFY, default http://127.0.0.1:8188; start ComfyUI first with start-comfy.py,
which keeps it off the PC's RAM). The edit lies on the input pixel for pixel: the input is scaled to a size
TextEncodeQwenImageEditPlus's 1 MP reference scaling keeps as it is (fit), padded by repeating its edge, then cropped
and scaled back.

GGUF, not the fp8 safetensors: safetensors maps a file copy-on-write, so Windows commits the whole file (20.4 GB edit
model + 9.4 GB text encoder) and with the other apps open that ran out (2026-11-26); GGUF is mapped read-only and the
models are small enough to sit on the 24 GB card. Q4_K_M, not Q5_K_M: Q5's 14.8 GB on the card plus the sampling's
activations and the desktop's own share (dwm, browsers: ~5 GB) passed what Windows lets one process keep resident, and
it shuffled the image MLP's 200 MB input in and out of system RAM on every step: 55-70 s a step against 7.9 s with Q4's
12.4 GB (2026-11-26; the timing probe found the 12288 -> 3072 MLP projection taking 400 ms where 8 ms is its speed).
Needs the ComfyUI-GGUF custom node (city96) and, in ComfyUI/models:
diffusion_models/UNET (unsloth/Qwen-Image-Edit-2511-GGUF), loras/LORA (lightx2v/Qwen-Image-Edit-2511-Lightning),
text_encoders/CLIP (unsloth/Qwen2.5-VL-7B-Instruct-GGUF) with that repo's mmproj-F16.gguf beside it renamed
Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf (ComfyUI-GGUF finds it by name; without it the edit cannot see the image),
vae/VAE (Comfy-Org's Qwen-Image repackage)."""
import io
import json
import math
import os
import time
import urllib.parse
import urllib.request
import uuid

import numpy as np
from PIL import Image

UNET = "qwen-image-edit-2511-Q4_K_M.gguf"
LORA = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
CLIP = "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
VAE = "qwen_image_vae.safetensors"
STEPS, SHIFT = 4, 3.1
TIMEOUT = 900          # s one edit may take (~70 s: each loads 19 GB of models, --cache-none)


class Unavailable(RuntimeError):
    pass


def url():
    return os.environ.get("SVRESTYLE_COMFY", "http://127.0.0.1:8188").rstrip("/")


def _get(path, timeout=30):
    return urllib.request.urlopen(url() + path, timeout=timeout).read()


def available():
    try:
        _get("/system_stats", 3)
        return True
    except OSError:
        return False


def fit(w, h):
    """(W, H, scale): multiples of 8 near 1 MP that TextEncodeQwenImageEditPlus scales to themselves (so its reference
    latent lies on the latent sampled), the input scaled by `scale` fitting inside with the least left over."""
    best = None
    for hh in range(512, 2048, 8):
        for ww in range(512, 2048, 8):
            sc = math.sqrt(1024 * 1024 / (ww * hh))
            if round(ww * sc / 8) * 8 != ww or round(hh * sc / 8) * 8 != hh:
                continue
            s = min(ww / w, hh / h)
            waste = 1 - (w * s) * (h * s) / (ww * hh)
            if best is None or waste < best[0]:
                best = (waste, ww, hh, s)
    return best[1:]


def _graph(name, prompt, seed, refs=()):
    """refs: up to two more uploaded images, Picture 2 and 3 to the prompt (the edit is still Picture 1's)."""
    images = {f"image{i + 2}": [f"r{i}", 0] for i in range(len(refs))}
    enc = lambda p: {"class_type": "TextEncodeQwenImageEditPlus",
                     "inputs": {"clip": ["2", 0], "vae": ["3", 0], "image1": ["4", 0], "prompt": p, **images}}
    ref = lambda c: {"class_type": "FluxKontextMultiReferenceLatentMethod",
                     "inputs": {"conditioning": [c, 0], "reference_latents_method": "index_timestep_zero"}}
    return {
        **{f"r{i}": {"class_type": "LoadImage", "inputs": {"image": r}} for i, r in enumerate(refs)},
        "0": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": UNET}},
        "1": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["0", 0], "lora_name": LORA,
                                                              "strength_model": 1.0}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": CLIP, "type": "qwen_image"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": name}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": SHIFT}},
        "6": {"class_type": "CFGNorm", "inputs": {"model": ["5", 0], "strength": 1.0}},
        "7": enc(prompt), "8": enc(""), "9": ref("7"), "10": ref("8"),
        "11": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "12": {"class_type": "KSampler", "inputs": {"model": ["6", 0], "seed": seed, "steps": STEPS, "cfg": 1.0,
                                                    "sampler_name": "euler", "scheduler": "simple",
                                                    "positive": ["9", 0], "negative": ["10", 0],
                                                    "latent_image": ["11", 0], "denoise": 1.0}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}},
        "14": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": "svrestyle/edit"}},
    }


def _upload(png, name):
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + png + \
           f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url() + "/upload/image", body,
                                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["name"]


def _png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return buf.getvalue()


def edit(rgb, prompt, seed=1, refs=()):
    """rgb HxWx3 uint8 edited as prompt asks -> HxWx3 uint8, on the input's pixels. refs: up to two more HxWx3 uint8
    pictures the prompt can name (Picture 2, 3), e.g. the Pokemon to draw. Unavailable: no ComfyUI."""
    if not available():
        raise Unavailable(f"no ComfyUI at {url()} (start it, or set SVRESTYLE_COMFY)")
    if len(refs) > 2:
        raise ValueError("at most two reference pictures")
    refs = [_upload(_png(np.ascontiguousarray(r)), f"svrestyle-ref-{uuid.uuid4().hex[:10]}.png") for r in refs]
    h, w = rgb.shape[:2]
    ww, hh, s = fit(w, h)
    sw, sh = round(w * s), round(h * s)
    small = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.LANCZOS))
    x = np.pad(small, ((0, hh - sh), (0, ww - sw), (0, 0)), mode="edge")
    name = _upload(_png(x), f"svrestyle-{uuid.uuid4().hex[:10]}.png")
    body = json.dumps({"prompt": _graph(name, prompt, seed, refs), "client_id": "svrestyle"}).encode()
    req = urllib.request.Request(url() + "/prompt", body, {"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    t0 = time.time()
    while True:
        hist = json.loads(_get(f"/history/{pid}")).get(pid)
        if hist:
            if hist.get("status", {}).get("status_str") == "error":
                raise RuntimeError(f"ComfyUI failed: {json.dumps(hist['status'])[:1500]}")
            if hist.get("outputs"):
                break
        if time.time() - t0 > TIMEOUT:
            raise RuntimeError(f"ComfyUI took over {TIMEOUT} s")
        time.sleep(1)
    o = hist["outputs"]["14"]["images"][0]
    q = urllib.parse.urlencode({"filename": o["filename"], "subfolder": o["subfolder"], "type": o["type"]})
    out = np.asarray(Image.open(io.BytesIO(_get("/view?" + q, 60))).convert("RGB"))[:sh, :sw]
    return np.asarray(Image.fromarray(out).resize((w, h), Image.LANCZOS))
