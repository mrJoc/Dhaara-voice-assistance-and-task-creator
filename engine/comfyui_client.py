"""
Local ComfyUI API Client (http://127.0.0.1:8188)
Supports:
1. Custom LTX-Video / Wan 2.1 API workflow JSON pasted into WORKFLOW_TEMPLATE.
2. AnimateDiff Moving MP4 Video Workflow (using DreamShaper 8 + mm_sd_v15_v2.ckpt + VHS_VideoCombine).
3. Single-frame high-res Image Workflow (for Thumbnails or when AnimateDiff is not used).
"""

import copy
import os
import random
import time
import uuid
import requests
import config

PROMPT_NODE_ID = "6"
WORKFLOW_TEMPLATE = {}


def is_comfyui_available() -> bool:
    try:
        resp = requests.get(f"{config.COMFYUI_URL}/system_stats", timeout=3)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _get_available_checkpoints() -> list:
    try:
        resp = requests.get(f"{config.COMFYUI_URL}/object_info/CheckpointLoaderSimple", timeout=5)
        if resp.status_code == 200:
            info = resp.json()
            ckpt_list = (
                info.get("CheckpointLoaderSimple", {})
                .get("input", {})
                .get("required", {})
                .get("ckpt_name", [[]])[0]
            )
            if isinstance(ckpt_list, list):
                return ckpt_list
    except Exception:
        pass
    return []


def _get_animatediff_models() -> list:
    try:
        resp = requests.get(f"{config.COMFYUI_URL}/object_info/ADE_AnimateDiffLoaderGen1", timeout=5)
        if resp.status_code == 200:
            info = resp.json()
            model_name_spec = (
                info.get("ADE_AnimateDiffLoaderGen1", {})
                .get("input", {})
                .get("required", {})
                .get("model_name", [[]])
            )
            if isinstance(model_name_spec, list) and model_name_spec:
                first = model_name_spec[0]
                if isinstance(first, list):
                    return first
                if first == "COMBO" and len(model_name_spec) > 1 and isinstance(model_name_spec[1], dict):
                    options = model_name_spec[1].get("options", [])
                    if isinstance(options, list):
                        return options
    except Exception:
        pass
    return []


def _has_vhs_video_combine() -> bool:
    try:
        resp = requests.get(f"{config.COMFYUI_URL}/object_info/VHS_VideoCombine", timeout=5)
        return resp.status_code == 200 and "VHS_VideoCombine" in resp.json()
    except Exception:
        return False


def _style_prompts(visual_style: str, prompt_text: str) -> tuple:
    """Return (positive_prompt, negative_prompt) tuned for 2d_animation, 3d_animation, or cinematic_doc."""
    st = (visual_style or "2d_animation").strip().lower()
    if st == "2d_animation":
        pos = f"2D cel-shaded anime cartoon illustration, vibrant hand-drawn Indian 2D animation art, clean linework, dynamic motion, {prompt_text}"
        neg = "photorealistic, real photo, 3d render, live action, blurry, low quality, distorted, watermark, text, ugly"
    elif st == "3d_animation":
        pos = f"3D Pixar Unreal Engine stylized animated storytelling, expressive 3D characters, volumetric lighting, dynamic motion, {prompt_text}"
        neg = "2d flat, sketch, lineart, blurry, low quality, distorted, watermark, text, ugly"
    else:
        pos = f"masterpiece, best quality, dynamic motion, dramatic cinematic lighting, rich colors, {prompt_text}"
        neg = "static, blurry, low quality, distorted, watermark, text, ugly"
    return pos, neg


def _build_animatediff_video_workflow(
    prompt_text: str, width: int, height: int, ckpt_name: str, motion_model: str, visual_style: str = "2d_animation"
) -> dict:
    # Fast, crisp 16-frame 8GB-VRAM-safe resolution (multiples of 8)
    w, h = (512, 288) if width >= height else (288, 512)
    pos_txt, neg_txt = _style_prompts(visual_style, prompt_text)
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "10": {
            "class_type": "ADE_AnimateDiffLoaderGen1",
            "inputs": {
                "model": ["4", 0],
                "model_name": motion_model,
                "beta_schedule": "autoselect",
            },
        },
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 16}},
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": pos_txt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": neg_txt, "clip": ["4", 1]},
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": random.randint(1, 2**31 - 1),
                "steps": 18,
                "cfg": 7.0,
                "sampler_name": "euler_ancestral",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["10", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "11": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["8", 0],
                "frame_rate": 8,
                "loop_count": 0,
                "filename_prefix": "VideoCreator_Anim",
                "format": "video/h264-mp4",
                "pingpong": False,
                "save_output": True,
            },
        },
    }


def _build_default_sd_workflow(prompt_text: str, width: int, height: int, ckpt_name: str, visual_style: str = "2d_animation") -> dict:
    if "xl" in ckpt_name.lower():
        w, h = (1024, 576) if width > height else (576, 1024)
    else:
        w, h = (768, 432) if width > height else (432, 768)
    pos_txt, neg_txt = _style_prompts(visual_style, prompt_text)

    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": random.randint(1, 2**31 - 1),
                "steps": 12 if "turbo" in ckpt_name.lower() else 28,
                "cfg": 2.0 if "turbo" in ckpt_name.lower() else 7.5,
                "sampler_name": "dpmpp_2m" if "turbo" not in ckpt_name.lower() else "euler",
                "scheduler": "karras" if "turbo" not in ckpt_name.lower() else "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": pos_txt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_txt, "clip": ["4", 1]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "VideoCreator", "images": ["8", 0]}},
    }


def generate_video_for_scene(
    visual_prompt: str,
    width: int,
    height: int,
    output_base_path: str,
    timeout_seconds: int = 360,
    prefer_image_only: bool = False,
    visual_style: str = "2d_animation",
) -> str:
    """
    Submit a prompt to local ComfyUI (/prompt), poll /history/{prompt_id},
    and download the generated MP4 video (AnimateDiff) or image.
    """
    if not is_comfyui_available():
        raise ConnectionError(
            f"Local ComfyUI server is not reachable at {config.COMFYUI_URL}. "
            "Start C:\\ComfyUI first or switch Visual Engine Mode."
        )

    if WORKFLOW_TEMPLATE and PROMPT_NODE_ID in WORKFLOW_TEMPLATE:
        workflow = copy.deepcopy(WORKFLOW_TEMPLATE)
        workflow[PROMPT_NODE_ID]["inputs"]["text"] = visual_prompt
    else:
        ckpts = _get_available_checkpoints()
        if not ckpts:
            raise FileNotFoundError(
                "ComfyUI is running at http://127.0.0.1:8188, but no model checkpoint was found in "
                "C:\\ComfyUI\\models\\checkpoints\\."
            )
        ad_models = _get_animatediff_models() if not prefer_image_only else []
        if not prefer_image_only and ad_models and _has_vhs_video_combine():
            workflow = _build_animatediff_video_workflow(visual_prompt, width, height, ckpts[0], ad_models[0], visual_style=visual_style)
        else:
            workflow = _build_default_sd_workflow(visual_prompt, width, height, ckpts[0], visual_style=visual_style)

    client_id = str(uuid.uuid4())
    payload = {"prompt": workflow, "client_id": client_id}

    resp = requests.post(f"{config.COMFYUI_URL}/prompt", json=payload, timeout=15)
    resp.raise_for_status()
    prompt_id = resp.json()["prompt_id"]

    start_time = time.time()
    while time.time() - start_time < timeout_seconds:
        hist_resp = requests.get(f"{config.COMFYUI_URL}/history/{prompt_id}", timeout=10)
        if hist_resp.status_code == 200:
            hist_data = hist_resp.json()
            if prompt_id in hist_data:
                outputs = hist_data[prompt_id].get("outputs", {})
                for _node_id, node_out in outputs.items():
                    media_list = node_out.get("gifs") or node_out.get("videos") or node_out.get("images") or []
                    if media_list:
                        media = media_list[0]
                        filename = media["filename"]
                        subfolder = media.get("subfolder", "")
                        media_type = media.get("type", "output")
                        view_url = (
                            f"{config.COMFYUI_URL}/view"
                            f"?filename={filename}&subfolder={subfolder}&type={media_type}"
                        )
                        dl = requests.get(view_url, timeout=60)
                        dl.raise_for_status()
                        ext = os.path.splitext(filename)[1].lower() or ".png"
                        final_path = os.path.splitext(output_base_path)[0] + ext
                        os.makedirs(os.path.dirname(final_path), exist_ok=True)
                        with open(final_path, "wb") as f:
                            f.write(dl.content)
                        return final_path
        time.sleep(2)

    raise TimeoutError(f"ComfyUI did not finish rendering prompt {prompt_id} within {timeout_seconds}s.")
