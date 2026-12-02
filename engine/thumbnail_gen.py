import base64
import datetime
import json
import os
import random
import subprocess
import urllib.parse
from typing import Dict, List, Tuple
import requests
from openai import OpenAI
from PIL import Image, ImageOps
import config
from engine.script_gen import _discover_gemini_models, _extract_json_payload
from engine.visual_gen import _fetch_openverse_image, _fetch_wikimedia_image, _fetch_script_matched_image
from engine import comfyui_client

_EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def _get_edge_exe() -> str:
    for p in _EDGE_CANDIDATES:
        if os.path.exists(p):
            return p
    return ""


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in (text or ""))


def _plan_thumbnail_content(
    scenes: List[dict],
    language: str,
    script_model: str,
    script_api_key: str,
    custom_title: str = "",
) -> Tuple[str, str, List[str], str, str]:
    """
    Use Gemini / Ollama to craft:
    1. A punchy 3-6 word Hindi Devanagari (or English) YouTube thumbnail title
    2. A short 2-3 word badge label
    3. 3 progressive English keyword queries for accurate image search
    4. A vivid English visual prompt directly matching the topic/custom_title
    5. A hex accent color matching the story mood
    """
    sample_narration = " ".join((s.get("script_text") or "") for s in scenes[:2])[:450].strip()
    user_focus = (custom_title or "").strip()
    combined_context = f"User Title/Topic: {user_focus}. Story Context: {sample_narration}".strip() if user_focus else sample_narration
    fallback_prompt = (scenes[0].get("visual_prompt") if scenes else "") or (user_focus or "dramatic cinematic storytelling")
    fallback_title = "एक अनकही कहानी" if str(language).lower() == "hindi" else "The Untold Story"
    fallback_badge = "STORYTELLING"
    fallback_queries = ["indian temple sunset", "golden forest light", "dramatic night sky"]
    fallback_accent = "#f97316"

    prompt = (
        f"Based on this {language} YouTube video input: '{combined_context}', return valid JSON ONLY:\n"
        "{\n"
        + (
            '  "title": "MUST be a HUGE, shocking, clickbait 3 to 5 word hook in pure Hindi Devanagari script (e.g. 7वां दरवाजा खुला तो प्रलय?, तंत्र का सबसे बड़ा सच!). If input is Roman Hinglish, convert to Hindi Devanagari!",\n'
            if str(language).lower() == "hindi"
            else f'  "title": "shocking clickbait 3 to 5 word YouTube thumbnail hook in {language}",\n'
        ) +
        '  "badge": "2 word uppercase category badge in English e.g. MYSTIC SECRETS or DIVINE STORY",\n'
        '  "search_queries": ["2-3 word specific English photo query", "2-3 word broader query", "2-word mood query"],\n'
        '  "visual_prompt": "vivid 20-25 word English image prompt keeping EXACT named characters/celebrities/deities from user input (e.g. Amitabh Bachchan, Lord Krishna and Sudama) with CONCRETE iconic props, bright front-facing cinematic lighting, clear faces (NEVER dark silhouette, NEVER replace named people with generic hero), NO text",\n'
        '  "accent_color": "#hexcolor matching mood e.g. #f59e0b"\n'
        "}"
    )

    attempts = []
    key = (script_api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    if key:
        gem_client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key)
        for m in _discover_gemini_models(key)[:6]:
            attempts.append((gem_client, m, True))
    ollama_client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ollama_client, config.OLLAMA_PRIMARY_MODEL, True))
    attempts.append((ollama_client, config.OLLAMA_FALLBACK_MODEL, False))

    for client, model_name, use_json_mode in attempts:
        try:
            kwargs = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.5,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            title = str(data.get("title") or "").strip() or fallback_title
            badge = str(data.get("badge") or "").strip() or fallback_badge
            queries = data.get("search_queries") or fallback_queries
            if not isinstance(queries, list) or not queries:
                queries = fallback_queries
            vp = str(data.get("visual_prompt") or "").strip() or fallback_prompt
            accent = str(data.get("accent_color") or "").strip()
            if not accent.startswith("#") or len(accent) not in (4, 7):
                accent = fallback_accent
            return title, badge, [str(q) for q in queries[:3]], vp, accent
        except Exception:
            continue

    return fallback_title, fallback_badge, fallback_queries, fallback_prompt, fallback_accent


def _try_gemini_image_generation(prompt: str, aspect_ratio: str, api_key: str, out_path: str) -> Tuple[bool, str]:
    """Attempt native Gemini image generation across all available Gemini image models."""
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    if not key:
        return False, "No Gemini API key"

    image_models = [
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-image",
        "gemini-2.5-flash-image",
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image",
        "gemini-3.1-flash-lite-image",
    ]
    last_reason = ""
    for model in image_models:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": aspect_ratio},
                },
            }
            resp = requests.post(url, params={"key": key}, json=payload, timeout=45)
            if resp.status_code == 200:
                candidates = resp.json().get("candidates", [])
                for cand in candidates:
                    for part in cand.get("content", {}).get("parts", []):
                        inline = part.get("inlineData") or part.get("inline_data")
                        if inline and inline.get("data"):
                            img_bytes = base64.b64decode(inline["data"])
                            with open(out_path, "wb") as f:
                                f.write(img_bytes)
                            if os.path.exists(out_path) and os.path.getsize(out_path) > 5000:
                                return True, f"Gemini Native Image ({model})"
            elif resp.status_code == 429:
                last_reason = "Gemini Image API returned 429 (Free tier quota=0; enable billing in Google AI Studio for direct Gemini image generation)"
            else:
                last_reason = f"Gemini Image API ({resp.status_code})"
        except Exception as exc:
            last_reason = str(exc)
            continue
    return False, last_reason


_THUMB_LEARNING_PATH = os.path.join(config.BASE_DIR, "thumbnail_learning.json")

THUMBNAIL_STYLES: List[Dict[str, str]] = [
    {
        "name": "fiery_gold_left",
        "title_grad": "linear-gradient(180deg, #fffbe6 0%, #ffd54f 38%, #ff8f00 78%, #d9480f 100%)",
        "glow": "rgba(255, 145, 0, 0.72)",
        "hook_color": "#ffffff",
        "badge_bg": "linear-gradient(135deg, #b91c1c 0%, #7f1d1d 100%)",
        "badge_border": "#fbbf24",
        "border": "#f59e0b",
    },
    {
        "name": "crimson_thunder_split",
        "title_grad": "linear-gradient(180deg, #ffffff 0%, #ffe4e6 42%, #fb7185 80%, #e11d48 100%)",
        "glow": "rgba(244, 63, 94, 0.75)",
        "hook_color": "#fde047",
        "badge_bg": "linear-gradient(135deg, #ea580c 0%, #9a3412 100%)",
        "badge_border": "#fef08a",
        "border": "#f43f5e",
    },
    {
        "name": "cyan_mystery_hud",
        "title_grad": "linear-gradient(180deg, #ecfeff 0%, #67e8f9 45%, #06b6d4 82%, #0e7490 100%)",
        "glow": "rgba(6, 182, 212, 0.75)",
        "hook_color": "#ffffff",
        "badge_bg": "linear-gradient(135deg, #dc2626 0%, #7f1d1d 100%)",
        "badge_border": "#67e8f9",
        "border": "#22d3ee",
    },
    {
        "name": "royal_saffron_temple",
        "title_grad": "linear-gradient(180deg, #fffbeb 0%, #fde68a 40%, #f97316 80%, #c2410c 100%)",
        "glow": "rgba(249, 115, 22, 0.75)",
        "hook_color": "#fef08a",
        "badge_bg": "linear-gradient(135deg, #7c2d12 0%, #451a03 100%)",
        "badge_border": "#fcd34d",
        "border": "#fb923c",
    },
    {
        "name": "emerald_cosmic_epic",
        "title_grad": "linear-gradient(180deg, #f0fdf4 0%, #86efac 42%, #10b981 82%, #047857 100%)",
        "glow": "rgba(16, 185, 129, 0.72)",
        "hook_color": "#fde047",
        "badge_bg": "linear-gradient(135deg, #991b1b 0%, #450a0a 100%)",
        "badge_border": "#6ee7b7",
        "border": "#10b981",
    },
    {
        "name": "crimson_neon_shock",
        "title_grad": "linear-gradient(180deg, #ffffff 0%, #fda4af 42%, #f43f5e 82%, #be123c 100%)",
        "glow": "rgba(244, 63, 94, 0.78)",
        "hook_color": "#fde047",
        "badge_bg": "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)",
        "badge_border": "#fda4af",
        "border": "#f43f5e",
    },
    {
        "name": "royal_purple_mystic",
        "title_grad": "linear-gradient(180deg, #faf5ff 0%, #d8b4fe 45%, #a855f7 85%, #6b21a8 100%)",
        "glow": "rgba(168, 85, 247, 0.75)",
        "hook_color": "#67e8f9",
        "badge_bg": "linear-gradient(135deg, #b45309 0%, #78350f 100%)",
        "badge_border": "#e9d5ff",
        "border": "#a855f7",
    },
    {
        "name": "cyber_teal_gold",
        "title_grad": "linear-gradient(180deg, #fefce8 0%, #fde047 45%, #eab308 85%, #a16207 100%)",
        "glow": "rgba(20, 184, 166, 0.78)",
        "hook_color": "#5eead4",
        "badge_bg": "linear-gradient(135deg, #0f766e 0%, #134e4a 100%)",
        "badge_border": "#fde047",
        "border": "#14b8a6",
    },
]


def _pick_next_thumbnail_style() -> Dict[str, str]:
    """Read thumbnail_learning.json and pick a fresh style avoiding the last 3 used styles."""
    recent_names: List[str] = []
    if os.path.exists(_THUMB_LEARNING_PATH):
        try:
            items = json.loads(open(_THUMB_LEARNING_PATH, "r", encoding="utf-8").read())
            if isinstance(items, list) and items:
                recent_names = [str(x.get("style_name") or "") for x in items[-3:] if isinstance(x, dict)]
        except Exception:
            pass
    pool = [s for s in THUMBNAIL_STYLES if s["name"] not in recent_names]
    if not pool and recent_names:
        pool = [s for s in THUMBNAIL_STYLES if s["name"] != recent_names[-1]]
    return random.choice(pool or THUMBNAIL_STYLES)


def _record_thumbnail_learning(entry: Dict[str, object]) -> None:
    """Append thumbnail style & layout metadata into thumbnail_learning.json."""
    items = []
    if os.path.exists(_THUMB_LEARNING_PATH):
        try:
            loaded = json.loads(open(_THUMB_LEARNING_PATH, "r", encoding="utf-8").read())
            if isinstance(loaded, list):
                items = loaded[-100:]
        except Exception:
            items = []
    entry["timestamp"] = datetime.datetime.now().isoformat()
    items.append(entry)
    with open(_THUMB_LEARNING_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _split_hook_and_hero(title: str) -> Tuple[str, str]:
    """Split a thumbnail title into (top_hook_line, massive_2line_hero_html)."""
    clean = " ".join((title or "").strip().split())
    if ":" in clean:
        parts = [p.strip() for p in clean.split(":", 1) if p.strip()]
        if len(parts) == 2 and len(parts[0].split()) <= 6:
            hook, hero = parts[0], parts[1]
        else:
            hook, hero = "", clean
    elif "?" in clean:
        idx = clean.find("?")
        left = clean[: idx + 1].strip()
        right = clean[idx + 1 :].strip()
        if right and len(left.split()) <= 6:
            hook, hero = left, right
        else:
            hook, hero = "", clean
    else:
        words = clean.split()
        if len(words) >= 5:
            hook = " ".join(words[:3])
            hero = " ".join(words[3:])
        else:
            hook, hero = "क्या आप जानते हैं?", clean

    # Split hero cleanly onto 2 punchy lines for maximum visual scale
    h_words = hero.split()
    if len(h_words) >= 2:
        mid = max(1, len(h_words) // 2)
        hero_html = " ".join(h_words[:mid]) + "<br/>" + " ".join(h_words[mid:])
    else:
        hero_html = hero
    return hook, hero_html


def _render_thumbnail_with_edge(
    bg_path: str,
    title: str,
    badge: str,
    accent_color: str,
    width: int,
    height: int,
    out_jpg_path: str,
    style_cfg: Dict[str, str] = None,
) -> bool:
    """Render crisp, high-CTR massive 3D Hindi Devanagari & English YouTube thumbnail via Edge headless."""
    edge_exe = _get_edge_exe()
    if not edge_exe:
        return False

    style = style_cfg or _pick_next_thumbnail_style()
    with open(bg_path, "rb") as f:
        bg_b64 = base64.b64encode(f.read()).decode("utf-8")

    is_vertical = height > width
    hook_text, hero_html = _split_hook_and_hero(title)
    hero_lines = [ln.strip() for ln in hero_html.split("<br/>") if ln.strip()] or [title]
    max_hero_chars = max(len(ln) for ln in hero_lines)
    hook_chars = max(1, len(hook_text))

    # Auto-size font so EVERY line (hook + each hero line) stays on ONE clean unbroken line
    avail_w = int(width * (0.90 if is_vertical else 0.60))
    hero_px = min(148 if not is_vertical else 108, max(56, int(avail_w / max(1, max_hero_chars * 0.64))))
    hook_px = min(54 if not is_vertical else 44, max(28, int(avail_w / max(1, hook_chars * 0.56))))
    hero_size = f"{hero_px}px"
    hook_size = f"{hook_px}px"
    hero_lines_html = "".join(
        f"<div class='hero-line'>{ln.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')}</div>"
        for ln in hero_lines
    )

    safe_hook = hook_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe_badge = (badge or "अनसुना रहस्य").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    if is_vertical:
        grad_css = "linear-gradient(to bottom, rgba(0,0,0,0.12) 0%, rgba(0,0,0,0.35) 38%, rgba(5,8,18,0.92) 78%, rgba(5,8,18,0.98) 100%)"
        wrap_css = "left: 30px; right: 30px; bottom: 85px; text-align: center;"
    else:
        grad_css = "linear-gradient(90deg, rgba(4,7,15,0.96) 0%, rgba(4,7,15,0.86) 44%, rgba(4,7,15,0.35) 68%, rgba(4,7,15,0.05) 100%)"
        wrap_css = "left: 48px; top: 50%; transform: translateY(-50%); width: 62%; text-align: left;"

    noto_path = os.path.join(config.BASE_DIR, "assets", "fonts", "NotoSansDevanagari.ttf").replace("\\", "/")
    font_face_css = (
        f"@font-face {{ font-family: 'NotoDeva'; src: url('file:///{noto_path}'); }}\n  "
        if os.path.isfile(noto_path) else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="hi">
<head>
<meta charset="utf-8" />
<style>
  {font_face_css}* {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    font-family: 'NotoDeva', 'Nirmala UI', 'Segoe UI', sans-serif;
    background: #050812;
  }}
  .canvas {{
    position: relative;
    width: {width}px;
    height: {height}px;
    background-image: url('data:image/jpeg;base64,{bg_b64}');
    background-size: cover;
    background-position: {'center top' if is_vertical else 'right center'};
    border: 6px solid {style['border']};
  }}
  .gradient {{
    position: absolute;
    inset: 0;
    background: {grad_css};
  }}
  .title-wrap {{
    position: absolute;
    {wrap_css}
  }}
  .hook {{
    font-size: {hook_size};
    font-weight: 700;
    color: {style['hook_color']};
    letter-spacing: 0;
    margin-bottom: 10px;
    white-space: nowrap;
    text-shadow: 0 5px 14px rgba(0,0,0,1), 0 0 8px rgba(0,0,0,0.9);
  }}
  .title {{
    font-size: {hero_size};
    font-weight: 700;
    letter-spacing: 0;
    line-height: 1.12;
    margin-bottom: 22px;
  }}
  .hero-line {{
    white-space: nowrap;
    letter-spacing: 0;
    background: {style['title_grad']};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    -webkit-text-stroke: 3px rgba(0, 0, 0, 0.85);
    paint-order: stroke fill;
    filter: drop-shadow(0 10px 14px rgba(0, 0, 0, 1)) drop-shadow(0 0 32px {style['glow']});
  }}
  .badge {{
    display: inline-block;
    background: {style['badge_bg']};
    color: #ffffff;
    border: 3px solid {style['badge_border']};
    font-size: 30px;
    font-weight: 900;
    letter-spacing: 1px;
    padding: 10px 28px;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.85), 0 0 18px {style['glow']};
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="gradient"></div>
    <div class="title-wrap">
      <div class="hook">{safe_hook}</div>
      <div class="title">{hero_lines_html}</div>
      <div class="badge">{safe_badge}</div>
    </div>
  </div>
</body>
</html>"""

    html_path = os.path.join(config.TEMP_DIR, "_thumb.html")
    png_path = os.path.join(config.TEMP_DIR, "_thumb_shot.png")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    file_url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        f"--screenshot={png_path}",
        file_url,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if res.returncode == 0 and os.path.exists(png_path) and os.path.getsize(png_path) > 5000:
            im = Image.open(png_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            im.save(out_jpg_path, format="JPEG", quality=94)
            return True
    except Exception:
        pass
    return False


def _fetch_hf_flux_schnell(prompt: str, width: int, height: int, out_path: str) -> bool:
    """Generate a high-resolution watermark-free image using free HuggingFace FLUX Spaces."""
    from gradio_client import Client

    full_prompt = f"{prompt}, cinematic artwork, vibrant colors, dramatic lighting, ultra detailed, no text"
    w = min(1280, max(512, (width // 16) * 16))
    h = min(1280, max(512, (height // 16) * 16))

    spaces = [
        (
            "multimodalart/FLUX.1-merged",
            "/infer",
            dict(
                prompt=full_prompt,
                seed=random.randint(1, 2**31 - 1),
                randomize_seed=True,
                width=min(1024, w),
                height=min(1024, h if w <= 1024 else int(h * 1024 / w)),
                guidance_scale=3.5,
                num_inference_steps=8,
            ),
        ),
        (
            "black-forest-labs/FLUX.1-schnell",
            "/infer",
            dict(
                prompt=full_prompt,
                seed=random.randint(1, 2**31 - 1),
                randomize_seed=True,
                width=w,
                height=h,
                num_inference_steps=4,
            ),
        ),
    ]
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    for space_id, api_name, kwargs in spaces:
        try:
            client = Client(space_id, token=hf_token) if hf_token else Client(space_id)
            res = client.predict(**kwargs, api_name=api_name)
            img_path = res[0] if isinstance(res, (list, tuple)) and res else res
            if isinstance(img_path, str) and os.path.exists(img_path) and os.path.getsize(img_path) > 5000:
                im = Image.open(img_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                im.save(out_path, "JPEG", quality=94)
                if os.path.exists(out_path) and os.path.getsize(out_path) > 5000:
                    return True
        except Exception:
            continue
    return False


def _fetch_pollinations_flux_clean(prompt: str, width: int, height: int, out_path: str) -> bool:
    """Generate a high-resolution Pollinations Flux image and crop out the bottom watermark strip."""
    try:
        req_h = height + 64
        seed = random.randint(1, 999999)
        full_prompt = f"{prompt}, cinematic artwork, vibrant rich colors, dramatic lighting, ultra detailed, no text"
        encoded = urllib.parse.quote(full_prompt)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={width}&height={req_h}&model=flux&seed={seed}&nologo=true"
        )
        resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and len(resp.content) > 8000 and "image" in resp.headers.get("content-type", "").lower():
            raw_tmp = out_path + ".raw.jpg"
            with open(raw_tmp, "wb") as f:
                f.write(resp.content)
            im = Image.open(raw_tmp).convert("RGB")
            if im.height > height:
                im = im.crop((0, 0, im.width, im.height - 64))
            im = im.resize((width, height), Image.Resampling.LANCZOS)
            im.save(out_path, "JPEG", quality=94)
            try:
                os.remove(raw_tmp)
            except Exception:
                pass
            return os.path.exists(out_path) and os.path.getsize(out_path) > 5000
    except Exception:
        pass
    return False


def generate_ai_thumbnail(
    scenes: List[dict],
    thumb_format: str = "16:9 YouTube Thumbnail (1280x720)",
    language: str = "Hindi",
    custom_title: str = "",
    script_model: str = config.SCRIPT_MODELS[0],
    script_api_key: str = "",
    custom_bg_path: str = "",
) -> Tuple[str, str]:
    """
    Generate a format-matched YouTube Thumbnail (1280x720 for 16:9, 720x1280 for 9:16).
    Returns (thumbnail_path, status_note).
    """
    is_shorts = "9:16" in (thumb_format or "")
    width, height = (720, 1280) if is_shorts else (1280, 720)
    aspect_ratio = "9:16" if is_shorts else "16:9"

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.TEMP_DIR, exist_ok=True)

    ai_title, badge, queries, visual_prompt, accent = _plan_thumbnail_content(
        scenes, language, script_model, script_api_key, custom_title=custom_title
    )
    cleaned_custom = (custom_title or "").strip()
    if cleaned_custom:
        if str(language).lower() == "hindi" and not _has_devanagari(cleaned_custom) and _has_devanagari(ai_title):
            final_title = ai_title
        else:
            final_title = cleaned_custom
    else:
        final_title = ai_title

    raw_bg = os.path.join(config.TEMP_DIR, "_thumb_bg.jpg")
    if custom_bg_path and os.path.exists(custom_bg_path):
        im = Image.open(custom_bg_path).convert("RGB")
        im = ImageOps.fit(im, (width, height), method=Image.Resampling.LANCZOS)
        im.save(raw_bg, "JPEG", quality=95)
        status_note = "Thumbnail generated from your Uploaded Image + 3D Gold Hindi Title!"
    else:
        gemini_ok, gemini_note = _try_gemini_image_generation(visual_prompt, aspect_ratio, script_api_key, raw_bg)
        if gemini_ok:
            status_note = f"Thumbnail generated with {gemini_note}!"
        elif _fetch_hf_flux_schnell(visual_prompt, width, height, raw_bg):
            status_note = "Thumbnail generated with Gemini AI Prompt + HuggingFace FLUX.1-schnell + 3D Gold Hindi Title!"
        elif _fetch_pollinations_flux_clean(visual_prompt, width, height, raw_bg):
            status_note = "Thumbnail generated with Gemini AI Prompt + Pollinations Flux AI + 3D Gold Hindi Title!"
        else:
            # Fallback to Local ComfyUI RTX 2070 Super GPU or stock if Pollinations is unreachable
            comfy_used = False
            try:
                if comfyui_client.is_comfyui_available():
                    comfy_base = os.path.join(config.TEMP_DIR, "_thumb_comfy")
                    comfy_img = comfyui_client.generate_video_for_scene(
                        visual_prompt, width, height, comfy_base, prefer_image_only=True
                    )
                    if os.path.exists(comfy_img):
                        Image.open(comfy_img).convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(raw_bg, "JPEG", quality=94)
                        comfy_used = True
            except Exception:
                comfy_used = False

            if comfy_used:
                status_note = f"Thumbnail generated with Gemini AI Prompt + Local RTX 2070 Super ComfyUI AI Art ({gemini_note})"
            else:
                ai_ok = _fetch_script_matched_image(visual_prompt, width, height, 0, raw_bg)
                if not ai_ok:
                    for q in queries:
                        if _fetch_openverse_image(q, width, height, 0, raw_bg) or _fetch_wikimedia_image(q, width, height, 0, raw_bg):
                            break
                status_note = f"Thumbnail generated with Gemini AI Prompt + AI Artwork ({gemini_note})."

    suffix = "9x16" if is_shorts else "16x9"
    out_path = os.path.join(config.OUTPUT_DIR, f"thumbnail_{suffix}.jpg")
    chosen_style = _pick_next_thumbnail_style()

    if not _render_thumbnail_with_edge(raw_bg, final_title, badge, accent, width, height, out_path, style_cfg=chosen_style):
        im = Image.open(raw_bg).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        im.save(out_path, format="JPEG", quality=94)

    _record_thumbnail_learning({
        "style_name": chosen_style["name"],
        "format": thumb_format,
        "title": final_title,
        "badge": badge,
        "out_path": out_path,
    })

    return out_path, f"{status_note} [Style: {chosen_style['name']}]"
