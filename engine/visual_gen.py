import io
import math
import os
import random
import re
import subprocess
import urllib.parse
from typing import List, Optional, Set
import requests
from PIL import Image, ImageDraw, ImageFont
import config
from engine import comfyui_client
from engine.audio_mastering import _get_ffmpeg_executable

_HTTP_HEADERS = {"User-Agent": "LocalAIVideoStudio/1.0"}


def _extract_search_keywords(prompt: str, max_words: int = 5) -> str:
    """Extract clean, high-signal English keywords from a visual prompt for image/video search."""
    stop_words = {
        "a", "an", "the", "in", "on", "at", "of", "with", "and", "or", "for", "to", "from",
        "is", "are", "was", "were", "cinematic", "scene", "shot", "angle", "lighting",
        "widescreen", "vertical", "portrait", "framing", "high", "detail", "detailed",
        "camera", "soft", "dramatic", "atmosphere", "atmospheric", "16", "9", "ultra",
        # Block generic/seasonal/commercial terms that lead to irrelevant stock videos
        "sale", "discount", "offer", "black", "friday", "shopping", "deal", "promo",
        "promotion", "advertisement", "banner", "poster", "minimal", "background",
    }
    words = re.findall(r"[a-zA-Z]{3,}", (prompt or "").lower())
    keywords = [w for w in words if w not in stop_words]
    if not keywords:
        return "nature landscape"
    return " ".join(keywords[:max_words])


def _fit_image_to_resolution(img: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop and resize an image cleanly to exact target (width, height)."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    target_ratio = width / float(height)
    src_ratio = src_w / float(src_h)

    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))

    return img.resize((width, height), Image.Resampling.LANCZOS)


def _create_fallback_image(width: int, height: int, scene_index: int) -> Image.Image:
    """Generate a rich cinematic gradient + bokeh fallback image if completely offline."""
    img = Image.new("RGB", (width, height), (24, 32, 54))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / float(max(1, height - 1))
        r = int(24 + 55 * ratio)
        g = int(32 + 35 * ratio)
        b = int(54 + 65 * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    rng = random.Random(scene_index + 101)
    for _ in range(12):
        cx = rng.randint(0, width)
        cy = rng.randint(0, height)
        rad = rng.randint(40, 160)
        color = (rng.randint(80, 180), rng.randint(70, 150), rng.randint(120, 220))
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=color, width=2)
    return img


def _download_image_to_path(url: str, width: int, height: int, out_path: str, timeout: int = 18) -> bool:
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
        ctype = resp.headers.get("content-type", "").lower()
        if resp.status_code == 200 and "image" in ctype and len(resp.content) > 5000:
            img = Image.open(io.BytesIO(resp.content))
            fitted = _fit_image_to_resolution(img, width, height)
            fitted.save(out_path, format="JPEG", quality=92)
            return True
    except Exception:
        pass
    return False


def _fetch_openverse_image(
    query: str, width: int, height: int, scene_index: int, out_path: str, used_urls: Optional[Set[str]] = None
) -> bool:
    try:
        resp = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": 10},
            headers=_HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                for offset in range(len(results)):
                    pick = results[(scene_index + offset) % len(results)]
                    img_url = pick.get("url")
                    if not img_url or (used_urls is not None and img_url in used_urls):
                        continue
                    if _download_image_to_path(img_url, width, height, out_path):
                        if used_urls is not None:
                            used_urls.add(img_url)
                        return True
    except Exception:
        pass
    return False


def _fetch_wikimedia_image(
    query: str, width: int, height: int, scene_index: int, out_path: str, used_urls: Optional[Set[str]] = None
) -> bool:
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": 10,
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            pages = list((resp.json().get("query", {}).get("pages", {}) or {}).values())
            bad_terms = ("logo", "flag", "map", "emblem", "crest", "coat_of_arms", "icon", "diagram", "chart", "kit", "jersey", ".svg")
            for offset in range(len(pages)):
                page = pages[(scene_index + offset) % len(pages)]
                title_lower = (page.get("title") or "").lower()
                info = (page.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "").lower()
                img_url = info.get("url", "")
                if not img_url or (used_urls is not None and img_url in used_urls):
                    continue
                if any(b in title_lower or b in img_url.lower() for b in bad_terms):
                    continue
                if "jpeg" in mime or "png" in mime or "webp" in mime:
                    if _download_image_to_path(img_url, width, height, out_path):
                        if used_urls is not None:
                            used_urls.add(img_url)
                        return True
    except Exception:
        pass
    return False


def _fetch_coverr_video(
    query: str, coverr_api_key: str, width: int, height: int, scene_index: int, out_mp4: str, used_urls: Optional[Set[str]] = None
) -> bool:
    """Fetch a copyright-safe HD MP4 stock video from Coverr.co without repeating clips in a video."""
    clean_key = (coverr_api_key or "").strip() or os.environ.get("COVERR_API_KEY", "").strip()
    if not clean_key:
        return False

    want_vertical = height > width
    try:
        resp = requests.get(
            "https://api.coverr.co/videos",
            params={"api_key": clean_key, "query": query, "urls": "true", "page_size": 10},
            headers=_HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            hits = [h for h in resp.json().get("hits", []) if not h.get("is_premium")]
            if not hits:
                return False
            oriented = [h for h in hits if bool(h.get("is_vertical")) == want_vertical]
            pool = oriented or hits
            for offset in range(len(pool)):
                pick = pool[(scene_index + offset) % len(pool)]
                urls = pick.get("urls") or {}
                mp4_url = urls.get("mp4") or urls.get("mp4_preview")
                if not mp4_url or (used_urls is not None and mp4_url in used_urls):
                    continue
                dl = requests.get(mp4_url, headers=_HTTP_HEADERS, timeout=45)
                if dl.status_code == 200 and len(dl.content) > 20000:
                    with open(out_mp4, "wb") as f:
                        f.write(dl.content)
                    if used_urls is not None:
                        used_urls.add(mp4_url)
                    return True
    except Exception:
        pass
    return False


def _fetch_pexels_video(
    query: str, pexels_api_key: str, width: int, height: int, scene_index: int, out_mp4: str, used_urls: Optional[Set[str]] = None
) -> bool:
    clean_key = (pexels_api_key or "").strip() or os.environ.get("PEXELS_API_KEY", "").strip()
    if not clean_key:
        raise ValueError("Pexels API Key is required for Pexels Free HD Stock Videos (get a free key at pexels.com/api).")

    orientation = "portrait" if height > width else "landscape"
    try:
        resp = requests.get(
            "https://api.pexels.com/videos/search",
            params={"query": query, "orientation": orientation, "per_page": 10},
            headers={"Authorization": clean_key, "User-Agent": _HTTP_HEADERS["User-Agent"]},
            timeout=15,
        )
        if resp.status_code == 401:
            raise PermissionError("Invalid Pexels API Key (401).")
        if resp.status_code == 200:
            videos = resp.json().get("videos", [])
            for offset in range(len(videos)):
                vid = videos[(scene_index + offset) % len(videos)]
                files = vid.get("video_files", [])
                mp4_files = [f for f in files if f.get("file_type") == "video/mp4" and f.get("link")]
                mp4_files.sort(key=lambda f: abs((f.get("width") or 0) - width))
                if not mp4_files:
                    continue
                link = mp4_files[0]["link"]
                if used_urls is not None and link in used_urls:
                    continue
                dl = requests.get(link, timeout=45)
                if dl.status_code == 200 and len(dl.content) > 10000:
                    with open(out_mp4, "wb") as f:
                        f.write(dl.content)
                    if used_urls is not None:
                        used_urls.add(link)
                    return True
    except (ValueError, PermissionError):
        raise
    except Exception:
        pass
    return False


_HINDI_PLACE_MAP = {
    "भारत": "India", "हिंदुस्तान": "India", "उत्तराखंड": "Uttarakhand India",
    "केदारनाथ": "Kedarnath Temple Uttarakhand", "बद्रीनाथ": "Badrinath Uttarakhand",
    "तुंगनाथ": "Tungnath Uttarakhand", "रुद्रप्रयाग": "Rudraprayag Uttarakhand",
    "असम": "Assam India", "कामाख्या": "Kamakhya Temple Guwahati", "गुवाहाटी": "Guwahati Assam",
    "पुरी": "Jagannath Temple Puri", "जगन्नाथ": "Jagannath Puri Odisha", "ओडिशा": "Odisha India",
    "केरल": "Kerala India", "पद्मनाभस्वामी": "Padmanabhaswamy Temple Kerala",
    "वाराणसी": "Varanasi India", "काशी": "Varanasi India", "अयोध्या": "Ayodhya India",
    "मथुरा": "Mathura India", "वृंदावन": "Vrindavan India", "द्वारका": "Dwarka Gujarat",
    "कुरुक्षेत्र": "Kurukshetra Haryana", "अमरनाथ": "Amarnath Cave Kashmir", "कश्मीर": "Kashmir India",
    "राजस्थान": "Rajasthan India", "गुजरात": "Gujarat India", "महाराष्ट्र": "Maharashtra India",
    "उत्तर प्रदेश": "Uttar Pradesh India", "मध्य प्रदेश": "Madhya Pradesh India",
    "हिमालय": "Himalayas", "नेपाल": "Nepal", "तिब्बत": "Tibet", "कैलाश": "Mount Kailash",
    "श्रीलंका": "Sri Lanka", "ब्रह्मपुत्र": "Brahmaputra River Assam", "गंगा": "Ganga River India",
}


def _extract_place_query(script_text: str, prompt: str) -> str:
    """Extract real-world place/state/country names from Hindi or English text."""
    combined = f"{prompt or ''} {script_text or ''}"
    for hi_name, en_name in _HINDI_PLACE_MAP.items():
        if hi_name in combined:
            return en_name

    stop_caps = {
        "The", "A", "An", "In", "On", "At", "Of", "And", "With", "From", "Scene", "Narration",
        "Visual", "Cinematic", "Dramatic", "High", "Ultra", "Shot", "Angle", "Camera", "Wide",
        "Lord", "Shani", "Dev", "Saturn", "Planet", "Peepal", "Tree", "Temple", "Mandir",
        "Shiva", "Krishna", "Hanuman", "Vishnu", "Ganesha", "Devi", "Maa", "God", "Goddess",
        "Cosmic", "Space", "Night", "Golden", "Sacred", "Ancient", "Indian", "Hindu", "Vedic",
        "Rahu", "Ketu", "Kundali", "Astrology", "Karma", "Worship", "Puja", "Diya", "River",
    }
    matches = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b", combined)
    filtered = []
    for m in matches:
        words = [w for w in m.split() if w not in stop_caps]
        if words:
            filtered.append(" ".join(words))
    return " ".join(filtered[:3]).strip()


def _fetch_map_pin_image(place_name: str, width: int, height: int, out_path: str) -> bool:
    """Geocode place/state/country via OpenStreetMap Nominatim and draw a pinned map visual."""
    if not place_name or not place_name.strip():
        return False
    try:
        geo = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place_name, "format": "json", "limit": 1},
            headers={"User-Agent": "VideoCreatorStudio/1.0"},
            timeout=12,
        )
        if geo.status_code != 200 or not geo.json():
            return False
        hit = geo.json()[0]
        lat = float(hit["lat"])
        lon = float(hit["lon"])
        ptype = str(hit.get("type") or "").lower()
        zoom = 5 if ptype in ("country", "administrative") else 8 if ptype in ("state", "region") else 11

        # Slippy map tile coordinates
        n = 2.0 ** zoom
        x_float = (lon + 180.0) / 360.0 * n
        lat_rad = math.radians(lat)
        y_float = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
        cx, cy = int(x_float), int(y_float)

        # Stitch 3x3 OSM tiles (768x768) around target
        canvas = Image.new("RGB", (768, 768), (24, 34, 52))
        fetched_any = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                tx = (cx + dx) % int(n)
                ty = max(0, min(int(n) - 1, cy + dy))
                t_url = f"https://tile.openstreetmap.org/{zoom}/{tx}/{ty}.png"
                try:
                    tr = requests.get(t_url, headers={"User-Agent": "VideoCreatorStudio/1.0"}, timeout=10)
                    if tr.status_code == 200:
                        tile_im = Image.open(io.BytesIO(tr.content)).convert("RGB")
                        canvas.paste(tile_im, ((dx + 1) * 256, (dy + 1) * 256))
                        fetched_any = True
                except Exception:
                    pass
        if not fetched_any:
            return False

        # Position exact pin pixel inside 3x3 canvas
        pin_x = int(256 + (x_float - cx) * 256)
        pin_y = int(256 + (y_float - cy) * 256)

        fitted = _fit_image_to_resolution(canvas, width, height)
        # Re-map pin roughly to center of fitted frame
        px, py = width // 2, height // 2
        draw = ImageDraw.Draw(fitted)
        # Outer glow + Red Map Pin
        draw.ellipse((px - 28, py - 28, px + 28, py + 28), outline=(239, 68, 68), width=4)
        draw.polygon([(px, py), (px - 18, py - 38), (px + 18, py - 38)], fill=(220, 38, 38))
        draw.ellipse((px - 20, py - 58, px + 20, py - 18), fill=(239, 68, 68), outline=(255, 255, 255), width=3)
        draw.ellipse((px - 7, py - 45, px + 7, py - 31), fill=(255, 255, 255))

        # Location Banner at bottom
        banner_h = 56
        draw.rectangle((0, height - banner_h, width, height), fill=(10, 15, 30))
        label = f"LOCATION: {place_name.upper()[:42]}"
        try:
            font = ImageFont.truetype("arialbd.ttf", 26)
        except Exception:
            font = ImageFont.load_default()
        draw.text((24, height - banner_h + 14), label, fill=(0, 245, 212), font=font)

        fitted.save(out_path, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def _fetch_freevideobacks_motion(
    query: str, width: int, height: int, scene_index: int, out_mp4: str, used_urls: Optional[Set[str]] = None
) -> bool:
    """Fallback: fetch an unused no-copyright motion graphics clip from @Freevideobacks via yt-dlp."""
    cache_dir = os.path.join(config.BASE_DIR, "assets", "motion_graphics")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        list_cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--dump-single-json",
            "--playlist-end",
            "20",
            "https://www.youtube.com/@Freevideobacks/videos",
        ]
        res = subprocess.run(list_cmd, capture_output=True, text=True, timeout=25)
        if res.returncode != 0 or not res.stdout.strip():
            return False
        import json as _json
        entries = _json.loads(res.stdout).get("entries") or []
        if not entries:
            return False

        q_words = set((query or "").lower().split())
        # Prefer entries matching query words, otherwise rotate unused entries
        scored = sorted(
            entries,
            key=lambda e: sum(1 for w in q_words if w in (e.get("title") or "").lower()),
            reverse=True,
        )
        chosen_id = None
        for offset in range(len(scored)):
            ent = scored[(scene_index + offset) % len(scored)]
            vid_id = ent.get("id")
            if not vid_id:
                continue
            vid_key = f"yt:{vid_id}"
            if used_urls is not None and vid_key in used_urls:
                continue
            chosen_id = vid_id
            break
        if not chosen_id:
            return False

        cached_mp4 = os.path.join(cache_dir, f"{chosen_id}.mp4")
        if not os.path.exists(cached_mp4) or os.path.getsize(cached_mp4) < 50000:
            dl_cmd = [
                "yt-dlp",
                "-f",
                "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/best[ext=mp4]",
                "--no-playlist",
                "-o",
                cached_mp4,
                f"https://www.youtube.com/watch?v={chosen_id}",
            ]
            dl_res = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=90)
            if dl_res.returncode != 0 or not os.path.exists(cached_mp4):
                return False

        # Fit & trim 18s cleanly to target resolution without audio
        ffmpeg_exe = _get_ffmpeg_executable()
        vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps=24"
        fit_res = subprocess.run(
            [ffmpeg_exe, "-y", "-ss", "0", "-t", "18", "-i", cached_mp4, "-an", "-vf", vf, "-c:v", "libx264", "-preset", "fast", out_mp4],
            capture_output=True,
            timeout=60,
        )
        if fit_res.returncode == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 20000:
            if used_urls is not None:
                used_urls.add(f"yt:{chosen_id}")
            return True
    except Exception:
        pass
    return False


_DEITY_VISUAL_MAP = (
    (("शिव", "महादेव", "भोलेनाथ", "शंकर", "shiva", "mahadev"), "Lord Shiva (Mahadev) with trishul, crescent moon and glowing divine aura"),
    (("राम", "श्रीराम", "ram", "shri ram"), "Lord Shri Ram with bow, golden crown and radiant divine aura"),
    (("कृष्ण", "श्रीकृष्ण", "कान्हा", "krishna", "kanha"), "Lord Shri Krishna with peacock feather, flute and glowing divine aura"),
    (("विष्णु", "नारायण", "vishnu", "narayan"), "Lord Vishnu with Sudarshan Chakra, shankh and golden divine aura"),
    (("हनुमान", "बजरंगबली", "hanuman", "bajrangbali"), "Lord Hanuman with golden gada and radiant divine aura"),
    (("शनि", "शनिदेव", "shani", "shanidev"), "Lord Shani Dev seated majestically with cosmic Saturn aura"),
    (("गणेश", "गणपति", "ganesh", "ganpati", "ganesha"), "Lord Ganesha with glowing divine aura"),
    (("दुर्गा", "काली", "माता", "लक्ष्मी", "सरस्वती", "durga", "kali", "lakshmi", "saraswati"), "Hindu Goddess Devi Maa with radiant golden divine aura"),
    (("ब्रह्मा", "brahma"), "Lord Brahma with lotus and glowing divine aura"),
)


def _enrich_deity_visual_prompt(prompt: str, script_text: str) -> str:
    """When a deity name is spoken in script_text, ensure that exact Bhagwan is clearly shown in the scene."""
    combined = f"{script_text or ''} {prompt or ''}".lower()
    matched = [desc for keys, desc in _DEITY_VISUAL_MAP if any(k in combined for k in keys)]
    if matched:
        return f"divine radiant portrayal of {matched[0]} clearly visible in center frame, {prompt}"
    return prompt


def _fetch_script_matched_image(
    prompt: str,
    width: int,
    height: int,
    scene_index: int,
    out_path: str,
    script_text: str = "",
    used_urls: Optional[Set[str]] = None,
    visual_style: str = "2d_animation",
) -> str:
    prompt = _enrich_deity_visual_prompt(prompt, script_text)
    keywords = _extract_search_keywords(prompt, max_words=4)
    place_query = _extract_place_query(script_text, prompt)
    encoded_prompt = urllib.parse.quote(prompt, safe="")
    seed = random.randint(1, 999999)

    combined_lower = f"{prompt} {script_text}".lower()
    is_sports_or_action = any(
        w in combined_lower
        for w in ("football", "soccer", "cricket", "stadium", "player", "match", "goal", "league", "standings", "fight", "action", "vs ")
    )
    is_myth_or_astro = any(
        w in combined_lower
        for w in (
            "तंत्र", "मंत्र", "ज्योतिष", "शनि", "राहु", "केतु", "वास्तु", "महाभारत", "रामायण", "शिव", "कृष्ण",
            "पीपल", "पूजा", "मंदिर", "ग्रह", "कुंडली", "देव", "भगवान",
            "tantra", "mantra", "astrology", "zodiac", "shiva", "krishna", "mahabharat", "ramayan",
            "deity", "celestial", "cosmic", "shani", "saturn", "planet", "peepal", "banyan", "worship", "puja", "temple",
        )
    )

    is_anim_mode = visual_style in ("2d_animation", "3d_animation")

    # 1. For real geographical places/states/countries ONLY in cinematic_doc mode (NEVER in 2D/3D animation or myth/astro)
    if place_query and not is_sports_or_action and not is_myth_or_astro and not is_anim_mode:
        if _fetch_wikimedia_image(place_query, width, height, scene_index, out_path, used_urls=used_urls):
            return out_path
        if _fetch_openverse_image(place_query, width, height, scene_index, out_path, used_urls=used_urls):
            return out_path
        # Only draw OpenStreetMap pin if place_query was explicitly matched from _HINDI_PLACE_MAP
        if place_query in _HINDI_PLACE_MAP.values():
            map_key = f"map:{place_query.lower()}"
            if (used_urls is None or map_key not in used_urls) and _fetch_map_pin_image(place_query, width, height, out_path):
                if used_urls is not None:
                    used_urls.add(map_key)
                return out_path

    # 2. For sports/action in documentary mode, try real Openverse action photos first
    if is_sports_or_action and not is_anim_mode:
        sport_q = "football soccer stadium players match" if any(w in combined_lower for w in ("football", "soccer", "league", "goal", "munich", "lazio", "torino", "fc")) else keywords
        if _fetch_openverse_image(sport_q, width, height, scene_index, out_path, used_urls=used_urls):
            return out_path

    if visual_style == "3d_animation":
        art_prompt = f"3D Pixar Unreal Engine stylized animated storytelling, volumetric lighting, {prompt}"
    elif visual_style == "2d_animation":
        art_prompt = prompt if "2d" in (prompt or "").lower() else f"2D cel-shaded animated illustration art style, rich vibrant storytelling artwork, {prompt}"
    else:
        art_prompt = f"cinematic dramatic storytelling artwork, rich lighting, {prompt}"

    # 3. Local ComfyUI AnimateDiff GPU video/art (always topic-matched, real moving animation!)
    try:
        if comfyui_client.is_comfyui_available():
            base_out = os.path.splitext(out_path)[0] + "_comfy"
            c_media = comfyui_client.generate_video_for_scene(
                prompt, width, height, base_out, prefer_image_only=False, visual_style=visual_style
            )
            if c_media and os.path.exists(c_media):
                if c_media.lower().endswith(".mp4"):
                    return c_media
                fitted = _fit_image_to_resolution(Image.open(c_media), width, height)
                fitted.save(out_path, format="JPEG", quality=92)
                return out_path
    except Exception:
        pass

    # 4. Custom topic-matched 2D Animated Art via Pollinations Flux (no random stock/Picsum!)
    encoded_prompt = urllib.parse.quote(art_prompt, safe="")
    req_h = height + 64
    pollinations_url = (
        f"{config.POLLINATIONS_IMAGE_URL.format(prompt=encoded_prompt)}"
        f"?width={width}&height={req_h}&model=flux&seed={seed}&nologo=true"
    )
    try:
        resp = requests.get(pollinations_url, headers=_HTTP_HEADERS, timeout=25, allow_redirects=True)
        ctype = resp.headers.get("content-type", "").lower()
        if resp.status_code == 200 and "image" in ctype and len(resp.content) > 5000:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            if img.height > height:
                img = img.crop((0, 0, img.width, img.height - 64))
            fitted = _fit_image_to_resolution(img, width, height)
            fitted.save(out_path, format="JPEG", quality=92)
            return out_path
    except Exception:
        pass

    if _fetch_openverse_image(keywords, width, height, scene_index, out_path, used_urls=used_urls):
        return out_path
    if _fetch_wikimedia_image(keywords, width, height, scene_index, out_path, used_urls=used_urls):
        return out_path

    fallback = _create_fallback_image(width, height, scene_index)
    fallback.save(out_path, format="JPEG", quality=90)
    return out_path


_STYLE_HISTORY_PATH = os.path.join(config.BASE_DIR, "engine", "visual_style_history.json")
VISUAL_STYLES = ("2d_animation", "3d_animation", "cinematic_doc")


def select_visual_style_for_script(scenes: List[dict]) -> str:
    """Pick 2d_animation, 3d_animation, or cinematic_doc based on script content + non-repeating rotation."""
    import json
    last_style = ""
    history = []
    if os.path.isfile(_STYLE_HISTORY_PATH):
        try:
            loaded = json.loads(open(_STYLE_HISTORY_PATH, "r", encoding="utf-8").read())
            if isinstance(loaded, list) and loaded:
                history = loaded[-30:]
                last_style = str(history[-1].get("visual_style") or "")
        except Exception:
            pass

    full_txt = " ".join(
        f"{s.get('script_text', '')} {s.get('visual_prompt', '')}" for s in (scenes or [])
    ).lower()

    if any(w in full_txt for w in ("महाभारत", "रामायण", "कृष्ण", "राम", "हनुमान", "कथा", "कहानी", "mahabharat", "ramayan", "story", "myth")):
        preferred = ["2d_animation", "3d_animation", "cinematic_doc"]
    elif any(w in full_txt for w in ("शनि", "ग्रह", "अंतरिक्ष", "ब्रह्मांड", "राहु", "planet", "saturn", "space", "cosmic", "galaxy")):
        preferred = ["3d_animation", "2d_animation", "cinematic_doc"]
    else:
        preferred = ["cinematic_doc", "2d_animation", "3d_animation"]

    chosen = next((st for st in preferred if st != last_style), preferred[0])
    try:
        history.append({"visual_style": chosen})
        with open(_STYLE_HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    print(f"  [Visual Style] Selected '{chosen}' (previous='{last_style or 'none'}')")
    return chosen


def generate_visuals(
    scenes: List[dict],
    video_format: str,
    visual_engine: str,
    temp_dir: str,
    pexels_api_key: str = "",
) -> List[str]:
    """
    Generate or fetch unique, script-matched visual assets for each scene:
    - Automatically rotates between 2d_animation, 3d_animation, and cinematic_doc matched to script
    - Never reuses the same clip/image URL in the same video
    """
    os.makedirs(temp_dir, exist_ok=True)
    width, height = config.RESOLUTIONS[video_format]
    visual_paths: List[str] = []
    used_urls: Set[str] = set()
    chosen_style = select_visual_style_for_script(scenes)

    use_comfy = "ComfyUI" in (visual_engine or "")
    use_pexels = "Pexels" in (visual_engine or "")

    coverr_key = os.environ.get("COVERR_API_KEY", "").strip()

    for idx, scene in enumerate(scenes):
        prompt = scene["visual_prompt"]
        script_txt = scene.get("script_text") or scene.get("hindi_text") or ""
        place_q = _extract_place_query(script_txt, prompt)
        keywords = place_q if place_q else _extract_search_keywords(prompt, max_words=3)
        _BLOCKED_TERMS = {
            "sale", "discount", "black friday", "shopping", "deal", "promo", "banner",
            "minimal", "advertisement", "christmas sale", "cyber monday",
        }
        if any(t in keywords.lower() for t in _BLOCKED_TERMS):
            keywords = _extract_search_keywords(prompt, max_words=3)

        if use_comfy:
            base_out = os.path.join(temp_dir, f"scene_{idx + 1}")
            actual_path = comfyui_client.generate_video_for_scene(prompt, width, height, base_out, visual_style=chosen_style)
            visual_paths.append(actual_path)
        elif use_pexels:
            out_mp4 = os.path.join(temp_dir, f"scene_{idx + 1}.mp4")
            if _fetch_pexels_video(keywords, pexels_api_key, width, height, idx, out_mp4, used_urls=used_urls):
                visual_paths.append(out_mp4)
            elif place_q:
                out_jpg = os.path.join(temp_dir, f"scene_{idx + 1}.jpg")
                actual_media = _fetch_script_matched_image(prompt, width, height, idx, out_jpg, script_text=script_txt, used_urls=used_urls, visual_style=chosen_style)
                visual_paths.append(actual_media)
            elif _fetch_freevideobacks_motion(keywords, width, height, idx, out_mp4, used_urls=used_urls):
                visual_paths.append(out_mp4)
            else:
                out_jpg = os.path.join(temp_dir, f"scene_{idx + 1}.jpg")
                actual_media = _fetch_script_matched_image(prompt, width, height, idx, out_jpg, script_text=script_txt, used_urls=used_urls, visual_style=chosen_style)
                visual_paths.append(actual_media)
        else:
            combined_low = f"{prompt} {script_txt}".lower()
            is_myth_story = any(
                w in combined_low
                for w in (
                    "रामायण", "महाभारत", "हनुमान", "रावण", "परशुराम", "सीता", "श्रीराम", "शिव", "कृष्ण",
                    "ramayan", "mahabharat", "hanuman", "ravan", "krishna", "shiva", "mytholog", "puran", "vedic",
                )
            )
            if is_myth_story:
                out_path = os.path.join(temp_dir, f"scene_{idx + 1}.jpg")
                actual_media = _fetch_script_matched_image(prompt, width, height, idx, out_path, script_text=script_txt, used_urls=used_urls, visual_style=chosen_style)
                visual_paths.append(actual_media)
                continue

            out_mp4 = os.path.join(temp_dir, f"scene_{idx + 1}.mp4")
            if chosen_style == "cinematic_doc" and coverr_key and _fetch_coverr_video(keywords, coverr_key, width, height, idx, out_mp4, used_urls=used_urls):
                visual_paths.append(out_mp4)
                continue
            out_path = os.path.join(temp_dir, f"scene_{idx + 1}.jpg")
            actual_media = _fetch_script_matched_image(prompt, width, height, idx, out_path, script_text=script_txt, used_urls=used_urls, visual_style=chosen_style)
            visual_paths.append(actual_media)

    return visual_paths
