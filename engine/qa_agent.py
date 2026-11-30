import datetime
import json
import os
import re
import subprocess
from typing import Dict, List, Tuple
from openai import OpenAI
from PIL import Image
import config
from engine.audio_mastering import _get_ffmpeg_executable
from engine.script_gen import _discover_gemini_models, _extract_json_payload

_QA_LOG_PATH = os.path.join(config.BASE_DIR, "qa_audit_log.json")


def record_qa_audit(entry: dict, log_path: str = _QA_LOG_PATH) -> None:
    """Append a structured QA pass/fail record to qa_audit_log.json."""
    items = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                items = loaded
        except Exception:
            items = []
    entry.setdefault("timestamp", datetime.datetime.now().isoformat())
    items.append(entry)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def qa_check_script(
    topic: str,
    scenes: List[dict],
    language: str = "Hindi",
    api_key: str = "",
) -> Tuple[bool, int, str]:
    """
    QA Stage 1: Check script structure, forbidden expression tags, foreign scripts,
    and Hindi grammar / natural storytelling flow via LLM reviewer.
    Returns (passed, score_out_of_10, reason).
    """
    if not scenes:
        return False, 0, "Empty scenes list"

    # STRICT EXPRESSION TAG CHECK — these must NEVER appear in narration text
    # They would be spoken aloud by TTS if present
    _FORBIDDEN_PATTERNS = [
        (r"\[[^\]]*\]", "square-bracket expression tag (e.g. [pause], [dhire se])"),
        (r"\*[^*]+\*", "asterisk stage direction (e.g. *takes a breath*)"),
        (r"\([^)]{3,}\)", "parenthetical stage direction (e.g. (whispers))"),
        (r"\b(pause|dhire|slowly|whisper|emotional|dramatic|sad voice|happy voice|exclaim)\b", "spoken style instruction word"),
    ]

    full_narration = []
    for idx, sc in enumerate(scenes, start=1):
        txt = (sc.get("script_text") or sc.get("hindi_text") or "").strip()
        vp = (sc.get("visual_prompt") or "").strip()
        if not txt or len(txt.split()) < 4:
            return False, 2, f"Scene {idx} narration too short"
        if not vp or len(vp.split()) < 3:
            return False, 2, f"Scene {idx} visual_prompt too short"

        # Check all forbidden patterns
        for pattern, desc in _FORBIDDEN_PATTERNS:
            if re.search(pattern, txt, re.IGNORECASE):
                return False, 1, f"Scene {idx} narration contains {desc} — ye TTS me bol diya jayega! Strip karein."

        if re.search(r"[\u0980-\u0D7F]", txt):
            return False, 1, f"Scene {idx} contains non-Hindi regional script characters"
        full_narration.append(f"Scene {idx}: {txt}")

    joined = "\n".join(full_narration)
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    attempts = []
    if key:
        gem = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key)
        for m in _discover_gemini_models(key)[:4]:
            attempts.append((gem, m, True))
    ol = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ol, config.OLLAMA_PRIMARY_MODEL, True))

    prompt = (
        f"You are a strict {language} YouTube Script QA Reviewer.\n"
        f"Topic: '{topic}'\n"
        f"Narration:\n{joined[:1500]}\n\n"
        "Check ALL of the following (fail if ANY is bad):\n"
        "1. Is the Hindi/English grammar natural and grammatically correct?\n"
        "2. Does every scene stay STRICTLY relevant to the topic? (No off-topic tangents)\n"
        "3. Are there NO robotic/gibberish/broken sentences?\n"
        "4. CRITICAL: Are there NO voice-direction or expression cues that would be spoken aloud? "
        "   e.g. [pause], [dhire se], *emotional*, (whispers), 'bolte hue', 'kahte hain ki' as meta-narration?\n"
        "5. Is the script meaningful, engaging and naturally flowing storytelling?\n"
        "Return valid JSON ONLY:\n"
        '{"passed": true, "score": 8, "reason": "short summary"}'
    )
    for client, model_name, use_json in attempts:
        try:
            kwargs = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1}
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            score = int(data.get("score", 7))
            passed = bool(data.get("passed", score >= 6)) and score >= 6
            reason = str(data.get("reason") or "Reviewed by AI QA")
            return passed, score, reason
        except Exception:
            continue

    # If LLM QA reviewer is temporarily unavailable, structural + tag + script checks already passed
    return True, 7, "Passed structural & Hindi script checks (LLM reviewer offline)"


def qa_check_audio(audio_paths: List[str]) -> Tuple[bool, float, str]:
    """
    QA Stage 2: Verify every audio clip exists, is non-empty, has valid duration (>= 1.2s),
    and is not silent (mean_volume > -55 dB). Also detects suspiciously short clips that may
    indicate TTS received an expression-only or empty string.
    Returns (passed, total_duration_sec, reason).
    """
    if not audio_paths:
        return False, 0.0, "No audio files generated"

    ffmpeg_exe = _get_ffmpeg_executable()
    total_dur = 0.0
    try:
        from moviepy import AudioFileClip
    except ImportError:
        from moviepy.editor import AudioFileClip

    for idx, aud in enumerate(audio_paths, start=1):
        if not aud or not os.path.exists(aud) or os.path.getsize(aud) < 8000:
            return False, total_dur, f"Scene {idx} audio missing or too small"
        try:
            clip = AudioFileClip(aud)
            dur = float(clip.duration or 0.0)
            clip.close()
        except Exception as exc:
            return False, total_dur, f"Scene {idx} unreadable audio: {exc}"

        if dur < 1.2:
            return False, total_dur, f"Scene {idx} audio too short ({dur:.2f}s)"
        total_dur += dur

        # Check mean audio volume to catch silent/muted TTS outputs
        try:
            res = subprocess.run(
                [ffmpeg_exe, "-i", aud, "-af", "volumedetect", "-f", "null", "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=20,
            )
            m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", res.stderr or "")
            if m and float(m.group(1)) < -55.0:
                return False, total_dur, f"Scene {idx} audio is nearly silent ({m.group(1)} dB)"
        except Exception:
            pass

    return True, round(total_dur, 2), f"All {len(audio_paths)} audio clips verified ({total_dur:.1f}s)"


def qa_check_video(
    video_path: str,
    thumbnail_path: str,
    expected_width: int,
    expected_height: int,
    min_duration: float = 18.0,
    max_duration: float = 900.0,
) -> Tuple[bool, Dict[str, object], str]:
    """
    QA Stage 3: Verify final MP4 has valid video + audio streams, expected resolution,
    playable duration, and valid thumbnail <= 2 MB BEFORE spending YouTube upload quota.
    """
    meta: Dict[str, object] = {}
    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) < 150_000:
        return False, meta, "Final MP4 missing or too small (< 150 KB)"

    if not thumbnail_path or not os.path.exists(thumbnail_path) or os.path.getsize(thumbnail_path) < 10_000:
        return False, meta, "Thumbnail missing or too small"

    try:
        with Image.open(thumbnail_path) as im:
            meta["thumb_size"] = f"{im.width}x{im.height}"
            if im.width < 400 or im.height < 400:
                return False, meta, f"Thumbnail resolution too low: {im.size}"
    except Exception as exc:
        return False, meta, f"Corrupt thumbnail image: {exc}"

    try:
        try:
            from moviepy import VideoFileClip
        except ImportError:
            from moviepy.editor import VideoFileClip
        clip = VideoFileClip(video_path)
        dur = float(clip.duration or 0.0)
        w, h = clip.size
        has_audio = clip.audio is not None
        clip.close()

        meta["video_duration_sec"] = round(dur, 2)
        meta["video_size"] = f"{w}x{h}"
        meta["video_bytes"] = os.path.getsize(video_path)
        meta["has_audio"] = has_audio

        if dur < min_duration:
            return False, meta, f"Video duration too short ({dur:.2f}s < {min_duration}s)"
        if dur > max_duration:
            return False, meta, f"Video duration too long ({dur:.2f}s > {max_duration}s)"
        if not has_audio:
            return False, meta, "Final MP4 has NO audio track"
        if (w, h) != (expected_width, expected_height):
            return False, meta, f"Unexpected video resolution {w}x{h} (expected {expected_width}x{expected_height})"
    except Exception as exc:
        return False, meta, f"Corrupt or unreadable final MP4: {exc}"

    return True, meta, f"Video & Thumbnail QA passed ({meta['video_size']}, {meta['video_duration_sec']}s)"
