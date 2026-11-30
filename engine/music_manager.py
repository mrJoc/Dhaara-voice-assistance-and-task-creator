import os
import random
import subprocess
from typing import List, Optional
from openai import OpenAI
import config
from engine.audio_mastering import _get_ffmpeg_executable
from engine.script_gen import _discover_gemini_models


_MOOD_KEYWORDS = {
    "Devotional / Spiritual": [
        "राम", "कृष्ण", "राधा", "शिव", "हनुमान", "भगवान", "मंदिर", "भक्ति", "प्रेम", "गीता",
        "ईश्वर", "प्रभु", "ram", "krishna", "radha", "shiva", "temple", "spiritual", "god", "bhakti",
    ],
    "Emotional / Heartfelt": [
        "आँसू", "दर्द", "दिल", "याद", "अकेला", "माँ", "पिता", "एहसास", "रो", "मोहब्बत",
        "tears", "pain", "heart", "alone", "emotional", "cry", "love", "memory",
    ],
    "Mystery / Space / Dark": [
        "रहस्य", "अंधेरा", "रात", "ब्रह्मांड", "अंतरिक्ष", "डर", "ख़ामोशी", "सन्नाटा", "राज",
        "mystery", "dark", "night", "space", "universe", "black hole", "secret", "horror",
    ],
    "Motivational / Inspiring": [
        "सफलता", "मेहनत", "जीत", "सपना", "हिम्मत", "लक्ष्य", "बदल", "कोशिश", "ताकत", "ज़िंदगी",
        "success", "dream", "win", "hustle", "motivate", "never give up", "strength", "goal",
    ],
}

_MOOD_FOLDER_MAP = {
    "Devotional / Spiritual": "devotional",
    "Emotional / Heartfelt": "emotional",
    "Motivational / Inspiring": "motivational",
    "Mystery / Space / Dark": "mystery",
    "Calm / Ambient": "calm",
}

# Musical frequencies (Hz) for warm ambient pad generation when no MP3 is placed in assets/music/
_MOOD_PAD_FREQS = {
    "devotional": (130.81, 196.00, 261.63),   # C3 - G3 - C4 (peaceful drone)
    "emotional": (110.00, 164.81, 220.00),    # A2 - E3 - A3 (warm minor feel)
    "motivational": (146.83, 220.00, 293.66), # D3 - A3 - D4 (uplifting fifth)
    "mystery": (98.00, 146.83, 185.00),       # G2 - D3 - F#3 (deep atmospheric)
    "calm": (123.47, 185.00, 246.94),         # B2 - F#3 - B3 (soft ambient)
}


def ensure_music_folders() -> None:
    os.makedirs(config.MUSIC_DIR, exist_ok=True)
    for folder in list(_MOOD_FOLDER_MAP.values()) + ["outro"]:
        os.makedirs(os.path.join(config.MUSIC_DIR, folder), exist_ok=True)
    readme_path = os.path.join(config.MUSIC_DIR, "README.txt")
    if not os.path.exists(readme_path):
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(
                "Drop any royalty-free .mp3 or .wav tracks from YouTube Studio Audio Library "
                "(studio.youtube.com -> Audio Library) into the matching mood folder:\n"
                "- devotional/\n- emotional/\n- motivational/\n- mystery/\n- calm/\n- outro/\n"
                "If a folder is empty, VideoCreator automatically synthesizes a soft ambient pad.\n"
            )


def detect_script_mood(scenes: List[dict]) -> str:
    """Detect the dominant mood of the script using Gemini (if available) or Hindi/English keywords."""
    full_text = " ".join(
        (s.get("script_text") or s.get("hindi_text") or "") + " " + (s.get("visual_prompt") or "")
        for s in scenes
    ).strip()

    if config.DEFAULT_GEMINI_API_KEY and full_text:
        client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=config.DEFAULT_GEMINI_API_KEY,
        )
        allowed = list(_MOOD_FOLDER_MAP.keys())
        for model_name in _discover_gemini_models(config.DEFAULT_GEMINI_API_KEY)[:5]:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{
                        "role": "user",
                        "content": (
                            f"Classify the mood of this video script into EXACTLY ONE of: {allowed}. "
                            f"Reply with ONLY the exact option string.\n\nScript: {full_text[:800]}"
                        ),
                    }],
                    temperature=0.1,
                )
                ans = (resp.choices[0].message.content or "").strip()
                for mood in allowed:
                    if mood.lower() in ans.lower():
                        return mood
            except Exception:
                continue

    lower_text = full_text.lower()
    best_mood = "Calm / Ambient"
    best_score = 0
    for mood, words in _MOOD_KEYWORDS.items():
        score = sum(lower_text.count(w.lower()) for w in words)
        if score > best_score:
            best_score = score
            best_mood = mood

    return best_mood


def _find_local_track_for_mood(mood_key: str) -> Optional[str]:
    folder = os.path.join(config.MUSIC_DIR, mood_key)
    if os.path.exists(folder):
        candidates = []
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith((".mp3", ".wav", ".m4a", ".ogg")):
                full = os.path.join(folder, fname)
                if os.path.getsize(full) > 5000:
                    candidates.append(full)
        if candidates:
            return random.choice(candidates)
    return None


def get_outro_music_track() -> Optional[str]:
    """Pick a royalty-free outro/end-screen track from assets/music/outro/."""
    ensure_music_folders()
    return _find_local_track_for_mood("outro")


def _generate_ambient_pad(mood_key: str, duration_sec: float, out_wav: str) -> str:
    """Generate a soft, warm, non-intrusive ambient pad matching the mood via FFmpeg."""
    ffmpeg_exe = _get_ffmpeg_executable()
    f1, f2, f3 = _MOOD_PAD_FREQS.get(mood_key, _MOOD_PAD_FREQS["calm"])
    dur = max(2.0, float(duration_sec) + 1.0)
    fade_out_start = max(0.5, dur - 2.0)

    expr = (
        f"aevalsrc=(0.28*sin(2*PI*{f1}*t)+0.20*sin(2*PI*{f2}*t)+0.12*sin(2*PI*{f3}*t))"
        f"*(0.85+0.15*sin(2*PI*0.18*t)):d={dur:.2f}:s=44100:c=stereo"
    )
    af = f"lowpass=f=750,afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_start:.2f}:d=2.0"

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi",
        "-i", expr,
        "-af", af,
        out_wav,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if res.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError("Failed to generate ambient background music.")
    return out_wav


def get_background_music_track(
    scenes: List[dict],
    selected_mood: str,
    duration_sec: float,
    temp_dir: str,
    uploaded_music_path: Optional[str] = None,
    scene_durations: Optional[List[float]] = None,
) -> Optional[tuple]:
    """
    Resolve background music track path and detected mood name.
    When `Auto-Detect from Script` is used with multiple scenes, builds a dynamic
    multi-track BGM mix that switches tracks across scene moods instead of repeating 1 track.
    """
    if selected_mood == "No Background Music":
        return None, "No Background Music"

    ensure_music_folders()

    if uploaded_music_path and os.path.exists(uploaded_music_path):
        return uploaded_music_path, "Custom Uploaded Music"

    if (
        "Auto-Detect" in selected_mood
        and scenes
        and scene_durations
        and len(scenes) == len(scene_durations)
        and len(scenes) >= 2
    ):
        try:
            os.makedirs(temp_dir, exist_ok=True)
            ffmpeg_exe = _get_ffmpeg_executable()
            used_tracks = set()
            seg_files = []
            mood_names = []
            for idx, (sc, dur) in enumerate(zip(scenes, scene_durations)):
                sc_mood = detect_script_mood([sc])
                mood_names.append(sc_mood)
                mood_key = _MOOD_FOLDER_MAP.get(sc_mood, "calm")
                folder = os.path.join(config.MUSIC_DIR, mood_key)
                candidates = [
                    os.path.join(folder, f)
                    for f in sorted(os.listdir(folder))
                    if f.lower().endswith((".mp3", ".wav", ".m4a", ".ogg")) and os.path.getsize(os.path.join(folder, f)) > 5000
                ] if os.path.exists(folder) else []
                fresh = [c for c in candidates if c not in used_tracks]
                track = random.choice(fresh or candidates) if candidates else None
                if not track:
                    track = os.path.join(temp_dir, f"bgm_pad_{idx}.wav")
                    _generate_ambient_pad(mood_key, dur, track)
                else:
                    used_tracks.add(track)
                seg_wav = os.path.join(temp_dir, f"_bgm_seg_{idx}.wav")
                fade_d = min(0.6, dur * 0.25)
                fade_out_st = max(0.1, dur - fade_d)
                cmd = [
                    ffmpeg_exe, "-y", "-stream_loop", "-1", "-i", track,
                    "-t", f"{dur:.2f}",
                    "-af", f"aresample=44100,afade=t=in:st=0:d={fade_d:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade_d:.2f}",
                    seg_wav,
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
                if res.returncode == 0 and os.path.exists(seg_wav):
                    seg_files.append(seg_wav)
            if seg_files:
                multi_bgm = os.path.join(temp_dir, "_bgm_multi.wav")
                cmd = [ffmpeg_exe, "-y"]
                for sf in seg_files:
                    cmd.extend(["-i", sf])
                inputs_str = "".join(f"[{i}:a]" for i in range(len(seg_files)))
                cmd.extend([
                    "-filter_complex", f"{inputs_str}concat=n={len(seg_files)}:v=0:a=1[outa]",
                    "-map", "[outa]", "-ar", "44100", multi_bgm,
                ])
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
                if res.returncode == 0 and os.path.exists(multi_bgm) and os.path.getsize(multi_bgm) > 1000:
                    return multi_bgm, f"Multi-Track Dynamic ({', '.join(dict.fromkeys(mood_names))})"
        except Exception:
            pass

    resolved_mood = detect_script_mood(scenes) if "Auto-Detect" in selected_mood else selected_mood
    mood_key = _MOOD_FOLDER_MAP.get(resolved_mood, "calm")

    local_track = _find_local_track_for_mood(mood_key)
    if local_track:
        return local_track, resolved_mood

    os.makedirs(temp_dir, exist_ok=True)
    pad_path = os.path.join(temp_dir, f"bgm_{mood_key}.wav")
    _generate_ambient_pad(mood_key, duration_sec, pad_path)
    return pad_path, f"{resolved_mood} (Ambient Pad)"


def mix_voice_with_bgm(
    voice_audio_path: str,
    bgm_path: Optional[str],
    output_path: str,
    bgm_volume: float = 0.10,
    outro_path: Optional[str] = None,
    voice_duration_sec: float = 0.0,
    outro_tail_sec: float = 3.0,
) -> str:
    """
    Mix main voiceover (100% clarity) with looping background music at `bgm_volume` (default 30%),
    and optionally swell in an end-of-video outro track during the final seconds.
    """
    ffmpeg_exe = _get_ffmpeg_executable()
    vol = max(0.0, min(0.8, float(bgm_volume)))
    has_bgm = bool(vol > 0.01 and bgm_path and os.path.exists(bgm_path))
    has_outro = bool(outro_path and os.path.exists(outro_path) and voice_duration_sec > 0.5)

    if not has_bgm and not has_outro:
        return voice_audio_path

    total_dur = max(1.0, float(voice_duration_sec) + (outro_tail_sec if has_outro else 0.0)) if voice_duration_sec > 0 else 0.0

    cmd = [ffmpeg_exe, "-y", "-i", voice_audio_path]
    filter_parts = []
    mix_inputs = ["[voice]"]

    if has_outro:
        filter_parts.append(f"[0:a]aresample=44100,apad=pad_dur={outro_tail_sec:.2f}[voice]")
    else:
        filter_parts.append("[0:a]aresample=44100[voice]")

    idx = 1
    if has_bgm:
        cmd.extend(["-i", bgm_path])
        if has_outro and voice_duration_sec > 1.0:
            fade_st = max(0.2, float(voice_duration_sec) - 0.5)
            filter_parts.append(
                f"[{idx}:a]aloop=loop=-1:size=2e+09,aresample=44100,volume={vol:.2f},"
                f"afade=t=out:st={fade_st:.2f}:d=1.0[bgm]"
            )
        else:
            filter_parts.append(f"[{idx}:a]aloop=loop=-1:size=2e+09,aresample=44100,volume={vol:.2f}[bgm]")
        mix_inputs.append("[bgm]")
        idx += 1

    if has_outro:
        cmd.extend(["-i", outro_path])
        outro_start = max(0.0, float(voice_duration_sec) - 0.5)
        outro_delay_ms = int(outro_start * 1000)
        outro_dur = outro_tail_sec + 0.5
        outro_vol = min(0.75, max(0.45, vol * 1.6))
        fade_out_st = max(0.5, outro_dur - 1.4)
        filter_parts.append(
            f"[{idx}:a]aresample=44100,atrim=0:{outro_dur:.2f},asetpts=PTS-STARTPTS,"
            f"volume={outro_vol:.2f},afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_st:.2f}:d=1.4,"
            f"adelay={outro_delay_ms}|{outro_delay_ms}[outro]"
        )
        mix_inputs.append("[outro]")

    if total_dur > 0:
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=longest:dropout_transition=2:normalize=0,"
            f"atrim=0:{total_dur:.2f}[outa]"
        )
    else:
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=2:normalize=0[outa]"
        )

    filter_complex = ";".join(filter_parts)
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outa]",
        "-ar", "44100",
        "-b:a", "192k",
        output_path,
    ])
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
        return output_path
    return voice_audio_path
