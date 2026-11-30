import os
import re
import shutil
import subprocess
from typing import List
import numpy as np
from PIL import Image
import config
from engine.audio_mastering import _get_ffmpeg_executable
from engine.music_manager import get_background_music_track, get_outro_music_track, mix_voice_with_bgm

# Support both MoviePy v2.x and v1.x imports
try:
    from moviepy import AudioFileClip, ImageClip, VideoFileClip, concatenate_videoclips, vfx
    MOVIEPY_V2 = True
except ImportError:
    from moviepy.editor import AudioFileClip, ImageClip, VideoFileClip, concatenate_videoclips, vfx
    MOVIEPY_V2 = False


def _set_clip_duration(clip, duration: float):
    return clip.with_duration(duration) if MOVIEPY_V2 else clip.set_duration(duration)


def _set_clip_audio(clip, audio_clip):
    return clip.with_audio(audio_clip) if MOVIEPY_V2 else clip.set_audio(audio_clip)


def _resize_clip(clip, width: int, height: int):
    return clip.resized((width, height)) if MOVIEPY_V2 else clip.resize((width, height))


def _detect_scene_weather(scene: dict) -> str:
    """Detect atmospheric weather effect (snow, rain, wind, fire) from scene text."""
    txt = (
        (scene.get("script_text") or scene.get("hindi_text") or "")
        + " "
        + (scene.get("visual_prompt") or "")
    ).lower()
    if any(k in txt for k in ("बर्फ", "स्नो", "हिम", "ग्लेशियर", "ठंड", "snow", "snowfall", "winter", "blizzard", "glacier")):
        return "snow"
    if any(k in txt for k in ("बारिश", "बरसात", "मानसून", "बूंद", "rain", "rainfall", "monsoon", "thunder", "storm")):
        return "rain"
    if any(k in txt for k in ("हवा", "आंधी", "तूफान", "बयार", "झोंका", "wind", "breeze", "gust", "mist", "fog")):
        return "wind"
    if any(k in txt for k in ("आग", "अग्नि", "दीया", "ज्वाला", "हवन", "fire", "flame", "ember", "sparks")):
        return "fire"
    return "none"


def _apply_weather_overlay(arr: np.ndarray, t: float, width: int, height: int, weather: str, seed: int) -> np.ndarray:
    """Render lightweight animated snow, rain, wind mist, or rising fire embers onto a frame."""
    if weather == "none":
        return arr

    rng = np.random.default_rng(seed + 77)
    out = arr.astype(np.int16)

    if weather == "snow":
        n = 95
        x0 = rng.integers(0, width, size=n)
        y0 = rng.integers(0, height, size=n)
        vx = rng.uniform(-22, 22, size=n)
        vy = rng.uniform(55, 130, size=n)
        radii = rng.integers(2, 4, size=n)
        xs = ((x0 + vx * t + 14 * np.sin(t * 2.0 + y0 * 0.02)) % width).astype(int)
        ys = ((y0 + vy * t) % height).astype(int)
        for x, y, r in zip(xs, ys, radii):
            y1, y2 = max(0, y - r), min(height, y + r)
            x1, x2 = max(0, x - r), min(width, x + r)
            out[y1:y2, x1:x2] = np.clip(out[y1:y2, x1:x2] + 155, 0, 255)

    elif weather == "rain":
        n = 110
        x0 = rng.integers(0, width, size=n)
        y0 = rng.integers(0, height, size=n)
        vy = rng.uniform(420, 680, size=n)
        xs = ((x0 - 80 * t) % width).astype(int)
        ys = ((y0 + vy * t) % height).astype(int)
        for x, y in zip(xs, ys):
            for k in range(14):
                yy = (y + k) % height
                xx = (x - k // 3) % width
                out[yy, xx] = np.clip(out[yy, xx] + np.array([95, 115, 145]), 0, 255)

    elif weather == "wind":
        n = 45
        x0 = rng.integers(0, width, size=n)
        y0 = rng.integers(0, height, size=n)
        vx = rng.uniform(260, 480, size=n)
        xs = ((x0 + vx * t) % width).astype(int)
        ys = ((y0 + 18 * np.sin(t * 2.5 + x0 * 0.01)) % height).astype(int)
        for x, y in zip(xs, ys):
            x2 = min(width, x + 36)
            y2 = min(height, y + 2)
            out[y:y2, x:x2] = np.clip(out[y:y2, x:x2] + 65, 0, 255)

    elif weather == "fire":
        n = 70
        x0 = rng.integers(0, width, size=n)
        y0 = rng.integers(0, height, size=n)
        vy = rng.uniform(70, 150, size=n)
        xs = ((x0 + 20 * np.sin(t * 3.0 + y0 * 0.03)) % width).astype(int)
        ys = ((y0 - vy * t) % height).astype(int)
        for x, y in zip(xs, ys):
            y2 = min(height, y + 3)
            x2 = min(width, x + 3)
            out[y:y2, x:x2] = np.clip(out[y:y2, x:x2] + np.array([180, 95, 15]), 0, 255)

    return out.astype(np.uint8)


def _make_ken_burns_clip(
    image_path: str,
    duration: float,
    width: int,
    height: int,
    scene_index: int = 0,
    zoom_amount: float = 0.14,
    weather_effect: str = "none",
):
    """
    Create a dynamic Ken Burns animation (Zoom-In, Pan-Right, Zoom-Out, Pan-Left, Tilt-Up, Tilt-Down)
    with atmospheric weather overlays (snow/rain/wind/fire) and smooth transitions.
    """
    overscan_w = int(width * 1.16)
    overscan_h = int(height * 1.16)
    base_img = Image.open(image_path).convert("RGB").resize((overscan_w, overscan_h), Image.Resampling.LANCZOS)
    base_clip = ImageClip(np.array(base_img))
    base_clip = _set_clip_duration(base_clip, duration)

    mode = scene_index % 6

    def _transform_frame(get_frame, t):
        progress = min(1.0, max(0.0, t / max(duration, 0.01)))
        frame = get_frame(t)

        if mode == 0:  # Smooth Zoom In
            scale = 1.0 + zoom_amount * progress
            cw, ch = int(width / scale * 1.16), int(height / scale * 1.16)
            x1 = (overscan_w - cw) // 2
            y1 = (overscan_h - ch) // 2
        elif mode == 1:  # Smooth Pan Left -> Right
            cw, ch = width, height
            x1 = int((overscan_w - cw) * progress)
            y1 = (overscan_h - ch) // 2
        elif mode == 2:  # Smooth Zoom Out
            scale = 1.0 + zoom_amount * (1.0 - progress)
            cw, ch = int(width / scale * 1.16), int(height / scale * 1.16)
            x1 = (overscan_w - cw) // 2
            y1 = (overscan_h - ch) // 2
        elif mode == 3:  # Smooth Pan Right -> Left
            cw, ch = width, height
            x1 = int((overscan_w - cw) * (1.0 - progress))
            y1 = (overscan_h - ch) // 2
        elif mode == 4:  # Tilt Up
            cw, ch = width, height
            x1 = (overscan_w - cw) // 2
            y1 = int((overscan_h - ch) * (1.0 - progress))
        else:  # Tilt Down
            cw, ch = width, height
            x1 = (overscan_w - cw) // 2
            y1 = int((overscan_h - ch) * progress)

        cw = max(1, min(overscan_w - x1, cw))
        ch = max(1, min(overscan_h - y1, ch))
        cropped = Image.fromarray(frame[y1:y1 + ch, x1:x1 + cw])
        resized = cropped.resize((width, height), Image.Resampling.BILINEAR)
        arr = np.array(resized)

        if weather_effect != "none":
            arr = _apply_weather_overlay(arr, t, width, height, weather_effect, scene_index)

        # Subtle 0.35s fade-in / fade-out transition
        fade_len = min(0.35, duration * 0.25)
        if t < fade_len:
            alpha = t / max(fade_len, 0.01)
            arr = (arr * alpha).astype(np.uint8)
        elif t > duration - fade_len:
            alpha = max(0.0, (duration - t) / max(fade_len, 0.01))
            arr = (arr * alpha).astype(np.uint8)
        return arr

    if MOVIEPY_V2:
        return base_clip.transform(_transform_frame)
    return base_clip.fl(_transform_frame)


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    return f"{h}:{m:02d}:{s:05.2f}"


def _write_hindi_ass_subtitles(
    scenes: List[dict],
    raw_durations: List[float],
    width: int,
    height: int,
    ass_path: str,
    lead_offset: float = 0.0,
) -> bool:
    """Create a synced .ass subtitle file for crisp Devanagari/English burned-in captions."""
    if not scenes or len(scenes) != len(raw_durations):
        return False

    is_vertical = height > width
    font_size = 54 if is_vertical else 46
    margin_v = 165 if is_vertical else 48
    fonts_dir = os.path.join(config.BASE_DIR, "assets", "fonts")
    has_noto = os.path.isfile(os.path.join(fonts_dir, "NotoSansDevanagari.ttf"))
    font_name = "Noto Sans Devanagari" if has_noto else "Nirmala UI"

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 0\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H0000D7FF,&H00FFFFFF,&H00000000,&H90000000,"
        f"0,0,0,0,100,100,0,0,1,2.5,1.5,2,32,32,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    dialogues: List[str] = []
    cursor_t = lead_offset
    for idx, (sc, dur) in enumerate(zip(scenes, raw_durations)):
        raw_txt = (sc.get("script_text") or sc.get("hindi_text") or "").strip()
        raw_txt = re.sub(r"\[[^\]]*\]|\*[^*]+\*|\([^)]{2,}\)", " ", raw_txt)
        raw_txt = re.sub(r"\s+", " ", raw_txt).strip()
        if raw_txt:
            words = raw_txt.split()
            chunks = [" ".join(words[i : i + 5]) for i in range(0, len(words), 5)]
            total_chars = max(1, sum(len(c) for c in chunks))
            local_t = cursor_t
            eff_dur = max(0.5, dur - (0.35 if idx > 0 else 0.0))
            for ch in chunks:
                ch_dur = max(0.35, eff_dur * (len(ch) / float(total_chars)))
                safe_ch = ch.replace("{", "(").replace("}", ")")
                dialogues.append(
                    f"Dialogue: 0,{_fmt_ass_time(local_t)},{_fmt_ass_time(local_t + ch_dur)},Default,,0,0,0,,{safe_ch}"
                )
                local_t += ch_dur
        cursor_t += dur - (0.4 if idx > 0 else 0.0)

    if not dialogues:
        return False
    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write(header + "\n".join(dialogues) + "\n")
    return True


def _burn_subtitles_ffmpeg(video_path: str, ass_path: str) -> None:
    """Burn .ass subtitles cleanly into video_path using libass + HarfBuzz."""
    if not os.path.exists(ass_path) or not os.path.exists(video_path):
        return
    ffmpeg_exe = _get_ffmpeg_executable()
    temp_out = video_path + ".subtmp.mp4"
    escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
    fonts_dir = os.path.join(config.BASE_DIR, "assets", "fonts")
    if os.path.isdir(fonts_dir):
        escaped_fonts = fonts_dir.replace("\\", "/").replace(":", "\\:")
        vf_filter = f"subtitles='{escaped_ass}':fontsdir='{escaped_fonts}'"
    else:
        vf_filter = f"ass='{escaped_ass}'"
    cmd = [
        ffmpeg_exe, "-y", "-i", video_path,
        "-vf", vf_filter,
        "-c:v", "libx264", "-preset", "fast", "-c:a", "copy",
        temp_out,
    ]
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, creationflags=no_win)
    if res.returncode == 0 and os.path.exists(temp_out) and os.path.getsize(temp_out) > 50000:
        os.replace(temp_out, video_path)
    elif os.path.exists(temp_out):
        os.remove(temp_out)


def assemble_video(
    visual_paths: List[str],
    audio_paths: List[str],
    video_format: str,
    output_path: str,
    temp_dir: str,
    scenes: List[dict] = None,
    bgm_mood: str = "Auto-Detect from Script",
    bgm_volume: float = 0.10,
    uploaded_bgm_path: str = None,
    cover_image_path: str = None,
) -> str:
    """
    Match each visual clip's duration to its corresponding voiceover clip,
    mix mood-matched background music at 30% volume, concatenate all scenes,
    export to MP4 (24fps, H.264, AAC), and clean up temp/.
    """
    if len(visual_paths) != len(audio_paths):
        raise ValueError("Mismatch between number of visual clips and audio clips.")

    width, height = config.RESOLUTIONS[video_format]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    scene_clips = []
    audio_clips = []

    try:
        # Calculate total duration and mix BGM across the full voiceover track if enabled
        raw_durations = []
        for aud_path in audio_paths:
            ac = AudioFileClip(aud_path)
            raw_durations.append(max(0.5, float(ac.duration)))
            ac.close()
        total_duration = sum(raw_durations)

        bgm_path, _resolved_mood = get_background_music_track(
            scenes=scenes or [],
            selected_mood=bgm_mood,
            duration_sec=total_duration,
            temp_dir=temp_dir,
            uploaded_music_path=uploaded_bgm_path,
            scene_durations=raw_durations,
        )

        # Concatenate scene voiceovers -> mix with BGM -> attach to concatenated visuals
        for idx, (vis_path, aud_path) in enumerate(zip(visual_paths, audio_paths)):
            audio_clip = AudioFileClip(aud_path)
            audio_clips.append(audio_clip)
            duration = max(0.5, float(audio_clip.duration))
            sc_dict = (scenes[idx] if scenes and idx < len(scenes) else {})
            weather = _detect_scene_weather(sc_dict)

            ext = os.path.splitext(vis_path)[1].lower()
            if ext in (".mp4", ".mov", ".webm", ".mkv"):
                v_clip = VideoFileClip(vis_path)
                v_clip = _resize_clip(v_clip, width, height)
                if v_clip.duration >= duration:
                    v_clip = v_clip.subclipped(0, duration) if MOVIEPY_V2 else v_clip.subclip(0, duration)
                else:
                    # Loop AI video clip seamlessly to match voiceover duration
                    repeats = int(duration // max(0.2, float(v_clip.duration))) + 1
                    looped = concatenate_videoclips([v_clip] * repeats, method="compose")
                    v_clip = looped.subclipped(0, duration) if MOVIEPY_V2 else looped.subclip(0, duration)
            else:
                v_clip = _make_ken_burns_clip(
                    vis_path, duration, width, height, scene_index=idx, weather_effect=weather
                )

            v_clip = _set_clip_audio(v_clip, audio_clip)
            if idx > 0 and duration > 1.2:
                if MOVIEPY_V2:
                    v_clip = v_clip.with_effects([vfx.CrossFadeIn(0.5)])
                else:
                    v_clip = v_clip.crossfadein(0.5)
            scene_clips.append(v_clip)

        final_clip = concatenate_videoclips(scene_clips, method="compose", padding=-0.4 if len(scene_clips) > 1 else 0)
        if cover_image_path and os.path.exists(cover_image_path):
            try:
                cover_img = Image.open(cover_image_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                cover_clip = _set_clip_duration(ImageClip(np.array(cover_img)), 0.35)
                scene_clips.insert(0, cover_clip)
                final_clip = concatenate_videoclips([cover_clip, final_clip], method="compose")
            except Exception:
                pass
        voice_dur = float(final_clip.duration or total_duration)
        outro_path = get_outro_music_track()
        outro_tail_sec = 3.0 if outro_path else 0.0

        if outro_path:
            try:
                last_frame = final_clip.get_frame(max(0.0, voice_dur - 0.05))
                tail_clip = _set_clip_duration(ImageClip(last_frame), outro_tail_sec)
                if MOVIEPY_V2:
                    tail_clip = tail_clip.with_effects([vfx.FadeOut(1.5)])
                else:
                    tail_clip = tail_clip.fx(vfx.fadeout, 1.5)
                scene_clips.append(tail_clip)
                final_clip = concatenate_videoclips([final_clip, tail_clip], method="compose")
            except Exception:
                outro_path = None
                outro_tail_sec = 0.0

        if (bgm_path and float(bgm_volume) > 0.01) or outro_path:
            voice_only_wav = os.path.join(temp_dir, "_voice_full.wav")
            mixed_mp3 = os.path.join(temp_dir, "_voice_with_bgm.mp3")
            final_clip.audio.write_audiofile(voice_only_wav, fps=44100, logger=None)
            mixed_path = mix_voice_with_bgm(
                voice_only_wav,
                bgm_path,
                mixed_mp3,
                bgm_volume=bgm_volume,
                outro_path=outro_path,
                voice_duration_sec=voice_dur,
                outro_tail_sec=outro_tail_sec,
            )
            mixed_audio = AudioFileClip(mixed_path)
            audio_clips.append(mixed_audio)
            final_clip = _set_clip_audio(final_clip, mixed_audio)

        final_clip.write_videofile(
            output_path,
            fps=config.DEFAULT_FPS,
            codec="libx264",
            audio_codec="aac",
            threads=4,
            logger=None,
        )
        final_clip.close()

        # Burn in synced Devanagari/English captions (@vediclore1 storytelling style)
        if scenes:
            ass_path = os.path.join(temp_dir, "_captions.ass")
            lead_offset = 0.35 if (cover_image_path and os.path.exists(cover_image_path)) else 0.0
            if _write_hindi_ass_subtitles(scenes, raw_durations, width, height, ass_path, lead_offset=lead_offset):
                _burn_subtitles_ffmpeg(output_path, ass_path)
    finally:
        for c in scene_clips:
            try:
                c.close()
            except Exception:
                pass
        for a in audio_clips:
            try:
                a.close()
            except Exception:
                pass

        # Auto-cleanup temporary files after rendering
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

    return output_path
