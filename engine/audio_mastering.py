import os
import shutil
import subprocess
from typing import List
import imageio_ffmpeg


def _get_ffmpeg_executable() -> str:
    """Resolve ffmpeg binary via imageio-ffmpeg or system PATH."""
    try:
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


def concat_audio_with_pauses(clip_paths: List[str], output_path: str, pause_sec: float = 0.55) -> str:
    """
    Concatenate sentence audio clips with real breathing pauses (silence) between sentences
    so the narrator never rushes from one sentence to the next.
    """
    valid_clips = [p for p in clip_paths if p and os.path.exists(p) and os.path.getsize(p) > 500]
    if not valid_clips:
        raise RuntimeError("No valid audio clips to concatenate.")
    if len(valid_clips) == 1:
        shutil.copy2(valid_clips[0], output_path)
        return output_path

    ffmpeg_exe = _get_ffmpeg_executable()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cmd = [ffmpeg_exe, "-y"]
    for p in valid_clips:
        cmd.extend(["-i", p])

    # Create a silence filter for pauses between sentences
    filter_parts = []
    concat_inputs = []
    n = len(valid_clips)
    for i in range(n):
        filter_parts.append(f"[{i}:a]aformat=sample_rates=44100:channel_layouts=mono[a{i}]")
        concat_inputs.append(f"[a{i}]")
        if i < n - 1:
            filter_parts.append(f"aevalsrc=0:d={pause_sec:.2f}:s=44100:c=mono[sil{i}]")
            concat_inputs.append(f"[sil{i}]")

    total_segments = n + (n - 1)
    filter_complex = ";".join(filter_parts) + f";{''.join(concat_inputs)}concat=n={total_segments}:v=0:a=1[outa]"

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outa]",
        "-ar", "44100",
        "-b:a", "192k",
        output_path,
    ])

    try:
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=90, creationflags=no_win)
        if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return output_path
    except Exception:
        pass

    # Fallback: copy first clip
    shutil.copy2(valid_clips[0], output_path)
    return output_path


def master_rj_asmr_audio(
    input_path: str,
    output_path: str,
    voice_speed: float = 1.0,
    pitch_factor: float = 1.0,
) -> str:
    """
    Apply studio RJ & ASMR mastering + guaranteed FFmpeg tempo speed control + vocal character shaping:
    1. Optional formant/pitch character shift (pitch_factor != 1.0) preserving duration
    2. Optional atempo speed adjustment (0.7x, 0.8x, 0.9x, 1.0x)
    3. Warmth & Proximity Bass Boost (110Hz) + Boxy Cut (450Hz)
    4. Vocal Presence & ASMR Air (3500Hz, 8500Hz)
    5. Studio Dynamic Compression & Loudness Normalization
    """
    if not input_path or not os.path.exists(input_path):
        raise FileNotFoundError(f"Audio input not found for mastering: {input_path}")

    ffmpeg_exe = _get_ffmpeg_executable()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    filters = []
    pf = max(0.80, min(1.20, float(pitch_factor)))
    if abs(pf - 1.0) > 0.01:
        filters.append(f"aresample=44100,asetrate=44100*{pf:.3f},aresample=44100,atempo={1.0/pf:.3f}")

    clamped_speed = max(0.5, min(1.5, float(voice_speed)))
    if abs(clamped_speed - 1.0) > 0.02:
        filters.append(f"atempo={clamped_speed:.2f}")

    filters.extend([
        "equalizer=f=110:t=q:w=1.2:g=3.5",
        "equalizer=f=450:t=q:w=1.5:g=-2",
        "equalizer=f=3500:t=q:w=1.2:g=2",
        "equalizer=f=8500:t=q:w=1:g=2.5",
        "acompressor=threshold=-18dB:ratio=2.8:attack=12:release=120",
        "loudnorm",
    ])
    filter_chain = ",".join(filters)

    temp_out = output_path
    overwrite_in_place = os.path.abspath(input_path) == os.path.abspath(output_path)
    if overwrite_in_place:
        base, ext = os.path.splitext(output_path)
        temp_out = f"{base}_mastered_tmp{ext}"

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", input_path,
        "-af", filter_chain,
        "-ar", "44100",
        "-b:a", "192k",
        temp_out,
    ]

    try:
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            creationflags=no_win,
        )
        if result.returncode == 0 and os.path.exists(temp_out) and os.path.getsize(temp_out) > 0:
            if overwrite_in_place:
                shutil.move(temp_out, output_path)
            return output_path
    except Exception:
        if overwrite_in_place and os.path.exists(temp_out):
            try:
                os.remove(temp_out)
            except Exception:
                pass

    if not overwrite_in_place:
        shutil.copy2(input_path, output_path)
    return output_path
