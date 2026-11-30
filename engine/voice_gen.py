import asyncio
import base64
import concurrent.futures
import os
import re
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple
import edge_tts
import requests
import config
from engine.audio_mastering import concat_audio_with_pauses, master_rj_asmr_audio

_OMNIVOICE_MODEL_CACHE = None
_KOKORO_CACHE = None
_PIPER_CACHE: Dict[str, object] = {}


def _get_kokoro_model():
    global _KOKORO_CACHE
    if _KOKORO_CACHE is None:
        from kokoro_onnx import Kokoro
        model_path = os.path.join(config.VOICES_DIR, "kokoro-v1.0.int8.onnx")
        voices_path = os.path.join(config.VOICES_DIR, "voices-v1.0.bin")
        _KOKORO_CACHE = Kokoro(model_path, voices_path)
    return _KOKORO_CACHE


def _synthesize_kokoro_local(
    text: str,
    language: str,
    voice_id: str,
    speed: float,
    out_wav_path: str,
    en_voice_id: str = "am_adam",
) -> None:
    import numpy as np
    import soundfile as sf

    kok = _get_kokoro_model()
    spd = max(0.6, min(1.3, float(speed)))
    if str(language).strip().lower() == "english":
        samples, sr = kok.create(text, voice=voice_id, speed=spd, lang="en-us")
    else:
        # Split code-mixed Hindi (Devanagari) and English (Latin) runs so English words are pronounced clearly
        chunks = re.findall(r"[A-Za-z0-9][A-Za-z0-9\s\-'.,]*|[^\x00-\x7F\s][^A-Za-z]*|[\s]+", text)
        audio_parts = []
        sr = 24000
        for ch in chunks:
            part = ch.strip()
            if not part:
                continue
            is_latin = bool(re.search(r"[A-Za-z]", part)) and not bool(re.search(r"[\u0900-\u097F]", part))
            seg_lang = "en-us" if is_latin else "hi"
            seg_voice = en_voice_id if is_latin else voice_id
            seg_samples, sr = kok.create(part, voice=seg_voice, speed=spd, lang=seg_lang)
            audio_parts.append(seg_samples)
        if not audio_parts:
            samples, sr = kok.create(text, voice=voice_id, speed=spd, lang="hi")
        else:
            samples = np.concatenate(audio_parts)

    sf.write(out_wav_path, samples, sr)
    if not os.path.exists(out_wav_path) or os.path.getsize(out_wav_path) < 1000:
        raise RuntimeError("Kokoro generated an empty audio file.")


def _synthesize_gtts_local(text: str, language: str, out_mp3_path: str) -> None:
    from gtts import gTTS
    tld = "co.in"
    lang = "en" if str(language).strip().lower() == "english" else "hi"
    tts = gTTS(text=text, lang=lang, tld=tld, slow=False)
    tts.save(out_mp3_path)
    if not os.path.exists(out_mp3_path) or os.path.getsize(out_mp3_path) < 1000:
        raise RuntimeError("gTTS generated an empty audio file.")


def _synthesize_gemini_tts(
    text: str,
    voice_name: str,
    style_prompt: str,
    language: str,
    api_key: str,
    out_wav_path: str,
) -> None:
    """Synthesize expressive Hindi/Hinglish/English speech via Google AI Studio Gemini TTS."""
    import wave

    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    if not key:
        raise ValueError("Gemini API key is required for Google AI Studio Gemini TTS.")

    tts_models = [
        "gemini-3.8-flash-lite-tts",
        "gemini-2.5-flash-preview-tts",
        "gemini-3.1-flash-tts-preview",
        "gemini-3.8-flash-tts",
    ]
    base_payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice_name or "Charon"}
                }
            },
        },
    }

    last_err = "Gemini TTS failed"
    for model in tts_models:
        try:
            payload = dict(base_payload)
            if model != "gemini-3.8-flash-lite-tts":
                payload["systemInstruction"] = {
                    "parts": [
                        {
                            "text": (
                                f"Read the user's {language} text naturally in a warm, expressive Indian storyteller voice. "
                                "Never read instructions or voice labels aloud; speak ONLY the exact text provided."
                            )
                        }
                    ]
                }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            resp = requests.post(url, params={"key": key}, json=payload, timeout=60)
            if resp.status_code == 200:
                candidates = resp.json().get("candidates", [])
                for cand in candidates:
                    for part in cand.get("content", {}).get("parts", []):
                        inline = part.get("inlineData") or part.get("inline_data")
                        if inline and inline.get("data"):
                            raw_bytes = base64.b64decode(inline["data"])
                            mime = (inline.get("mimeType") or "").lower()
                            if "wav" in mime or raw_bytes[:4] == b"RIFF":
                                with open(out_wav_path, "wb") as f:
                                    f.write(raw_bytes)
                            else:
                                with wave.open(out_wav_path, "wb") as wf:
                                    wf.setnchannels(1)
                                    wf.setsampwidth(2)
                                    wf.setframerate(24000)
                                    wf.writeframes(raw_bytes)
                            if os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 1000:
                                return
            else:
                last_err = f"{model} returned {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            last_err = str(exc)
            continue
    raise RuntimeError(last_err)


async def _synthesize_edge_tts_async(
    text: str,
    voice: str,
    output_path: str,
    rate: str = "-4%",
    pitch: str = "-2Hz",
) -> None:
    # Add natural line-break breath pauses where '...' appears
    paced_text = text.replace("...", ",\n").replace("। ", "।\n")
    communicate = edge_tts.Communicate(text=paced_text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(output_path)


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def _synthesize_edge_tts_with_retry(
    text: str,
    voice: str,
    output_path: str,
    rate: str = "-6%",
    pitch: str = "-2Hz",
    retries: int = 3,
) -> bool:
    for attempt in range(retries):
        try:
            _run_async(_synthesize_edge_tts_async(text, voice, output_path, rate=rate, pitch=pitch))
            if os.path.exists(output_path) and os.path.getsize(output_path) > 2000:
                return True
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    return False


def _get_omnivoice_model():
    """Load k2-fsa/OmniVoice lazily and cache in memory."""
    global _OMNIVOICE_MODEL_CACHE
    if _OMNIVOICE_MODEL_CACHE is not None:
        return _OMNIVOICE_MODEL_CACHE

    try:
        import torch
        from omnivoice import OmniVoice
    except ImportError as exc:
        raise ImportError(
            "OmniVoice Python package is not installed. Install PyTorch + OmniVoice with:\n"
            "pip install torch torchaudio omnivoice soundfile"
        ) from exc

    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    _OMNIVOICE_MODEL_CACHE = OmniVoice.from_pretrained(
        config.OMNIVOICE_MODEL_ID,
        device_map=device_map,
        dtype=dtype,
    )
    return _OMNIVOICE_MODEL_CACHE


def _synthesize_omnivoice_direct(
    text: str,
    language: str,
    instruct: str,
    reference_audio_path: Optional[str],
    out_wav_path: str,
) -> None:
    """Synthesize speech directly using open-source k2-fsa/OmniVoice."""
    import soundfile as sf

    model = _get_omnivoice_model()
    lang_name = "English" if str(language).strip().lower() == "english" else "Hindi"

    kwargs = {
        "text": text,
        "language": lang_name,
        "num_step": 16,
    }
    if reference_audio_path and os.path.exists(reference_audio_path):
        kwargs["ref_audio"] = reference_audio_path
    elif instruct:
        kwargs["instruct"] = instruct

    audio = model.generate(**kwargs)
    waveform = audio[0] if isinstance(audio, (list, tuple)) else audio
    sf.write(out_wav_path, waveform, 24000)

    if not os.path.exists(out_wav_path) or os.path.getsize(out_wav_path) < 1000:
        raise RuntimeError("OmniVoice generated an empty audio file.")


def is_voicestudio_running(base_url: str = config.VOICESTUDIO_BASE_URL) -> bool:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/v1/audio/voices", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def list_voicestudio_voices(base_url: str = config.VOICESTUDIO_BASE_URL) -> List[str]:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/v1/audio/voices", timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            voices = data.get("voices", data) if isinstance(data, dict) else data
            if isinstance(voices, list):
                names = []
                for v in voices:
                    if isinstance(v, str):
                        names.append(v)
                    elif isinstance(v, dict):
                        names.append(str(v.get("id") or v.get("name") or "default"))
                return names or ["default"]
    except Exception:
        pass
    return ["default"]


def _resolve_voicestudio_backend_model(selected_model_label: str) -> str:
    lower = (selected_model_label or "").lower()
    if "voxcpm2" in lower:
        return "voxcpm2"
    if "cosyvoice" in lower:
        return "cosyvoice"
    return "omnivoice"


def _synthesize_voicestudio(
    text: str,
    language: str,
    backend_model: str,
    voice_id: str,
    instruct: str,
    speed: float,
    out_wav_path: str,
    base_url: str = config.VOICESTUDIO_BASE_URL,
    api_key: str = "",
) -> None:
    tts_url = f"{base_url.rstrip('/')}/v1/audio/speech"
    lang_code = "en" if str(language).strip().lower() == "english" else "hi"

    headers = {"Content-Type": "application/json"}
    clean_key = (api_key or "").strip() or os.environ.get("OMNIVOICE_API_KEY", "").strip()
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"

    payload = {
        "model": backend_model,
        "input": text[:4096],
        "voice": voice_id or "elder",
        "language": lang_code,
        "response_format": "wav",
        "speed": speed,
    }

    for attempt in range(4):
        resp = requests.post(tts_url, json=payload, headers=headers, timeout=300)
        if resp.status_code == 503 and "still starting" in resp.text.lower():
            if attempt < 3:
                time.sleep(10)
                continue
            raise RuntimeError(
                f"VoiceStudio is still loading PyTorch/models at {base_url}. Please wait 20-30 seconds and click again."
            )
        break

    if resp.status_code == 403 and "model_licence_required" in resp.text:
        raise PermissionError(
            f"VoiceStudio requires you to accept the model licence first: Open {base_url} -> Model Catalogue -> Review & Accept Licence."
        )
    if resp.status_code != 200:
        raise RuntimeError(f"VoiceStudio API error ({resp.status_code}): {resp.text[:300]}")

    with open(out_wav_path, "wb") as f:
        f.write(resp.content)

    if not os.path.exists(out_wav_path) or os.path.getsize(out_wav_path) < 1000:
        raise RuntimeError("VoiceStudio returned an empty audio file.")


def _resolve_reference_audio(uploaded_sample_path: Optional[str]) -> Optional[str]:
    if uploaded_sample_path and os.path.exists(uploaded_sample_path):
        return uploaded_sample_path
    if os.path.exists(config.DEFAULT_REFERENCE_VOICE):
        return config.DEFAULT_REFERENCE_VOICE
    return None


def _try_fish_speech_tts(text: str, reference_audio_path: Optional[str], out_wav_path: str) -> bool:
    payload = {"text": text, "format": "wav", "streaming": False}
    if reference_audio_path and os.path.exists(reference_audio_path):
        with open(reference_audio_path, "rb") as f:
            ref_b64 = base64.b64encode(f.read()).decode("utf-8")
        payload["references"] = [{"audio": ref_b64, "text": ""}]

    try:
        resp = requests.post(config.FISH_SPEECH_URL, json=payload, timeout=90)
        if resp.status_code == 200 and resp.content:
            with open(out_wav_path, "wb") as f:
                f.write(resp.content)
            return os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 0
    except Exception:
        pass
    return False


def _synthesize_windows_sapi_fallback(text: str, out_wav_path: str) -> bool:
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = -1; "
        f"$s.SetOutputToWaveFile('{out_wav_path.replace(chr(39), chr(39)*2)}'); "
        f"$s.Speak('{text.replace(chr(39), chr(39)*2)}'); "
        "$s.Dispose()"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0),
        )
        return res.returncode == 0 and os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 0
    except Exception:
        return False


def get_agent_config(agent_label: str) -> Dict[str, object]:
    for a in config.STORYTELLING_AGENTS:
        if a["label"] == agent_label:
            return a
    return config.STORYTELLING_AGENTS[0]


def extract_preview_script(scenes: List[dict], max_words: int = 145) -> str:
    """Combine scene narrations up to `max_words` (~145 words = ~1 min, ~55 words = ~20 sec)."""
    words: List[str] = []
    for scene in scenes:
        text = (scene.get("script_text") or scene.get("hindi_text") or "").strip()
        if not text:
            continue
        scene_words = text.split()
        if len(words) + len(scene_words) <= max_words:
            words.extend(scene_words)
        else:
            remaining = max_words - len(words)
            if remaining > 0:
                words.extend(scene_words[:remaining])
            break
    return " ".join(words).strip()


def _speed_to_edge_rate(speed: float) -> str:
    pct = int(round((speed - 1.0) * 100))
    return f"{pct:+d}%"


def _split_into_sentences(text: str) -> List[str]:
    """
    Split narration on [pause] cues and sentence boundaries, stripping ALL bracketed/parenthesized
    stage directions and expression cues ([...], *...*, (whispers), etc.) so they are never spoken aloud.
    """
    normalized = re.sub(r"\[[^\]]*\]", " ", text or "")
    normalized = re.sub(r"\*[^*]+\*", " ", normalized)
    normalized = re.sub(r"\([^)]*\)", " ", normalized)
    parts = re.split(r"(?<=[।.!?])\s+|\.\.\.\s*", normalized.strip())
    sentences = [re.sub(r"\s+", " ", p).strip() for p in parts if p and p.strip()]
    return sentences if sentences else [re.sub(r"\s+", " ", normalized).strip()]


def _clean_tts_text(text: str) -> str:
    """Strip ALL expression/stage cues ([...], (...), *...*) so TTS never speaks them aloud."""
    cleaned = re.sub(r"\[pause\]", ", ", text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"\*[^*]+\*", " ", cleaned)
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _synthesize_for_agent(
    text: str,
    agent_cfg: Dict[str, object],
    language: str,
    raw_mp3: str,
    raw_wav: str,
    mastered_mp3: str,
    voice_model: str,
    voicestudio_url: str = config.VOICESTUDIO_BASE_URL,
    custom_voice_id: str = "",
    reference_audio_path: Optional[str] = None,
    voice_speed: float = 0.8,
    api_key: str = "",
) -> str:
    model_str = voice_model or ""
    resolved_ref = _resolve_reference_audio(reference_audio_path)
    generated_raw_path = None
    effective_speed = max(0.5, min(1.5, float(voice_speed)))
    ffmpeg_speed = 1.0  # Applied via FFmpeg atempo for local models that ignore API speed

    if "Gemini TTS" in model_str:
        gemini_voice = str(agent_cfg.get("gemini_voice", "Charon"))
        style_prompt = str(agent_cfg.get("vs_instruct", "warm storytelling voice"))
        try:
            _synthesize_gemini_tts(_clean_tts_text(text), gemini_voice, style_prompt, language, api_key, raw_wav)
            generated_raw_path = raw_wav
            ffmpeg_speed = effective_speed
        except Exception:
            # Seamless fallback to Edge-TTS if no Gemini API key or quota reached
            edge_voice = str(agent_cfg["edge_en"] if str(language).strip().lower() == "english" else agent_cfg["edge_hi"])
            edge_rate = _speed_to_edge_rate(effective_speed)
            tts_sentences = _split_into_sentences(text)
            sent_files = []
            for s_idx, sent in enumerate(tts_sentences):
                sent_mp3 = f"{os.path.splitext(raw_mp3)[0]}_s{s_idx}.mp3"
                if _synthesize_edge_tts_with_retry(_clean_tts_text(sent), edge_voice, sent_mp3, rate=edge_rate, pitch=str(agent_cfg["pitch"]), retries=3):
                    sent_files.append(sent_mp3)
            if sent_files:
                concat_audio_with_pauses(sent_files, raw_wav, pause_sec=0.60)
                generated_raw_path = raw_wav

    elif "Google TTS" in model_str:
        sentences = _split_into_sentences(text)
        sent_files = []
        for s_idx, sent in enumerate(sentences):
            sent_mp3 = f"{os.path.splitext(raw_mp3)[0]}_s{s_idx}.mp3"
            _synthesize_gtts_local(_clean_tts_text(sent), language, sent_mp3)
            sent_files.append(sent_mp3)
        concat_audio_with_pauses(sent_files, raw_wav, pause_sec=0.55)
        generated_raw_path = raw_wav
        ffmpeg_speed = effective_speed

    elif "OmniVoice Open-Source" in model_str:
        try:
            _synthesize_omnivoice_direct(
                text=_clean_tts_text(text),
                language=language,
                instruct=str(agent_cfg["vs_instruct"]),
                reference_audio_path=resolved_ref,
                out_wav_path=raw_wav,
            )
            generated_raw_path = raw_wav
            ffmpeg_speed = effective_speed
        except ImportError:
            if is_voicestudio_running(voicestudio_url):
                chosen_voice = (custom_voice_id or "").strip() or str(agent_cfg["vs_voice"])
                sentences = _split_into_sentences(text)
                sent_files = []
                for s_idx, sent in enumerate(sentences):
                    sent_wav = f"{os.path.splitext(raw_wav)[0]}_s{s_idx}.wav"
                    _synthesize_voicestudio(
                        text=_clean_tts_text(sent),
                        language=language,
                        backend_model="omnivoice",
                        voice_id=chosen_voice,
                        instruct=str(agent_cfg["vs_instruct"]),
                        speed=1.0,
                        out_wav_path=sent_wav,
                        base_url=voicestudio_url,
                    )
                    sent_files.append(sent_wav)
                concat_audio_with_pauses(sent_files, raw_wav, pause_sec=0.55)
                generated_raw_path = raw_wav
                ffmpeg_speed = effective_speed
            else:
                raise

    elif "VoiceStudio Local" in model_str:
        if not is_voicestudio_running(voicestudio_url):
            raise ConnectionError(
                f"Local VoiceStudio is not running at {voicestudio_url}. "
                "Start VoiceStudio (github.com/debpalash/voiceStudio) on port 3900 or select another model from the dropdown."
            )
        backend_model = _resolve_voicestudio_backend_model(model_str)
        chosen_voice = (custom_voice_id or "").strip() or str(agent_cfg["vs_voice"])
        sentences = _split_into_sentences(text)
        sent_files = []
        for s_idx, sent in enumerate(sentences):
            sent_wav = f"{os.path.splitext(raw_wav)[0]}_s{s_idx}.wav"
            _synthesize_voicestudio(
                text=_clean_tts_text(sent),
                language=language,
                backend_model=backend_model,
                voice_id=chosen_voice,
                instruct=str(agent_cfg["vs_instruct"]),
                speed=1.0,
                out_wav_path=sent_wav,
                base_url=voicestudio_url,
            )
            sent_files.append(sent_wav)
        concat_audio_with_pauses(sent_files, raw_wav, pause_sec=0.55)
        generated_raw_path = raw_wav
        ffmpeg_speed = effective_speed

    elif "Fish Speech" in model_str:
        if not _try_fish_speech_tts(_clean_tts_text(text), resolved_ref, raw_wav):
            raise ConnectionError(
                f"Local Fish Speech server is not running at {config.FISH_SPEECH_URL}."
            )
        generated_raw_path = raw_wav
        ffmpeg_speed = effective_speed

    else:
        edge_voice = str(agent_cfg["edge_en"] if str(language).strip().lower() == "english" else agent_cfg["edge_hi"])
        edge_rate = _speed_to_edge_rate(effective_speed)
        tts_sentences = _split_into_sentences(text)
        sent_files = []
        for s_idx, sent in enumerate(tts_sentences):
            sent_mp3 = f"{os.path.splitext(raw_mp3)[0]}_s{s_idx}.mp3"
            sent_wav = f"{os.path.splitext(raw_wav)[0]}_s{s_idx}.wav"
            if _synthesize_edge_tts_with_retry(
                _clean_tts_text(sent), edge_voice, sent_mp3, rate=edge_rate, pitch=str(agent_cfg["pitch"]), retries=3
            ):
                sent_files.append(sent_mp3)
            elif _synthesize_windows_sapi_fallback(_clean_tts_text(sent), sent_wav):
                sent_files.append(sent_wav)
        if sent_files:
            concat_audio_with_pauses(sent_files, raw_wav, pause_sec=0.60)
            generated_raw_path = raw_wav

    if not generated_raw_path or not os.path.exists(generated_raw_path):
        raise RuntimeError("Failed to generate voiceover audio.")

    return master_rj_asmr_audio(
        generated_raw_path,
        mastered_mp3,
        voice_speed=ffmpeg_speed,
        pitch_factor=float(agent_cfg.get("pitch_factor", 1.0)),
    )


def generate_single_model_sample(
    sample_text: str,
    agent_label: str,
    language: str,
    temp_dir: str,
    voice_model: str,
    voicestudio_url: str = config.VOICESTUDIO_BASE_URL,
    custom_voice_id: str = "",
    reference_audio_path: Optional[str] = None,
    voice_speed: float = 0.8,
    api_key: str = "",
) -> str:
    """Generate a sample audio clip for the currently selected dropdown model + agent."""
    os.makedirs(temp_dir, exist_ok=True)
    agent_cfg = get_agent_config(agent_label)
    raw_mp3 = os.path.join(temp_dir, "selected_model_sample_raw.mp3")
    raw_wav = os.path.join(temp_dir, "selected_model_sample_raw.wav")
    out_mp3 = os.path.join(temp_dir, "selected_model_sample.mp3")

    return _synthesize_for_agent(
        text=sample_text,
        agent_cfg=agent_cfg,
        language=language,
        raw_mp3=raw_mp3,
        raw_wav=raw_wav,
        mastered_mp3=out_mp3,
        voice_model=voice_model,
        voicestudio_url=voicestudio_url,
        custom_voice_id=custom_voice_id,
        reference_audio_path=reference_audio_path,
        voice_speed=voice_speed,
        api_key=api_key,
    )


def generate_multi_agent_previews(
    sample_text: str,
    language: str,
    temp_dir: str,
    voice_model: str,
    voicestudio_url: str = config.VOICESTUDIO_BASE_URL,
    custom_voice_id: str = "",
    reference_audio_path: Optional[str] = None,
    voice_speed: float = 0.8,
) -> List[Tuple[str, str]]:
    """Generate previews for all 4 storytelling agents using the selected voice model."""
    os.makedirs(temp_dir, exist_ok=True)
    is_local_heavy = any(k in (voice_model or "") for k in ("OmniVoice", "VoiceStudio", "Fish Speech"))
    workers = 1 if is_local_heavy else 2

    def _build_one(idx_agent):
        idx, agent = idx_agent
        raw_mp3 = os.path.join(temp_dir, f"preview_agent_{idx + 1}_raw.mp3")
        raw_wav = os.path.join(temp_dir, f"preview_agent_{idx + 1}_raw.wav")
        out_mp3 = os.path.join(temp_dir, f"preview_agent_{idx + 1}.mp3")
        path = _synthesize_for_agent(
            text=sample_text,
            agent_cfg=agent,
            language=language,
            raw_mp3=raw_mp3,
            raw_wav=raw_wav,
            mastered_mp3=out_mp3,
            voice_model=voice_model,
            voicestudio_url=voicestudio_url,
            custom_voice_id=custom_voice_id,
            reference_audio_path=reference_audio_path,
            voice_speed=voice_speed,
        )
        return (str(agent["label"]), path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_build_one, enumerate(config.STORYTELLING_AGENTS)))

    return results


def generate_voiceovers(
    scenes: List[dict],
    agent_label: str,
    language: str,
    temp_dir: str,
    voice_model: str,
    voicestudio_url: str = config.VOICESTUDIO_BASE_URL,
    custom_voice_id: str = "",
    reference_audio_path: Optional[str] = None,
    voice_speed: float = 0.8,
    api_key: str = "",
) -> List[str]:
    """Generate studio-mastered storytelling voiceovers for every scene."""
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(config.VOICES_DIR, exist_ok=True)
    agent_cfg = get_agent_config(agent_label)

    if reference_audio_path and os.path.exists(reference_audio_path):
        ext = os.path.splitext(reference_audio_path)[1].lower() or ".wav"
        saved_ref = os.path.join(config.VOICES_DIR, f"uploaded_reference{ext}")
        try:
            shutil.copy2(reference_audio_path, saved_ref)
            reference_audio_path = saved_ref
        except Exception:
            pass

    audio_paths: List[str] = []

    for idx, scene in enumerate(scenes):
        narration = scene.get("script_text") or scene.get("hindi_text") or ""
        raw_mp3 = os.path.join(temp_dir, f"scene_{idx + 1}_raw.mp3")
        raw_wav = os.path.join(temp_dir, f"scene_{idx + 1}_raw.wav")
        mastered_mp3 = os.path.join(temp_dir, f"scene_{idx + 1}.mp3")

        final_scene_audio = _synthesize_for_agent(
            text=narration,
            agent_cfg=agent_cfg,
            language=language,
            raw_mp3=raw_mp3,
            raw_wav=raw_wav,
            mastered_mp3=mastered_mp3,
            voice_model=voice_model,
            voicestudio_url=voicestudio_url,
            custom_voice_id=custom_voice_id,
            reference_audio_path=reference_audio_path,
            voice_speed=voice_speed,
            api_key=api_key,
        )
        audio_paths.append(final_scene_audio)

    return audio_paths
