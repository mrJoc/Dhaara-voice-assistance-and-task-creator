import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DEFAULT_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TEMP_DIR = os.path.join(BASE_DIR, "temp")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
VOICES_DIR = os.path.join(BASE_DIR, "assets", "voices")
MUSIC_DIR = os.path.join(BASE_DIR, "assets", "music")
DEFAULT_REFERENCE_VOICE = os.path.join(VOICES_DIR, "reference_rj_voice.wav")

BGM_MOODS = [
    "Auto-Detect from Script",
    "Devotional / Spiritual",
    "Emotional / Heartfelt",
    "Motivational / Inspiring",
    "Mystery / Space / Dark",
    "Calm / Ambient",
    "No Background Music",
]
DEFAULT_BGM_VOLUME = 0.10

# Ollama Local LLM Configuration
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_PRIMARY_MODEL = "qwen2.5"
OLLAMA_FALLBACK_MODEL = "llama3.2"

# Script Writer AI Models Dropdown
SCRIPT_MODELS = [
    "Google Gemini (Gemini 4 Neon / 3.8 Flash - Best Natural Hindi)",
    "Groq Llama 3.3 70B (Free API Key - Fast & Smart)",
    "Local Ollama: gemma2:9b (Best Local Hindi - ollama pull gemma2:9b)",
    "Local Ollama: qwen2.5 (Installed Local)",
]

# Open-Source OmniVoice (k2-fsa/OmniVoice) Direct Model ID
OMNIVOICE_MODEL_ID = "k2-fsa/OmniVoice"

# Open-Source Local VoiceStudio (debpalash/voiceStudio) Configuration
VOICESTUDIO_BASE_URL = "http://localhost:3900"
VOICESTUDIO_TTS_URL = f"{VOICESTUDIO_BASE_URL}/v1/audio/speech"
VOICESTUDIO_VOICES_URL = f"{VOICESTUDIO_BASE_URL}/v1/audio/voices"

# Local Fish Speech / OpenAudio API Endpoint (Optional)
FISH_SPEECH_URL = "http://127.0.0.1:8080/v1/tts"

# ComfyUI Local Video Generation Endpoint
COMFYUI_URL = "http://127.0.0.1:8188"

# Pollinations Free AI Image Endpoint
POLLINATIONS_IMAGE_URL = "https://image.pollinations.ai/prompt/{prompt}"

# Script Languages
LANGUAGES = ["Hindi", "English"]

# Video Resolutions
RESOLUTIONS = {
    "16:9 YouTube Long": (1280, 720),
    "9:16 YouTube Shorts": (720, 1280),
}

# Unified Voice Model Dropdown (Only natural Hindi/Hinglish engines)
VOICE_MODELS = [
    "Google AI Studio Gemini TTS (Best Expressive Hindi & Hinglish)",
    "Edge-TTS Neural Hindi & English (Free Unlimited Fallback)",
    "Google TTS Free (Natural Hindi & Hinglish Fallback)",
]

VOICE_ENGINES = VOICE_MODELS

# 4 Distinct Storytelling Agents (tuned for natural breaths, pauses, and vocal weight)
STORYTELLING_AGENTS = [
    {
        "label": "Agent 1: Dhaara (Aoede) - Sweet & Expressive Female",
        "vs_voice": "nova",
        "vs_instruct": "warm, sweet, expressive real Indian female conversational and storytelling voice, natural Hindi pronunciation, engaging emotional pacing",
        "vs_speed": 0.96,
        "gemini_voice": "Aoede",
        "edge_hi": "hi-IN-SwaraNeural",
        "edge_en": "en-US-AriaNeural",
        "kokoro_hi": "hf_alpha",
        "kokoro_en": "af_heart",
        "piper_hi": "hi_IN-priyamvada-medium.onnx",
        "rate": "-2%",
        "pitch": "+0Hz",
        "pitch_factor": 1.00,
    },
    {
        "label": "Agent 2: Midnight RJ - Deep & Warm Male",
        "vs_voice": "elder",
        "vs_instruct": "deep, warm, intimate midnight RJ male voice, natural audible breaths, subtle vocal fry, emotional emphasis on key words, unhurried storytelling",
        "vs_speed": 0.98,
        "gemini_voice": "Charon",
        "edge_hi": "hi-IN-MadhurNeural",
        "edge_en": "en-US-GuyNeural",
        "kokoro_hi": "hm_omega",
        "kokoro_en": "am_adam",
        "piper_hi": "hi_IN-pratham-medium.onnx",
        "rate": "+0%",
        "pitch": "+0Hz",
        "pitch_factor": 1.00,
    },
    {
        "label": "Agent 3: Documentary Narrator - Authoritative Male",
        "vs_voice": "echo",
        "vs_instruct": "rich, authoritative documentary male narrator, chest resonance, dramatic pauses, strong word emphasis, natural breathing",
        "vs_speed": 0.96,
        "gemini_voice": "Fenrir",
        "edge_hi": "hi-IN-MadhurNeural",
        "edge_en": "en-IN-PrabhatNeural",
        "kokoro_hi": "hm_psi",
        "kokoro_en": "am_michael",
        "piper_hi": "hi_IN-pratham-medium.onnx",
        "rate": "-1%",
        "pitch": "-1Hz",
        "pitch_factor": 1.00,
    },
    {
        "label": "Agent 4: Expressive Host - Clear & Natural Female",
        "vs_voice": "shimmer",
        "vs_instruct": "expressive, natural, warm female storyteller, clear diction, emotional modulation and natural breathing",
        "vs_speed": 0.97,
        "gemini_voice": "Kore",
        "edge_hi": "hi-IN-SwaraNeural",
        "edge_en": "en-IN-NeerjaNeural",
        "kokoro_hi": "hf_beta",
        "kokoro_en": "af_bella",
        "piper_hi": "hi_IN-priyamvada-medium.onnx",
        "rate": "+0%",
        "pitch": "+0Hz",
        "pitch_factor": 1.00,
    },
]

VISUAL_ENGINES = [
    "Smart Script-Matched Visuals + Motion (Free Openverse/Wikimedia/AI)",
    "Pexels Free HD Stock Videos (Free Pexels API Key)",
    "Local ComfyUI Text-to-Video",
]

DEFAULT_FPS = 24
FINAL_VIDEO_FILENAME = "final_video.mp4"
