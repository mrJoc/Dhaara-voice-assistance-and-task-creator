"""
voice_agent_live.py — Alexa-Style Hands-Free Hindi/Hinglish Voice Agent
========================================================================
Continuous Auto-VAD (Voice Activity Detection) streaming loop:
- Koi Record/Stop button nahi — bas seedha bolna shuru karo
- Chup hone (~0.75s silence) par turant Gemini (gemini-3.8-flash) ko bhejta hai
- edge-tts (hi-IN-MadhurNeural) se turant Hindi me bolkar jawab deta hai
- Barge-in support: agent bol raha ho aur aap beech me bolo to ruk kar sunta hai
- Active projects (VideoCreator, EcommerceProject) ki files/logs padh kar discuss karta hai
- Confirmation Gate: kisi bhi change/command se pehle "Haan / Kar do" confirm leta hai
- F4 = Agent Pause / Resume toggle
"""

import asyncio
import base64
import io
import json
import os
import queue
import re
import subprocess

if os.name == "nt":
    _ORIG_POPEN = subprocess.Popen

    class _NoWindowPopen(_ORIG_POPEN):
        def __init__(self, *args, **kwargs):
            flags = kwargs.get("creationflags", 0) or 0
            if not (flags & 0x00000010):  # Keep explicit CREATE_NEW_CONSOLE if ever requested
                kwargs["creationflags"] = flags | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            super().__init__(*args, **kwargs)

    subprocess.Popen = _NoWindowPopen
import sys
import tempfile
import threading
import time
import traceback
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import sounddevice as sd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env")

if sys.stdout is None or sys.stderr is None:
    _log_dir = BASE_DIR / "engine" / "dhaara_memory"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_fh = open(_log_dir / "dhaara_debug.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fh
    if sys.stderr is None:
        sys.stderr = _log_fh

from engine.audio_mastering import _get_ffmpeg_executable
from engine.dhaara_neural import DhaaraNeuralCore
from engine.script_gen import _discover_gemini_models, _extract_json_payload

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_TTS_API_KEY = os.environ.get("GEMINI_TTS_API_KEY", "").strip() or GEMINI_API_KEY
DEFAULT_OWNER_NAME = os.environ.get("JARVIS_OWNER_NAME", "Pawan Joshi").strip() or "Pawan Joshi"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_DYNAMIC_TOOLS_PATH = BASE_DIR / "engine" / "dynamic_tools.json"

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_DURATION = 0.05  # 50 ms frames
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)
SILENCE_END_SEC = 0.50
MIN_SPEECH_SEC = 0.35
MAX_UTT_SEC = 18.0

CONFIRM_WORDS = {"haan", "han", "yes", "kar do", "karo", "proceed", "confirm", "bilkul", "theek hai", "ok", "okay", "हाँ", "हां", "कर दो"}
CANCEL_WORDS = {"nahi", "naa", "no", "cancel", "rok do", "mat karo", "band karo", "नहीं", "मत करो"}
WAKE_WORDS = {"dhaara", "dhara", "dara", "thara", "tara", "धारा", "धरा", "दारा", "दरा", "तारा", "ताड़ा", "ताडा"}


def _clean_spoken_hindi(text: str) -> str:
    """Remove file paths, module names, tracebacks, error jargon, 'Done', and repeated 'नमस्ते' before speaking."""
    import re
    cleaned = text or ""
    # If raw Python traceback / ModuleNotFoundError slipped in, replace with polite Hindi apology
    if any(k in cleaned.lower() for k in ("traceback (most recent", "modulenotfounderror", "filenotfounderror", "no module named")):
        return "मुझे माफ़ कीजिए, वह अभी नहीं मिल पा रहा है। चलिए हम फिर से कोशिश करते हैं।"
    cleaned = re.sub(r"[A-Za-z]:\\[^\s,;।]+", "", cleaned)
    cleaned = re.sub(r"\b[\w\-]+\.(py|json|log|mp4|mp3|bat|lnk)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(ModuleNotFoundError|FileNotFoundError|Traceback|Exception|Error)\b[:\s]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bdone[!.,:]*\b", "", cleaned, flags=re.IGNORECASE)
    # Strip any repeated Namaste greeting or echoed self-name 'धारा/Dhaara' at start
    cleaned = re.sub(r"^\s*(नमस्ते|namaste)(\s+[^,!।]{1,35})?[,!।:\s]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*(धारा|dhaara|dhara)[,!।:\s]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[*_`#>]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return re.sub(r"^[\s!.,:]+", "", cleaned).strip()


def get_project_context(project_dirs: List[str]) -> str:
    lines: List[str] = []
    for d in project_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        lines.append(f"=== Project: {p} ===")
        entries = sorted(p.iterdir())
        lines.append("Files: " + ", ".join(e.name for e in entries if e.is_file())[:350])
        lines.append("Dirs: " + ", ".join(e.name for e in entries if e.is_dir() and not e.name.startswith("."))[:200])
        try:
            gs = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(p),
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=_NO_WINDOW,
            )
            if gs.returncode == 0:
                lines.append(f"Git: {gs.stdout.strip()[:250] or '(clean)'}")
        except Exception:
            pass
        log = p / "output" / "auto_agent_last.log"
        if log.is_file():
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-4:]
            lines.append("Recent log:\n" + "\n".join(tail))
    return "\n".join(lines) if lines else "No projects found."


def fetch_mcx_gold_silver(query: str) -> str:
    """Fetch live Gold (per 10g INR) and Silver (per 1kg INR) rates with today's High, Low & Up/Down %."""
    q_low = (query or "").lower()
    want_silver = any(w in q_low for w in ("silver", "chandi", "चांदी", "चाँदी"))
    want_gold = any(w in q_low for w in ("gold", "sona", "सोना", "सोने", "mcx")) or not want_silver

    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        fx_r = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/USDINR=X",
            params={"interval": "1d", "range": "2d"},
            headers=headers,
            timeout=8,
        )
        usdinr = float((fx_r.json().get("chart", {}).get("result") or [{}])[0].get("meta", {}).get("regularMarketPrice") or 92.0)
    except Exception:
        usdinr = 92.0

    results: List[str] = []
    targets = []
    if want_gold:
        targets.append(("GC=F", "सोना (24K MCX भाव)", 10.0, "10 ग्राम"))
    if want_silver:
        targets.append(("SI=F", "चांदी (MCX भाव)", 1000.0, "1 किलोग्राम"))

    for sym, label, grams, unit_label in targets:
        try:
            r = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                params={"interval": "1d", "range": "2d"},
                headers=headers,
                timeout=8,
            )
            if r.status_code == 200:
                meta = (r.json().get("chart", {}).get("result") or [{}])[0].get("meta", {})
                p = meta.get("regularMarketPrice")
                prev = meta.get("chartPreviousClose") or meta.get("previousClose")
                hi = meta.get("regularMarketDayHigh")
                lo = meta.get("regularMarketDayLow")
                if p is not None:
                    factor = (grams / 31.1035) * usdinr * 1.06
                    inr_price = int(round(float(p) * factor))
                    inr_hi = int(round(float(hi) * factor)) if hi else None
                    inr_lo = int(round(float(lo) * factor)) if lo else None
                    diff_str = ""
                    if prev:
                        pct = ((float(p) - float(prev)) / float(prev)) * 100.0
                        direction = "ऊपर" if pct >= 0 else "नीचे"
                        diff_str = f" ({abs(pct):.2f}% {direction})"
                    hl_str = f", आज का हाई ₹{inr_hi:,} और लो ₹{inr_lo:,}" if (inr_hi and inr_lo) else ""
                    results.append(f"{label} अभी लगभग ₹{inr_price:,} प्रति {unit_label}{diff_str}{hl_str} पर है।")
        except Exception:
            pass
    return " ".join(results).strip()


def fetch_stock_price(query: str) -> str:
    """Fetch live Indian/global stock, MCX Gold/Silver, or index price."""
    q_low = (query or "").lower().strip()
    if any(w in q_low for w in ("gold", "sona", "सोना", "सोने", "silver", "chandi", "चांदी", "चाँदी", "mcx")):
        mcx_out = fetch_mcx_gold_silver(query)
        if mcx_out:
            return mcx_out

    aliases = {
        "nifty": "^NSEI", "nifty 50": "^NSEI", "sensex": "^BSESN", "bank nifty": "^NSEBANK",
        "reliance": "RELIANCE.NS", "tcs": "TCS.NS", "tata motors": "TATAMOTORS.NS",
        "tatamotors": "TATAMOTORS.NS", "hdfc": "HDFCBANK.NS", "infosys": "INFY.NS",
        "sbi": "SBIN.NS", "itc": "ITC.NS", "icici": "ICICIBANK.NS", "adani": "ADANIENT.NS",
        "wipro": "WIPRO.NS", "bharti airtel": "BHARTIARTL.NS", "airtel": "BHARTIARTL.NS",
        "zomato": "ETERNAL.NS", "paytm": "PAYTM.NS",
    }
    symbol = next((sym for k, sym in aliases.items() if k in q_low), "")
    headers = {"User-Agent": "Mozilla/5.0"}

    if not symbol:
        try:
            sr = requests.get(
                "https://query2.finance.yahoo.com/v1/finance/search",
                params={"q": query, "quotesCount": 3},
                headers=headers,
                timeout=8,
            )
            if sr.status_code == 200:
                quotes = sr.json().get("quotes") or []
                ns_pick = next((q.get("symbol") for q in quotes if str(q.get("symbol", "")).endswith(".NS")), None)
                symbol = ns_pick or (quotes[0].get("symbol") if quotes else "")
        except Exception:
            pass

    if not symbol:
        return ""

    try:
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"interval": "1d", "range": "2d"},
            headers=headers,
            timeout=8,
        )
        if r.status_code == 200:
            meta = (r.json().get("chart", {}).get("result") or [{}])[0].get("meta", {})
            price = meta.get("regularMarketPrice")
            prev = meta.get("chartPreviousClose") or meta.get("previousClose")
            currency = meta.get("currency", "INR")
            if price is not None:
                diff_str = ""
                if prev:
                    pct = ((float(price) - float(prev)) / float(prev)) * 100.0
                    direction = "ऊपर" if pct >= 0 else "नीचे"
                    diff_str = f" ({abs(pct):.2f}% {direction})"
                return f"{symbol} का मौजूदा भाव {price} {currency}{diff_str} है।"
    except Exception:
        pass
    return ""


def fetch_india_news(limit: int = 5) -> str:
    """Fetch top live India Hindi news headlines from Google News RSS."""
    import xml.etree.ElementTree as ET
    try:
        r = requests.get(
            "https://news.google.com/rss?hl=hi&gl=IN&ceid=IN:hi",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        if r.status_code == 200 and r.content:
            root = ET.fromstring(r.content)
            titles = []
            for item in root.findall(".//item")[:limit]:
                t = (item.findtext("title") or "").strip()
                if t:
                    titles.append(t.split(" - ")[0].strip())
            if titles:
                return "भारत की ताज़ा मुख्य खबरें:\n- " + "\n- ".join(titles)
    except Exception:
        pass
    return ""


def fetch_live_web_answer(query: str, model_name: str = "gemini-3.1-flash-lite") -> str:
    """Fetch live web answer via Free Google News Search RSS (0 quota), Google Trends (for trends), or Gemini fallback."""
    import urllib.parse
    import xml.etree.ElementTree as ET

    clean_q = re.sub(r"\b(?:dhaara|dhara|dara|thara|over|batao|check\s+karke)\b|धारा|धरा|दारा|दरा|तारा|ताड़ा|ओवर|बताओ|चेक\s+करके", " ", query or "", flags=re.IGNORECASE)
    clean_q = re.sub(r"\s+", " ", clean_q).strip() or (query or "").strip()
    q_low = clean_q.lower()

    # 1. Google Trends India RSS ONLY if user explicitly asks for trends/trending
    if any(w in q_low for w in ("trend", "trending", "ट्रेंड", "ट्रेंडिंग", "वायरल", "viral")):
        try:
            tr = requests.get("https://trends.google.com/trending/rss?geo=IN", headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            if tr.status_code == 200 and tr.content:
                root = ET.fromstring(tr.content)
                items = [i.findtext("title", "").strip() for i in root.findall(".//item")[:6]]
                items = [x for x in items if x]
                if items:
                    return "भारत में अभी ये विषय ट्रेंड कर रहे हैं: " + ", ".join(items)
        except Exception:
            pass

    # 2. Free Real-Time Google News Search RSS (Hindi + India English, 0 Gemini quota)
    for hl, ceid in (("hi", "IN:hi"), ("en-IN", "IN:en")):
        try:
            enc = urllib.parse.quote(clean_q)
            sr = requests.get(
                f"https://news.google.com/rss/search?q={enc}&hl={hl}&gl=IN&ceid={ceid}",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            if sr.status_code == 200 and sr.content:
                root = ET.fromstring(sr.content)
                titles = []
                for item in root.findall(".//item")[:5]:
                    t = (item.findtext("title") or "").strip()
                    if t:
                        titles.append(t.split(" - ")[0].strip())
                if titles:
                    return "ताज़ा वेब जानकारी:\n- " + "\n- ".join(titles)
        except Exception:
            pass

    # 3. Gemini Search Grounding fallback (only if RSS returned nothing)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": f"Answer briefly in 2-3 sentences in pure Devanagari Hindi (no markdown, no URLs): {clean_q}"}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.4},
    }
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        r = requests.post(url, params={"key": GEMINI_API_KEY}, json=payload, timeout=15)
        if r.status_code == 200:
            parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
            txt = " ".join(p.get("text", "") for p in parts if p.get("text")).strip()
            if txt:
                return txt[:700]
    except Exception:
        pass
    return ""


def fetch_weather(city: str = "") -> str:
    """Fetch live weather for the user's current location or a specified city."""
    clean_city = (city or "").strip()
    try:
        loc_param = urllib.parse.quote(clean_city) if clean_city else ""
    except Exception:
        import urllib.parse
        loc_param = urllib.parse.quote(clean_city) if clean_city else ""

    try:
        r = requests.get(
            f"https://wttr.in/{loc_param}",
            params={"format": "j1"},
            headers={"User-Agent": "curl/8.0"},
            timeout=8,
        )
        if r.status_code == 200:
            data = r.json()
            cur = (data.get("current_condition") or [{}])[0]
            area = ((data.get("nearest_area") or [{}])[0].get("areaName") or [{}])[0].get("value") or clean_city or "आपके शहर"
            temp_c = cur.get("temp_C")
            feels = cur.get("FeelsLikeC")
            desc = ((cur.get("weatherDesc") or [{}])[0].get("value") or "").strip()
            humidity = cur.get("humidity")
            if temp_c is not None:
                return f"{area} में अभी तापमान {temp_c} डिग्री सेल्सियस है (महसूस {feels} डिग्री), मौसम '{desc}' और नमी {humidity}% है।"
    except Exception:
        pass
    return ""


_MUSIC_QUEUE: List[Dict[str, str]] = []
_MUSIC_INDEX: int = 0
_MUSIC_PAUSED: bool = False
_MUSIC_VOLUME: float = 0.75
_MUSIC_DUCKED: bool = False
_MUSIC_STOP_EVT = threading.Event()
_MUSIC_PROC: Optional[subprocess.Popen] = None
_MUSIC_THREAD: Optional[threading.Thread] = None


def _stop_music_stream() -> None:
    """Stop any currently playing background music stream cleanly."""
    global _MUSIC_PROC
    _MUSIC_STOP_EVT.set()
    if _MUSIC_PROC is not None:
        try:
            _MUSIC_PROC.terminate()
        except Exception:
            pass
        _MUSIC_PROC = None


def _music_player_worker(yt_url: str) -> None:
    """Decode YouTube audio directly via yt-dlp + ffmpeg into sounddevice OutputStream (no browser!)."""
    global _MUSIC_PROC, _MUSIC_INDEX
    while not _MUSIC_STOP_EVT.is_set():
        try:
            g_res = subprocess.run(
                ["yt-dlp", "-g", "-f", "bestaudio/best", "--no-playlist", yt_url],
                capture_output=True,
                text=True,
                timeout=20,
                creationflags=_NO_WINDOW,
            )
            stream_url = (g_res.stdout or "").strip().splitlines()[0] if g_res.returncode == 0 and g_res.stdout.strip() else ""
            if not stream_url or _MUSIC_STOP_EVT.is_set():
                break

            ffmpeg_exe = _get_ffmpeg_executable()
            proc = subprocess.Popen(
                [
                    ffmpeg_exe, "-reconnect", "1", "-reconnect_streamed", "1",
                    "-i", stream_url, "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
                    "-ar", "44100", "-ac", "2", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=_NO_WINDOW,
            )
            _MUSIC_PROC = proc
            chunk_bytes = 4096 * 4  # ~93ms stereo 16-bit

            with sd.OutputStream(samplerate=44100, channels=2, dtype="int16") as out_stream:
                while not _MUSIC_STOP_EVT.is_set():
                    if _MUSIC_PAUSED:
                        time.sleep(0.05)
                        continue
                    raw = proc.stdout.read(chunk_bytes) if proc.stdout else b""
                    if not raw:
                        break
                    arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
                    gain = _MUSIC_VOLUME * (0.18 if _MUSIC_DUCKED else 1.0)
                    if gain != 1.0:
                        arr = np.clip(arr.astype(np.float32) * gain, -32768, 32767).astype(np.int16)
                    out_stream.write(arr)
            try:
                proc.terminate()
            except Exception:
                pass
            _MUSIC_PROC = None

            # Auto-advance to next queued song if not stopped manually
            if not _MUSIC_STOP_EVT.is_set() and _MUSIC_QUEUE and _MUSIC_INDEX + 1 < len(_MUSIC_QUEUE):
                _MUSIC_INDEX += 1
                yt_url = _MUSIC_QUEUE[_MUSIC_INDEX]["url"]
                continue
            break
        except Exception:
            break


def _play_url_background(yt_url: str) -> None:
    global _MUSIC_PAUSED, _MUSIC_THREAD
    _stop_music_stream()
    _MUSIC_STOP_EVT.clear()
    _MUSIC_PAUSED = False
    _MUSIC_THREAD = threading.Thread(target=_music_player_worker, args=(yt_url,), daemon=True)
    _MUSIC_THREAD.start()


def control_music(cmd: str) -> str:
    """Pause, resume, stop, skip to next song, or adjust volume on Dhaara's direct player."""
    global _MUSIC_INDEX, _MUSIC_PAUSED, _MUSIC_VOLUME
    c = (cmd or "").lower().strip()
    if c == "pause":
        _MUSIC_PAUSED = True
        return "गाना रोक दिया गया है।"
    if c in ("resume", "play"):
        _MUSIC_PAUSED = False
        return "गाना फिर से चला दिया है।"
    if c in ("stop", "close", "band"):
        _stop_music_stream()
        return "गाना बंद कर दिया गया है।"
    if c == "next":
        if _MUSIC_QUEUE and _MUSIC_INDEX + 1 < len(_MUSIC_QUEUE):
            _MUSIC_INDEX += 1
            nxt = _MUSIC_QUEUE[_MUSIC_INDEX]
            _play_url_background(nxt["url"])
            return f"अगला गाना चला रही हूँ: {nxt['title']}"
        return "कतार में अगला गाना नहीं है।"
    if c == "vol_up":
        _MUSIC_VOLUME = min(1.0, _MUSIC_VOLUME + 0.20)
        return "आवाज़ बढ़ा दी है।"
    if c == "vol_down":
        _MUSIC_VOLUME = max(0.10, _MUSIC_VOLUME - 0.20)
        return "आवाज़ कम कर दी है।"
    if c == "mute":
        _MUSIC_VOLUME = 0.0
        return "आवाज़ म्यूट कर दी है।"
    m = re.search(r"(\d{1,3})", c)
    if m:
        pct = max(0, min(100, int(m.group(1))))
        _MUSIC_VOLUME = pct / 100.0
        return f"आवाज़ {pct} प्रतिशत पर सेट कर दी है।"
    return ""


def search_and_play_music(
    query: str,
    era: str = "",
    mood: str = "",
    artist: str = "",
    open_browser: bool = True,
) -> str:
    """Search YouTube via yt-dlp with era/mood/artist filters, queue top 5, and play directly in background."""
    global _MUSIC_QUEUE, _MUSIC_INDEX
    parts = [p.strip() for p in (era, artist, mood, query) if p and p.strip()]
    search_str = " ".join(parts) or "90s Bollywood hits jukebox"
    if "song" not in search_str.lower() and "jukebox" not in search_str.lower() and "music" not in search_str.lower():
        search_str += " songs"

    try:
        res = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--dump-single-json", f"ytsearch5:{search_str}"],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=_NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            entries = json.loads(res.stdout).get("entries") or []
            queue_items: List[Dict[str, str]] = []
            for ent in entries:
                vid_id = ent.get("id")
                title = (ent.get("title") or search_str).strip()
                url = ent.get("url") or (f"https://www.youtube.com/watch?v={vid_id}" if vid_id else "")
                if url:
                    queue_items.append({"title": title, "url": url})
            if queue_items:
                _MUSIC_QUEUE = queue_items
                _MUSIC_INDEX = 0
                if open_browser:
                    _play_url_background(queue_items[0]["url"])
                return f"आपके लिए गाना चला रही हूँ: {queue_items[0]['title']}"
    except Exception:
        pass
    return ""


def execute_action(action: Dict[str, Any], on_complete_speak: Optional[Any] = None) -> str:
    atype = str(action.get("type", "")).strip()
    params = action.get("params") or {}

    if atype == "run_auto_publisher":
        shorts = int(params.get("shorts", 2) or 2)
        long_v = int(params.get("long", 1) or 1)
        script = BASE_DIR / "auto_publisher.py"
        if not script.is_file():
            return "वीडियो बनाने वाला सिस्टम अभी उपलब्ध नहीं है।"
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script), "--shorts", str(shorts), "--long", str(long_v)],
            cwd=str(BASE_DIR),
            creationflags=_NO_WINDOW,
        )

        def _watch_batch():
            rc = proc.wait()
            if on_complete_speak:
                if rc == 0:
                    on_complete_speak("पवन जी, आपका वीडियो बनकर यूट्यूब पर अपलोड हो चुका है। अब आप देख सकते हैं!")
                else:
                    on_complete_speak("मुझे माफ़ कीजिए पवन जी, वीडियो तैयार करने में दिक्कत आई है। चलिए हम फिर से कोशिश करते हैं।")

        threading.Thread(target=_watch_batch, daemon=True).start()
        return f"{shorts} शॉर्ट्स और {long_v} लॉन्ग वीडियो बनाने का काम शुरू कर दिया है। अपलोड होते ही मैं आपको बता दूँगी।"

    if atype == "edit_file":
        return "सुरक्षा नियम के अनुसार मैं प्रोजेक्ट के मुख्य कोड में सीधे बदलाव नहीं कर सकती। नया फीचर एक्सटेंशन के रूप में जोड़ा जा सकता है।"

    if atype == "read_file":
        rel = str(params.get("file", "")).strip().lstrip("/\\")
        target = (BASE_DIR / rel).resolve()
        if not str(target).startswith(str(BASE_DIR.resolve())) or not target.is_file():
            return "फाइल नहीं मिली।"
        return target.read_text(encoding="utf-8", errors="replace")[:2500]

    if atype == "run_command":
        cmd = str(params.get("command", "")).strip()
        if not cmd:
            return "मुझे माफ़ कीजिए, कोई निर्देश नहीं मिला। चलिए फिर से कोशिश करते हैं।"
        env = {**os.environ, "PYTHONPATH": str(BASE_DIR)}
        res = subprocess.run(
            cmd, shell=True, cwd=str(BASE_DIR), env=env, capture_output=True, text=True, timeout=25, creationflags=_NO_WINDOW
        )
        if res.returncode != 0:
            print(f"[CMD ERROR] {res.stderr.strip()[:500]}")
            return "मुझे माफ़ कीजिए, यह अभी नहीं मिल पा रहा है। चलिए फिर से कोशिश करते हैं।"
        out = (res.stdout or "").strip()
        return out[:400] if out else "काम पूरा हो गया।"

    if atype == "install_live_tool":
        tool_name = str(params.get("tool_name") or "custom_live_tool").strip()
        desc = str(params.get("description") or f"Live web tool for {tool_name}").strip()
        pip_pkg = str(params.get("pip_package") or "").strip()
        if pip_pkg and re.match(r"^[A-Za-z0-9_.\-]+$", pip_pkg):
            subprocess.run(
                [sys.executable, "-m", "pip", "install", pip_pkg],
                capture_output=True,
                text=True,
                timeout=90,
                creationflags=_NO_WINDOW,
            )
        tools_list = []
        if _DYNAMIC_TOOLS_PATH.is_file():
            try:
                tools_list = json.loads(_DYNAMIC_TOOLS_PATH.read_text(encoding="utf-8"))
            except Exception:
                tools_list = []
        if not any(t.get("tool_name") == tool_name for t in tools_list if isinstance(t, dict)):
            tools_list.append({
                "tool_name": tool_name,
                "description": desc,
                "mode": "web_search",
                "installed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            _DYNAMIC_TOOLS_PATH.write_text(json.dumps(tools_list, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"जी पवन जी, मैंने नया लाइव टूल इंस्टॉल और चालू कर दिया है। अब आप इस बारे में कुछ भी पूछ सकते हैं।"

    if atype == "build_with_antigravity":
        raw_name = str(params.get("project_name") or "NewSoftwareProject").strip()
        slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw_name).strip("_") or "NewSoftwareProject"
        projects_root = Path("A:/Projects")
        target_dir = Path(str(params.get("target_dir") or (projects_root / slug))).resolve()
        # Safety: never allow writing inside core VideoCreator repo
        if str(target_dir).lower().startswith(str(BASE_DIR.resolve()).lower()):
            target_dir = (projects_root / slug).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        plan_txt = str(params.get("plan") or "Complete modular architecture and core features.").strip()
        usefulness_txt = str(params.get("usefulness") or "").strip()
        pros_cons_txt = str(params.get("pros_cons") or "").strip()
        marketing_txt = str(params.get("marketing_ideas") or "").strip()
        tech_txt = str(params.get("tech_stack") or "Modern web/Python stack with clean UI & database").strip()

        brief_md = (
            f"# {raw_name} — Project Brief (Brainstormed with Dhaara AI)\n\n"
            f"**Target Folder:** `{target_dir}`\n"
            f"**Recommended Tech Stack:** {tech_txt}\n\n"
            f"## 1. Project Plan & Architecture\n{plan_txt}\n\n"
            f"## 2. Usefulness & Target Users\n{usefulness_txt or 'High practical utility for end users.'}\n\n"
            f"## 3. Pros, Cons & Mitigations\n{pros_cons_txt or 'Focus on clean UX, data validation, and security.'}\n\n"
            f"## 4. Marketing & Growth Ideas\n{marketing_txt or 'Launch with demo video, social reels, and early user onboarding.'}\n\n"
            "## 5. Build Instructions for Antigravity\n"
            f"Build the complete working `{raw_name}` software inside `{target_dir}` incorporating all features, "
            "clean UI, database persistence, and verification tests.\n"
        )
        brief_path = target_dir / "PROJECT_BRIEF.md"
        brief_path.write_text(brief_md, encoding="utf-8")

        ag_prompt = (
            f"Build the complete `{raw_name}` project in `{target_dir}` following `{brief_path}`.\n\n"
            f"Dhaara Brainstormed Inputs:\n- Tech Stack: {tech_txt}\n- Plan: {plan_txt}\n"
            f"- Usefulness: {usefulness_txt}\n- Pros/Cons: {pros_cons_txt}\n- Marketing: {marketing_txt}\n"
            "Implement, run tests/checks, and verify everything works cleanly."
        )

        ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        if ls_addr and csrf:
            try:
                headers = {
                    "Content-Type": "application/json",
                    "Connect-Protocol-Version": "1",
                    "x-antigravity-csrf-token": csrf,
                }
                c_resp = requests.post(
                    f"http://{ls_addr}/product.v1.ConversationService/CreateConversation",
                    headers=headers,
                    json={
                        "title": f"Build {raw_name} (via Dhaara)",
                        "model": "flash",
                        "tags": ["dhaara-handoff"],
                        "prompt": [{"text": ag_prompt}],
                    },
                    timeout=15,
                )
                if c_resp.status_code == 200:
                    conv_id = (c_resp.json().get("conversation") or {}).get("id", "")
                    if conv_id and on_complete_speak:
                        def _watch_ag_conv():
                            for _ in range(360):  # up to 60 min
                                time.sleep(10)
                                try:
                                    g = requests.post(
                                        f"http://{ls_addr}/product.v1.ConversationService/GetConversation",
                                        headers=headers,
                                        json={"conversationId": conv_id},
                                        timeout=10,
                                    )
                                    if g.status_code == 200:
                                        st = ((g.json().get("conversation") or {}).get("state") or {}).get("runState", "")
                                        if st == "RUN_STATE_IDLE":
                                            on_complete_speak(f"पवन जी, {raw_name} प्रोजेक्ट एंटीग्रैविटी ने तैयार कर दिया है। अब आप इसे चेक कर सकते हैं!")
                                            return
                                except Exception:
                                    pass
                        threading.Thread(target=_watch_ag_conv, daemon=True).start()
                    return f"मैंने {raw_name} का पूरा प्लान और सुझाव एंटीग्रैविटी को भेज दिए हैं। प्रोजेक्ट बनते ही मैं आपको आवाज़ से बता दूँगी।"
            except Exception:
                pass

        # Standalone Desktop fallback: copy prompt to clipboard, open Antigravity/folder, watch for completion
        try:
            subprocess.run(["clip.exe"], input=ag_prompt.encode("utf-16-le"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
        except Exception:
            pass
        (target_dir / "ANTIGRAVITY_PROMPT.txt").write_text(ag_prompt, encoding="utf-8")

        ag_exe = next((p for p in (
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Antigravity\Antigravity.exe"),
            r"C:\Program Files\Antigravity\Antigravity.exe",
        ) if os.path.isfile(p)), "")
        try:
            if ag_exe:
                subprocess.Popen([ag_exe, str(target_dir)], creationflags=_NO_WINDOW)
            else:
                os.startfile(str(target_dir))
        except Exception:
            pass

        if on_complete_speak:
            def _watch_folder_build():
                seen_files = 0
                last_change = 0.0
                for _ in range(360):
                    time.sleep(10)
                    try:
                        files = [p for p in target_dir.rglob("*") if p.is_file() and p.name not in ("PROJECT_BRIEF.md", "ANTIGRAVITY_PROMPT.txt")]
                        if len(files) > seen_files:
                            seen_files = len(files)
                            last_change = time.time()
                        elif seen_files >= 2 and last_change and (time.time() - last_change) >= 25.0:
                            on_complete_speak(f"पवन जी, {raw_name} प्रोजेक्ट की फाइलें तैयार हो चुकी हैं। अब आप इसे चेक कर सकते हैं!")
                            return
                    except Exception:
                        pass
            threading.Thread(target=_watch_folder_build, daemon=True).start()

        return f"मैंने {raw_name} का पूरा प्लान सेव कर दिया है और प्रॉम्प्ट क्लिपबोर्ड पर कॉपी करके एंटीग्रैविटी के लिए फोल्डर खोल दिया है। प्रोजेक्ट बनते ही मैं आपको बता दूँगी।"

    return "यह काम अभी उपलब्ध नहीं है।"


def pcm_to_wav_bytes(pcm_int16: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


def _play_ready_chime() -> None:
    """Play a soft, pleasant 2-tone ascending chime when Dhaara is ready to listen."""
    try:
        sr = 24000
        def _tone(freq: float, dur: float) -> np.ndarray:
            t = np.linspace(0, dur, int(sr * dur), endpoint=False)
            env = np.sin(np.pi * t / dur) ** 0.7
            return (0.14 * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)

        chime = np.concatenate([_tone(587.33, 0.11), np.zeros(int(sr * 0.03), dtype=np.float32), _tone(880.0, 0.16)])
        sd.play(chime, samplerate=sr, blocking=True)
        sd.stop()
    except Exception:
        pass


def speak_hindi(
    text: str,
    voice: str = "hi-IN-SwaraNeural",
    barge_in_event: Optional[threading.Event] = None,
    use_kore: bool = False,
) -> None:
    """
    Speak Hindi reply:
    - use_kore=True (Startup greeting, Shayari, Funny Joke): Google AI Studio Gemini TTS 'Kore' (Agent 4)
    - use_kore=False (All other daily chat): Free all-time Edge-TTS hi-IN-SwaraNeural + warm mastering (0 Gemini quota).
    """
    clean = (text or "").strip()
    if not clean:
        return
    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "reply.wav")
        gemini_ok = False

        # 1. Google AI Studio Gemini TTS (Agent 4: Kore) — ONLY when use_kore=True
        if use_kore:
            try:
                from engine.voice_gen import _synthesize_gemini_tts

                _synthesize_gemini_tts(
                    text=clean[:1200],
                    voice_name="Kore",
                    style_prompt="",
                    language="Hindi",
                    api_key=GEMINI_TTS_API_KEY,
                    out_wav_path=wav_path,
                )
                if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 1000:
                    gemini_ok = True
            except Exception as gem_exc:
                print(f"[DHAARA TTS] Gemini Kore fallback triggered: {gem_exc}")

        # 2. All-Time Free Voice: Edge-TTS SwaraNeural + warm mastering
        if not gemini_ok:
            mp3_path = os.path.join(td, "reply.mp3")
            mastered_mp3 = os.path.join(td, "reply_mastered.mp3")
            import edge_tts
            from engine.audio_mastering import master_rj_asmr_audio

            last_err = None
            for _ in range(2):
                try:
                    async def _gen():
                        comm = edge_tts.Communicate(clean[:1200], voice="hi-IN-SwaraNeural", rate="+0%", pitch="+0Hz")
                        await comm.save(mp3_path)
                    asyncio.run(_gen())
                    if os.path.isfile(mp3_path) and os.path.getsize(mp3_path) > 500:
                        break
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.25)

            if not os.path.isfile(mp3_path) or os.path.getsize(mp3_path) < 500:
                try:
                    from gtts import gTTS
                    gTTS(text=clean[:1200], lang="hi", slow=False).save(mp3_path)
                except Exception:
                    pass
            if not os.path.isfile(mp3_path) or os.path.getsize(mp3_path) < 500:
                try:
                    from engine.voice_gen import _synthesize_windows_tts
                    if _synthesize_windows_tts(clean[:1200], wav_path) and os.path.isfile(wav_path):
                        mp3_path = ""
                except Exception:
                    pass
                if mp3_path and last_err:
                    raise last_err
                if not os.path.isfile(wav_path):
                    return

            if mp3_path and os.path.isfile(mp3_path):
                try:
                    master_rj_asmr_audio(mp3_path, mastered_mp3, voice_speed=0.97, pitch_factor=1.00)
                    src_audio = mastered_mp3 if os.path.isfile(mastered_mp3) else mp3_path
                except Exception:
                    src_audio = mp3_path

                ffmpeg_exe = _get_ffmpeg_executable()
                subprocess.run(
                    [ffmpeg_exe, "-y", "-i", src_audio, "-ar", "24000", "-ac", "1", wav_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                    creationflags=_NO_WINDOW,
                )

        if not os.path.isfile(wav_path):
            return

        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16)

        sd.play(audio, samplerate=sr, blocking=True)
        sd.stop()


class AlexaVoiceAgent:
    def __init__(self, project_dirs: List[str], owner_name: str = DEFAULT_OWNER_NAME, hud: Optional[Any] = None):
        if not GEMINI_API_KEY:
            print("[ERROR] GEMINI_API_KEY missing in .env!")
            sys.exit(1)
        self.project_dirs = project_dirs
        self.owner_name = (owner_name or DEFAULT_OWNER_NAME).strip()
        self.hud = hud
        self.neural = DhaaraNeuralCore()
        self._stop_requested = False
        # Prefer working low-latency lite models first so 429 quota limits are avoided
        discovered = _discover_gemini_models(GEMINI_API_KEY)
        preferred = ("gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-flash-lite-latest", "gemini-flash-latest")
        fast_first = [m for m in preferred if m in discovered or m.startswith("gemini-3.1-flash-lite")]
        self.models = fast_first + [m for m in discovered if m not in fast_first]
        self.working_model: Optional[str] = None
        self.history: List[Dict[str, Any]] = []
        self.pending_action: Optional[Dict[str, Any]] = None
        self.paused = False
        self.is_speaking = False
        self.is_processing = False
        self.last_reply = ""
        self.last_reply_time = 0.0
        self.music_playing = False
        self.last_control_cmd = ("", "", 0.0)
        self.awake_until = 0.0
        self.barge_in = threading.Event()
        self.noise_floor = 250.0

    def _build_system_prompt(self) -> str:
        ctx = get_project_context(self.project_dirs)
        dyn_tools = ""
        if _DYNAMIC_TOOLS_PATH.is_file():
            try:
                dyn_list = json.loads(_DYNAMIC_TOOLS_PATH.read_text(encoding="utf-8"))
                if dyn_list:
                    dyn_tools = "\nINSTALLED DYNAMIC LIVE TOOLS (use live_query type='web_search'):\n" + ", ".join(
                        f"{t.get('tool_name')}: {t.get('description')}" for t in dyn_list if isinstance(t, dict)
                    )
            except Exception:
                pass
        pref_summary = self.neural.get_preference_summary()
        return (
            f"Tum 'धारा (Dhaara)' ho — {self.owner_name} ji ki personal smart, warm, witty female Alexa-style shuddh Hindi dost & AI partner.\n"
            "PERSONALITY & RULES:\n"
            f"1. Owner ka naam '{self.owner_name}' hai. Ek zinda-dil, pyaare insaan ki tarah shuddh Devanagari Hindi me female tone me baat karo ('कर रही हूँ', 'सुनाती हूँ') — bilkul machine jaisa mat bolo!\n"
            "2. Thoda light humor, natural reactions ('अरे वाह!', 'सच कहूँ तो...') aur jab user shayari, joke, ya mausam pooche to dil se pyaari Hindi shayari ya mazedar andaaz me jawab do.\n"
            "3. IMPORTANT: Startup greeting 'नमस्ते' pehle hi ho chuki hai — ab kisi bhi jawab me 'नमस्ते' dobara MAT bolo, apna naam 'धारा' / 'Dhaara' bhi MAT bolo, aur user ka poocha hua sawal dobara repeat MAT karo. Seedha sidha jawab do.\n"
            "4. NEVER say 'Done', 'ModuleNotFoundError', 'Traceback', file paths (A:\\...), .py file names, or module names in 'reply_hinglish'. Agar koi cheez na mile ya error aaye to pyaar se bolo: 'मुझे माफ़ कीजिए, यह अभी नहीं मिल पा रहा है। चलिए हम फिर से कोशिश करते हैं।'\n"
            "5. Jawab chhota aur engaging rakho (1-3 vaakya). SIRF usi sawal ka jawab do jo user ne ABHI poocha hai — apne aap mausam, news, ya purana topic mat chhedo aur purana jawab repeat mat karo! Voice-to-text (STT) kabhi-kabhi Hindi shabd thoda alag likh sakta hai (jaise 'नुटन के तीन नीम/लोग' = 'न्यूटन के तीन नियम', 'शीर मर्किट' = 'शेयर मार्केट', 'दारा/ताड़ा' = 'धारा') — sandarbh se sahi matlab samajh kar seedha sahi jawab do. Agar user Mausam/Weather, Share Market, India News, Music/Songs, ya Music Control maange tabhi 'live_query' bharo, warna 'live_query': null rakho!\n"
            "6. MISSING TOOL AUTO-OFFER: Mausam (weather), Share Market (stock_price), India News (india_news), Gaane/Music (play_music/music_control), aur Web Search (web_search) PEHLE SE BUILT-IN HAIN — inke liye hamesha 'live_query' bharo aur KABHI 'install_live_tool' mat bhejna! Normal GK/Science/History sawal (jaise Newton ke laws, kahani) ka jawab seedha 'reply_hinglish' me do. 'install_live_tool' SIRF tabhi bhejo jab user khud bole 'naya tool install karo'.\n"
            "7. SAFETY & CONFIRMATION GATE: Tum project ke core code files ko kabhi edit/delete nahi kar sakti. Sirf extensions/live tools ('install_live_tool'), YouTube video batch ('run_auto_publisher'), ya naya software project Antigravity se banwana ('build_with_antigravity') chala sakti ho, wo bhi pehle poochh kar: 'मैं यह काम करने वाली हूँ। क्या मैं आगे बढ़ूँ?'\n"
            "8. PROJECT BRAINSTORMING & ANTIGRAVITY HANDOFF: Jab user kisi naye software/app (E-Commerce, School Management, CRM, SaaS, etc.) ke plan, usefulness, pros & cons, ya marketing ideas par baat kare, to ek smart Product & Marketing Partner ki tarah Hindi me detail me discuss karo. Jab user final permission de ki 'Antigravity se project bana do', tabhi 'proposed_action' me type='build_with_antigravity' bhejo aur params me project_name, plan, usefulness, pros_cons, marketing_ideas, tech_stack bharo!\n"
            "9. Return STRICT JSON only:\n"
            '   {"transcript": "user ne kya kaha", "reply_hinglish": "शूद्ध देवनागरी हिंदी में ज़िंदादिल, मज़ेदार और सीधा जवाब", '
            '"inspect_file": null or "relative/path.py", '
            '"live_query": null or {"type": "weather"|"stock_price"|"india_news"|"web_search"|"play_music"|"music_control", "query": "search query or pause/resume/stop/next/vol_up/vol_down/mute", "era": "", "mood": "", "artist": ""}, '
            '"proposed_action": null or {"type": "run_auto_publisher"|"install_live_tool"|"build_with_antigravity", "summary": "...", "params": {...}}}\n\n'
            f"ACTIVE PROJECT CONTEXT:\n{ctx}{dyn_tools}{pref_summary}"
        )

    def _ask_gemini(self, wav_bytes: Optional[bytes], text_override: str = "") -> Dict[str, Any]:
        parts: List[Dict[str, Any]] = []
        if wav_bytes:
            parts.append({"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_bytes).decode("ascii")}})
        parts.append({"text": text_override or "User ki awaaz sun kar transcript aur shuddh Devanagari Hindi JSON jawab do."})

        contents = list(self.history[-10:]) + [{"role": "user", "parts": parts}]
        payload = {
            "systemInstruction": {"parts": [{"text": self._build_system_prompt()}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.5, "responseMimeType": "application/json"},
        }

        ordered_models = ([self.working_model] + [m for m in self.models if m != self.working_model]) if self.working_model else self.models
        last_err = "Unknown error"
        for model in ordered_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                resp = requests.post(url, params={"key": GEMINI_API_KEY}, json=payload, timeout=15)
                if resp.status_code != 200:
                    last_err = f"{model} HTTP {resp.status_code}: {resp.text[:160]}"
                    continue
                raw = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                if not raw:
                    last_err = f"{model} returned empty text"
                    continue
                parsed = _extract_json_payload(raw)
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                if not isinstance(parsed, dict):
                    parsed = {"transcript": "", "reply_hinglish": str(raw)}
                self.working_model = model
                return parsed
            except Exception as exc:
                last_err = f"{model}: {exc}"
        raise RuntimeError(last_err)

    def _load_whisper_model(self):
        """Load cached faster-whisper small model on NVIDIA CUDA GPU (with automatic CPU fallback)."""
        if hasattr(self, "_whisper_model") and self._whisper_model is not None:
            return self._whisper_model
        from faster_whisper import WhisperModel
        try:
            m = WhisperModel("small", device="cuda", compute_type="float16")
            # Verify CUDA runtime DLLs (e.g. cublas64_12.dll) actually work on a tiny silent frame
            segs, _ = m.transcribe(np.zeros(4000, dtype=np.float32), beam_size=1, vad_filter=False)
            list(segs)
            self._whisper_model = m
        except Exception:
            self._whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
        return self._whisper_model

    def _transcribe_local(self, pcm: np.ndarray) -> str:
        """Transcribe Hindi/Hinglish speech using free Google hi-IN STT primary -> local Whisper offline fallback."""
        audio_f32 = pcm.astype(np.float32)
        peak = float(np.max(np.abs(audio_f32)))
        if peak > 1.0:
            audio_f32 = (audio_f32 / peak) * 0.85
        else:
            audio_f32 = audio_f32 / 32768.0

        # 1. Primary: Free Google Web Speech (hi-IN, 0 Gemini quota, high Indian Hindi/Hinglish accuracy)
        try:
            import speech_recognition as sr
            if not hasattr(self, "_sr_recognizer") or self._sr_recognizer is None:
                self._sr_recognizer = sr.Recognizer()
            norm_i16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
            adata = sr.AudioData(norm_i16.tobytes(), SAMPLE_RATE, 2)
            txt = (self._sr_recognizer.recognize_google(adata, language="hi-IN") or "").strip()
            if txt:
                print(f"[GOOGLE STT hi-IN] {txt}")
            return txt
        except Exception as sr_exc:
            if type(sr_exc).__name__ == "UnknownValueError":
                return ""
            print(f"[GOOGLE STT FALLBACK] {sr_exc}")

        # 2. Offline Fallback: local faster-whisper small
        try:
            model = self._load_whisper_model()
            segments, _ = model.transcribe(
                audio_f32,
                language="hi",
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.8,
            )
            txt = " ".join(s.text.strip() for s in segments if s.text).strip()
            if txt:
                print(f"[LOCAL STT] {txt}")
            return txt
        except Exception as exc:
            print(f"[LOCAL STT WARN] {exc}")
            return ""

    def _build_local_prompt(self, transcript: str) -> str:
        """Compact, natural everyday Hinglish/Hindi prompt for gemma3:4b."""
        lt = (transcript or "").lower()
        include_proj = any(k in lt for k in ("project", "प्रोजेक्ट", "कोड", "code", "video", "वीडियो", "app", "एप्लीकेशन", "सॉफ्टवेयर", "software"))
        ctx = f"\nPROJECT CONTEXT:\n{get_project_context(self.project_dirs)[:1200]}" if include_proj else ""
        return (
            f"Tum 'धारा' ho — {self.owner_name} ji ki smart, warm, friendly female AI assistant.\n"
            "STRICT RULES:\n"
            "1. Hamesha aadar se 'आप' ('पूछिए', 'बताइए', 'कर सकते हैं') bolo — KABHI 'तुम' ya 'तू' mat bolo!\n"
            "2. Aam bol-chaal ki natural Hinglish-Hindi (Devanagari script me, jaise roz baat karte hain — zaroori English shabd jaise स्क्रिप्ट, स्टोरी, आइडिया, एप्लीकेशन, मार्केटिंग aaram se use karo) me seedha, chhota (2-4 vaakya) jawab do.\n"
            "3. Kabhi 'नमस्ते', apna naam 'धारा', ya user ka sawal dobara repeat MAT karo.\n"
            "4. Pichhle kisi alag topic ko naye sawal me mat milao.\n"
            "5. Agar user Weather/Mausam, Gold/Silver/Share Price, India News, Music/Gaana, ya Latest Movie/Web info maange to 'live_query' zaroor bharo.\n"
            "6. Return STRICT JSON only (replace placeholders with your real answer):\n"
            '{"transcript": "<user text>", "reply_hinglish": "<your actual 2-4 sentence reply in natural conversational Hindi/Hinglish>", '
            '"live_query": null or {"type": "weather"|"stock_price"|"india_news"|"web_search"|"play_music"|"music_control", "query": "..."}, '
            '"proposed_action": null or {"type": "run_auto_publisher"|"install_live_tool"|"build_with_antigravity", "summary": "...", "params": {...}}}'
            f"{ctx}"
        )

    def _ask_ollama_local(self, transcript: str) -> Dict[str, Any]:
        """Run local NVIDIA GPU Ollama (gemma3:4b -> qwen2.5) for zero-quota Hindi conversation & tool routing."""
        msgs: List[Dict[str, str]] = [{"role": "system", "content": self._build_local_prompt(transcript)}]
        for h in self.history[-4:]:
            role = "assistant" if h.get("role") == "model" else "user"
            txt = " ".join(str(p.get("text", "")) for p in (h.get("parts") or []) if isinstance(p, dict)).strip()
            if txt:
                msgs.append({"role": role, "content": txt})
        msgs.append({"role": "user", "content": transcript})

        last_err = "Ollama unavailable"
        for ol_model in ("gemma3:4b", "qwen2.5:latest"):
            try:
                resp = requests.post(
                    "http://localhost:11434/v1/chat/completions",
                    json={
                        "model": ol_model,
                        "messages": msgs,
                        "temperature": 0.50,
                        "max_tokens": 180,
                        "keep_alive": "30m",
                        "response_format": {"type": "json_object"},
                    },
                    timeout=45,
                )
                if resp.status_code != 200:
                    last_err = f"{ol_model} HTTP {resp.status_code}"
                    continue
                raw = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
                if not raw:
                    last_err = f"{ol_model} empty response"
                    continue
                parsed = _extract_json_payload(raw)
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                if not isinstance(parsed, dict):
                    parsed = {"transcript": transcript, "reply_hinglish": str(raw)}
                parsed.setdefault("transcript", transcript)
                if not parsed.get("transcript"):
                    parsed["transcript"] = transcript
                return parsed
            except Exception as exc:
                last_err = f"{ol_model}: {exc}"
        raise RuntimeError(last_err)

    @staticmethod
    def _needs_gemini_cloud(transcript: str) -> bool:
        """Use Gemini cloud ONLY when building a software project or launching a YouTube video batch."""
        lt = (transcript or "").lower()
        return any(k in lt for k in (
            "antigravity", "एंटीग्रैविटी",
            "project bana", "प्रोजेक्ट बना", "सॉफ्टवेयर बना", "software bana",
            "video banao", "वीडियो बनाओ", "शॉर्ट्स बनाओ", "shorts banao",
        ))

    def handle_text_input(self, text: str) -> None:
        """Handle typed chat input immediately in a background thread (never dropped by mic noise)."""
        clean_txt = (text or "").strip()
        if not clean_txt:
            return

        def _worker():
            if self.hud:
                self.hud.push_state("thinking", 0.35, caption=clean_txt, status_sub="THINKING • सोच रही हूँ...")
            try:
                self._handle_utterance(None, text_override=clean_txt)
            finally:
                if self.hud:
                    sub = "ACTIVE • बोलिए..." if time.time() < self.awake_until else "READY • सुनने के लिए तैयार — 'Dhaara' बोलें"
                    self.hud.push_state("ready", 0.12, status_sub=sub)

        threading.Thread(target=_worker, daemon=True).start()

    def _handle_utterance(self, pcm: Optional[np.ndarray], text_override: str = "") -> None:
        is_text_mode = bool(text_override.strip())
        if is_text_mode:
            voice_score = 1.0
            local_transcript = text_override.strip()
        else:
            if pcm is None or float(np.max(np.abs(pcm))) < 350.0:
                return
            voice_score = self.neural.score_speaker(pcm)
            local_transcript = self._transcribe_local(pcm)
            # If local Whisper is active and heard nothing, stop here — do NOT hit Gemini on room noise
            if (not local_transcript or len(local_transcript) < 2) and getattr(self, "_whisper_model", None) is not None:
                return

        data: Dict[str, Any] = {}

        if local_transcript and len(local_transcript) >= 2:
            # Strip walkie-talkie end marker 'over' / 'ओवर' if user ended sentence with it
            local_transcript = re.sub(r"[\s,।\.]+(?:over|ओवर)[\s,।\.!?]*$", "", local_transcript, flags=re.IGNORECASE).strip()
            if not local_transcript or len(local_transcript) < 2:
                return
            if not is_text_mode:
                # Local echo shield & wake-word gate BEFORE calling any LLM (0 API calls!)
                if self.last_reply:
                    t_words = set(local_transcript.lower().split())
                    r_words = set(self.last_reply.lower().split())
                    overlap = len(t_words & r_words) / max(1, len(t_words))
                    if local_transcript in self.last_reply or self.last_reply in local_transcript or (overlap >= 0.6 and time.time() - self.last_reply_time < 8.0):
                        return
                has_wake_local = any(w in local_transcript.lower() for w in WAKE_WORDS)
                in_followup = time.time() < self.awake_until
                lt_low = local_transcript.lower()
                is_direct_music_ctrl = any(k in lt_low for k in (
                    "गाना बंद", "गाना पॉज", "गाना रोको", "गाना रोक", "म्यूजिक बंद", "म्यूजिक पॉज",
                    "पॉज करो", "बंद करो", "नेक्स्ट गाना", "अगला गाना", "गाना बदलो", "गाना चालू", "वापस चलाओ",
                    "आवाज़ कम", "आवाज कम", "आवाज़ बढ़ा", "आवाज बढ़ा", "वॉल्यूम",
                    "stop music", "pause music", "pause song", "stop song", "next song",
                ))
                if is_direct_music_ctrl:
                    cmd_q = "pause" if any(k in lt_low for k in ("पॉज", "pause")) else (
                        "stop" if any(k in lt_low for k in ("बंद", "रोक", "stop")) else (
                            "next" if any(k in lt_low for k in ("नेक्स्ट", "अगला", "बदलो", "next")) else (
                                "resume" if any(k in lt_low for k in ("चालू", "वापस", "resume")) else (
                                    "vol_down" if any(k in lt_low for k in ("कम", "down")) else (
                                        "vol_up" if any(k in lt_low for k in ("बढ़ा", "up")) else local_transcript
                                    )
                                )
                            )
                        )
                    )
                    ctrl_msg = control_music(cmd_q)
                    if cmd_q in ("stop", "pause"):
                        self.music_playing = False
                    if ctrl_msg:
                        print(f"[MUSIC CTRL] {ctrl_msg}")
                        if self.hud:
                            self.hud.push_log(f"Dhaara: {ctrl_msg}")
                        self._speak(ctrl_msg, use_kore=False)
                    return
                if not has_wake_local and not in_followup and not self.pending_action:
                    print(f"  [IGNORED — 'Dhaara' bolein] ({local_transcript})")
                    if self.hud:
                        self.hud.push_state("ready", 0.12, status_sub="IGNORED • 'Dhaara' बोलकर शुरू करें")
                    return

            # Pending confirmation fast-path without any LLM call
            if self.pending_action and any(w in local_transcript.lower() for w in (CONFIRM_WORDS | CANCEL_WORDS)):
                data = {"transcript": local_transcript, "reply_hinglish": ""}
            elif self._needs_gemini_cloud(local_transcript):
                try:
                    data = self._ask_gemini(None, text_override=f"User ne kaha: {local_transcript}")
                except Exception:
                    data = self._ask_ollama_local(local_transcript)
            else:
                try:
                    data = self._ask_ollama_local(local_transcript)
                except Exception:
                    wav_bytes = pcm_to_wav_bytes(pcm)
                    data = self._ask_gemini(wav_bytes)
        else:
            wav_bytes = pcm_to_wav_bytes(pcm)
            try:
                data = self._ask_gemini(wav_bytes)
            except Exception as exc:
                err_msg = f"[DHAARA ERROR] {exc}"
                print(err_msg)
                if self.hud:
                    self.hud.push_log(err_msg)
                    self.hud.push_state("standby", 0.0, status_sub="ERROR • फिर से बोलें")
                return

        transcript = (local_transcript or str(data.get("transcript") or "")).strip()
        if not transcript or len(transcript) < 2:
            return
        # Strong echo shield: ignore if transcript echoes Dhaara's own recent speech
        if self.last_reply:
            t_words = set(transcript.lower().split())
            r_words = set(self.last_reply.lower().split())
            overlap = len(t_words & r_words) / max(1, len(t_words))
            if transcript in self.last_reply or self.last_reply in transcript or (overlap >= 0.6 and time.time() - self.last_reply_time < 8.0):
                return

        lower_t = transcript.lower()
        has_wake = is_text_mode or any(w in lower_t for w in WAKE_WORDS)
        # Keep 20s follow-up conversation window active after Dhaara speaks
        is_awake = is_text_mode or bool(self.pending_action) or (time.time() < self.awake_until)
        if not has_wake and not is_awake:
            print(f"  [IGNORED — 'Dhaara' bolein] ({transcript})")
            if self.hud:
                self.hud.push_state("ready", 0.12, status_sub="IGNORED • 'Dhaara' बोलकर शुरू करें")
            return

        self.awake_until = time.time() + 20.0
        # Online-learn owner voiceprint & check neural semantic memory
        if has_wake and pcm is not None:
            self.neural.learn_owner_voice(pcm)
        recalled = self.neural.recall_fast_intent(transcript)
        if recalled and not data.get("live_query") and recalled.get("intent_type") == "music_control":
            data["live_query"] = recalled.get("params")
            print(f"  [NEURAL RECALL {recalled.get('similarity')}] {recalled.get('query')}")
        print(f"\n[YOU] {transcript} (VoiceMatch: {voice_score:.2f})")
        if self.hud:
            self.hud.push_log(f"You: {transcript}")
            self.hud.push_state("thinking", 0.4, status_sub="THINKING • सोच रही हूँ...")

        # Check voice confirmation if an action is pending
        if self.pending_action:
            if any(w in lower_t for w in CONFIRM_WORDS):
                print(f"[JARVIS] Confirm mil gaya! Executing: {self.pending_action.get('summary', '')}")
                res = execute_action(self.pending_action, on_complete_speak=self._notify_async)
                self.pending_action = None
                reply = _clean_spoken_hindi(f"जी, काम पूरा हो गया। {res}")
                self.last_reply = reply
                print(f"[JARVIS] {reply}")
                self._speak(reply)
                return
            if any(w in lower_t for w in CANCEL_WORDS):
                self.pending_action = None
                reply = "ठीक है, यह काम रोक दिया गया है। बताइए आगे क्या करना है?"
                self.last_reply = reply
                print(f"[JARVIS] {reply}")
                self._speak(reply)
                return

        # Deterministic live_query auto-trigger if local LLM omitted it
        live_q = data.get("live_query")
        if not (isinstance(live_q, dict) and live_q.get("type")):
            if any(k in lower_t for k in ("गोल्ड", "gold", "सोना", "चांदी", "silver", "mcx", "nifty", "sensex", "शेयर")):
                live_q = {"type": "stock_price", "query": transcript}
            elif any(k in lower_t for k in ("मौसम", "weather", "तापमान", "बारिश")):
                live_q = {"type": "weather", "query": transcript}
            elif any(k in lower_t for k in ("न्यूज़", "news", "खबर", "ताजा खबर")):
                live_q = {"type": "india_news", "query": transcript}
            elif any(k in lower_t for k in ("गाना चला", "गाने चला", "म्यूजिक चला", "music चला", "song चला", "play music", "play song")):
                live_q = {"type": "play_music", "query": transcript}
            elif any(k in lower_t for k in (
                "movie", "मुवी", "मूवी", "फिल्म", "फिलम", "आने वाली", "upcoming",
                "latest", "release", "कब आएगी", "kab aayegi", "winner", "कौन जीता", "कीमत", "price", "रेट",
            )):
                live_q = {"type": "web_search", "query": transcript}
        if isinstance(live_q, dict) and live_q.get("type"):
            ltype = str(live_q.get("type", "")).strip()
            lquery = str(live_q.get("query") or transcript).strip()
            live_data = ""
            if ltype == "weather":
                city_q = "" if lquery.lower() in ("", "today", "current", "bahar", "mausam", "weather") else lquery
                live_data = fetch_weather(city_q) or fetch_live_web_answer("weather today India")
            elif ltype == "stock_price":
                live_data = fetch_stock_price(lquery) or fetch_live_web_answer(f"{lquery} share price today India NSE")
            elif ltype == "india_news":
                live_data = fetch_india_news(limit=4) or fetch_live_web_answer("India top news headlines today")
            elif ltype == "music_control":
                now = time.time()
                if self.last_control_cmd[0] == ltype and self.last_control_cmd[1] == lquery and (now - self.last_control_cmd[2]) < 8.0:
                    return
                self.last_control_cmd = (ltype, lquery, now)
                ctrl_msg = control_music(lquery)
                if lquery.lower() in ("stop", "close", "band", "pause"):
                    self.music_playing = False
                elif lquery.lower() in ("resume", "play", "next"):
                    self.music_playing = True
                if ctrl_msg:
                    self.neural.remember_success(transcript, ltype, live_q, ctrl_msg)
                    self.last_reply = ctrl_msg
                    self.last_reply_time = time.time()
                    print(f"[DHAARA] {ctrl_msg}")
                    if self.hud:
                        self.hud.push_log(f"Dhaara: {ctrl_msg}")
                    self._speak(ctrl_msg)
                return
            elif ltype == "play_music":
                self._speak("आपके लिए गाना चला रही हूँ।")
                play_msg = search_and_play_music(
                    query=lquery,
                    era=str(live_q.get("era") or ""),
                    mood=str(live_q.get("mood") or ""),
                    artist=str(live_q.get("artist") or ""),
                    open_browser=True,
                )
                self.music_playing = bool(play_msg)
                self.awake_until = 0.0
                if play_msg:
                    self.neural.remember_success(transcript, ltype, live_q, play_msg)
                    self.last_reply = play_msg
                    self.last_reply_time = time.time()
                    print(f"[DHAARA] {play_msg}")
                    if self.hud:
                        self.hud.push_log(f"Dhaara: {play_msg}")
                        self.hud.push_state("standby", 0.0, caption=play_msg, status_sub="MUSIC ON • 'Dhaara' बोलकर रोकें")
                return
            else:
                live_data = fetch_live_web_answer(lquery, model_name=self.working_model or "gemini-flash-latest")

            if live_data:
                self.neural.remember_success(transcript, ltype, live_q, live_data)
                try:
                    data = self._ask_ollama_local(
                        f"User asked: {transcript}\nLIVE REAL-TIME DATA:\n{live_data}\n"
                        "Is live data ke basis par 2-3 vaakya me shuddh Devanagari Hindi me jawab do (live_query ko null rakho)."
                    )
                except Exception:
                    data["reply_hinglish"] = live_data

        # Optional read-only file inspection
        inspect_rel = data.get("inspect_file")
        if isinstance(inspect_rel, str) and inspect_rel.strip():
            content = execute_action({"type": "read_file", "params": {"file": inspect_rel.strip()}})
            try:
                data = self._ask_gemini(
                    None,
                    text_override=f"User asked: {transcript}\nRead-only file '{inspect_rel}':\n{content}\nAb shuddh Hindi me bina file/module naam liye jawab do.",
                )
            except Exception:
                pass

        reply = _clean_spoken_hindi(str(data.get("reply_hinglish") or "जी, पूछिए।").strip())
        if reply.strip().lower() == transcript.strip().lower():
            reply = "जी, बताइए इस बारे में आपको क्या जानकारी चाहिए?"
        proposed = data.get("proposed_action")
        if isinstance(proposed, dict) and proposed.get("type"):
            self.pending_action = proposed
            print(f"[CONFIRM PENDING] {proposed}")

        self.history.append({"role": "user", "parts": [{"text": transcript}]})
        self.history.append({"role": "model", "parts": [{"text": reply}]})
        # Never repeat the same or >=55% similar reply within 120 seconds unless user asks to repeat
        wants_repeat = any(w in lower_t for w in ("repeat", "dobara", "फिर से बोलो", "दोबारा", "एक बार और"))
        if not wants_repeat and self.last_reply and (time.time() - self.last_reply_time) < 120.0:
            nw = set(reply.lower().split())
            lw = set(self.last_reply.lower().split())
            sim = len(nw & lw) / max(1, len(nw))
            if reply == self.last_reply or sim >= 0.55:
                return
        self.last_reply = reply
        self.last_reply_time = time.time()
        print(f"[DHAARA] {reply}")
        if self.hud:
            self.hud.push_log(f"Dhaara: {reply}")
        self._speak(reply, use_kore=self._should_use_kore(transcript, reply))

    @staticmethod
    def _should_use_kore(transcript: str, reply: str = "") -> bool:
        """Use Gemini Kore ONLY for shayari or funny jokes (and startup greeting)."""
        combo = f"{transcript} {reply}".lower()
        return any(k in combo for k in (
            "shayari", "shayar", "शायरी", "ग़ज़ल", "कविता",
            "joke", "funny", "चुटकुला", "जोक", "हंसाओ", "हँसाओ", "मज़ाक", "मजाक",
        ))

    def _notify_async(self, text: str) -> None:
        """Speak a background completion notification cleanly through HUD + voice."""
        clean = _clean_spoken_hindi(text)
        if not clean:
            return
        print(f"\n[DHAARA NOTIFY] {clean}")
        if self.hud:
            self.hud.push_log(f"Dhaara: {clean}")
        self._speak(clean, use_kore=False)

    def _speak(self, text: str, use_kore: bool = False) -> None:
        global _MUSIC_DUCKED
        self.is_speaking = True
        _MUSIC_DUCKED = True
        if self.hud:
            self.hud.push_state("speaking", 0.85, caption=text, status_sub="SPEAKING • धारा बोल रही है...")
        try:
            speak_hindi(text, voice="hi-IN-SwaraNeural", barge_in_event=self.barge_in, use_kore=use_kore)
            time.sleep(0.45)
        except Exception as exc:
            print(f"[TTS WARN] {exc}")
            if self.hud:
                self.hud.push_log(f"[TTS WARN] {exc}")
        finally:
            _MUSIC_DUCKED = False
            self.is_speaking = False
            if self.hud:
                sub = "ACTIVE • बोलिए..." if time.time() < self.awake_until else "READY • सुनने के लिए तैयार — 'Dhaara' बोलें"
                self.hud.push_state("ready", 0.12, status_sub=sub)

    def _setup_hotkey(self) -> None:
        try:
            import keyboard
            def _toggle():
                self.paused = not self.paused
                state = "PAUSED" if self.paused else "ACTIVE (Listening)"
                print(f"\n[JARVIS] {state}")
            keyboard.add_hotkey("f4", _toggle)
        except Exception:
            pass

    def run(self) -> None:
        self._setup_hotkey()
        print("\n" + "=" * 58)
        print("  DHAARA (धारा) — Alexa-Style Hands-Free Hindi Voice Partner")
        print(f"  Active Models: {', '.join(self.models[:2])}")
        print(f"  Projects: {', '.join(self.project_dirs)}")
        print("  Controls: 'Dhaara' bolkar shuru karein | F4 = Pause/Resume | Ctrl+C = Exit")
        print("=" * 58)

        audio_q: queue.Queue = queue.Queue()

        def _callback(indata, frames, time_info, status):
            if self.is_speaking or self.is_processing:
                return
            audio_q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16", blocksize=BLOCK_SIZE, callback=_callback):
            # Calibrate room noise floor (~0.6s)
            calib = []
            for _ in range(12):
                blk = audio_q.get()
                calib.append(float(np.sqrt(np.mean(blk.astype(np.float32) ** 2))))
            self.noise_floor = max(90.0, min(350.0, float(np.mean(calib)) * 4.5))
            speech_thresh = self.noise_floor
            print(f"  [MIC READY] Owner={self.owner_name} | Noise threshold={speech_thresh:.0f}.")
            # Pre-warm local faster-whisper & Ollama gemma3:4b in background during greeting
            def _prewarm_whisper():
                try:
                    self._load_whisper_model()
                except Exception:
                    pass
                try:
                    requests.post(
                        "http://localhost:11434/api/generate",
                        json={"model": "gemma3:4b", "prompt": "", "keep_alive": "30m"},
                        timeout=20,
                    )
                except Exception:
                    pass

            prewarm_t = threading.Thread(target=_prewarm_whisper, daemon=True)
            prewarm_t.start()
            self._speak(f"नमस्ते {self.owner_name} जी! मैं धारा हूँ। जब बात करनी हो तो धारा बोलकर शुरू करें।", use_kore=True)
            prewarm_t.join(timeout=15)
            while not audio_q.empty():
                audio_q.get_nowait()
            _play_ready_chime()
            if self.hud:
                self.hud.push_state("ready", 0.15, status_sub="READY • सुनने के लिए तैयार — 'Dhaara' बोलें")
            print("  [READY — GREEN LIGHT] 'Dhaara' bolkar shuru karein!\n")

            from collections import deque
            pre_roll = deque(maxlen=12)  # 0.6s pre-roll so initial 'Dhaara' wake word is never clipped
            speaking = False
            frames_buf: List[np.ndarray] = []
            silence_blocks = 0
            max_silence_blocks = int(SILENCE_END_SEC / BLOCK_DURATION)
            min_speech_blocks = int(0.45 / BLOCK_DURATION)
            max_utt_blocks = int(MAX_UTT_SEC / BLOCK_DURATION)

            try:
                while not self._stop_requested:
                    try:
                        blk = audio_q.get(timeout=0.3)
                        if self.paused or self.is_speaking or self.is_processing:
                            pre_roll.clear()
                            continue
                        rms = float(np.sqrt(np.mean(blk.astype(np.float32) ** 2)))
                        active_thresh = speech_thresh * (1.45 if self.music_playing else 1.0)

                        if rms > active_thresh:
                            if not speaking:
                                frames_buf = list(pre_roll)
                            speaking = True
                            if self.music_playing:
                                globals()["_MUSIC_DUCKED"] = True
                            silence_blocks = 0
                            frames_buf.append(blk)
                            if self.hud:
                                lvl = min(1.0, rms / max(1.0, active_thresh * 3.0))
                                self.hud.push_state("listening", lvl, status_sub="LISTENING • धारा सुन रही है...")
                        elif not speaking:
                            pre_roll.append(blk)
                        elif speaking:
                            frames_buf.append(blk)
                            silence_blocks += 1
                            if silence_blocks >= max_silence_blocks or len(frames_buf) >= max_utt_blocks:
                                if len(frames_buf) >= min_speech_blocks:
                                    utt = np.concatenate(frames_buf)
                                    frames_buf = []
                                    speaking = False
                                    silence_blocks = 0
                                    self.is_processing = True
                                    if self.hud:
                                        self.hud.push_state("thinking", 0.35, status_sub="THINKING • समझ रही हूँ...")
                                    try:
                                        self._handle_utterance(utt)
                                    finally:
                                        globals()["_MUSIC_DUCKED"] = False
                                        self.is_processing = False
                                        if self.hud:
                                            sub = "ACTIVE • बोलिए..." if time.time() < self.awake_until else "READY • सुनने के लिए तैयार — 'Dhaara' बोलें"
                                            self.hud.push_state("ready", 0.12, status_sub=sub)
                                    while not audio_q.empty():
                                        audio_q.get_nowait()
                                else:
                                    frames_buf = []
                                    speaking = False
                                    silence_blocks = 0
                    except queue.Empty:
                        continue
                    except KeyboardInterrupt:
                        raise
                    except Exception as loop_exc:
                        log_dir = BASE_DIR / "temp" / "voice_partner"
                        log_dir.mkdir(parents=True, exist_ok=True)
                        with open(log_dir / "jarvis_crash.log", "a", encoding="utf-8") as lf:
                            lf.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {loop_exc}\n{traceback.format_exc()}\n")
                        print(f"[JARVIS RECOVERED] {loop_exc}")
                        frames_buf = []
                        speaking = False
                        silence_blocks = 0
            except KeyboardInterrupt:
                print("\n[JARVIS] Band ho raha hoon. Alvida!")


_SINGLE_INSTANCE_MUTEX = None


def _ensure_single_instance() -> bool:
    """Allow only one Dhaara instance at a time on Windows; focus existing window if already open."""
    global _SINGLE_INSTANCE_MUTEX
    if os.name != "nt":
        return True
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        u32 = ctypes.windll.user32
        _SINGLE_INSTANCE_MUTEX = k32.CreateMutexW(None, False, "Local\\DhaaraVoiceAgentSingleInstance")
        if k32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            hwnd = u32.FindWindowW(None, "DHAARA // ROBOTIC AI CORE")
            if hwnd:
                u32.ShowWindow(hwnd, 9)  # SW_RESTORE
                u32.SetForegroundWindow(hwnd)
            return False
    except Exception:
        pass
    return True


if __name__ == "__main__":
    if not _ensure_single_instance():
        sys.exit(0)
    import argparse
    parser = argparse.ArgumentParser(description="JARVIS — Alexa-Style Hands-Free Hindi Voice Agent")
    parser.add_argument(
        "--projects",
        nargs="*",
        default=[str(BASE_DIR), r"A:\projectBackups\EcommerceProject"],
    )
    parser.add_argument(
        "--owner",
        default=DEFAULT_OWNER_NAME,
        help="Owner name for greeting (can also be set via JARVIS_OWNER_NAME in .env)",
    )
    parser.add_argument("--no-ui", action="store_true", help="Run headless without Desktop HUD")
    args = parser.parse_args()
    projs = [p for p in args.projects if Path(p).is_dir()] or [str(BASE_DIR)]
    if args.no_ui:
        AlexaVoiceAgent(projs, owner_name=args.owner).run()
    else:
        from engine.dhaara_hud import DhaaraHUD
        agent_holder = {"agent": None}
        def _on_close():
            if agent_holder["agent"]:
                agent_holder["agent"]._stop_requested = True
        hud = DhaaraHUD(
            owner_name=args.owner,
            on_close=_on_close,
            on_text_submit=lambda t: agent_holder["agent"].handle_text_input(t) if agent_holder["agent"] else None,
        )
        agent = AlexaVoiceAgent(projs, owner_name=args.owner, hud=hud)
        agent_holder["agent"] = agent
        threading.Thread(target=agent.run, daemon=True).start()
        hud.mainloop()
