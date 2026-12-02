"""
telegram_bot.py — Private Phone Remote Control for Dhaara & VideoCreator
=========================================================================
Lightweight pure-HTTP long-polling Telegram bot (no extra pip packages needed).
Allows Pawan Joshi to trigger Shorts/Long videos, ask Dhaara questions,
receive thumbnails/videos on phone, and approve YouTube uploads remotely.

Setup:
1. Open @BotFather in Telegram -> /newbot -> copy Bot Token.
2. Add TELEGRAM_BOT_TOKEN=<token> in .env (optional: TELEGRAM_CHAT_ID=<your_id>).
3. Run: python engine/telegram_bot.py (or start_telegram_bot.bat)
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import urllib3.util.connection as _urllib3_cn
from dotenv import load_dotenv

# Force IPv4 for Telegram Bot API (prevents WinError 10054 on IPv6-broken ISPs)
_urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env")

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
ALLOWED_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
_OWNER_FILE = BASE_DIR / "engine" / "dhaara_memory" / "telegram_owner.json"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

_ACTIVE_JOB: Optional[subprocess.Popen] = None
_JOB_LOCK = threading.Lock()


def _api_url(method: str) -> str:
    return f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"


def _send_text(chat_id: str, text: str) -> None:
    try:
        requests.post(
            _api_url("sendMessage"),
            json={"chat_id": chat_id, "text": text[:4000]},
            timeout=15,
        )
    except Exception as exc:
        print(f"[TG SEND WARN] {exc}")


def _send_photo(chat_id: str, photo_path: str, caption: str = "") -> None:
    if not os.path.isfile(photo_path):
        return
    try:
        with open(photo_path, "rb") as f:
            requests.post(
                _api_url("sendPhoto"),
                data={"chat_id": chat_id, "caption": caption[:1000]},
                files={"photo": f},
                timeout=30,
            )
    except Exception as exc:
        print(f"[TG PHOTO WARN] {exc}")


def _send_video(chat_id: str, video_path: str, caption: str = "") -> None:
    if not os.path.isfile(video_path) or os.path.getsize(video_path) > 48 * 1024 * 1024:
        return
    try:
        with open(video_path, "rb") as f:
            requests.post(
                _api_url("sendVideo"),
                data={"chat_id": chat_id, "caption": caption[:1000]},
                files={"video": f},
                timeout=120,
            )
    except Exception as exc:
        print(f"[TG VIDEO WARN] {exc}")


def _get_or_bind_owner(chat_id: str) -> bool:
    """Bind first user chat_id automatically if TELEGRAM_CHAT_ID is unset, locking out strangers."""
    if ALLOWED_CHAT_ID:
        return str(chat_id) == str(ALLOWED_CHAT_ID)
    _OWNER_FILE.parent.mkdir(parents=True, exist_ok=True)
    if _OWNER_FILE.is_file():
        try:
            saved = str(json.loads(_OWNER_FILE.read_text(encoding="utf-8")).get("chat_id", ""))
            if saved:
                return str(chat_id) == saved
        except Exception:
            pass
    _OWNER_FILE.write_text(json.dumps({"chat_id": str(chat_id)}), encoding="utf-8")
    return True


def _latest_batch_files() -> Dict[str, Any]:
    out_dir = BASE_DIR / "output"
    batches = sorted(out_dir.glob("auto_batch_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not batches:
        return {}
    latest = batches[0]
    mp4s = sorted(latest.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    thumbs = sorted(latest.glob("*_thumb.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "batch": str(latest),
        "mp4s": [str(p) for p in mp4s if p.stat().st_size > 10000],
        "thumbs": [str(p) for p in thumbs if p.stat().st_size > 5000],
    }


def _ask_dhaara_text(prompt: str) -> str:
    """Ask local Ollama gemma3:4b (0 quota) with instant Gemini flash-lite fallback when GPU is busy."""
    sys_msg = (
        "Tum Dhaara ho — Pawan Joshi ji ki smart female AI assistant. "
        "Hamesha aadar se 'आप' bolkar aam bol-chaal ki natural Hinglish me 2-4 vaakya me jawab do."
    )
    try:
        r = requests.post(
            "http://localhost:11434/v1/chat/completions",
            json={
                "model": "gemma3:4b",
                "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                "temperature": 0.55,
                "max_tokens": 220,
                "keep_alive": "30m",
            },
            timeout=20,
        )
        if r.status_code == 200:
            txt = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
            if txt:
                return txt
    except Exception:
        pass

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        for model in ("gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview"):
            try:
                gr = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    params={"key": api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": sys_msg}]},
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.55, "maxOutputTokens": 220},
                    },
                    timeout=15,
                )
                if gr.status_code == 200:
                    txt = (gr.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "") or "").strip()
                    if txt:
                        return txt
            except Exception:
                continue
    return "Abhi GPU video render me vyast hai, kripya thodi der baad dobara poochein."


def _run_publisher_async(chat_id: str, shorts: int, long_v: int, dry_run: bool) -> None:
    global _ACTIVE_JOB
    with _JOB_LOCK:
        if _ACTIVE_JOB and _ACTIVE_JOB.poll() is None:
            _send_text(chat_id, "Ek video batch pehle se chal raha hai. /status se check karein.")
            return
        cmd = [
            sys.executable, "-u", str(BASE_DIR / "auto_publisher.py"),
            "--shorts", str(shorts), "--long", str(long_v),
        ]
        if dry_run:
            cmd.append("--dry-run")
        _ACTIVE_JOB = subprocess.Popen(cmd, cwd=str(BASE_DIR), creationflags=_NO_WINDOW)

    mode = "Test (Dry-Run)" if dry_run else "YouTube Upload"
    _send_text(chat_id, f"Shuru kar diya hai: {shorts} Short(s), {long_v} Long ({mode}). Ban'te hi bhejungi!")

    def _wait_and_notify():
        rc = _ACTIVE_JOB.wait()
        info = _latest_batch_files()
        if rc == 0 and info:
            _send_text(chat_id, f"Batch poora ho gaya! Folder: {info['batch']}")
            for th in info.get("thumbs", [])[:3]:
                _send_photo(chat_id, th, Path(th).name)
            for vid in info.get("mp4s", [])[:3]:
                _send_video(chat_id, vid, Path(vid).name)
        else:
            _send_text(chat_id, f"Batch khatam hua (code={rc}). /status se latest files check karein.")

    threading.Thread(target=_wait_and_notify, daemon=True).start()


def handle_message(chat_id: str, text: str) -> None:
    cmd = (text or "").strip()
    low = cmd.lower()

    if low in ("/start", "/help", "help"):
        _send_text(
            chat_id,
            "Namaste Pawan ji! Main Dhaara Telegram Remote hoon:\n\n"
            "/short - 1 Test Short (1-2 min, bina upload)\n"
            "/test3 - Teeno style (2D, 3D, Cinematic) ke 3 Test Shorts\n"
            "/upload_short - 1 Short banakar YouTube par upload karein\n"
            "/status - Running job aur latest video/thumbnail dekhein\n"
            "/latest - Aakhiri video aur thumbnail phone par bhejein\n"
            "Ya seedha koi bhi sawal/idea type karein!",
        )
    elif low == "/short":
        _run_publisher_async(chat_id, shorts=1, long_v=0, dry_run=True)
    elif low == "/test3":
        _run_publisher_async(chat_id, shorts=3, long_v=0, dry_run=True)
    elif low == "/upload_short":
        _run_publisher_async(chat_id, shorts=1, long_v=0, dry_run=False)
    elif low == "/status":
        running = bool(_ACTIVE_JOB and _ACTIVE_JOB.poll() is None)
        info = _latest_batch_files()
        _send_text(
            chat_id,
            f"Job Running: {'YES' if running else 'NO'}\n"
            f"Latest Batch: {info.get('batch', 'None')}\n"
            f"Videos: {len(info.get('mp4s', []))} | Thumbs: {len(info.get('thumbs', []))}",
        )
    elif low == "/latest":
        info = _latest_batch_files()
        if not info or (not info.get("mp4s") and not info.get("thumbs")):
            _send_text(chat_id, "Abhi koi video batch nahi mila.")
            return
        for th in info.get("thumbs", [])[:2]:
            _send_photo(chat_id, th, Path(th).name)
        for vid in info.get("mp4s", [])[:2]:
            _send_video(chat_id, vid, Path(vid).name)
    else:
        reply = _ask_dhaara_text(cmd)
        _send_text(chat_id, reply)


def main() -> None:
    if not BOT_TOKEN:
        print("[ERROR] TELEGRAM_BOT_TOKEN missing in .env!")
        print("Telegram me @BotFather ko /newbot bhejein aur token .env me TELEGRAM_BOT_TOKEN=... daalein.")
        sys.exit(1)

    print("[DHAARA TELEGRAM BOT] Listening for your phone commands...")
    offset = 0
    while True:
        try:
            r = requests.get(
                _api_url("getUpdates"),
                params={"offset": offset, "timeout": 25},
                timeout=35,
            )
            if r.status_code != 200:
                time.sleep(3)
                continue
            for upd in r.json().get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat_id = str((msg.get("chat") or {}).get("id") or "")
                txt = str(msg.get("text") or "").strip()
                if not chat_id or not txt:
                    continue
                if not _get_or_bind_owner(chat_id):
                    _send_text(chat_id, "Unauthorized: Yeh private bot sirf Pawan Joshi ji ke liye hai.")
                    continue
                threading.Thread(target=handle_message, args=(chat_id, txt), daemon=True).start()
        except KeyboardInterrupt:
            print("\n[DHAARA TELEGRAM BOT] Stopped.")
            break
        except Exception as exc:
            print(f"[TG POLL WARN] {exc}")
            time.sleep(3)


if __name__ == "__main__":
    main()
