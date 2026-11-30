import base64
import json
import mimetypes
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

import config
from engine.script_gen import _discover_gemini_models


VOICE_PARTNER_DIR = os.path.join(config.TEMP_DIR, "voice_partner")


def _ensure_dir() -> None:
    os.makedirs(VOICE_PARTNER_DIR, exist_ok=True)


def get_project_snapshot(project_dir: str) -> str:
    """Return a concise read-only snapshot of a project directory for discussion."""
    project_dir = (project_dir or "").strip() or config.BASE_DIR
    if not os.path.isdir(project_dir):
        return f"[Project path not found: {project_dir}]"

    lines: List[str] = [f"Project Root: {project_dir}"]
    try:
        entries = sorted(os.listdir(project_dir))
        dirs = [e for e in entries if os.path.isdir(os.path.join(project_dir, e)) and not e.startswith(".")]
        files = [e for e in entries if os.path.isfile(os.path.join(project_dir, e))]
        lines.append(f"Top-level folders: {', '.join(dirs[:20]) or '(none)'}")
        lines.append(f"Top-level files: {', '.join(files[:25]) or '(none)'}")
    except Exception as exc:
        lines.append(f"Listing error: {exc}")

    # Check git status if it's a git repo
    try:
        proc = subprocess.run(
            ["git", "status", "--short"],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            git_out = proc.stdout.strip() or "(clean working tree)"
            lines.append(f"Git status:\n{git_out[:800]}")
    except Exception:
        pass

    # Check VideoCreator batch log if present
    log_path = os.path.join(project_dir, "output", "auto_agent_last.log")
    if os.path.isfile(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = f.readlines()[-6:]
            lines.append("Recent auto_agent_last.log:\n" + "".join(tail).strip())
        except Exception:
            pass

    return "\n".join(lines)


def read_project_file_snippet(project_dir: str, rel_path: str, max_chars: int = 3500) -> str:
    """Safely read a file inside project_dir (read-only) when requested."""
    base = os.path.abspath((project_dir or "").strip() or config.BASE_DIR)
    target = os.path.abspath(os.path.join(base, rel_path.strip().lstrip("/\\")))
    if not target.startswith(base) or not os.path.isfile(target):
        return f"[File not accessible or not found: {rel_path}]"
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(max_chars)
        return f"--- {rel_path} ---\n{content}"
    except Exception as exc:
        return f"[Read error for {rel_path}: {exc}]"


def _call_gemini_multimodal(
    api_key: str,
    system_prompt: str,
    history: List[Dict[str, str]],
    user_text: str,
    audio_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Send conversation + optional mic audio to Gemini and parse structured JSON reply."""
    models = _discover_gemini_models(api_key)
    contents: List[Dict[str, Any]] = []

    for msg in history[-10:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content", "")).strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})

    user_parts: List[Dict[str, Any]] = []
    if audio_path and os.path.isfile(audio_path):
        mime, _ = mimetypes.guess_type(audio_path)
        mime = mime or "audio/wav"
        with open(audio_path, "rb") as af:
            b64_audio = base64.b64encode(af.read()).decode("ascii")
        user_parts.append({"inlineData": {"mimeType": mime, "data": b64_audio}})

    prompt_text = user_text.strip() if user_text and user_text.strip() else "Sun kar Hindi/Hinglish me samjho aur jawab do."
    user_parts.append({"text": prompt_text})
    contents.append({"role": "user", "parts": user_parts})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.6,
            "responseMimeType": "application/json",
        },
    }

    last_err = "Unknown Gemini error"
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            resp = requests.post(url, params={"key": api_key}, json=payload, timeout=45)
            if resp.status_code != 200:
                last_err = f"{model} HTTP {resp.status_code}: {resp.text[:250]}"
                continue
            data = resp.json()
            raw_text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if not raw_text:
                last_err = f"{model} returned empty response"
                continue
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and parsed.get("reply_hinglish"):
                return parsed
            return {
                "transcript": user_text or "",
                "reply_hinglish": raw_text,
                "proposed_action": None,
            }
        except Exception as exc:
            last_err = f"{model}: {exc}"
            continue

    raise RuntimeError(f"Gemini Voice Partner error: {last_err}")


def synthesize_hindi_reply(text: str, voice_name: str = "hi-IN-MadhurNeural") -> Optional[str]:
    """Generate spoken Hindi audio reply using edge-tts."""
    clean = (text or "").strip()
    if not clean:
        return None
    _ensure_dir()
    out_path = os.path.join(VOICE_PARTNER_DIR, f"reply_{int(time.time() * 1000)}.mp3")

    try:
        import asyncio
        import edge_tts

        async def _save():
            communicate = edge_tts.Communicate(clean[:1400], voice=voice_name, rate="+4%")
            await communicate.save(out_path)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(lambda: asyncio.run(_save())).result(timeout=30)
        else:
            asyncio.run(_save())
        return out_path if os.path.isfile(out_path) else None
    except Exception:
        return None


def converse_with_partner(
    user_text: str,
    audio_path: Optional[str],
    project_dir: str,
    history: Optional[List[Dict[str, str]]],
    api_key: str = "",
    tts_voice: str = "hi-IN-MadhurNeural",
) -> Tuple[List[Dict[str, str]], Optional[str], Dict[str, Any], str]:
    """
    Process one conversational turn (voice and/or text) with project awareness
    and strict confirmation-before-action behavior.
    Returns: (updated_history, tts_audio_path, proposed_action_dict, status_text)
    """
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    if not key:
        raise ValueError("Gemini API Key missing hai. Settings ya .env me GEMINI_API_KEY set karein.")

    history = list(history or [])
    snapshot = get_project_snapshot(project_dir)

    system_prompt = (
        "You are 'Jarvis-AI Partner', an intelligent Hindi/Hinglish voice coding & YouTube project partner.\n"
        "RULES:\n"
        "1. Always respond in natural, clear Hindi/Hinglish (devanagari ya clean roman hinglish mix).\n"
        "2. Discuss ideas, bugs, plans, and project status step-by-step based ONLY on the real project snapshot provided.\n"
        "3. MANDATORY CONFIRMATION GATE: Never claim you already edited files or ran a batch unless the user explicitly clicked Confirm.\n"
        "   When you and the user agree on an action, set 'proposed_action' with clear details so the UI asks for explicit confirmation.\n"
        "4. Return STRICT JSON only with keys:\n"
        '   - "transcript": string (exact summary/transcript of what the user asked in voice/text)\n'
        '   - "reply_hinglish": string (concise, warm, intelligent Hindi/Hinglish reply to speak aloud)\n'
        '   - "inspect_file": string or null (optional relative path in project if you need to read a file first)\n'
        '   - "proposed_action": null OR {"type": "run_auto_publisher"|"check_trending"|"antigravity_task"|"custom_plan", '
        '"title": "short title", "what_will_happen": "clear Hinglish explanation of files/commands", '
        '"params": {"shorts": 5, "long": 1, "topic": ""}}\n\n'
        f"CURRENT PROJECT SNAPSHOT:\n{snapshot}"
    )

    result = _call_gemini_multimodal(
        api_key=key,
        system_prompt=system_prompt,
        history=history,
        user_text=user_text,
        audio_path=audio_path,
    )

    # Optional automatic read-only file inspection (safe, no edits)
    inspect_rel = result.get("inspect_file")
    if isinstance(inspect_rel, str) and inspect_rel.strip():
        snippet = read_project_file_snippet(project_dir, inspect_rel)
        followup_prompt = (
            f"{system_prompt}\n\nREAD-ONLY FILE CONTENT REQUESTED:\n{snippet}\n\n"
            "Ab is file ko dekh kar apna final Hinglish reply aur agar zaroori ho to proposed_action JSON do (inspect_file ko null rakho)."
        )
        result = _call_gemini_multimodal(
            api_key=key,
            system_prompt=followup_prompt,
            history=history,
            user_text=result.get("transcript") or user_text,
            audio_path=None,
        )

    user_display = (user_text or "").strip() or str(result.get("transcript") or "[Voice Message]").strip()
    reply = str(result.get("reply_hinglish") or "Samajh gaya, aage batayein.").strip()
    proposed = result.get("proposed_action")
    if not isinstance(proposed, dict):
        proposed = {}

    history.append({"role": "user", "content": user_display})
    history.append({"role": "assistant", "content": reply})

    voice_reply_path = synthesize_hindi_reply(reply, voice_name=tts_voice)
    status = "Confirmation pending — pehle plan check karke Confirm dabayein." if proposed else "Listening & Ready."
    return history, voice_reply_path, proposed, status


def execute_confirmed_action(
    proposed_action: Optional[Dict[str, Any]],
    project_dir: str,
) -> Tuple[str, Optional[str]]:
    """
    Execute an action ONLY after explicit user confirmation in the UI.
    Returns: (result_message_hinglish, tts_audio_path)
    """
    if not proposed_action or not isinstance(proposed_action, dict):
        msg = "Koi pending action nahi hai."
        return msg, synthesize_hindi_reply(msg)

    action_type = str(proposed_action.get("type", "")).strip()
    params = proposed_action.get("params") or {}
    project_dir = (project_dir or "").strip() or config.BASE_DIR

    if action_type == "run_auto_publisher":
        shorts = int(params.get("shorts", 2) or 2)
        long_cnt = int(params.get("long", 1) or 1)
        script_path = os.path.join(project_dir, "auto_publisher.py")
        if not os.path.isfile(script_path):
            msg = f"auto_publisher.py is folder me nahi mila: {project_dir}"
            return msg, synthesize_hindi_reply(msg)
        subprocess.Popen(
            ["python", "-u", script_path, "--shorts", str(shorts), "--long", str(long_cnt)],
            cwd=project_dir,
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        msg = f"Confirm mil gaya! {shorts} Shorts aur {long_cnt} Long video ka batch start kar diya gaya hai."
        return msg, synthesize_hindi_reply(msg)

    if action_type == "check_trending":
        try:
            from engine.trending_agent import fetch_trending_topics
            topics = fetch_trending_topics(count=5)
            lines = [f"- {t.get('topic', t)}" if isinstance(t, dict) else f"- {t}" for t in topics[:5]]
            msg = "Aaj ke top trending topics:\n" + "\n".join(lines)
        except Exception as exc:
            msg = f"Trending fetch karne me error aaya: {exc}"
        return msg, synthesize_hindi_reply(msg)

    # For custom code plans / Antigravity tasks, save an approved plan brief for the user/IDE
    _ensure_dir()
    plan_file = os.path.join(VOICE_PARTNER_DIR, f"approved_plan_{int(time.time())}.json")
    with open(plan_file, "w", encoding="utf-8") as f:
        json.dump(
            {"project_dir": project_dir, "action": proposed_action, "approved_at": time.strftime("%Y-%m-%d %H:%M:%S")},
            f,
            ensure_ascii=False,
            indent=2,
        )
    msg = (
        f"Plan approve ho gaya aur save kar diya gaya hai: {plan_file}. "
        f"Aap ise Antigravity me run kar sakte hain ya step-by-step aage badh sakte hain."
    )
    return msg, synthesize_hindi_reply("Plan approve ho gaya hai! Ab aap aage badh sakte hain.")
