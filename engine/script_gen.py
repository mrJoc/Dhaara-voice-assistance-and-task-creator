import json
import os
import re
from typing import List, Dict
from openai import OpenAI
import config


def _clean_narration_text(text: str) -> str:
    """Remove ALL expression/stage cues, markdown formatting, and emoji from narration text.
    This is the SINGLE source-of-truth cleaner applied at script parse time.
    TTS must NEVER receive bracketed expressions, asterisk directions, or parenthetical cues.
    """
    if not text:
        return ""
    # Strip square-bracket cues: [pause], [dhire se], [emotional], etc.
    cleaned = re.sub(r"\[[^\]]*\]", " ", text)
    # Strip asterisk stage directions: *takes a breath*, *emotional*
    cleaned = re.sub(r"\*[^*]+\*", " ", cleaned)
    # Strip parenthetical cues longer than 2 chars: (whispers), (slowly)
    cleaned = re.sub(r"\([^)]{2,}\)", " ", cleaned)
    # Strip markdown formatting
    cleaned = re.sub(r"[_`#>~]+", "", cleaned)
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002700-\U000027BF"
        "\U0001F900-\U0001F9FF"
        "]+",
        flags=re.UNICODE,
    )
    cleaned = emoji_pattern.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_json_payload(raw_content: str) -> dict:
    """Parse JSON strictly, stripping markdown code fences if present."""
    text = raw_content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def format_scenes_for_editor(scenes: List[Dict[str, str]]) -> str:
    """Format scenes into a human-friendly editable text block."""
    lines = []
    for idx, scene in enumerate(scenes, start=1):
        narration = scene.get("script_text") or scene.get("hindi_text") or ""
        visual = scene.get("visual_prompt") or ""
        lines.append(f"=== Scene {idx} ===")
        lines.append(f"Narration: {narration}")
        lines.append(f"Visual Prompt: {visual}")
        lines.append("")
    return "\n".join(lines).strip()


def parse_scenes_from_editor(editor_text: str) -> List[Dict[str, str]]:
    """Parse the editable script box back into a structured list of scenes."""
    if not editor_text or not editor_text.strip():
        raise ValueError("Script is empty. Please generate a script in Step 1 first.")

    blocks = re.split(r"===\s*Scene\s*\d+\s*===", editor_text.strip(), flags=re.IGNORECASE)
    scenes: List[Dict[str, str]] = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        narration_match = re.search(
            r"Narration\s*:\s*(.*?)(?=\n\s*Visual\s*Prompt\s*:|$)",
            block,
            flags=re.IGNORECASE | re.DOTALL,
        )
        visual_match = re.search(
            r"Visual\s*Prompt\s*:\s*(.*)$",
            block,
            flags=re.IGNORECASE | re.DOTALL,
        )

        narration = _clean_narration_text(narration_match.group(1)) if narration_match else ""
        visual_prompt = visual_match.group(1).strip() if visual_match else ""

        if narration:
            scenes.append({
                "script_text": narration,
                "hindi_text": narration,
                "visual_prompt": visual_prompt or "Cinematic atmospheric scene, soft lighting, ultra detailed",
            })

    if not scenes:
        raise ValueError("Could not parse any valid scenes from the script box. Keep the 'Narration:' and 'Visual Prompt:' labels.")

    return scenes


def plan_scenes_from_pasted_script(
    pasted_text: str,
    video_format: str = "16:9 YouTube Long",
) -> List[Dict[str, str]]:
    """
    Take any raw script pasted by the user (from ChatGPT, Gemini, or manual notes),
    split it into natural scenes preserving their exact wording, and generate
    matching English visual prompts using local Ollama (with clean fallback).
    """
    if not pasted_text or not pasted_text.strip():
        raise ValueError("Please paste your script first.")

    # If already formatted with === Scene X ===, parse directly
    if "=== Scene" in pasted_text and "Narration:" in pasted_text:
        return parse_scenes_from_editor(pasted_text)

    # Split by paragraphs first; if single block, group every 2 sentences into a scene
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", pasted_text.strip()) if p.strip()]
    if len(raw_paras) == 1:
        sents = [s.strip() for s in re.split(r"(?<=[।.!?])\s+", raw_paras[0]) if s.strip()]
        chunks = []
        for i in range(0, len(sents), 2):
            chunks.append(" ".join(sents[i:i + 2]))
        raw_paras = chunks or [raw_paras[0]]

    orientation = "vertical 9:16 portrait framing" if "9:16" in video_format else "cinematic 16:9 widescreen framing"
    scenes: List[Dict[str, str]] = []
    for p in raw_paras[:12]:
        cleaned = _clean_narration_text(p)
        if cleaned:
            scenes.append({
                "script_text": cleaned,
                "hindi_text": cleaned,
                "visual_prompt": f"Cinematic atmospheric scene, {orientation}, dramatic lighting",
            })

    if not scenes:
        raise ValueError("No valid sentences found in the pasted script.")

    # Use local Ollama to generate script-matched English visual prompts for each scene
    try:
        client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
        narrations = [s["script_text"] for s in scenes]
        sys_msg = (
            "You are a visual director. Given a list of narration scenes (in Hindi or English), "
            "return a JSON object {\"visual_prompts\": [\"...\", ...]} with the EXACT same length. "
            f"Each prompt must be a concise, vivid English visual description (8-18 words) matching that scene's exact subject, setting, and {orientation}."
        )
        for model_name in (config.OLLAMA_PRIMARY_MODEL, config.OLLAMA_FALLBACK_MODEL):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": json.dumps({"scenes": narrations}, ensure_ascii=False)},
                    ],
                    temperature=0.3,
                    response_format={"type": "json_object"},
                )
                data = _extract_json_payload(resp.choices[0].message.content)
                prompts = data.get("visual_prompts", [])
                if isinstance(prompts, list) and len(prompts) == len(scenes):
                    for idx, vp in enumerate(prompts):
                        if str(vp).strip():
                            scenes[idx]["visual_prompt"] = str(vp).strip()
                    break
            except Exception:
                continue
    except Exception:
        pass

    return scenes


def _proofread_hindi_scenes(client: OpenAI, model_name: str, scenes: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Second-pass Hindi grammar & naturalness proofreader.
    Fixes gender/verb agreement (e.g. 'आपका निष्ठा... था' -> 'आपकी निष्ठा... थी')
    and replaces overly bookish phrasing with natural spoken Hindi.
    """
    try:
        lines_input = [s["script_text"] for s in scenes]
        proof_prompt = (
            "You are a strict native Hindi grammar & storytelling editor. Fix ALL Hindi grammar, gender agreement (स्त्रीलिंग/पुल्लिंग), "
            "and verb agreement mistakes in the following list of Hindi scenes.\n"
            "Rules:\n"
            "- Fix feminine/masculine agreements: e.g. 'आपका निष्ठा और योग्यता महत्वपूर्ण था' -> 'आपकी यह निष्ठा और योग्यता बहुत ज़रूरी थी'.\n"
            "- Replace archaic/bookish words ('दर्पण', 'अत्यंत', 'मार्ग', 'स्वप्न', 'अश्रु') with natural everyday Hindi ('शीशा', 'बहुत', 'रास्ता', 'सपना', 'आँसू').\n"
            "- Add clear delivery cues where appropriate: [deep], [soft], [emotional], and [pause] so the narrator knows where to pause and speak with feeling.\n"
            "- Keep the exact same number of items in JSON: {\"lines\": [\"...\", ...]}"
        )
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": proof_prompt},
                {"role": "user", "content": json.dumps({"lines": lines_input}, ensure_ascii=False)},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        data = _extract_json_payload(resp.choices[0].message.content)
        fixed_lines = data.get("lines", [])
        if isinstance(fixed_lines, list) and len(fixed_lines) == len(scenes):
            for i, fixed in enumerate(fixed_lines):
                cleaned = _clean_narration_text(str(fixed))
                if cleaned:
                    scenes[i]["script_text"] = cleaned
                    scenes[i]["hindi_text"] = cleaned
    except Exception:
        pass
    return scenes


def _discover_gemini_models(api_key: str) -> List[str]:
    """Query Google Gemini /v1beta/models prioritizing currently active, working flash models."""
    preferred = [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.8-flash",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemini-3.5-flash",
    ]
    skip = {"gemini-4-neon", "gemini-2.5-flash"}
    try:
        import requests
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": api_key},
            timeout=10,
        )
        if resp.status_code == 200:
            available = []
            for m in resp.json().get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                if "generateContent" in methods:
                    name = m.get("name", "").replace("models/", "")
                    if name and name not in skip and "embedding" not in name and "tts" not in name and "image" not in name:
                        available.append(name)
            if available:
                ordered = [p for p in preferred if p in available]
                for a in available:
                    if ("flash" in a or "gemini-3" in a) and a not in ordered:
                        ordered.append(a)
                for a in available:
                    if a not in ordered:
                        ordered.append(a)
                return ordered[:6]
    except Exception:
        pass
    return preferred


def generate_script_and_scenes(
    topic: str,
    num_scenes: int,
    video_format: str = "16:9 YouTube Long",
    language: str = "Hindi",
    script_model: str = config.SCRIPT_MODELS[-1],
    script_api_key: str = "",
) -> List[Dict[str, str]]:
    """
    Generate a structured JSON list of scenes using the chosen AI Script Model
    (Google Gemini, Groq Llama 3.3 70B, Local Ollama gemma2:9b, or Local Ollama qwen2.5).
    """
    if not topic or not topic.strip():
        raise ValueError("Please enter a video topic or idea.")

    orientation = "vertical 9:16 portrait framing" if "9:16" in video_format else "cinematic 16:9 widescreen framing"
    is_english = str(language).strip().lower() == "english"

    is_short = "9:16" in video_format
    word_guide = (
        "22 to 30 words per scene (for a punchy 25-50 second YouTube Short)"
        if is_short
        else "85 to 110 words per scene (for an in-depth 8-10 minute YouTube documentary video)"
    )

    if is_english:
        lang_rules = (
            "Rules for 'script_text':\n"
            "- Write natural, engaging spoken English with clear storytelling flow.\n"
            "- Every scene MUST move the story forward with NEW factual/historical/cultural details. NEVER repeat sentences.\n"
            f"- Length: {word_guide}.\n"
            "- No markdown, no emojis, no bracketed tags like [pause] or [deep], no scene numbers."
        )
    else:
        lang_rules = (
            "Rules for 'script_text' (VERY IMPORTANT):\n"
            "- Write in natural, meaningful, grammatically correct spoken Hindi (Prachalit Bolchal ki Hindi in Devanagari).\n"
            "- Every sentence MUST make complete, logical, factual sense. NEVER invent fake Sanskrit words or gibberish.\n"
            "- Every scene MUST tell the NEXT chapter of the story (Hook -> Origin/History -> Deep Facts/Mysteries -> Takeaway).\n"
            "- Check Hindi gender & verb agreement carefully (e.g., 'उनकी निष्ठा... थी', 'उनका प्रेम... था').\n"
            f"- Length: {word_guide}.\n"
            "- No markdown, no emojis, no bracketed tags like [pause] or [deep], no scene numbers."
        )

    system_prompt = (
        f"You are an expert {language} YouTube storyteller and visual director. "
        "Return valid JSON ONLY with a single top-level key 'scenes' containing a list of scene objects. "
        "Each scene object MUST have exactly two string keys: 'script_text' and 'visual_prompt'.\n"
        f"{lang_rules}\n"
        "Rules for 'visual_prompt':\n"
        "- Concise, vivid English visual description matching that exact scene (no repetition across scenes).\n"
        f"- Include lighting, mood, and {orientation}."
    )

    user_prompt = (
        f"Write a {num_scenes}-scene {language} storytelling script on: '{topic.strip()}'. "
        f"Make sure all {num_scenes} scenes are completely distinct and progress the story from start to finish. "
        'Return strictly JSON: {"scenes": [{"script_text": "...", "visual_prompt": "..."}]}'
    )

    model_choice = script_model or ""
    if "Gemini" in model_choice:
        key = (script_api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise ValueError("Google Gemini API Key is required (get a FREE key at aistudio.google.com/apikey).")
        client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key, timeout=30.0)
        models_to_try = _discover_gemini_models(key)
        extra_params = {"temperature": 0.65}
    elif "Groq" in model_choice:
        key = (script_api_key or "").strip() or os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise ValueError("Groq API Key is required (get a FREE key at console.groq.com/keys).")
        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)
        models_to_try = ["llama-3.3-70b-versatile"]
        extra_params = {"temperature": 0.65, "frequency_penalty": 0.5, "presence_penalty": 0.4}
    elif "gemma2" in model_choice:
        client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
        models_to_try = ["gemma2:9b", "gemma2"]
        extra_params = {"temperature": 0.6, "frequency_penalty": 0.6, "presence_penalty": 0.5}
    else:
        client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
        models_to_try = [config.OLLAMA_PRIMARY_MODEL, config.OLLAMA_FALLBACK_MODEL]
        extra_params = {"temperature": 0.6, "frequency_penalty": 0.7, "presence_penalty": 0.6}

    last_error = None

    for model_name in models_to_try:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                **extra_params,
            )
            raw_text = response.choices[0].message.content
            data = _extract_json_payload(raw_text)
            scenes_raw = data.get("scenes", [])
            if not isinstance(scenes_raw, list) or len(scenes_raw) == 0:
                raise ValueError(f"Model '{model_name}' returned empty scenes list.")

            cleaned_scenes: List[Dict[str, str]] = []
            for idx, item in enumerate(scenes_raw[:num_scenes]):
                raw_narration = item.get("script_text") or item.get("hindi_text") or ""
                narration = _clean_narration_text(str(raw_narration))
                visual_prompt = str(item.get("visual_prompt", "")).strip()
                if not narration:
                    raise ValueError(f"Scene {idx + 1} has empty 'script_text'.")
                if not visual_prompt:
                    visual_prompt = f"Cinematic scene representing {topic.strip()}, high detail, {orientation}"
                cleaned_scenes.append({
                    "script_text": narration,
                    "hindi_text": narration,
                    "visual_prompt": visual_prompt,
                })

            if not cleaned_scenes:
                raise ValueError(f"Model '{model_name}' produced no valid scenes.")

            return cleaned_scenes

        except Exception as exc:
            last_error = exc
            continue

    # Automatic local Ollama fallback when cloud API (Gemini/Groq) has a transient 503/429 spike
    if "Ollama" not in model_choice:
        try:
            ollama_client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
            for ol_model in (config.OLLAMA_PRIMARY_MODEL, config.OLLAMA_FALLBACK_MODEL):
                try:
                    response = ollama_client.chat.completions.create(
                        model=ol_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.6,
                    )
                    data = _extract_json_payload(response.choices[0].message.content)
                    scenes_raw = data.get("scenes", [])
                    cleaned_scenes: List[Dict[str, str]] = []
                    for idx, item in enumerate(scenes_raw[:num_scenes]):
                        raw_narration = item.get("script_text") or item.get("hindi_text") or ""
                        narration = _clean_narration_text(str(raw_narration))
                        visual_prompt = str(item.get("visual_prompt", "")).strip() or f"Cinematic scene representing {topic.strip()}, high detail, {orientation}"
                        if narration:
                            cleaned_scenes.append({
                                "script_text": narration,
                                "hindi_text": narration,
                                "visual_prompt": visual_prompt,
                            })
                    if cleaned_scenes:
                        return cleaned_scenes
                except Exception:
                    continue
        except Exception:
            pass

    raise RuntimeError(
        f"Failed to generate script with '{script_model}'. "
        f"If using Local Ollama gemma2:9b, run 'ollama pull gemma2:9b' first. Details: {last_error}"
    )
