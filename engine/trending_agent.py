import json
import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Set
import requests
from openai import OpenAI
import config
from engine.script_gen import _discover_gemini_models, _extract_json_payload

_HISTORY_PATH = os.path.join(config.BASE_DIR, "published_history.json")


def load_published_topics(history_path: str = _HISTORY_PATH) -> Set[str]:
    if not os.path.exists(history_path):
        return set()
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(item.get("topic", "")).strip().lower() for item in data if isinstance(item, dict)}
    except Exception:
        return set()


def record_published_topic(entry: dict, history_path: str = _HISTORY_PATH) -> None:
    items = []
    if os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                items = loaded
        except Exception:
            items = []
    items.append(entry)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _fetch_rss_titles(url: str, limit: int = 20) -> List[str]:
    titles: List[str] = []
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and resp.text:
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item/title"):
                txt = (item.text or "").strip()
                if txt and txt not in titles:
                    # Strip trailing source name from Google News titles
                    clean = re.split(r"\s+-\s+", txt)[0].strip()
                    if clean and clean not in titles:
                        titles.append(clean)
                if len(titles) >= limit:
                    break
    except Exception:
        pass
    return titles


def _brainstorm_trending_topics(needed: int, avoid: Set[str], language: str, api_key: str, news_hints: List[str] = None) -> List[str]:
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    attempts = []
    if key:
        gem = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key, timeout=25.0)
        for m in _discover_gemini_models(key)[:5]:
            attempts.append((gem, m, True))
    ol = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ol, config.OLLAMA_PRIMARY_MODEL, True))

    avoid_sample = ", ".join(list(avoid)[:20])
    hints_str = ", ".join((news_hints or [])[:12])
    prompt = (
        f"You are a top Indian YouTube Strategist in the niche of: "
        f"Indian Mythology (Ramayan, Mahabharat, Shiv, Krishna), "
        f"Astrology & Jyotish (Shani, Rahu-Ketu, Vastu, Graha), "
        f"Ancient Indian History & Mysterious Temples (Kedarnath, Kamakhya, Padmanabhaswamy, Kailash, Jagannath, Tungnath), "
        f"and Tantra / Ancient Secrets.\n"
        f"Current India search/news context (use ONLY if relevant, otherwise pick iconic high-search topics): [{hints_str}].\n"
        f"STRICT RULES:\n"
        f"- Pick REAL, famous, genuinely searchable topics that real people watch on YouTube.\n"
        f"- NEVER invent weird fake combinations or meaningless jargon.\n"
        f"- STRICTLY FORBIDDEN: sports, football, cricket, politics, Bollywood gossip, stock market.\n"
        f"Return valid JSON ONLY with key 'topics' containing {needed} clear, high-CTR topics in {language}. "
        f"Avoid these already used topics: [{avoid_sample}]."
    )
    for client, model_name, use_json in attempts:
        try:
            kwargs = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.75}
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            raw = data.get("topics") or []
            if isinstance(raw, list) and raw:
                cleaned = [str(t).strip() for t in raw if str(t).strip() and str(t).strip().lower() not in avoid]
                if cleaned:
                    return cleaned[:needed]
        except Exception:
            continue
    return [
        "कैलाश पर्वत और भगवान शिव का अनसुलझा रहस्य",
        "कामाख्या मंदिर और तंत्र साधना का गुप्त विज्ञान",
        "पद्मनाभस्वामी मंदिर के सातवें दरवाजे का रहस्य",
        "शनि और राहु की युति का ज्योतिषीय प्रभाव",
        "महाभारत के अश्वत्थामा के अमर होने का सच",
        "प्राचीन भारतीय वास्तु शास्त्र के 5 गुप्त नियम",
    ][:needed]


def fetch_trending_topics(
    count: int = 6,
    geo: str = "IN",
    language: str = "Hindi",
    api_key: str = "",
) -> List[str]:
    """
    Fetch current India trends as context and curate fresh, non-duplicate topics
    strictly in Mythology, Astrology, Ancient History, Temples, Tantra & Secrets.
    """
    used = load_published_topics()
    news_hints: List[str] = []

    for rss_url in [
        f"https://trends.google.com/trending/rss?geo={geo}",
        f"https://news.google.com/rss?hl=hi&gl={geo}&ceid={geo}:hi",
    ]:
        for t in _fetch_rss_titles(rss_url, limit=25):
            has_valid_script = bool(re.search(r"[A-Za-z0-9\u0900-\u097F]", t))
            has_other_indic = bool(re.search(r"[\u0980-\u0D7F]", t))
            if has_valid_script and not has_other_indic and t not in news_hints:
                news_hints.append(t)

    return _brainstorm_trending_topics(count, used, language, api_key, news_hints=news_hints)[:count]


def select_best_agent_for_topic(topic: str, scenes: List[dict], last_agent_label: str = "") -> str:
    """
    1st Priority Default: Dhaara (Aoede - Sweet & Expressive Female, index 0).
    Uses Dhaara as the primary voice across automated YouTube videos.
    """
    agents = [a["label"] for a in config.STORYTELLING_AGENTS]
    return agents[0]


def generate_youtube_seo_metadata(
    topic: str,
    scenes: List[dict],
    is_short: bool = False,
    language: str = "Hindi",
    api_key: str = "",
) -> Dict[str, object]:
    """Generate high-CTR YouTube Title, SEO Description, Tags, and Hashtags."""
    summary = " ".join((s.get("script_text") or "") for s in scenes[:3])[:600]
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    attempts = []
    if key:
        gem = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key, timeout=25.0)
        for m in _discover_gemini_models(key)[:5]:
            attempts.append((gem, m, True))
    ol = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ol, config.OLLAMA_PRIMARY_MODEL, True))

    kind = "YouTube Short (vertical, under 60s)" if is_short else "YouTube Long Storytelling Video"
    prompt = (
        f"Generate high-CTR, search-optimized YouTube SEO metadata in {language} for this {kind} on topic '{topic}'. "
        f"Script snippet: '{summary}'. Return valid JSON ONLY:\n"
        "{\n"
        '  "title": "curiosity-driven clickable title under 80 chars (mix clear Hindi + 1-2 searchable keywords)",\n'
        '  "description": "rich 3-paragraph SEO description with keywords, viewer question CTA, and clear summary",\n'
        '  "tags": ["12 to 15 high-search Hindi and English YouTube tags"],\n'
        '  "hashtags": ["#Shorts", "#HindiStories", "#Mythology", "#AncientIndia", "#Mystery", "#SanatanDharma"]\n'
        "}"
    )

    credits_footer = (
        "\n\n---\n"
        "Royalty-Free Visuals & Music Credits:\n"
        "• Stock Videos: Coverr.co (Free License)\n"
        "• Motion Graphics provided by http://www.tubebacks.com (https://www.youtube.com/@Freevideobacks)\n"
        "• Archival Photos & Maps: Wikimedia Commons / Openverse / OpenStreetMap\n"
        "• Background & Outro Music: Mixkit Stock Music (Free License)"
    )

    for client, model_name, use_json in attempts:
        try:
            kwargs = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.6}
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            title = str(data.get("title") or topic).strip()[:95]
            if is_short and "#shorts" not in title.lower():
                title = f"{title[:85]} #Shorts"
            elif not is_short:
                title = re.sub(r"\[?\s*#?shorts\s*\]?", "", title, flags=re.IGNORECASE).strip()
            hashtags = [str(h).strip() for h in (data.get("hashtags") or []) if str(h).strip()]
            if is_short and "#Shorts" not in hashtags:
                hashtags.insert(0, "#Shorts")
            elif not is_short:
                hashtags = [h for h in hashtags if "shorts" not in h.lower()]
            tags = [str(t).strip() for t in (data.get("tags") or []) if str(t).strip()][:15]
            desc_body = str(data.get("description") or topic).strip()
            full_desc = f"{desc_body}{credits_footer}\n\n{' '.join(hashtags[:12])}".strip()
            return {"title": title, "description": full_desc, "tags": tags, "hashtags": hashtags}
        except Exception:
            continue

    fallback_tags = ["Hindi Story", "Trending", "YouTube India", topic[:30]]
    fallback_hash = ["#Shorts", "#Trending", "#HindiStory"] if is_short else ["#Trending", "#HindiStory", "#Documentary"]
    title = f"{topic[:82]} #Shorts" if is_short else topic[:95]
    return {
        "title": title,
        "description": f"{topic}\n\nSubscribe for more stories!\n\n{' '.join(fallback_hash)}",
        "tags": fallback_tags,
        "hashtags": fallback_hash,
    }
