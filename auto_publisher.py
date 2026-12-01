import argparse
import datetime
import os
import shutil
import subprocess

if os.name == "nt":
    _ORIG_POPEN = subprocess.Popen

    class _NoWindowPopen(_ORIG_POPEN):
        def __init__(self, *args, **kwargs):
            flags = kwargs.get("creationflags", 0) or 0
            if not (flags & 0x00000010):
                kwargs["creationflags"] = flags | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            super().__init__(*args, **kwargs)

    subprocess.Popen = _NoWindowPopen

import config
from engine.script_gen import generate_script_and_scenes
from engine.voice_gen import _clean_tts_text, generate_voiceovers
from engine.visual_gen import generate_visuals
from engine.video_editor import assemble_video
from engine.thumbnail_gen import generate_ai_thumbnail
from engine.qa_agent import (
    qa_check_audio,
    qa_check_script,
    qa_check_video,
    record_qa_audit,
)
from engine.trending_agent import (
    fetch_trending_topics,
    generate_youtube_seo_metadata,
    record_published_topic,
    select_best_agent_for_topic,
)
from engine.youtube_uploader import get_authenticated_youtube_service, upload_video_to_youtube


def _build_and_verify_one(
    idx: int,
    total_slots: int,
    video_format: str,
    num_scenes: int,
    is_short: bool,
    topic: str,
    batch_dir: str,
    last_agent_label: str,
    language: str,
    dry_run: bool,
    api_key: str,
) -> tuple:
    """Build one Short/Long video and pass all 3 QA stages before YouTube upload."""
    kind = "SHORT" if is_short else "LONG"
    exp_w, exp_h = config.RESOLUTIONS[video_format]
    job_temp = os.path.join(config.TEMP_DIR, f"auto_job_{idx}")

    scenes = None
    audios = None
    chosen_agent = ""
    script_score = 0
    script_reason = ""
    audio_dur = 0.0

    # Stage 1 & 2: Script + Hindi Grammar QA and Audio QA (up to 3 attempts)
    for attempt in range(1, 4):
        shutil.rmtree(job_temp, ignore_errors=True)
        os.makedirs(job_temp, exist_ok=True)

        scenes = generate_script_and_scenes(
            topic=topic,
            num_scenes=num_scenes,
            video_format=video_format,
            language=language,
            script_model=config.SCRIPT_MODELS[0],
            script_api_key=api_key,
        )
        for sc in scenes:
            sc["script_text"] = _clean_tts_text(sc.get("script_text") or sc.get("hindi_text") or "")

        s_ok, script_score, script_reason = qa_check_script(topic, scenes, language=language, api_key=api_key)
        if not s_ok:
            print(f"  [QA Script FAIL attempt {attempt}] score={script_score}/10: {script_reason}")
            continue

        chosen_agent = select_best_agent_for_topic(topic, scenes, last_agent_label=last_agent_label)
        print(f"  Attempt {attempt} [Script QA {script_score}/10 PASS]: Voice = {chosen_agent}")

        audios = generate_voiceovers(
            scenes=scenes,
            agent_label=chosen_agent,
            language=language,
            temp_dir=job_temp,
            voice_model=config.VOICE_MODELS[0],
            voice_speed=0.90,
            api_key=api_key,
        )
        a_ok, audio_dur, a_reason = qa_check_audio(audios)
        if a_ok:
            print(f"  [Audio QA PASS] {a_reason}")
            break
        print(f"  [QA Audio FAIL attempt {attempt}]: {a_reason}")
        audios = None

    if not scenes or not audios:
        record_qa_audit({
            "status": "FAIL",
            "stage": "SCRIPT_OR_AUDIO",
            "kind": kind,
            "topic": topic,
            "script_score": script_score,
            "reason": script_reason or "Failed script/audio QA after 3 attempts",
            "uploaded": False,
        })
        return False, last_agent_label, None

    seo = generate_youtube_seo_metadata(
        topic=topic,
        scenes=scenes,
        is_short=is_short,
        language=language,
        api_key=api_key,
    )

    thumb_fmt = "9:16 Shorts Cover (720x1280)" if is_short else "16:9 YouTube Thumbnail (1280x720)"
    thumb_path, thumb_note = generate_ai_thumbnail(
        scenes=scenes,
        thumb_format=thumb_fmt,
        language=language,
        custom_title="",
        script_model=config.SCRIPT_MODELS[0],
        script_api_key=api_key,
    )
    out_thumb = os.path.join(batch_dir, f"{idx}_{kind.lower()}_thumb.jpg")
    shutil.copy2(thumb_path, out_thumb)

    visuals = generate_visuals(
        scenes=scenes,
        video_format=video_format,
        visual_engine=config.VISUAL_ENGINES[0],
        temp_dir=job_temp,
    )

    out_mp4 = os.path.join(batch_dir, f"{idx}_{kind.lower()}.mp4")
    assemble_video(
        visual_paths=visuals,
        audio_paths=audios,
        video_format=video_format,
        output_path=out_mp4,
        temp_dir=job_temp,
        scenes=scenes,
        bgm_mood="Auto-Detect from Script",
        bgm_volume=config.DEFAULT_BGM_VOLUME,
        cover_image_path=out_thumb if is_short else None,
    )

    # Stage 3: Final Rendered Video & Thumbnail QA BEFORE spending YouTube quota
    min_dur = 61.0 if is_short else 420.0
    max_dur = 118.0 if is_short else 900.0
    v_ok, v_meta, v_reason = qa_check_video(out_mp4, out_thumb, exp_w, exp_h, min_duration=min_dur, max_duration=max_dur)
    if not v_ok:
        print(f"  [QA Video FAIL — UPLOAD BLOCKED] {v_reason}")
        record_qa_audit({
            "status": "FAIL",
            "stage": "VIDEO_QA",
            "kind": kind,
            "topic": topic,
            "voice_agent": chosen_agent,
            "script_score": script_score,
            "audio_duration_sec": audio_dur,
            "reason": v_reason,
            "meta": v_meta,
            "uploaded": False,
        })
        return False, chosen_agent, None

    print(f"  [Video QA PASS] {v_reason}")
    upload_info = {"status": "dry_run", "privacy": "private", "url": ""}
    if not dry_run:
        upload_info = upload_video_to_youtube(
            video_path=out_mp4,
            thumbnail_path=out_thumb,
            title=str(seo["title"]),
            description=str(seo["description"]),
            tags=list(seo["tags"]),
            privacy_status="private",
        )
        record_published_topic({
            "timestamp": datetime.datetime.now().isoformat(),
            "topic": topic,
            "kind": kind,
            "voice_agent": chosen_agent,
            "title": seo["title"],
            "youtube_url": upload_info.get("url", ""),
            "thumbnail_attached": upload_info.get("thumbnail_attached", ""),
        })

    record_qa_audit({
        "status": "PASS",
        "stage": "ALL_PASSED",
        "kind": kind,
        "topic": topic,
        "voice_agent": chosen_agent,
        "script_score": script_score,
        "audio_duration_sec": audio_dur,
        "video_meta": v_meta,
        "title": seo["title"],
        "thumb_note": thumb_note,
        "uploaded": not dry_run,
        "youtube_url": upload_info.get("url", ""),
    })

    print(f"Done [{idx}/{total_slots} {kind}] Title: {seo['title']} | Voice: {chosen_agent} | Upload: {upload_info}")
    return True, chosen_agent, {"topic": topic, "kind": kind, "voice": chosen_agent, "seo": seo, "video": out_mp4, "thumb": out_thumb, "upload": upload_info}


def run_daily_batch(
    num_shorts: int = 5,
    num_long: int = 1,
    language: str = "Hindi",
    dry_run: bool = False,
    api_key: str = "",
) -> list:
    """
    Daily automated pipeline within YouTube Data API v3 free quota (~10,000 units/day):
    5 Shorts + 1 Long = 6 uploads (~9,900 units/day), gated by Script/Audio/Video QA before upload.
    """
    total_needed = max(0, int(num_shorts)) + max(0, int(num_long))
    if total_needed == 0:
        print("Nothing to generate (num_shorts=0, num_long=0).")
        return []

    # Fetch extra backup topics so if any topic fails QA, a replacement video can be built
    topics = fetch_trending_topics(count=total_needed + 4, geo="IN", language=language, api_key=api_key)
    print(f"Fetched {len(topics)} niche trending topics: {topics}")

    slots = [("9:16 YouTube Shorts", 6, True)] * int(num_shorts) + [("16:9 YouTube Long", 14, False)] * int(num_long)
    batch_dir = os.path.join(config.OUTPUT_DIR, "auto_batch_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(batch_dir, exist_ok=True)
    log_path = os.path.join(config.OUTPUT_DIR, "auto_agent_last.log")

    results = []
    last_agent_label = ""
    topic_cursor = 0

    for slot_idx, (video_format, num_scenes, is_short) in enumerate(slots, start=1):
        kind = "SHORT" if is_short else "LONG"
        while topic_cursor < len(topics):
            topic = topics[topic_cursor]
            topic_cursor += 1
            print(f"\n[{slot_idx}/{len(slots)}] Building {kind}: {topic}")
            try:
                ok, last_agent_label, item = _build_and_verify_one(
                    idx=slot_idx,
                    total_slots=len(slots),
                    video_format=video_format,
                    num_scenes=num_scenes,
                    is_short=is_short,
                    topic=topic,
                    batch_dir=batch_dir,
                    last_agent_label=last_agent_label,
                    language=language,
                    dry_run=dry_run,
                    api_key=api_key,
                )
                if ok and item:
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(f"[{datetime.datetime.now().isoformat()}] PASS [{kind}] {topic} -> {item['upload']}\n")
                    results.append(item)
                    break
            except Exception as exc:
                err_msg = f"[{datetime.datetime.now().isoformat()}] ERROR [{kind}] {topic}: {exc}"
                print(f"  [!] {err_msg} — trying backup topic...")
                record_qa_audit({
                    "status": "FAIL",
                    "stage": "EXCEPTION",
                    "kind": kind,
                    "topic": topic,
                    "reason": str(exc),
                    "uploaded": False,
                })
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(err_msg + "\n")

    return results


def main():
    parser = argparse.ArgumentParser(description="Automated Daily Trending VideoCreator -> YouTube Private Publisher")
    parser.add_argument("--shorts", type=int, default=5, help="Number of 9:16 Shorts per day (default: 5)")
    parser.add_argument("--long", type=int, default=1, help="Number of 16:9 Long videos per day (default: 1)")
    parser.add_argument("--language", type=str, default="Hindi", choices=["Hindi", "English"])
    parser.add_argument("--dry-run", action="store_true", help="Generate & QA-verify videos locally without uploading to YouTube")
    parser.add_argument("--auth-only", action="store_true", help="Run 1-time YouTube OAuth login to save token.json")
    args = parser.parse_args()

    if args.auth_only:
        get_authenticated_youtube_service()
        print("YouTube OAuth authenticated and token.json saved successfully!")
        return

    run_daily_batch(
        num_shorts=args.shorts,
        num_long=args.long,
        language=args.language,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
