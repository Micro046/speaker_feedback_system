"""Revisit missing reviews without changing the timed run or resending successful reviews."""

import asyncio
import json
import pickle
import sys
from pathlib import Path

import httpx
from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from dotenv import dotenv_values
from openai import AsyncOpenAI
from review_reports import TITLES

from speaker_feedback.reporting import combined_recommendations as report
from speaker_feedback.reporting.rehearsal import render_guide, words_from_speech


async def retry(folder, visual_only=False):
    def read(key):
        return json.loads((folder / (key + ".json")).read_text())

    set_tracing_disabled(True)
    payload = read("content-payload")
    content = (
        read("retry-content")
        if (folder / "retry-content.json").exists()
        else read("content-report")
    )
    resumed = (folder / "retry-visual.json").exists()
    visual = read("retry-visual") if resumed else read("visual-report")
    original = content["slides"]
    todo = {s["slide_id"] for s in original if s.get("verification") == "request_failed"}
    if visual_only:
        statuses = {"Analysis Failed"} if resumed else {"Analysis Failed", "Unavailable"}
        todo = {str(s["slide_id"]) for s in visual["slides"] if s["status"] in statuses}
    if not todo:
        return
    records = []

    async def log(response):
        await response.aread()
        usage = response.json().get("usage") or {}
        records.append(dict(status=response.status_code, cost=usage.get("cost")))
        if response.is_success and usage.get("cost") != 0:
            raise RuntimeError("Missing zero-cost confirmation")

    hooks = report.FreeRoutePacer().hooks(log)
    async with httpx.AsyncClient(timeout=75, event_hooks=hooks) as http:
        client = AsyncOpenAI(
            base_url=report.OPEN_ROUTER_BASE_URL,
            api_key=dotenv_values(".env")["OPEN_ROUTER"],
            http_client=http,
            max_retries=0,
        )
        model = OpenAIChatCompletionsModel(model="openrouter/free", openai_client=client)
        sem = asyncio.Semaphore(1)
        if visual_only:
            agent = report._build_visual_agent(model)
            cfg = report.VisualRunConfig(max_concurrency=1, max_retries=1)
            merged = {
                str(s["slide_id"]): s
                for s in report._merge_visual_slide_data(read("visual-payload"))
            }
            for i, old in enumerate(visual["slides"]):
                sid = str(old["slide_id"])
                if sid in todo and sid in merged:
                    visual["slides"][i] = await report._analyze_visual_slide(
                        merged[sid], agent, sem, cfg
                    )
                    print(sid, visual["slides"][i]["status"], flush=True)
        else:
            agent = report._build_content_agent(model)
            cfg = report.ContentRunConfig(max_concurrency=1, max_retries=1)
            for i, slide in enumerate(report.prepare(payload)):
                if slide["slide_id"] in todo:
                    assert slide["slide_id"] == original[i]["slide_id"]
                    original[i] = await report._analyze_content_slide(
                        slide, payload["overall"], payload["derived_metrics"], agent, sem, cfg
                    )
                    print(slide["slide_id"], original[i].get("verification"), flush=True)
    assert all(r["cost"] == 0 for r in records if r["status"] == 200)
    log_file = "retry-visual-log.json" if visual_only else "retry-log.json"
    history = json.loads((folder / log_file).read_text()) if (folder / log_file).exists() else []
    (folder / log_file).write_text(json.dumps(history + records, indent=2))
    if visual_only:
        (folder / "retry-visual.json").write_text(json.dumps(visual, indent=2))
    else:
        (folder / "retry-content.json").write_text(json.dumps(content, indent=2))
    with (folder / "analyze_speech_tool.pkl").open("rb") as f:
        words = words_from_speech(pickle.load(f))
    render_guide(folder / "retry.pdf", content, visual, words, TITLES[folder.name])


if __name__ == "__main__":
    asyncio.run(retry(Path("data/outputs/optimized") / sys.argv[1], "--visual" in sys.argv))
