"""Measure the voice pipeline: speech in, the agent with its tools, speech out.

    python -m voice.measure --model models/Jais-3-7B-Q4_K_M.gguf --out voice_run.json

It loads the three components, fetches one real Egyptian-Arabic recording, times the
ASR on its own (three passes), the agent on its own, the TTS on its own, then one
full spoken turn end to end. The summary is printed as JSON and written to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_DATASET = "marioraafat10/arzen-clean"
DEFAULT_QUESTION = "معايا ٣٥ جنيه وصرفت ١٢ جنيه، فاضل معايا كام؟"


def fetch_clip(dataset: str, workdir: Path, row: int = 0, split: str = "train") -> dict:
    """Fetch one row of a public dataset and decode it to 16 kHz mono wav."""
    api = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
        {"dataset": dataset, "config": "default", "split": split, "offset": row, "length": 1}
    )
    payload = json.load(urllib.request.urlopen(api))["rows"][0]["row"]
    raw = workdir / "question.raw"
    wav = workdir / "question.wav"
    urllib.request.urlretrieve(payload["audio"][0]["src"], raw)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
    )
    return {"transcript": payload.get("transcript") or payload.get("text") or "", "wav": str(wav)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure one spoken turn, stage by stage.")
    parser.add_argument("--model", required=True, help="GGUF path for the Jais brain")
    parser.add_argument("--tts-repo", default=os.environ.get("TINY_VOCA_REPO", "../arabic-tts-tiny-voca"))
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="public dataset with real Egyptian audio")
    parser.add_argument("--asr-model", default="small")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--passes", type=int, default=3, help="ASR passes, so the number is not one lucky run")
    parser.add_argument("--workdir", default="/content/voice_work")
    parser.add_argument("--out", default="", help="write the summary JSON here")
    args = parser.parse_args(argv)

    print("voice.measure starting", flush=True)

    from agent.brains import JaisBrain
    from agent.loop import run_turn
    from voice.asr import WhisperASR
    from voice.tts import TinyVocaTTS
    from voice.turn import spoken_turn

    threads = args.threads or os.cpu_count() or 2
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    tts = TinyVocaTTS(repo=args.tts_repo, threads=threads)
    tts_load = round(time.time() - started, 2)
    asr = WhisperASR(model_size=args.asr_model, threads=threads)
    started = time.time()
    brain = JaisBrain(args.model, n_ctx=4096, threads=threads, think=False)
    brain_load = round(time.time() - started, 2)
    loads = {"tts": tts_load, "asr": asr.load_seconds, "brain": brain_load}
    print("loads", json.dumps(loads), flush=True)

    clip = fetch_clip(args.dataset, workdir)
    print("dataset transcript:", clip["transcript"], flush=True)

    asr_runs = [asr.transcribe(clip["wav"]) for _ in range(args.passes)]
    for run in asr_runs:
        print(json.dumps(run, ensure_ascii=False), flush=True)

    heard = asr_runs[-1]["text"]
    turn = run_turn(brain, heard)
    print("heard:", heard, flush=True)
    for step in turn["tool_steps"]:
        print("tool:", step["name"], step["arguments"], "->", step["result"], flush=True)
    print("answer:", turn["answer"], flush=True)

    answer_tts = tts.speak(turn["answer"], workdir / "answer.wav")
    print("tts", json.dumps(answer_tts, ensure_ascii=False), flush=True)

    spoken = spoken_turn(asr, brain, tts, clip["wav"], workdir / "answer_full.wav")
    summary = {
        "input": f"{args.dataset}, row 0 (real human speech)",
        "dataset_transcript": clip["transcript"],
        "heard": spoken["heard"]["text"],
        "tool_calls": [f"{s['name']}({s['arguments']}) = {s['result']}" for s in spoken["tool_steps"]],
        "answer": spoken["answer"],
        "stages": spoken["stages"],
        "audio_in_seconds": spoken["audio_in_seconds"],
        "audio_out_seconds": spoken["audio_out_seconds"],
        "total_seconds": spoken["total_seconds"],
        "spoken_turn_realtime_factor": spoken["spoken_turn_realtime_factor"],
        "loads": loads,
        "cpus": threads,
        "asr_passes": [
            {"seconds": r["seconds"], "realtime_factor": r["realtime_factor"], "text": r["text"]} for r in asr_runs
        ],
        "agent_alone": {
            "seconds": turn["seconds"],
            "tokens": turn["tokens"],
            "tokens_per_second": turn["tokens_per_second"],
        },
        "tts_alone": {
            key: answer_tts[key]
            for key in ("audio_seconds", "seconds", "realtime_factor", "first_audio_seconds")
        },
    }

    control = tts.speak(DEFAULT_QUESTION, workdir / "control_question.wav")
    control_heard = asr.transcribe(workdir / "control_question.wav")
    summary["control"] = {"tts": control, "asr": control_heard}

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("VOICE_JSON " + json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
