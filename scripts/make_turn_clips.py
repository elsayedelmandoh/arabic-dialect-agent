"""Build the README turn clips from the audio a Colab run produced.

    python scripts/make_turn_clips.py /path/to/samples_manifest.json /path/to/wavs

Each clip is one full turn: the recorded question, a 0.4 s pause, then the answer
the pipeline spoke. Both parts are resampled to 24 kHz mono and the whole turn is
normalised to -16 LUFS, so the question and the answer sit at the same level. The
question audio is CC-BY-SA-4.0 dataset audio, so the clips are too; the answer
audio is this repo's own output.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples"
SLUGS = {
    0: "01_weekends",
    6: "02_music",
    9: "03_travel",
    11: "04_best_place",
    48: "05_favorite_film",
    35: "06_daily_routine",
    277: "07_where_from",
    321: "08_travel_abroad",
}


def build(entry, workdir):
    slug = SLUGS[entry["row"]]
    question = Path(workdir) / entry["question_wav"]
    answer = Path(workdir) / entry["answer_wav"]
    target = OUT / (slug + ".wav")
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(question), "-i", str(answer),
        "-filter_complex",
        "[0:a]aresample=24000,apad=pad_dur=0.4[q];"
        "[q][1:a]concat=n=2:v=0:a=1[cat];"
        "[cat]loudnorm=I=-16:TP=-1.5:LRA=11[out]",
        "-map", "[out]", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(target),
    ], check=True)
    return slug, target


def main():
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    workdir = sys.argv[2]
    OUT.mkdir(exist_ok=True)
    rows = []
    for entry in manifest["entries"]:
        slug, target = build(entry, workdir)
        rows.append({
            "file": target.name,
            "row": entry["row"],
            "dataset": manifest["dataset"],
            "dataset_transcript": entry["dataset_transcript"],
            "heard": entry["heard"],
            "answer": entry["answer"],
            "tool_calls": [f"{s['name']}({s['arguments']}) = {s['result']}" for s in entry["tool_steps"]],
            "audio_in_seconds": entry["audio_in_seconds"],
            "audio_out_seconds": entry["audio_out_seconds"],
            "asr_seconds": entry["asr_seconds"],
            "agent_seconds": entry["agent_seconds"],
            "tts_seconds": entry["tts_seconds"],
            "total_seconds": entry["total_seconds"],
            "cpus": entry["cpus"],
        })
    (OUT / "manifest.json").write_text(
        json.dumps({"license": "CC-BY-SA-4.0 (the question audio comes from the dataset named per clip)",
                    "clips": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["file"], row["audio_in_seconds"], row["audio_out_seconds"], row["total_seconds"])


if __name__ == "__main__":
    main()
