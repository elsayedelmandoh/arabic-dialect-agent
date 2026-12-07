"""One spoken turn from the command line.

    python -m voice.demo --model models/Jais-3-7B-Q4_K_M.gguf --wav question.wav --out answer.wav
    python -m voice.demo --brain karnak --question "معايا ٣٥ جنيه وصرفت ١٢" --out answer.wav

With --question the question audio is synthesized by the same TTS component
first, which is how the demo runs on a box with no microphone. Say so when
quoting the numbers: ASR on synthetic speech is not ASR on a person.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

from agent.brains import build_brain
from voice.asr import WhisperASR
from voice.tts import TinyVocaTTS
from voice.turn import spoken_turn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Speech in, Egyptian dialect answer out, speech back.")
    parser.add_argument("--brain", default="jais", choices=("jais", "karnak"))
    parser.add_argument("--model", default="", help="GGUF path for --brain jais")
    parser.add_argument("--repo", default="Applied-Innovation-Center/Karnak-6B-v1.0", help="HF repo for --brain karnak")
    parser.add_argument("--wav", default="", help="a recorded question, mono wav")
    parser.add_argument("--question", default="", help="text to synthesize as the question instead of --wav")
    parser.add_argument("--out", default="answer.wav", help="where to write the spoken answer")
    parser.add_argument("--asr-model", default="small", help="faster-whisper size: tiny, base, small, medium")
    parser.add_argument("--voice", default="arcs_male")
    parser.add_argument("--no-think", action="store_true", help="skip the Jais thinking block and answer straight away")
    parser.add_argument("--tts-repo", default=os.environ.get("TINY_VOCA_REPO", "../egyptian-tts-tiny-voca"))
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if not args.wav and not args.question:
        parser.error("give --wav or --question")
    if args.brain == "jais" and not args.model:
        parser.error("--model is required for --brain jais")

    threads = args.threads or os.cpu_count() or 2
    tts = TinyVocaTTS(repo=args.tts_repo, voice=args.voice, threads=threads)
    asr = WhisperASR(model_size=args.asr_model, threads=threads)
    brain = (
        build_brain("jais", model=args.model, think=not args.no_think)
        if args.brain == "jais"
        else build_brain("karnak", repo=args.repo)
    )

    wav_in = args.wav
    question_tts = None
    if not wav_in:
        target = os.path.join(tempfile.mkdtemp(), "question.wav")
        question_tts = tts.speak(args.question, target)
        wav_in = question_tts["wav"]

    result = spoken_turn(asr, brain, tts, wav_in, args.out)
    result["question_was_synthesized"] = bool(args.question)
    if question_tts:
        result["question_tts"] = question_tts

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"brain: {brain.label}")
        print(f"heard: {result['heard']['text']}")
        for step in result["tool_steps"]:
            print(f"tool: {step['name']}({step['arguments']}) -> {step['result']}")
        print(f"answer: {result['answer']}")
        print(f"wrote {result['said']['wav']}")
        print(json.dumps(result["stages"], ensure_ascii=False))
        print(f"total {result['total_seconds']}s for {result['audio_in_seconds']}s of speech")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
