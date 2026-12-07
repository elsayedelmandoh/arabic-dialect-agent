"""One spoken turn, end to end, with every stage timed."""
from __future__ import annotations

import time
from pathlib import Path

from agent.loop import run_turn


def spoken_turn(asr, brain, tts, wav_in: str | Path, wav_out: str | Path | None = None) -> dict:
    """Hear a question, answer it with the agent, say the answer back."""
    started = time.time()
    heard = asr.transcribe(wav_in)
    agent_started = time.time()
    turn = run_turn(brain, heard["text"], retry_canned=True)
    agent_seconds = round(time.time() - agent_started, 2)
    said = tts.speak(turn["answer"], wav_out)
    total = round(time.time() - started, 2)
    return {
        "brain": brain.label,
        "question_wav": str(wav_in),
        "heard": heard,
        "answer": turn["answer"],
        "tool_steps": turn["tool_steps"],
        "said": said,
        "stages": {
            "asr_seconds": heard["seconds"],
            "agent_seconds": agent_seconds,
            "tts_seconds": said["seconds"],
        },
        "total_seconds": total,
        "audio_in_seconds": heard["audio_seconds"],
        "audio_out_seconds": said["audio_seconds"],
        "spoken_turn_realtime_factor": round(total / max(heard["audio_seconds"], 0.1), 2),
    }
