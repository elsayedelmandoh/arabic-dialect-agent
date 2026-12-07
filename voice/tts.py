"""Speech out, through the tiny-voca component.

The TTS lives in its own repo (elsayedelmandoh/egyptian-tts-tiny-voca) and is used
from there, not copied here. Point TINY_VOCA_REPO at a clone of it, or keep the
two repos side by side.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def _load_engine(repo: str):
    path = Path(repo).expanduser().resolve()
    if not (path / "tiny_voca_tts").is_dir():
        raise FileNotFoundError(
            f"no tiny_voca_tts package in {path}. Clone elsayedelmandoh/egyptian-tts-tiny-voca "
            "next to this repo, or set TINY_VOCA_REPO."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from tiny_voca_tts import TinyVocaONNX

    return TinyVocaONNX


class TinyVocaTTS:
    """The tiny-voca Arabic TTS, as a component."""

    def __init__(self, repo: str | None = None, voice: str = "arcs_male", threads: int = 0):
        engine_class = _load_engine(repo or os.environ.get("TINY_VOCA_REPO", "../egyptian-tts-tiny-voca"))
        self.voice = voice
        self.threads = threads or os.cpu_count() or 2
        started = time.time()
        self.engine = engine_class(threads=self.threads)
        self.load_seconds = round(time.time() - started, 2)

    def speak(self, text: str, out_path: str | Path | None = None) -> dict:
        """Synthesize one answer. Returns the path plus what it cost."""
        import soundfile as sf

        started = time.time()
        result = self.engine.synthesize(text, voice=self.voice)
        seconds = round(time.time() - started, 2)
        if out_path is not None:
            sf.write(str(out_path), result.audio, result.sample_rate)
        return {
            "wav": str(out_path) if out_path else "",
            "audio_seconds": round(float(result.audio_seconds), 2),
            "seconds": seconds,
            "realtime_factor": round(float(result.audio_seconds) / seconds, 2) if seconds else 0.0,
            "first_audio_seconds": round(float(result.first_audio_seconds), 2),
            "voice": self.voice,
            "load_seconds": self.load_seconds,
        }
