"""Speech to text with faster-whisper on the CPU."""
from __future__ import annotations

import os
import time
from pathlib import Path


class WhisperASR:
    """faster-whisper on CPU, int8. One model, loaded once and reused."""

    def __init__(self, model_size: str = "small", threads: int = 0, language: str = "ar", compute_type: str = "int8"):
        from faster_whisper import WhisperModel

        self.language = language
        self.model_size = model_size
        self.threads = threads or os.cpu_count() or 2
        started = time.time()
        self.model = WhisperModel(model_size, device="cpu", compute_type=compute_type, cpu_threads=self.threads)
        self.load_seconds = round(time.time() - started, 2)

    def transcribe(self, wav_path: str | Path) -> dict:
        """Transcribe one file. Returns the text plus what it cost."""
        started = time.time()
        segments, info = self.model.transcribe(
            str(wav_path),
            language=self.language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        seconds = round(time.time() - started, 2)
        audio_seconds = round(float(getattr(info, "duration", 0.0)), 2)
        return {
            "text": text,
            "audio_seconds": audio_seconds,
            "seconds": seconds,
            "realtime_factor": round(audio_seconds / seconds, 2) if seconds else 0.0,
            "model": self.model_size,
            "threads": self.threads,
            "load_seconds": self.load_seconds,
        }
