"""The voice layer: speech in, dialect answer out, speech back.

Each stage is timed on its own so the README can quote real numbers instead of
an end-to-end guess.
"""

from voice.asr import WhisperASR
from voice.tts import TinyVocaTTS
from voice.turn import spoken_turn

__all__ = ["WhisperASR", "TinyVocaTTS", "spoken_turn"]
