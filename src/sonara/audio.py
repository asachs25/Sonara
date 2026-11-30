"""Audio helpers shared by training and inference."""

from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

SAMPLE_RATE = 8000


def to_mono_8k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
  """Mix down to mono and resample to 8 kHz. `audio` has shape (frames, channels)."""
  mono = audio.mean(axis=1)
  if sample_rate != SAMPLE_RATE:
    factor = gcd(sample_rate, SAMPLE_RATE)
    mono = resample_poly(mono, SAMPLE_RATE // factor, sample_rate // factor)
  return mono.astype(np.float32, copy=False)


def read_audio(path: Path, frames: int = -1) -> np.ndarray:
  """Read an audio file as mono 8 kHz float32 (optionally only the first `frames`)."""
  audio, sample_rate = sf.read(path, frames=frames, dtype="float32", always_2d=True)
  return to_mono_8k(audio, sample_rate)


def convert_flac_to_8k(src: Path, dest: Path) -> None:
  """Replace a downloaded FLAC by a mono 8 kHz 16-bit copy to keep the cache small."""
  info = sf.info(src)
  if info.samplerate == SAMPLE_RATE and info.channels == 1:
    src.replace(dest)
    return

  audio = read_audio(src)
  audio = np.clip(audio, -1.0, 1.0)
  sf.write(dest, audio, samplerate=SAMPLE_RATE, format="FLAC", subtype="PCM_16")
  src.unlink(missing_ok=True)
