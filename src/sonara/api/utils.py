"""Helpers of the API: load the model, read the audio, build the answer."""

from functools import cache
import io
from pathlib import Path
import zipfile

from fastapi import HTTPException
from google.api_core import exceptions as google_exceptions
from google.cloud import storage
import soundfile as sf
import torch

from src.sonara.audio import SAMPLE_RATE, to_mono_8k
from src.sonara.config import env_bool, env_int, env_required, env_str
from src.sonara.model import load_model


def load_model_from_env():
  """The model named MODEL_NAME (in MODELS_DIR), and how to run it."""
  path = Path(env_str("MODELS_DIR", "models")) / f"{env_required('MODEL_NAME')}.pth"
  if not path.is_file():
    raise RuntimeError(f"Model file not found: {path}")

  settings = dict(
      # true for models trained with MIXTURE_CONSISTENCY (dprnn_v10).
      consistent=env_bool("MODEL_MIXTURE_CONSISTENCY", False),
      leak_gate=env_bool("LEAK_GATE", False),
  )
  return load_model(path), path.stem, settings


@cache
def gcs_client() -> storage.Client:
  """One client for the whole server: creating one costs an authentication."""
  return storage.Client()


def split_gcs_uri(uri: str) -> tuple[str, str]:
  """gs://bucket/path -> (bucket, path)."""
  bucket, _, path = uri.removeprefix("gs://").partition("/")
  if not uri.startswith("gs://") or not bucket:
    raise HTTPException(status_code=400, detail=f"Invalid GCS URI: {uri}")
  return bucket, path


def download_from_gcs(uri: str) -> bytes:
  bucket, path = split_gcs_uri(uri)
  try:
    return gcs_client().bucket(bucket).blob(path).download_as_bytes()
  except google_exceptions.NotFound:
    raise HTTPException(status_code=404, detail=f"Not found: {uri}") from None
  except google_exceptions.Forbidden:
    raise HTTPException(status_code=403, detail=f"No access to {uri}") from None


def read_mixture(audio_file) -> torch.Tensor:
  """Decode an audio file (bytes or file object) to mono 8 kHz.

  The duration is checked before decoding: a recording that is too long is
  refused without being decoded first.
  """
  if isinstance(audio_file, bytes):
    audio_file = io.BytesIO(audio_file)
  max_seconds = env_int("PREDICT_MAX_SECONDS", 14400)
  try:
    with sf.SoundFile(audio_file) as sound:
      if sound.frames > max_seconds * sound.samplerate:
        raise HTTPException(status_code=413, detail=f"Audio is longer than {max_seconds} seconds.")
      audio = sound.read(dtype="float32", always_2d=True)
      sample_rate = sound.samplerate
  except sf.LibsndfileError:
    raise HTTPException(status_code=400, detail="Unreadable audio file.") from None

  mixture = torch.from_numpy(to_mono_8k(audio, sample_rate))
  if len(mixture) == 0 or mixture.std() == 0:
    raise HTTPException(status_code=400, detail="Audio is empty or silent.")
  return mixture


def to_wav_files(speakers: torch.Tensor) -> dict[str, bytes]:
  """{"speaker_0.wav": ..., "speaker_1.wav": ...}"""
  files = {}
  for index, speaker in enumerate(speakers):
    wav = io.BytesIO()
    sf.write(wav, speaker.numpy(), SAMPLE_RATE, format="WAV")
    files[f"speaker_{index}.wav"] = wav.getvalue()
  return files


def to_zip(files: dict[str, bytes]) -> bytes:
  archive = io.BytesIO()
  with zipfile.ZipFile(archive, "w") as zip_file:
    for name, data in files.items():
      zip_file.writestr(name, data)
  return archive.getvalue()


def upload_to_gcs(files: dict[str, bytes], folder_uri: str) -> dict[str, str]:
  """Write the files into gs://bucket/folder/ and return their URIs."""
  bucket_name, folder = split_gcs_uri(folder_uri.rstrip("/") + "/")
  bucket = gcs_client().bucket(bucket_name)
  uris = {}
  for name, data in files.items():
    bucket.blob(folder + name).upload_from_string(data, content_type="audio/wav")
    uris[name] = f"gs://{bucket_name}/{folder}{name}"
  return uris
