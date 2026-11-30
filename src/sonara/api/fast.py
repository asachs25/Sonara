from contextlib import asynccontextmanager
import io
from pathlib import Path
import zipfile

import fastapi
from fastapi import File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
import soundfile as sf
import torch

from src.sonara.api.utils import default_train_config, run_training_and_upload
from src.sonara.audio import SAMPLE_RATE, to_mono_8k
from src.sonara.config import env_int, env_required, env_str
from src.sonara.model import load_model, separate


@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
  """Load the model chosen with MODEL_NAME (in MODELS_DIR) once at startup."""
  model_path = Path(env_str("MODELS_DIR", "models")) / f"{env_required('MODEL_NAME')}.pth"
  if not model_path.is_file():
    raise RuntimeError(f"Model file not found: {model_path}")
  app.state.model = load_model(model_path)
  app.state.model_name = model_path.stem
  yield


app = fastapi.FastAPI(title="Sonara DPRNN API", lifespan=lifespan)


class TrainRequest(BaseModel):
  fraction: float | None = Field(default=None, gt=0.0, le=1.0)
  snippet_duration: int | None = Field(default=None, ge=1, le=60)
  epochs: int = Field(default=50, ge=1, le=500)
  batch_size: int = Field(default=8, ge=1, le=256)
  lr: float = Field(default=3e-4, gt=0.0)
  seed: int = Field(default=42)
  run_name: str = Field(default="dprnn_v1", min_length=1)


@app.get("/")
def root():
  return {"greeting": "hello, this is a project from Heru and the French Guy"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
  """Separate the two speakers of an audio file.

  Returns a zip archive with `speaker_0.wav` and `speaker_1.wav` (8 kHz mono).
  """
  try:
    audio, sample_rate = sf.read(file.file, dtype="float32", always_2d=True)
  except sf.LibsndfileError:
    raise HTTPException(status_code=400, detail="Unreadable audio file.")

  mixture = torch.from_numpy(to_mono_8k(audio, sample_rate))
  max_seconds = env_int("PREDICT_MAX_SECONDS", 60)
  if len(mixture) > max_seconds * SAMPLE_RATE:
    raise HTTPException(
        status_code=413, detail=f"Audio is longer than {max_seconds} seconds."
    )
  if len(mixture) == 0 or mixture.std() == 0:
    raise HTTPException(status_code=400, detail="Audio is empty or silent.")

  speakers = separate(app.state.model, mixture)

  archive = io.BytesIO()
  with zipfile.ZipFile(archive, "w") as zip_file:
    for index, speaker in enumerate(speakers):
      wav = io.BytesIO()
      sf.write(wav, speaker.numpy(), SAMPLE_RATE, format="WAV")
      zip_file.writestr(f"speaker_{index}.wav", wav.getvalue())

  return Response(
      content=archive.getvalue(),
      media_type="application/zip",
      headers={"X-Model-Name": app.state.model_name},
  )


@app.post("/train")
def train(request: TrainRequest | None = None):
  """Train DPRNN-TasNet on the sampled splits and upload the results to GCS."""
  request = request or TrainRequest()
  config = default_train_config()
  # Fields left empty in the request keep their value from the environment.
  for name, value in request.model_dump().items():
    if value is not None:
      setattr(config, name, value)

  results, model_uri, report_uri = run_training_and_upload(config)
  return {
      "status": "ok",
      "model_gcs_uri": model_uri,
      "report_gcs_uri": report_uri,
      "results": results,
  }
