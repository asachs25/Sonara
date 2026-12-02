"""HTTP API: separate the two people of a recorded conversation.

Run locally with `make run-api`. The model is set in .env (MODEL_NAME, ...).
"""

from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from src.sonara.api.utils import (
    download_from_gcs,
    load_model_from_env,
    read_mixture,
    to_wav_files,
    to_zip,
    upload_to_gcs,
)
from src.sonara.audio import SAMPLE_RATE
from src.sonara.model import separate

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("sonara")


@asynccontextmanager
async def lifespan(app: FastAPI):
  """Load the model once, when the server starts."""
  app.state.model, app.state.model_name, app.state.settings = load_model_from_env()
  logger.info("model %s loaded with %s", app.state.model_name, app.state.settings)
  yield


app = FastAPI(title="Sonara API", lifespan=lifespan)


@app.get("/")
def root():
  return {"greeting": "hello, this is a project from Heru and the French Guy"}


@app.post("/predict")
def predict(
    file: UploadFile | None = File(default=None),
    gcs_uri: str | None = Form(default=None),
    output_prefix: str | None = Form(default=None),
):
  """Separate the two people of an audio file.

  Input, one of:
    - `file`: the uploaded audio (max 32 MiB on Cloud Run),
    - `gcs_uri`: gs://bucket/path of the audio (no size limit, for long recordings).

  Output:
    - by default, a zip with speaker_0.wav and speaker_1.wav (8 kHz mono),
    - with `output_prefix` (gs://bucket/folder): the two wav files are written
      there and their URIs are returned as JSON.
  """
  if (file is None) == (gcs_uri is None):
    raise HTTPException(status_code=400, detail="Provide exactly one of `file` or `gcs_uri`.")
  started = time.perf_counter()

  mixture = read_mixture(file.file if file else download_from_gcs(gcs_uri))
  speakers = separate(app.state.model, mixture, **app.state.settings)
  wav_files = to_wav_files(speakers)

  logger.info(
      "separated %.0fs of audio in %.1fs",
      len(mixture) / SAMPLE_RATE, time.perf_counter() - started,
  )
  if output_prefix:
    uris = upload_to_gcs(wav_files, output_prefix)
    return JSONResponse({"model": app.state.model_name, "outputs": uris})
  return Response(
      content=to_zip(wav_files),
      media_type="application/zip",
      headers={"X-Model-Name": app.state.model_name},
  )
