"""Copy every FLAC of gs://$GCS_BUCKET_NAME/data/ to data_8khz/, resampled to 8 kHz.

    uv run python scripts/downsample_8k.py [--limit N] [--workers 8]

Files already converted are skipped, so the script can be run again after an
interruption. Training doesn't need it: its cache converts to 8 kHz on the fly.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
from pathlib import Path
import sys

import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sonara.config import env_required, gcp_project_id  # noqa: E402
from src.sonara.training.data import open_bucket  # noqa: E402

SRC_PREFIX = "data/"
DST_PREFIX = "data_8khz/"
TARGET_SR = 8000


def is_flac(blob_name: str) -> bool:
  """A FLAC file (not a folder, nor a macOS "._" metadata file)."""
  name = Path(blob_name).name
  return name.lower().endswith(".flac") and not name.startswith("._")


def convert(bucket, src_name: str, dst_name: str) -> None:
  audio, _ = librosa.load(io.BytesIO(bucket.blob(src_name).download_as_bytes()), sr=TARGET_SR, mono=False)
  buffer = io.BytesIO()
  sf.write(buffer, audio.T if audio.ndim > 1 else audio, samplerate=TARGET_SR, format="FLAC")
  buffer.seek(0)
  bucket.blob(dst_name).upload_from_file(buffer, content_type="audio/flac")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--limit", type=int, help="convert at most this many files")
  parser.add_argument("--workers", type=int, default=8)
  args = parser.parse_args()

  bucket = open_bucket(env_required("GCS_BUCKET_NAME"), gcp_project_id())
  # One listing of each folder, instead of one exists() request per file.
  done = {blob.name for blob in bucket.list_blobs(prefix=DST_PREFIX)}
  todo = [
      (blob.name, DST_PREFIX + blob.name.removeprefix(SRC_PREFIX))
      for blob in bucket.list_blobs(prefix=SRC_PREFIX)
      if is_flac(blob.name)
  ]
  skipped = sum(dst in done for _, dst in todo)
  todo = [(src, dst) for src, dst in todo if dst not in done][: args.limit]
  print(f"{len(todo)} files to convert to gs://{bucket.name}/{DST_PREFIX} ({skipped} already done)", flush=True)

  converted = errors = 0
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures = {pool.submit(convert, bucket, src, dst): src for src, dst in todo}
    for done_count, future in enumerate(as_completed(futures), start=1):
      try:
        future.result()
        converted += 1
      except Exception as error:  # report it and go on with the other files
        errors += 1
        print(f"ERROR {futures[future]}: {error}", flush=True)
      if done_count % 100 == 0 or done_count == len(todo):
        print(f"[{done_count}/{len(todo)}] converted={converted} errors={errors}", flush=True)


if __name__ == "__main__":
  main()
