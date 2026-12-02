"""Write the mixture of each conversation, speaker_ab.flac = (a + b) / 2, next to its tracks.

    uv run python scripts/fuse_speakers.py [--workers 6]

Works on gs://$GCS_BUCKET_NAME/data/<conversation>/. Conversations that
already have a speaker_ab.flac are skipped. Training doesn't need these files:
it builds the mixture on the fly from the two tracks.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import tempfile

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sonara.config import env_required, gcp_project_id  # noqa: E402
from src.sonara.training.data import open_bucket  # noqa: E402

PREFIX = "data/"
OUT_FILENAME = "speaker_ab.flac"
BLOCK_SECONDS = 60  # audio processed at once, to keep memory low on long conversations


def fuse(bucket, conv_prefix: str) -> None:
  """Download both tracks of a conversation, mix them block by block, upload the mixture."""
  with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    for track in ("speaker_a.flac", "speaker_b.flac"):
      bucket.blob(conv_prefix + track).download_to_filename(str(tmp_dir / track))

    out = tmp_dir / OUT_FILENAME
    with (
        sf.SoundFile(tmp_dir / "speaker_a.flac") as a,
        sf.SoundFile(tmp_dir / "speaker_b.flac") as b,
        sf.SoundFile(out, mode="w", samplerate=a.samplerate, channels=1, subtype="PCM_24") as mixture,
    ):
      length = min(len(a), len(b))
      block = BLOCK_SECONDS * a.samplerate
      for start in range(0, length, block):
        frames = min(block, length - start)
        track_a = a.read(frames, dtype="float32", always_2d=True).mean(axis=1)
        track_b = b.read(frames, dtype="float32", always_2d=True).mean(axis=1)
        mixture.write((track_a + track_b) / 2.0)

    bucket.blob(conv_prefix + OUT_FILENAME).upload_from_filename(str(out), content_type="audio/flac")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--workers", type=int, default=6)
  args = parser.parse_args()

  bucket = open_bucket(env_required("GCS_BUCKET_NAME"), gcp_project_id())
  blobs = {blob.name for blob in bucket.list_blobs(prefix=PREFIX) if not blob.name.endswith("/")}
  # data/<conversation>/<file> -> data/<conversation>/
  conv_prefixes = sorted({"/".join(name.split("/")[:2]) + "/" for name in blobs if name.count("/") >= 2})

  todo, skipped, missing = [], 0, 0
  for conv_prefix in conv_prefixes:
    if conv_prefix + OUT_FILENAME in blobs:
      skipped += 1
    elif {conv_prefix + "speaker_a.flac", conv_prefix + "speaker_b.flac"} <= blobs:
      todo.append(conv_prefix)
    else:
      missing += 1
  print(
      f"{len(conv_prefixes)} conversations under {PREFIX}: {len(todo)} to fuse, "
      f"{skipped} already done, {missing} without both tracks",
      flush=True,
  )

  fused = errors = 0
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures = {pool.submit(fuse, bucket, conv_prefix): conv_prefix for conv_prefix in todo}
    for done_count, future in enumerate(as_completed(futures), start=1):
      try:
        future.result()
        fused += 1
      except Exception as error:  # report it and go on with the other conversations
        errors += 1
        print(f"ERROR {futures[future]}: {error}", flush=True)
      if done_count % 100 == 0 or done_count == len(todo):
        print(f"[{done_count}/{len(todo)}] fused={fused} errors={errors}", flush=True)


if __name__ == "__main__":
  main()
