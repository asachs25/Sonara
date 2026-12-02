from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import tempfile
from google.cloud import storage
from requests.adapters import HTTPAdapter
import soundfile as sf

PROJECT_ID = "sonara-515905"
BUCKET_NAME = "my_sonara_bucket"
PREFIX = "data/"
OUT_FILENAME = "speaker_ab.flac"
BLOCK_SECONDS = 60
MAX_WORKERS = 6


def build_client() -> storage.Client:
  client = storage.Client(project=PROJECT_ID)
  client._http.mount(
      "https://", HTTPAdapter(pool_connections=MAX_WORKERS, pool_maxsize=MAX_WORKERS)
  )
  return client


def list_existing_blobs(client: storage.Client, bucket: storage.Bucket, prefix: str) -> set[str]:
  return {
      b.name
      for b in client.list_blobs(bucket, prefix=prefix)
      if not b.name.endswith("/")
  }


def fuse_one_conversation(
    conv_prefix: str,
    existing_blobs: set[str],
    out_filename: str,
    block_seconds: int,
) -> str:
  dst_name = f"{conv_prefix}{out_filename}"
  if dst_name in existing_blobs:
    return "SKIP"

  a_name = f"{conv_prefix}speaker_a.flac"
  b_name = f"{conv_prefix}speaker_b.flac"
  if a_name not in existing_blobs or b_name not in existing_blobs:
    return "MISSING"

  client = build_client()
  bucket = client.bucket(BUCKET_NAME)

  with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_path = Path(tmp_dir)
    local_a = tmp_path / "speaker_a.flac"
    local_b = tmp_path / "speaker_b.flac"
    local_out = tmp_path / out_filename

    bucket.blob(a_name).download_to_filename(str(local_a))
    bucket.blob(b_name).download_to_filename(str(local_b))

    with (
        sf.SoundFile(local_a) as fa,
        sf.SoundFile(local_b) as fb,
        sf.SoundFile(
            local_out,
            mode="w",
            samplerate=fa.samplerate,
            channels=1,
            subtype="PCM_24",
        ) as fo,
    ):
      length = min(len(fa), len(fb))
      block_frames = block_seconds * fa.samplerate

      for start in range(0, length, block_frames):
        n_frames = min(block_frames, length - start)
        sig_a = fa.read(n_frames, dtype="float32", always_2d=True).mean(axis=1)
        sig_b = fb.read(n_frames, dtype="float32", always_2d=True).mean(axis=1)
        fo.write((sig_a + sig_b) / 2.0)

    bucket.blob(dst_name).upload_from_filename(
        str(local_out), content_type="audio/flac"
    )

  return "OK"


def main() -> None:
  client = build_client()
  bucket = client.bucket(BUCKET_NAME)

  existing_blobs = list_existing_blobs(client, bucket, PREFIX)
  conv_prefixes = sorted({
      "/".join(name.split("/")[:2]) + "/"
      for name in existing_blobs
      if name.startswith(PREFIX) and len(name.split("/")) >= 3
  })

  total = len(conv_prefixes)
  print(
      f"Conversations détectées sous {PREFIX} : {total} (workers={MAX_WORKERS})",
      flush=True,
  )
  if total == 0:
    return

  ok = skip = miss = err = 0
  with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
    futures = {
        pool.submit(
            fuse_one_conversation,
            conv_prefix,
            existing_blobs,
            OUT_FILENAME,
            BLOCK_SECONDS,
        ): conv_prefix
        for conv_prefix in conv_prefixes
    }

    for idx, fut in enumerate(as_completed(futures), start=1):
      conv_prefix = futures[fut]
      try:
        status = fut.result()
        if status == "OK":
          ok += 1
        elif status == "SKIP":
          skip += 1
        elif status == "MISSING":
          miss += 1
      except Exception as exc:
        err += 1
        print(f"ERR [{conv_prefix}]: {exc}", flush=True)

      if idx % 100 == 0 or idx == total:
        print(
            f"[{idx}/{total}] ok={ok} skip={skip} miss={miss} err={err}",
            flush=True,
        )


if __name__ == "__main__":
  main()
