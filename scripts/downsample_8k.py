from concurrent.futures import ThreadPoolExecutor, as_completed
import io
from pathlib import Path
import librosa
from google.cloud import storage
import soundfile as sf

PROJECT_ID = "sonara-515905"
BUCKET_NAME = "my_sonara_bucket"
SRC_PREFIX = "data/"
DST_PREFIX = "data_8khz/"
TARGET_SR = 8000


def _is_valid_flac(blob_name: str) -> bool:
    if blob_name.endswith("/"):
        return False
    name = Path(blob_name).name
    if name == ".DS_Store" or name.startswith("._"):
        return False
    return name.lower().endswith(".flac")


def convert_blob(blob_name: str) -> str:
    rel_path = blob_name[len(SRC_PREFIX) :]
    dst_blob_name = f"{DST_PREFIX}{rel_path}"

    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)

    if bucket.blob(dst_blob_name).exists():
        return f"SKIP: {dst_blob_name}"

    raw_bytes = bucket.blob(blob_name).download_as_bytes()
    y, _ = librosa.load(io.BytesIO(raw_bytes), sr=TARGET_SR, mono=False)

    audio_to_write = y.T if y.ndim > 1 else y
    out_buf = io.BytesIO()
    sf.write(out_buf, audio_to_write, samplerate=TARGET_SR, format="FLAC")
    out_buf.seek(0)

    bucket.blob(dst_blob_name).upload_from_file(out_buf, content_type="audio/flac")
    return f"OK: {dst_blob_name}"


def main(max_workers: int = 8, limit: int | None = None) -> None:
    client = storage.Client(project=PROJECT_ID)
    blobs = [
        b.name
        for b in client.list_blobs(BUCKET_NAME, prefix=SRC_PREFIX)
        if _is_valid_flac(b.name)
    ]
    if limit is not None:
        blobs = blobs[:limit]

    total = len(blobs)
    print(f"Fichiers .flac à traiter : {total} -> gs://{BUCKET_NAME}/{DST_PREFIX}", flush=True)

    ok = skipped = errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(convert_blob, name): name for name in blobs}
        for idx, fut in enumerate(as_completed(futures), start=1):
            src_name = futures[fut]
            try:
                res = fut.result()
                if res.startswith("OK:"):
                    ok += 1
                elif res.startswith("SKIP:"):
                    skipped += 1
            except Exception as exc:
                errors += 1
                print(f"ERR [{src_name}]: {exc}", flush=True)

            if idx % 100 == 0 or idx == total:
                print(
                    f"[{idx}/{total}] ok={ok} skip={skipped} err={errors}",
                    flush=True,
                )


if __name__ == "__main__":
    main(max_workers=8)
