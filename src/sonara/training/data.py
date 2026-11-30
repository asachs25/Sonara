"""Dataset access: download conversations from GCS, cache them, build tensors."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import random
import shutil

from google.cloud import storage
import pandas as pd
from requests.adapters import HTTPAdapter
import soundfile as sf
import torch
from torch.utils.data import TensorDataset

from src.sonara.audio import SAMPLE_RATE, convert_flac_to_8k, read_audio

# Order matters: mixture first, then the two speakers.
AUDIO_FILENAMES = ("speaker_ab.flac", "speaker_a.flac", "speaker_b.flac")
SPLITS = ("train", "val", "test")


def open_bucket(
    bucket_name: str, project_id: str | None = None, workers: int = 8
) -> storage.Bucket:
  client = storage.Client(project=project_id)
  # Allow as many parallel connections as download threads.
  client._http.mount(
      "https://", HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
  )
  return client.bucket(bucket_name)


def ensure_splits_csv(
    local_path: Path,
    bucket_name: str,
    project_id: str | None = None,
    blob_name: str | None = None,
) -> Path:
  """Return the splits CSV, downloading it from GCS if it is not on disk."""
  if local_path.is_file():
    return local_path

  blob_name = blob_name or os.getenv(
      "GCS_SPLITS_BLOB_NAME", "splits/conversation_splits.csv"
  )
  blob = storage.Client(project=project_id).bucket(bucket_name).blob(blob_name)
  if not blob.exists():
    raise FileNotFoundError(
        f"Splits CSV not found locally ({local_path}) nor on GCS "
        f"(gs://{bucket_name}/{blob_name})."
    )
  local_path.parent.mkdir(parents=True, exist_ok=True)
  blob.download_to_filename(str(local_path))
  return local_path


def sample_conversation_ids(
    splits: pd.DataFrame, fraction: float, seed: int
) -> dict[str, list[str]]:
  """Pick a random `fraction` of the conversations of each split."""
  if not 0.0 < fraction <= 1.0:
    raise ValueError("fraction must be in (0, 1].")

  rng = random.Random(seed)
  sampled = {}
  for split in SPLITS:
    ids = sorted(
        splits.loc[splits["split"] == split, "conversation_id"]
        .astype(str)
        .str.strip()
        .unique()
    )
    count = max(1, int(len(ids) * fraction)) if ids else 0
    sampled[split] = sorted(rng.sample(ids, count))
  return sampled


class ConversationCache:
  """Local copy of the GCS conversations, stored as 8 kHz mono FLAC files."""

  def __init__(
      self,
      bucket: storage.Bucket,
      data_prefix: str,
      cache_dir: Path,
      max_bytes: int | None = None,
      workers: int = 8,
  ):
    self.bucket = bucket
    self.data_prefix = data_prefix.rstrip("/")
    self.cache_dir = cache_dir
    self.max_bytes = max_bytes
    self.workers = workers
    cache_dir.mkdir(parents=True, exist_ok=True)

  def size_bytes(self) -> int:
    return sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())

  def fetch(self, conv_ids: list[str]) -> dict[str, dict[str, Path]]:
    """Make sure the given conversations are cached and return their file paths."""
    paths: dict[str, dict[str, Path]] = defaultdict(dict)
    to_download: list[tuple[str, Path]] = []

    for conv_id in conv_ids:
      conv_dir = self.cache_dir / conv_id
      if conv_dir.exists():
        os.utime(conv_dir, None)
      for filename in AUDIO_FILENAMES:
        local_path = conv_dir / filename
        paths[conv_id][filename] = local_path
        if not local_path.exists():
          to_download.append((f"{self.data_prefix}/{conv_id}/{filename}", local_path))

    if to_download:
      self._evict_if_needed(keep=set(conv_ids))
      with ThreadPoolExecutor(max_workers=self.workers) as pool:
        # list() re-raises the first download error.
        list(pool.map(lambda item: self._download(*item), to_download))

    return paths

  def clear(self, conv_ids: list[str]) -> None:
    for conv_id in conv_ids:
      shutil.rmtree(self.cache_dir / conv_id, ignore_errors=True)
    gc.collect()

  def _download(self, blob_name: str, dest: Path) -> None:
    blob = self.bucket.blob(blob_name)
    if not blob.exists():
      raise FileNotFoundError(f"Blob not found: gs://{self.bucket.name}/{blob_name}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = dest.with_suffix(".raw.flac.tmp")
    converted_tmp = dest.with_suffix(".8k.flac.tmp")
    try:
      blob.download_to_filename(str(raw_tmp))
      convert_flac_to_8k(raw_tmp, converted_tmp)
      converted_tmp.replace(dest)
    finally:
      raw_tmp.unlink(missing_ok=True)
      converted_tmp.unlink(missing_ok=True)

  def _evict_if_needed(self, keep: set[str]) -> None:
    """Delete the least recently used conversations once the cache is too big."""
    if not self.max_bytes:
      return
    total = self.size_bytes()
    if total <= self.max_bytes:
      return

    target = int(self.max_bytes * 0.85)
    candidates = [
        p for p in self.cache_dir.iterdir() if p.is_dir() and p.name not in keep
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime)
    for conv_dir in candidates:
      if total <= target:
        break
      total -= sum(f.stat().st_size for f in conv_dir.rglob("*") if f.is_file())
      shutil.rmtree(conv_dir, ignore_errors=True)


def _snippet_count(paths: list[Path], snippet_duration: int) -> int:
  """Number of full snippets in a conversation (0 if it is unusable)."""
  if not all(p.is_file() for p in paths):
    return 0
  infos = [sf.info(p) for p in paths]
  sample_rate = infos[0].samplerate
  if any(info.samplerate != sample_rate for info in infos):
    return 0
  return min(info.frames for info in infos) // (snippet_duration * sample_rate)


def count_snippets(
    conv_ids: list[str],
    cached: dict[str, dict[str, Path]],
    snippet_duration: int,
) -> dict[str, int]:
  """Snippets per conversation, leaving out conversations without any."""
  counts = {}
  for conv_id in conv_ids:
    paths = [cached[conv_id][name] for name in AUDIO_FILENAMES]
    count = _snippet_count(paths, snippet_duration)
    if count > 0:
      counts[conv_id] = count
  return counts


def build_dataset(
    conv_ids: list[str],
    cached: dict[str, dict[str, Path]],
    snippet_duration: int,
) -> TensorDataset:
  """Load conversations into memory as (mixture, [speaker_a, speaker_b]) snippets."""
  snippet_size = SAMPLE_RATE * snippet_duration
  counts = count_snippets(conv_ids, cached, snippet_duration)
  if not counts:
    raise RuntimeError("No valid snippet found for this split.")

  audio = torch.empty((sum(counts.values()), 3, snippet_size), dtype=torch.float32)
  start = 0
  for conv_id, n_snippets in counts.items():
    stop = start + n_snippets
    for channel, filename in enumerate(AUDIO_FILENAMES):
      signal = read_audio(cached[conv_id][filename], frames=n_snippets * snippet_size)
      signal = signal[: n_snippets * snippet_size].reshape(n_snippets, snippet_size)
      if channel > 0:
        # The mixture is (a + b) / 2, so the targets must be halved as well.
        signal = signal / 2.0
      audio[start:stop, channel] = torch.from_numpy(signal)
    start = stop

  return TensorDataset(audio[:, 0:1], audio[:, 1:3])


def split_into_chunks(
    conv_ids: list[str], snippet_counts: dict[str, int], max_snippets: int
) -> list[list[str]]:
  """Group conversations so that each group fits in memory."""
  chunks: list[list[str]] = []
  current: list[str] = []
  current_size = 0
  for conv_id in conv_ids:
    size = snippet_counts.get(conv_id, 0)
    if size == 0:
      continue
    if current and current_size + size > max_snippets:
      chunks.append(current)
      current, current_size = [], 0
    current.append(conv_id)
    current_size += size
  if current:
    chunks.append(current)
  return chunks
