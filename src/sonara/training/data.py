"""Training data: conversations on GCS, cached locally, cut into snippets.

Each conversation has one track per person (speaker_a.flac, speaker_b.flac).
A snippet holds both tracks, halved, shape (2, time); the mixture the model
hears is their sum, (a + b) / 2.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import random
import shutil
import time

from google.api_core.exceptions import NotFound
from google.cloud import storage
import pandas as pd
from requests.adapters import HTTPAdapter
import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.sonara.audio import SAMPLE_RATE, convert_flac_to_8k, read_audio
from src.sonara.config import env_str

TRACKS = ("speaker_a.flac", "speaker_b.flac")
SPLITS = ("train", "val", "test")
DOWNLOAD_WORKERS = 8
DOWNLOAD_BATCH = 25  # conversations downloaded at once when counting snippets


def open_bucket(bucket_name: str, project_id: str | None = None) -> storage.Bucket:
  client = storage.Client(project=project_id)
  # Allow as many parallel connections as download threads.
  adapter = HTTPAdapter(pool_connections=DOWNLOAD_WORKERS, pool_maxsize=DOWNLOAD_WORKERS)
  client._http.mount("https://", adapter)
  return client.bucket(bucket_name)


def read_splits(local_path: Path, bucket: storage.Bucket) -> pd.DataFrame:
  """The conversation_id -> split table, downloaded from GCS if not on disk."""
  if not local_path.is_file():
    blob_name = env_str("GCS_SPLITS_BLOB_NAME", "splits/conversation_splits.csv")
    blob = bucket.blob(blob_name)
    if not blob.exists():
      raise FileNotFoundError(
          f"Splits CSV not found locally ({local_path}) nor at gs://{bucket.name}/{blob_name}"
      )
    local_path.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(local_path))
  return pd.read_csv(local_path)


def sample_conversations(
    splits: pd.DataFrame, fraction: float, seed: int
) -> dict[str, list[str]]:
  """A random `fraction` of the conversations of each split."""
  rng = random.Random(seed)
  sampled = {}
  for split in SPLITS:
    ids = splits.loc[splits["split"] == split, "conversation_id"].astype(str).str.strip()
    ids = sorted(ids.unique())
    count = max(1, int(len(ids) * fraction)) if ids else 0
    sampled[split] = sorted(rng.sample(ids, count))
  return sampled


class ConversationCache:
  """Local copy of the conversations, as 8 kHz mono FLAC files.

  With `max_bytes`, the least recently used conversations are deleted when the
  cache grows too big.
  """

  def __init__(
      self,
      bucket: storage.Bucket,
      data_prefix: str,
      cache_dir: Path,
      max_bytes: int | None = None,
  ):
    self.bucket = bucket
    self.data_prefix = data_prefix.strip("/")
    self.cache_dir = cache_dir
    self.max_bytes = max_bytes
    cache_dir.mkdir(parents=True, exist_ok=True)

  def size_bytes(self) -> int:
    return sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())

  def fetch(self, conv_ids: list[str]) -> dict[str, list[Path]]:
    """Make sure the conversations are cached; returns the paths of their tracks."""
    paths = {}
    missing = []
    for conv_id in conv_ids:
      conv_dir = self.cache_dir / conv_id
      if conv_dir.exists():
        os.utime(conv_dir)  # mark as recently used
      paths[conv_id] = [conv_dir / track for track in TRACKS]
      missing += [
          (f"{self.data_prefix}/{conv_id}/{path.name}", path)
          for path in paths[conv_id]
          if not path.exists()
      ]

    if missing:
      self._evict(keep=set(conv_ids))
      with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        list(pool.map(lambda item: self._download(*item), missing))  # re-raises errors
    return paths

  def clear(self, conv_ids: list[str]) -> None:
    for conv_id in conv_ids:
      shutil.rmtree(self.cache_dir / conv_id, ignore_errors=True)

  def _download(self, blob_name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_suffix(".raw.tmp")
    converted = dest.with_suffix(".8k.tmp")
    try:
      # No exists() check first: it would cost one more request per file.
      self.bucket.blob(blob_name).download_to_filename(str(raw))
      convert_flac_to_8k(raw, converted)
      converted.replace(dest)
    except NotFound:
      raise FileNotFoundError(f"Blob not found: gs://{self.bucket.name}/{blob_name}") from None
    finally:
      raw.unlink(missing_ok=True)
      converted.unlink(missing_ok=True)

  def _evict(self, keep: set[str]) -> None:
    if not self.max_bytes:
      return
    total = self.size_bytes()
    if total <= self.max_bytes:
      return
    conv_dirs = [p for p in self.cache_dir.iterdir() if p.is_dir() and p.name not in keep]
    for conv_dir in sorted(conv_dirs, key=lambda p: p.stat().st_mtime):
      if total <= self.max_bytes * 0.85:
        break
      total -= sum(f.stat().st_size for f in conv_dir.rglob("*") if f.is_file())
      shutil.rmtree(conv_dir, ignore_errors=True)


def snippet_count(paths: list[Path], snippet_duration: int) -> int:
  """Number of full snippets in a conversation (0 if it is unusable)."""
  if not all(path.is_file() for path in paths):
    return 0
  infos = [sf.info(path) for path in paths]
  if any(info.samplerate != SAMPLE_RATE for info in infos):
    return 0
  return min(info.frames for info in infos) // (snippet_duration * SAMPLE_RATE)


def count_snippets(
    cache: ConversationCache, conv_ids: list[str], snippet_duration: int
) -> dict[str, int]:
  """Download a split and count the snippets of each conversation (skipping
  conversations without any)."""
  counts = {}
  for start in range(0, len(conv_ids), DOWNLOAD_BATCH):
    batch = conv_ids[start : start + DOWNLOAD_BATCH]
    for conv_id, paths in cache.fetch(batch).items():
      if count := snippet_count(paths, snippet_duration):
        counts[conv_id] = count
  if not counts:
    raise RuntimeError("No valid snippet found for this split.")
  return counts


def load_snippets(
    cache: ConversationCache, counts: dict[str, int], snippet_duration: int
) -> torch.Tensor:
  """Load conversations into memory as snippets of shape (snippets, 2, time)."""
  size = SAMPLE_RATE * snippet_duration
  snippets = torch.empty((sum(counts.values()), 2, size))
  start = 0
  for conv_id, paths in cache.fetch(list(counts)).items():
    count = counts[conv_id]
    for track, path in enumerate(paths):
      audio = read_audio(path, frames=count * size)[: count * size]
      snippets[start : start + count, track] = torch.from_numpy(audio).reshape(count, size) / 2.0
    start += count
  return snippets


def group_into_chunks(counts: dict[str, int], max_snippets: int) -> list[dict[str, int]]:
  """Consecutive conversations, grouped so that a group holds at most
  `max_snippets` snippets (a longer conversation gets a group of its own)."""
  chunks: list[dict[str, int]] = [{}]
  size = 0
  for conv_id, count in counts.items():
    if chunks[-1] and size + count > max_snippets:
      chunks.append({})
      size = 0
    chunks[-1][conv_id] = count
    size += count
  return chunks


def iter_chunks(
    cache: ConversationCache,
    counts: dict[str, int],
    snippet_duration: int,
    max_snippets: int,
    timer: dict[str, float],
) -> Iterator[torch.Tensor]:
  """Yield the snippets of `counts`' conversations, at most `max_snippets` at a
  time (in their order).

  The next chunk is read from disk in a background thread while the current
  one is used; `timer["waiting_for_data"]` adds up the time spent waiting.
  """
  chunks = group_into_chunks(counts, max_snippets)
  with ThreadPoolExecutor(max_workers=1) as pool:
    next_chunk = pool.submit(load_snippets, cache, chunks[0], snippet_duration)
    for index in range(len(chunks)):
      started = time.perf_counter()
      snippets = next_chunk.result()
      timer["waiting_for_data"] = timer.get("waiting_for_data", 0.0) + time.perf_counter() - started
      if index + 1 < len(chunks):
        next_chunk = pool.submit(load_snippets, cache, chunks[index + 1], snippet_duration)
      yield snippets
      del snippets
      gc.collect()


class RemixDataset(Dataset):
  """Training snippets, part of them remixed on the fly from two other people.

  With probability `prob`, a snippet's two tracks are replaced by one person of
  this snippet and one person of another random snippet (usually another
  conversation), each with a random gain of +/- `gain_db` dB, the second one
  shifted in time. This creates many more overlapping-speech examples than
  real conversations (where people mostly take turns) and new pairs of voices
  at every epoch.

  Random pairs are mostly easy (a man and a woman). With `pitches` (median
  pitch of each track in semitones, NaN if unknown, see pitch.py), a share
  `pair_prob` of the remixes picks the second person among the tracks whose
  pitch is within `pair_semitones` of the first one: the hard case of two
  similar voices.
  """

  def __init__(
      self,
      snippets: torch.Tensor,
      prob: float,
      gain_db: float,
      pitches: torch.Tensor | None = None,
      pair_prob: float = 0.0,
      pair_semitones: float = 2.0,
  ):
    self.snippets = snippets  # (snippets, 2, time)
    self.prob = prob
    self.gain_db = gain_db
    self.pitches = pitches  # (snippets, 2)
    self.pair_prob = pair_prob if pitches is not None else 0.0
    self.pair_semitones = pair_semitones
    if self.pair_prob > 0.0:
      flat = pitches.flatten()
      known = (~flat.isnan()).nonzero()[:, 0]
      order = flat[known].argsort()
      self.sorted_tracks = known[order]  # flat indices (snippet * 2 + track), by pitch
      self.sorted_pitches = flat[known][order]

  def __len__(self) -> int:
    return len(self.snippets)

  def _close_voice(self, index: int, track: int) -> tuple[int, int] | None:
    """A track of another snippet with a pitch close to this one, if any."""
    pitch = self.pitches[index, track]
    if pitch.isnan():
      return None
    low, high = torch.searchsorted(
        self.sorted_pitches, torch.stack([pitch - self.pair_semitones, pitch + self.pair_semitones])
    ).tolist()
    for _ in range(4):  # the candidate can be this snippet's other track: retry
      if high - low < 2:
        return None
      flat = int(self.sorted_tracks[int(torch.randint(low, high, ()))])
      if flat // 2 != index:
        return flat // 2, flat % 2
    return None

  def __getitem__(self, index: int) -> torch.Tensor:
    tracks = self.snippets[index]
    if len(self) < 2 or torch.rand(()) >= self.prob:
      return tracks
    track = int(torch.randint(2, ()))
    first = tracks[track]
    pair = None
    if self.pair_prob > 0.0 and torch.rand(()) < self.pair_prob:
      pair = self._close_voice(index, track)
    if pair is None:
      other = int(torch.randint(len(self) - 1, ()))
      other += other >= index  # any snippet but this one
      pair = other, int(torch.randint(2, ()))
    second = self.snippets[pair[0], pair[1]]
    second = second.roll(int(torch.randint(second.size(-1), ())))
    gains = 10.0 ** ((torch.rand(2) * 2.0 - 1.0) * self.gain_db / 20.0)
    return torch.stack([first, second]) * gains[:, None]
