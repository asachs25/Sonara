"""Train the DPRNN-TasNet speaker separation model."""

from dataclasses import dataclass
import gc
from pathlib import Path
import random
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.sonara.config import (
    env_bool,
    env_float,
    env_fraction,
    env_int,
    env_str,
)
from src.sonara.model import build_model
from src.sonara.training.data import (
    ConversationCache,
    build_dataset,
    count_snippets,
    ensure_splits_csv,
    open_bucket,
    sample_conversation_ids,
    split_into_chunks,
)
from src.sonara.training.losses import (
    active_speakers,
    pit_loss,
    pit_si_sdr,
)

# Number of conversations downloaded at once when counting snippets.
DOWNLOAD_BATCH = 25


@dataclass
class TrainConfig:
  run_name: str = "dprnn_v1"
  epochs: int = 50
  batch_size: int = 2
  lr: float = 3e-4
  seed: int = 42
  fraction: float = 0.2
  snippet_duration: int = 8
  patience: int = 5
  use_amp: bool = False
  cleanup_cache: bool = False
  max_cache_gb: float = 0.0
  chunk_snippets: int = 8192

  @classmethod
  def from_env(cls, is_cloud_run: bool = False) -> "TrainConfig":
    return cls(
        run_name=env_str("RUN_NAME", cls.run_name),
        epochs=env_int("EPOCHS", cls.epochs),
        batch_size=env_int("BATCH_SIZE", cls.batch_size),
        lr=env_float("LR", cls.lr),
        seed=env_int("SEED", cls.seed),
        fraction=env_fraction("DATA_FRACTION", cls.fraction),
        snippet_duration=env_int("SNIPPET_DURATION", cls.snippet_duration),
        patience=env_int("PATIENCE", cls.patience),
        use_amp=env_bool("USE_AMP", cls.use_amp),
        cleanup_cache=env_bool("SONARA_CLEANUP_CACHE", is_cloud_run),
        max_cache_gb=env_float("SONARA_MAX_CACHE_GB", 14.0 if is_cloud_run else 0.0),
        chunk_snippets=env_int("SONARA_CHUNK_SNIPPETS", cls.chunk_snippets),
    )


def set_seed(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def run_batches(
    model: nn.Module,
    dataset,
    config: TrainConfig,
    device: torch.device,
    amp_enabled: bool,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, int, list[float], list[float]]:
  """Run the model over a dataset, training it if an optimizer is given.

  Returns (summed loss, number of items, model SI-SDR scores, mixture SI-SDR scores).
  The SI-SDR scores only cover snippets where both speakers are talking.
  """
  loader = DataLoader(
      dataset,
      batch_size=config.batch_size,
      shuffle=optimizer is not None,
      pin_memory=device.type == "cuda",
  )
  loss_sum = 0.0
  items = 0
  model_scores: list[float] = []
  mixture_scores: list[float] = []

  for mixtures, targets in loader:
    mixtures = mixtures.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
      predictions = model(mixtures)
    predictions = predictions.float()
    loss = pit_loss(predictions, targets)

    if optimizer is not None:
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
      optimizer.step()

    loss_sum += loss.item() * mixtures.size(0)
    items += mixtures.size(0)

    both_talking = active_speakers(targets).all(dim=1)
    if optimizer is None and both_talking.any():
      reference = targets[both_talking]
      model_scores.extend(pit_si_sdr(predictions[both_talking], reference).tolist())
      # Baseline: use the raw mixture as the estimate of both speakers.
      mixture_estimate = mixtures[both_talking].repeat(1, 2, 1)
      mixture_scores.extend(pit_si_sdr(mixture_estimate, reference).tolist())

  return loss_sum, items, model_scores, mixture_scores


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cache: ConversationCache,
    conv_ids: list[str],
    snippet_counts: dict[str, int],
    config: TrainConfig,
    device: torch.device,
    amp_enabled: bool,
) -> float:
  """One pass over the training conversations. Returns the mean loss."""
  model.train()
  loss_sum = 0.0
  items = 0
  for chunk in split_into_chunks(conv_ids, snippet_counts, config.chunk_snippets):
    dataset = build_dataset(chunk, cache.fetch(chunk), config.snippet_duration)
    chunk_loss, chunk_items, _, _ = run_batches(
        model, dataset, config, device, amp_enabled, optimizer
    )
    loss_sum += chunk_loss
    items += chunk_items
    del dataset
    gc.collect()
  return loss_sum / max(1, items)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    cache: ConversationCache,
    conv_ids: list[str],
    snippet_counts: dict[str, int],
    config: TrainConfig,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
  """Returns the loss, the SI-SDR and the SI-SDR improvement over the mixture."""
  model.eval()
  loss_sum = 0.0
  items = 0
  model_scores: list[float] = []
  mixture_scores: list[float] = []

  for chunk in split_into_chunks(conv_ids, snippet_counts, config.chunk_snippets):
    dataset = build_dataset(chunk, cache.fetch(chunk), config.snippet_duration)
    chunk_loss, chunk_items, chunk_model, chunk_mixture = run_batches(
        model, dataset, config, device, amp_enabled
    )
    loss_sum += chunk_loss
    items += chunk_items
    model_scores += chunk_model
    mixture_scores += chunk_mixture
    del dataset
    gc.collect()

  si_sdr = float(np.mean(model_scores)) if model_scores else float("nan")
  mixture_si_sdr = float(np.mean(mixture_scores)) if mixture_scores else float("nan")
  return {
      "loss": loss_sum / max(1, items),
      "si_sdr": si_sdr,
      "si_sdri": si_sdr - mixture_si_sdr,
  }


def count_split_snippets(
    cache: ConversationCache, conv_ids: list[str], snippet_duration: int
) -> dict[str, int]:
  """Download a split and count the snippets of each conversation."""
  counts: dict[str, int] = {}
  for start in range(0, len(conv_ids), DOWNLOAD_BATCH):
    batch = conv_ids[start : start + DOWNLOAD_BATCH]
    counts.update(count_snippets(batch, cache.fetch(batch), snippet_duration))
  if not counts:
    raise RuntimeError("No valid snippet found for this split.")
  return counts


def train_dprnn_model(
    *,
    config: TrainConfig,
    splits_csv: Path,
    bucket_name: str,
    project_id: str | None = None,
    data_prefix: str = "data/",
    cache_dir: Path = Path("/tmp/sonara_cache"),
    out_dir: Path = Path("checkpoints"),
    on_best_checkpoint: Callable[[Path, int, float], None] | None = None,
) -> dict:
  set_seed(config.seed)
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
  gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else None
  if device.type == "cuda":
    torch.set_float32_matmul_precision("high")
  amp_enabled = device.type == "cuda" and config.use_amp

  print(f"[sonara] {config} device={device} gpu={gpu_name} x{gpu_count}", flush=True)

  splits = pd.read_csv(ensure_splits_csv(splits_csv, bucket_name, project_id))
  sampled_ids = sample_conversation_ids(splits, config.fraction, config.seed)

  max_cache_bytes = int(config.max_cache_gb * 1024**3) or None
  cache = ConversationCache(
      open_bucket(bucket_name, project_id), data_prefix, cache_dir, max_cache_bytes
  )

  snippet_counts: dict[str, dict[str, int]] = {}
  for split in ("val", "test", "train"):
    print(
        f"[sonara] caching split={split} ({len(sampled_ids[split])} conversations)...",
        flush=True,
    )
    snippet_counts[split] = count_split_snippets(
        cache, sampled_ids[split], config.snippet_duration
    )
  totals = {split: sum(counts.values()) for split, counts in snippet_counts.items()}
  print(
      f"[sonara] snippets {totals} | cache={cache.size_bytes() / 1024**3:.2f} GiB",
      flush=True,
  )

  model = build_model().to(device)
  if gpu_count >= 2:
    model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
  raw_model = model.module if isinstance(model, nn.DataParallel) else model

  optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=2
  )

  out_dir.mkdir(parents=True, exist_ok=True)
  best_checkpoint = out_dir / f"{config.run_name}_best.pth"
  best_val_loss = float("inf")
  epochs_without_improvement = 0
  epochs_run = config.epochs

  def evaluate_split(split: str) -> dict[str, float]:
    return evaluate(
        model, cache, list(snippet_counts[split]), snippet_counts[split],
        config, device, amp_enabled,
    )  # fmt: skip

  try:
    for epoch in range(1, config.epochs + 1):
      started = time.perf_counter()

      train_ids = list(snippet_counts["train"])
      random.Random(config.seed + epoch).shuffle(train_ids)
      train_loss = train_epoch(
          model, optimizer, cache, train_ids, snippet_counts["train"],
          config, device, amp_enabled,
      )  # fmt: skip

      val = evaluate_split("val")
      scheduler.step(val["loss"])

      is_best = val["loss"] < best_val_loss
      if is_best:
        best_val_loss = val["loss"]
        epochs_without_improvement = 0
        torch.save(raw_model.state_dict(), best_checkpoint)
        if on_best_checkpoint is not None:
          on_best_checkpoint(best_checkpoint, epoch, best_val_loss)
      else:
        epochs_without_improvement += 1

      print(
          f"[epoch {epoch:03d}/{config.epochs:03d}] train_loss={train_loss:.6f} "
          f"val_loss={val['loss']:.6f} val_si_sdri={val['si_sdri']:.2f}dB "
          f"lr={optimizer.param_groups[0]['lr']:.2e} "
          f"time={time.perf_counter() - started:.1f}s"
          f"{' *best*' if is_best else ''}",
          flush=True,
      )

      if epochs_without_improvement >= config.patience:
        epochs_run = epoch
        print(
            f"[sonara] early stopping at epoch {epoch} "
            f"(no improvement for {config.patience} epochs)",
            flush=True,
        )
        break

    raw_model.load_state_dict(
        torch.load(best_checkpoint, map_location=device, weights_only=True)
    )
    test = evaluate_split("test")
  finally:
    if config.cleanup_cache:
      cache.clear([cid for ids in sampled_ids.values() for cid in ids])

  print(
      f"[sonara] finished best_val_loss={best_val_loss:.6f} "
      f"test_loss={test['loss']:.6f} test_si_sdr={test['si_sdr']:.2f}dB "
      f"test_si_sdri={test['si_sdri']:.2f}dB",
      flush=True,
  )

  return {
      "status": "trained",
      "run_name": config.run_name,
      "device": str(device),
      "gpu_name": gpu_name,
      "gpu_count": gpu_count,
      "amp_bf16": amp_enabled,
      "fraction": config.fraction,
      "snippet_duration": config.snippet_duration,
      "epochs": config.epochs,
      "batch_size": config.batch_size,
      "lr": config.lr,
      "conversations_count": {split: len(ids) for split, ids in sampled_ids.items()},
      "snippets_count": totals,
      "best_val_loss": round(best_val_loss, 6),
      "test_loss": round(test["loss"], 6),
      "test_si_sdr_db": round(test["si_sdr"], 3),
      "test_si_sdri_db": round(test["si_sdri"], 3),
      "epochs_run": epochs_run,
      "patience": config.patience,
      "model_local_path": str(best_checkpoint),
  }
