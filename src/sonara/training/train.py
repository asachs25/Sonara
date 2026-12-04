"""Train the speaker separation model (DPRNN-TasNet)."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.sonara.model import MODEL_SIZES, build_model
from src.sonara.training.config import TrainConfig
from src.sonara.training.data import (
    ConversationCache,
    RemixDataset,
    count_snippets,
    iter_chunks,
    open_bucket,
    read_splits,
    sample_conversations,
)
from src.sonara.training.losses import conversation_loss, conversation_metrics
from src.sonara.training.pitch import median_pitch

# Called with (checkpoint path, epoch, val loss) every time the model improves.
OnBestCheckpoint = Callable[[Path, int, float], None]


def log(message: str) -> None:
  print(message, flush=True)


def set_seed(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)


def load_weights(model: nn.Module, source: str, project_id: str | None, tmp_dir: Path) -> None:
  """Start from saved weights: a local path or gs://bucket/blob."""
  path = Path(source)
  if source.startswith("gs://"):
    bucket_name, _, blob_name = source.removeprefix("gs://").partition("/")
    path = tmp_dir / "init_checkpoint.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    open_bucket(bucket_name, project_id).blob(blob_name).download_to_filename(str(path))
  weights = torch.load(path, map_location="cpu", weights_only=True)
  missing = [key for key in model.state_dict() if key not in weights]
  if not missing:
    model.load_state_dict(weights)
    log(f"[sonara] initialised weights from {source}")
    return

  # A deeper model than the checkpoint: only whole DPRNN blocks may be missing.
  # They are appended after the loaded ones and start as identities (each block
  # adds its normalised output to its input: zero gains, zero output), so the
  # model starts exactly where the checkpoint was, then learns to use them.
  if not all(key.startswith("masker.net.") for key in missing):
    raise ValueError(f"{source} doesn't match the model: missing {missing[:5]}")
  model.load_state_dict(weights, strict=False)
  new_blocks = sorted({int(key.split(".")[2]) for key in missing})
  with torch.no_grad():
    for index in new_blocks:
      block = model.masker.net[index]
      for norm in (block.intra_norm, block.inter_norm):
        norm.gamma.zero_()
        norm.beta.zero_()
  log(f"[sonara] initialised weights from {source}, new identity blocks {new_blocks}")


class Step:
  """Everything needed to run the model on a batch."""

  def __init__(self, model: nn.Module, config: TrainConfig, device: torch.device):
    self.model = model
    self.config = config
    self.device = device
    self.use_amp = device.type == "cuda" and config.use_amp
    self.augment = config.augment if config.augment.enabled else None

  def mix(
      self, tracks: torch.Tensor, generator: torch.Generator | None, augmented: bool
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """(mixtures, targets) for a batch of tracks: their plain sum, or a noisy,
    reverberant mixture with dry targets (see augment.py)."""
    tracks = tracks.to(self.device, non_blocking=True)
    if augmented:
      return self.augment(tracks, generator)
    return tracks.sum(dim=1, keepdim=True), tracks

  def separate(self, mixtures: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
      return self.model(mixtures).float()

  def loss(
      self, predictions: torch.Tensor, targets: torch.Tensor, mixtures: torch.Tensor
  ) -> torch.Tensor:
    c = self.config
    return conversation_loss(
        predictions, targets, mixtures, c.snr_max_db,
        overlap_weight=c.overlap_weight, leak_weight=c.leak_weight,
        silence_weight=c.silence_weight,
    )  # fmt: skip


def train_one_epoch(
    step: Step,
    optimizer: torch.optim.Optimizer,
    warmup: torch.optim.lr_scheduler.LambdaLR | None,
    cache: ConversationCache,
    counts: dict[str, int],
    generator: torch.Generator,
    timer: dict[str, float],
) -> float:
  """One pass over the training conversations (in the order of `counts`).
  Returns the mean loss."""
  config = step.config
  step.model.train()
  loss_sum = torch.zeros((), device=step.device)  # kept on the GPU: no sync per batch
  items = 0
  for snippets in iter_chunks(cache, counts, config.snippet_duration, config.chunk_snippets, timer):
    pitches = None
    if config.pair_prob > 0.0 and config.mix_prob > 0.0:
      started = time.perf_counter()
      pitches = median_pitch(snippets, step.device)
      timer["pitch"] = timer.get("pitch", 0.0) + time.perf_counter() - started
    dataset = RemixDataset(
        snippets, config.mix_prob, config.mix_gain_db,
        pitches, config.pair_prob, config.pair_semitones,
    )  # fmt: skip
    loader = DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True, pin_memory=step.device.type == "cuda"
    )
    for tracks in loader:
      mixtures, targets = step.mix(tracks, generator, augmented=step.augment is not None)
      loss = step.loss(step.separate(mixtures), targets, mixtures)

      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(step.model.parameters(), max_norm=5.0)
      optimizer.step()
      if warmup is not None and warmup.last_epoch < config.warmup_steps:
        warmup.step()

      loss_sum += loss.detach() * len(tracks)
      items += len(tracks)
  return loss_sum.item() / max(1, items)


class Scores:
  """Loss and metrics averaged over an evaluation.

  Everything stays on the GPU until `summary()`, so the evaluation doesn't wait
  for the GPU after every batch.
  """

  def __init__(self) -> None:
    self.loss_sum = torch.zeros((), dtype=torch.float64)
    self.items = 0
    self.values: dict[str, list[torch.Tensor]] = {}  # per-snippet values, NaN = n/a

  def add(self, loss, predictions, targets, mixtures, close: torch.Tensor) -> None:
    """`close`: per snippet, whether its two people have voices of close pitch."""
    self.loss_sum = self.loss_sum.to(loss.device) + loss.detach().double() * len(targets)
    self.items += len(targets)
    metrics = conversation_metrics(predictions, targets, mixtures)
    si_sdri = (metrics["si_sdri_best"] + metrics["si_sdri_worst"]) / 2.0
    metrics["close_si_sdri"] = torch.where(close.to(si_sdri.device), si_sdri, torch.nan)
    for name, values in metrics.items():
      self.values.setdefault(name, []).append(values.detach())

  def summary(self) -> dict[str, float]:
    means = {
        name: torch.cat(values).double().nanmean().item() for name, values in self.values.items()
    }
    means["si_sdri"] = (means["si_sdri_best"] + means["si_sdri_worst"]) / 2.0
    close = torch.cat(self.values["close_si_sdri"])
    means["close_share"] = (~close.isnan()).double().mean().item() if len(close) else 0.0
    means["loss"] = self.loss_sum.item() / max(1, self.items)
    return means


@torch.no_grad()
def evaluate(
    step: Step, cache: ConversationCache, counts: dict[str, int], timer: dict[str, float]
) -> dict[str, dict[str, float]]:
  """Scores on the clean mixtures, and on augmented ones when augmentation is on.

  Returns {"clean": metrics} or {"augmented": metrics, "clean": metrics}, both
  computed in one pass over the audio. The augmented mixtures always use the
  same seed, so every epoch is scored on the same ones.
  """
  config = step.config
  step.model.eval()
  variants = ["augmented", "clean"] if step.augment else ["clean"]
  scores = {variant: Scores() for variant in variants}
  generator = torch.Generator(device=step.device).manual_seed(config.seed + 1)

  for snippets in iter_chunks(cache, counts, config.snippet_duration, config.chunk_snippets, timer):
    pitches = median_pitch(snippets, step.device)
    close = (pitches[:, 0] - pitches[:, 1]).abs() <= config.pair_semitones  # False if NaN
    for tracks, close_batch in DataLoader(list(zip(snippets, close)), batch_size=config.batch_size):
      for variant in variants:
        mixtures, targets = step.mix(tracks, generator, augmented=variant == "augmented")
        predictions = step.separate(mixtures)
        loss = step.loss(predictions, targets, mixtures)
        scores[variant].add(loss, predictions, targets, mixtures, close_batch)
  return {variant: s.summary() for variant, s in scores.items()}


def describe(metrics: dict[str, float]) -> str:
  return (
      f"si_sdri={metrics['si_sdri']:.2f}dB "
      f"(best={metrics['si_sdri_best']:.2f} worst={metrics['si_sdri_worst']:.2f}) "
      f"ovl_si_sdri={metrics['overlap_si_sdri']:.2f}dB "
      f"leak={metrics['leak_db']:.1f}dB noise={metrics['noise_db']:.1f}dB "
      f"close_si_sdri={metrics['close_si_sdri']:.2f}dB ({metrics['close_share']:.0%} of snippets)"
  )


def describe_all(results: dict[str, dict[str, float]]) -> str:
  return " | ".join(
      f"{variant}: loss={m['loss']:.6f} {describe(m)}" for variant, m in results.items()
  )


def pick_device() -> tuple[torch.device, str | None]:
  """The GPU when there is one (and its name), else the CPU."""
  if not torch.cuda.is_available():
    return torch.device("cpu"), None
  torch.set_float32_matmul_precision("high")
  # The snippets always have the same length: let cuDNN pick its fastest kernels once.
  torch.backends.cudnn.benchmark = True
  return torch.device("cuda"), torch.cuda.get_device_name(0)


def prepare_data(
    config: TrainConfig,
    bucket_name: str,
    project_id: str | None,
    splits_csv: Path,
    data_prefix: str,
    cache_dir: Path,
) -> tuple[ConversationCache, dict[str, list[str]], dict[str, dict[str, int]]]:
  """Download every split once and count its snippets.

  Returns the cache, the conversations of each split, and the number of
  snippets of each of their conversations.
  """
  bucket = open_bucket(bucket_name, project_id)
  conversations = sample_conversations(
      read_splits(splits_csv, bucket), config.data_fraction, config.seed
  )
  max_cache_bytes = int(config.max_cache_gb * 1024**3) or None
  cache = ConversationCache(bucket, data_prefix, cache_dir, max_cache_bytes)
  counts = {}
  for split in ("val", "test", "train"):
    log(f"[sonara] caching split={split} ({len(conversations[split])} conversations)...")
    counts[split] = count_snippets(cache, conversations[split], config.snippet_duration)
  totals = {split: sum(c.values()) for split, c in counts.items()}
  log(f"[sonara] snippets {totals} | cache={cache.size_bytes() / 1024**3:.2f} GiB")
  return cache, conversations, counts


def build_optimizer(
    model: nn.Module, config: TrainConfig
) -> tuple[
    torch.optim.Optimizer,
    torch.optim.lr_scheduler.LambdaLR | None,
    torch.optim.lr_scheduler.ReduceLROnPlateau,
]:
  """Adam(W), a linear warmup over the first steps (stepped every batch), then
  the LR is halved when the val loss stalls for 2 epochs (stepped every epoch)."""
  optimizer_class = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
  optimizer = optimizer_class(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
  warmup = None
  if config.warmup_steps > 0:
    warmup = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1.0, (i + 1) / config.warmup_steps)
    )
  on_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
  return optimizer, warmup, on_plateau


def train(
    config: TrainConfig,
    bucket_name: str,
    project_id: str | None = None,
    splits_csv: Path = Path("data/conversation_splits.csv"),
    data_prefix: str = "data/",
    cache_dir: Path = Path("/tmp/sonara_cache"),
    out_dir: Path = Path("checkpoints"),
    on_best_checkpoint: OnBestCheckpoint | None = None,
) -> dict:
  """Train, keep the checkpoint with the best val loss, score it on the test split."""
  set_seed(config.seed)
  device, gpu = pick_device()
  log(f"[sonara] {config} device={device} gpu={gpu}")

  cache, conversations, counts = prepare_data(
      config, bucket_name, project_id, splits_csv, data_prefix, cache_dir
  )

  model = build_model(**MODEL_SIZES[config.model_size])
  if config.init_checkpoint:
    load_weights(model, config.init_checkpoint, project_id, cache_dir)
  model = model.to(device)
  step = Step(model, config, device)
  optimizer, warmup, on_plateau = build_optimizer(model, config)
  train_generator = torch.Generator(device=device).manual_seed(config.seed)

  # With augmentation, the checkpoint is chosen on the augmented val mixtures
  # (closer to real recordings); the clean ones are logged for comparison.
  selection = "augmented" if step.augment else "clean"
  out_dir.mkdir(parents=True, exist_ok=True)
  checkpoint = out_dir / f"{config.run_name}_best.pth"
  best_val_loss = float("inf")
  epochs_without_improvement = 0
  epochs_run = 0

  try:
    if config.init_checkpoint:
      log(f"[epoch 000/{config.epochs:03d}] starting model | val {describe_all(evaluate(step, cache, counts['val'], {}))}")

    for epoch in range(1, config.epochs + 1):
      epochs_run = epoch
      started = time.perf_counter()
      timer: dict[str, float] = {}

      # A new order of the conversations at every epoch (the snippets of a
      # chunk are shuffled again by the DataLoader).
      train_ids = list(counts["train"])
      random.Random(config.seed + epoch).shuffle(train_ids)
      train_loss = train_one_epoch(
          step, optimizer, warmup, cache, {i: counts["train"][i] for i in train_ids},
          train_generator, timer,
      )  # fmt: skip
      train_time = time.perf_counter() - started

      results = evaluate(step, cache, counts["val"], timer)
      val = results[selection]
      on_plateau.step(val["loss"])

      improved = val["loss"] < best_val_loss
      if improved:
        best_val_loss = val["loss"]
        epochs_without_improvement = 0
        torch.save(model.state_dict(), checkpoint)
        if on_best_checkpoint is not None:
          on_best_checkpoint(checkpoint, epoch, best_val_loss)
      else:
        epochs_without_improvement += 1

      total_time = time.perf_counter() - started
      log(
          f"[epoch {epoch:03d}/{config.epochs:03d}] train_loss={train_loss:.6f} "
          f"val_loss={val['loss']:.6f} val_{describe(val)} "
          f"lr={optimizer.param_groups[0]['lr']:.2e} time={total_time:.1f}s "
          f"(train={train_time:.0f}s val={total_time - train_time:.0f}s "
          f"waiting_for_data={timer.get('waiting_for_data', 0.0):.0f}s)"
          f"{' *best*' if improved else ''}"
      )
      if selection == "augmented":
        log(f"[epoch {epoch:03d}] clean val: {describe(results['clean'])}")

      if epochs_without_improvement >= config.patience:
        log(f"[sonara] early stopping at epoch {epoch} (no improvement for {config.patience} epochs)")
        break

    if not checkpoint.is_file():
      raise RuntimeError("The val loss never improved (NaN?): there is no checkpoint to test.")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test = evaluate(step, cache, counts["test"], {})
  finally:
    if config.cleanup_cache:
      cache.clear([conv_id for ids in conversations.values() for conv_id in ids])

  log(f"[sonara] finished best_val_loss={best_val_loss:.6f} | test {describe_all(test)}")
  return {
      "run_name": config.run_name,
      "config": asdict(config),
      "device": str(device),
      "gpu": gpu,
      "conversations": {split: len(ids) for split, ids in conversations.items()},
      "snippets": {split: sum(c.values()) for split, c in counts.items()},
      "epochs_run": epochs_run,
      "best_val_loss": round(best_val_loss, 6),
      "selected_on": selection,
      "test": {variant: {k: round(v, 3) for k, v in m.items()} for variant, m in test.items()},
      "model_local_path": str(checkpoint),
  }
