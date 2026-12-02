"""Loss and metrics for separating the two people of a conversation.

All tensors have shape (batch, 2 speakers, time) unless stated otherwise.

In a conversation snippet both people usually talk at some point, so
snippet-level scores miss what matters: what an output lets through while its
person is silent (the other person, background noise), and the few frames
where both talk at once. The loss therefore works per 32 ms frame
(after Kezek, arXiv 2611.16933).
"""

import torch

FRAME = 256  # 32 ms at 8 kHz
ACTIVITY_DB = -40.0  # a frame is active above this level relative to the loudest frame
MIN_FRAMES = 4  # regions shorter than this (~128 ms) are ignored


def si_sdr(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
  """Scale-invariant signal-to-distortion ratio in dB, shape (batch, speakers)."""
  prediction = prediction - prediction.mean(dim=-1, keepdim=True)
  target = target - target.mean(dim=-1, keepdim=True)
  scale = (prediction * target).sum(dim=-1, keepdim=True) / (
      target.square().sum(dim=-1, keepdim=True) + eps
  )
  projected = scale * target
  noise = prediction - projected
  return 10.0 * torch.log10(
      (projected.square().sum(dim=-1) + eps) / (noise.square().sum(dim=-1) + eps)
  )


def active_speakers(targets: torch.Tensor) -> torch.Tensor:
  """Which speakers are audible in each snippet (RMS above 1% of the loudest)."""
  rms = targets.square().mean(dim=-1).sqrt()
  threshold = (rms.amax(dim=1, keepdim=True) * 0.01).clamp_min(1e-5)
  return rms > threshold


def frame_activity(targets: torch.Tensor, dilate: int = 2) -> torch.Tensor:
  """Per-sample speech activity of each target, same shape as `targets`.

  Computed on 32 ms frames, relative to the loudest frame of the snippet, then
  widened by `dilate` frames on each side to keep word onsets and endings.
  """
  batch, speakers, time = targets.shape
  frames = -(-time // FRAME)
  padded = torch.nn.functional.pad(targets, (0, frames * FRAME - time))
  energy = padded.reshape(batch, speakers, frames, FRAME).square().mean(dim=-1)
  peak = energy.amax(dim=(1, 2), keepdim=True).clamp_min(1e-10)
  active = (energy > peak * 10.0 ** (ACTIVITY_DB / 10.0)).float()
  if dilate:
    active = torch.nn.functional.max_pool1d(
        active.reshape(batch * speakers, 1, frames),
        kernel_size=2 * dilate + 1, stride=1, padding=dilate,
    ).reshape(batch, speakers, frames)  # fmt: skip
  return active.repeat_interleave(FRAME, dim=-1)[..., :time] > 0


def long_enough(mask: torch.Tensor) -> torch.Tensor:
  return mask.sum(dim=-1) >= MIN_FRAMES * FRAME


def masked_si_sdr(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
  mask = mask.to(prediction.dtype)
  return si_sdr(prediction * mask, target * mask)


def energy_ratio_db(
    signal: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor,
    floor_db: float,
    eps: float = 1e-8,
) -> torch.Tensor:
  """Energy of `signal` relative to `reference` on the masked samples, in dB,
  floored at `floor_db` (so that a near-perfect output stops pulling the loss)."""
  mask = mask.to(signal.dtype)
  energy = (signal * mask).square().sum(dim=-1)
  reference_energy = (reference * mask).square().sum(dim=-1)
  floor = 10.0 ** (floor_db / 10.0) * reference_energy
  return 10.0 * torch.log10(energy + floor + eps) - 10.0 * torch.log10(reference_energy + eps)


class Regions:
  """Frames of a batch where each person talks, both talk, or nobody talks."""

  def __init__(self, targets: torch.Tensor):
    self.active = frame_activity(targets)  # (batch, 2, time)
    self.overlap = self.active.all(dim=1, keepdim=True).expand_as(targets)
    self.nobody = ~self.active.any(dim=1, keepdim=True).expand_as(targets)
    # For each slot: frames where the *other* person talks alone.
    self.other_alone = self.active.flip(1) & ~self.active


def conversation_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mixtures: torch.Tensor,
    snr_max_db: float = 30.0,
    overlap_weight: float = 2.0,
    leak_weight: float = 1.0,
    silence_weight: float = 0.0,
    level_weight: float = 0.5,
) -> torch.Tensor:
  """Permutation-invariant loss for two-person conversations.

  For each output, in dB (then divided by 20 to keep values small):
    - SI-SDR on the frames where its person talks (capped at `snr_max_db`),
    - `overlap_weight` x SI-SDR on the frames where both talk,
    - `level_weight` x level error on its active frames (SI-SDR ignores scale),
    + `leak_weight` x leakage: its energy while the other person talks alone,
    + `silence_weight` x noise: its error while nobody talks, relative to the
      mixture (background noise and room reverberation let through).
  Leakage and noise are floored at -`snr_max_db` dB.

  `mixtures` has shape (batch, 1, time).
  """
  # The recordings are very quiet: normalise so that the epsilons don't dominate.
  scale = targets.square().mean(dim=-1).sqrt().amax(dim=1).clamp_min(1e-4)[:, None, None]
  predictions, targets, mixtures = predictions / scale, targets / scale, mixtures / scale
  regions = Regions(targets)
  mixtures = mixtures.expand_as(targets)

  def loss_for(order: list[int]) -> torch.Tensor:
    """Loss when output i is matched with target order[i]."""
    target = targets[:, order]
    active = regions.active[:, order]
    other_alone = regions.other_alone[:, order]

    speech = masked_si_sdr(predictions, target, active).clamp_max(snr_max_db)
    overlap = masked_si_sdr(predictions, target, regions.overlap).clamp_max(snr_max_db)
    level = (
        energy_ratio_db(predictions, target, active, floor_db=-200.0).abs()
    )
    leak = energy_ratio_db(predictions, target.flip(1), other_alone, -snr_max_db)
    noise = energy_ratio_db(predictions - target, mixtures, regions.nobody, -snr_max_db)

    loss = (
        long_enough(active) * (-speech + level_weight * level)
        - overlap_weight * long_enough(regions.overlap) * overlap
        + leak_weight * long_enough(other_alone) * leak
    )
    if silence_weight > 0:
      loss = loss + silence_weight * long_enough(regions.nobody) * noise
    return (loss / 20.0).mean(dim=1)

  return torch.minimum(loss_for([0, 1]), loss_for([1, 0])).mean()


def mixture_consistency(predictions: torch.Tensor, mixtures: torch.Tensor) -> torch.Tensor:
  """Spread the residual equally so that the outputs sum to the mixture."""
  residual = mixtures - predictions.sum(dim=1, keepdim=True)
  return predictions + residual / predictions.size(1)


def best_permutation(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
  """Reorder the outputs to match the targets (best mean SI-SDR)."""
  straight = si_sdr(predictions, targets).mean(dim=1)
  swapped = si_sdr(predictions.flip(1), targets).mean(dim=1)
  return torch.where((straight >= swapped)[:, None, None], predictions, predictions.flip(1))


def conversation_metrics(
    predictions: torch.Tensor, targets: torch.Tensor, mixtures: torch.Tensor
) -> dict[str, torch.Tensor]:
  """Per-snippet metrics in dB, NaN where they don't apply.

  "si_sdr": mean SI-SDR of the two outputs; "si_sdri_best" / "si_sdri_worst":
  improvement over the mixture of the better / worse output (snippets where
  both people talk). "overlap_si_sdri": improvement on the frames where both
  talk. "leak_db": energy of an output while the other person talks alone,
  relative to them. "noise_db": what an output lets through while nobody
  talks, relative to the mixture. Leak and noise are for the worse output;
  lower is better.
  """
  predictions = best_permutation(predictions, targets)
  regions = Regions(targets)
  mixtures = mixtures.expand_as(targets)
  nan = torch.full(targets.shape[:1], float("nan"), device=targets.device)

  improvement = si_sdr(predictions, targets) - si_sdr(mixtures, targets)
  both_talk = active_speakers(targets).all(dim=1)

  overlap = (
      masked_si_sdr(predictions, targets, regions.overlap)
      - masked_si_sdr(mixtures, targets, regions.overlap)
  ).mean(dim=1)

  leak = energy_ratio_db(predictions, targets.flip(1), regions.other_alone, floor_db=-60.0)
  leak = torch.where(long_enough(regions.other_alone), leak, -torch.inf).amax(dim=1)

  noise = energy_ratio_db(predictions - targets, mixtures, regions.nobody, floor_db=-60.0)

  return {
      "si_sdr": torch.where(both_talk, si_sdr(predictions, targets).mean(dim=1), nan),
      "si_sdri_best": torch.where(both_talk, improvement.amax(dim=1), nan),
      "si_sdri_worst": torch.where(both_talk, improvement.amin(dim=1), nan),
      "overlap_si_sdri": torch.where(long_enough(regions.overlap[:, 0]), overlap, nan),
      "leak_db": torch.where(leak.isinf(), nan, leak),
      "noise_db": torch.where(long_enough(regions.nobody[:, 0]), noise.amax(dim=1), nan),
  }
