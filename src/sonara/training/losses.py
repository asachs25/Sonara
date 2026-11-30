"""Separation losses and metrics. All tensors have shape (batch, n_speakers, time)."""

import torch


def si_sdr(
    prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
  """Scale-invariant signal-to-distortion ratio in dB, shape (batch, n_speakers)."""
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
  """Which speakers are audible (RMS above 1% of the loudest one)."""
  rms = targets.square().mean(dim=-1).sqrt()
  threshold = (rms.amax(dim=1, keepdim=True) * 0.01).clamp_min(1e-5)
  return rms > threshold


def pit_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
  """Permutation-invariant loss: SI-SDR on active speakers + L1 amplitude term.

  Signals are divided by the loudest target first: the recordings are very quiet,
  so SI-SDR's epsilon would otherwise dominate. The L1 term penalises wrong levels
  and leakage into silent targets.
  """
  rms = targets.square().mean(dim=-1).sqrt()
  scale = rms.amax(dim=1, keepdim=True).clamp_min(1e-4).unsqueeze(-1)
  predictions = predictions / scale
  targets = targets / scale
  active = active_speakers(targets)

  def assignment_loss(target: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    sdr_loss = torch.where(active, -si_sdr(predictions, target) / 20.0, 0.0)
    amplitude_loss = (predictions - target).abs().mean(dim=-1)
    return (sdr_loss + 0.5 * amplitude_loss).mean(dim=1)

  # With two speakers there are only two possible assignments.
  straight = assignment_loss(targets, active)
  swapped = assignment_loss(targets.flip(1), active.flip(1))
  return torch.minimum(straight, swapped).mean()


def pit_si_sdr(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
  """Mean SI-SDR in dB of the best speaker assignment, one value per item."""
  straight = si_sdr(predictions, targets).mean(dim=1)
  swapped = si_sdr(predictions, targets.flip(1)).mean(dim=1)
  return torch.maximum(straight, swapped)
