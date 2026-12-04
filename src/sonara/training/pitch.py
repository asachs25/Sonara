"""Median pitch of each track, to pair similar voices when remixing and to
score the model on them (two men, two women, close timbres)."""

import torch

from src.sonara.audio import SAMPLE_RATE


@torch.no_grad()
def median_pitch(
    tracks: torch.Tensor,
    device: torch.device | str = "cpu",
    sample_rate: int = SAMPLE_RATE,
    frame: int = 512,
    hop: int = 256,
    fmin: float = 60.0,
    fmax: float = 400.0,
    min_voiced: int = 10,
    batch: int = 512,
) -> torch.Tensor:
  """Median fundamental frequency of each track, in semitones (12 * log2(Hz)).

  `tracks` has shape (..., time); the result has shape (...), NaN for a track
  with fewer than `min_voiced` voiced frames (silent, or nobody talks).

  Per 64 ms frame, the pitch is the first autocorrelation peak within 90% of
  the highest one between `fmin` and `fmax` (avoids picking twice the period);
  a frame counts as voiced when it is loud enough (within 25 dB of the track's
  loudest frames) and periodic enough (normalised autocorrelation > 0.5).
  """
  shape = tracks.shape[:-1]
  flat = tracks.reshape(-1, tracks.shape[-1])
  window = torch.hann_window(frame, device=device)
  low, high = int(sample_rate / fmax), int(sample_rate / fmin)
  results = []
  for start in range(0, len(flat), batch):
    x = flat[start : start + batch].to(device, torch.float32)
    frames = x.unfold(-1, frame, hop)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    energy = frames.square().mean(dim=-1)
    spectrum = torch.fft.rfft(frames * window, n=2 * frame)
    autocorr = torch.fft.irfft(spectrum.abs().square(), n=2 * frame)[..., :frame]
    autocorr = autocorr / autocorr[..., :1].clamp_min(1e-10)

    lags = autocorr[..., low : high + 1]
    peak = lags.amax(dim=-1, keepdim=True)
    first = (lags >= 0.9 * peak).int().argmax(dim=-1, keepdim=True)
    # Climb to the top of that peak, then refine between samples (parabola).
    search = (first + torch.arange(12, device=device)).clamp(max=lags.shape[-1] - 1)
    top = search.gather(-1, lags.gather(-1, search).argmax(dim=-1, keepdim=True))
    sides = lags.gather(-1, torch.cat([top - 1, top, top + 1], dim=-1).clamp(0, lags.shape[-1] - 1))
    left, centre, right = sides.unbind(-1)
    curvature = left - 2 * centre + right
    shift = torch.where(curvature < 0, 0.5 * (left - right) / curvature, 0.0).clamp(-0.5, 0.5)
    lag = top[..., 0].float() + shift + low
    pitch = 12.0 * torch.log2(sample_rate / lag)

    loud = energy > torch.quantile(energy, 0.95, dim=-1, keepdim=True) * 10 ** (-25 / 10)
    voiced = loud & (peak[..., 0] > 0.5) & (energy > 1e-8)
    pitch = torch.where(voiced, pitch, torch.nan)
    median = pitch.nanmedian(dim=-1).values
    results.append(torch.where(voiced.sum(dim=-1) >= min_voiced, median, torch.nan).cpu())
  return torch.cat(results).reshape(shape)
