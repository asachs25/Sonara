"""Room reverberation and background noise for training mixtures.

The dataset mixtures are digital sums of two close-talk tracks, while the app
gets real recordings: one microphone in a room, with reverberation and
background noise. `RoomAugment` simulates that on the GPU, per batch:

  - each item gets a synthetic room (RT60) and each speaker their own impulse
    response (direct path + exponentially decaying, low-passed noise tail);
  - colored noise (white to brown) is added at a random SNR.

The mixture is rebuilt from the reverberant sources (+ noise), while the
targets keep only the direct path and the early reflections (first 50 ms), so
the model learns to separate *and* to remove the room and the noise.
"""

from dataclasses import dataclass
import math

import torch

from src.sonara.audio import SAMPLE_RATE

EARLY_MS = 50.0  # reflections kept in the targets (perceived as part of the voice)
RT60_MIN = 0.15  # s
DRR_DB = (-3.0, 12.0)  # direct-to-reverberant ratio range of each speaker
PREDELAY_MS = (1.0, 10.0)  # gap between the direct path and the first reflections
TAIL_CUTOFF_HZ = (1000.0, 3500.0)  # walls absorb high frequencies
NOISE_SNR_MAX_DB = 30.0


def _uniform(n: int, low: float, high, generator, device) -> torch.Tensor:
  return low + (high - low) * torch.rand(n, generator=generator, device=device)


def _next_pow2(n: int) -> int:
  return 1 << (n - 1).bit_length()


@dataclass
class RoomAugment:
  reverb_prob: float = 0.7
  noise_prob: float = 0.7
  rt60_max: float = 0.8
  noise_snr_min_db: float = 5.0

  @property
  def enabled(self) -> bool:
    return self.reverb_prob > 0 or self.noise_prob > 0

  def __call__(
      self, sources: torch.Tensor, generator: torch.Generator
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """`sources` (batch, 2, time) -> (mixture (batch, 1, time), targets (batch, 2, time))."""
    sources = sources.float()
    targets = sources
    reverberant = sources
    if self.reverb_prob > 0:
      reverberant, targets = self._reverb(sources, generator)
    mixture = reverberant.sum(dim=1, keepdim=True)
    if self.noise_prob > 0:
      mixture = mixture + self._noise(mixture, generator)
    return mixture, targets

  def _reverb(
      self, sources: torch.Tensor, generator: torch.Generator
  ) -> tuple[torch.Tensor, torch.Tensor]:
    batch, speakers, time = sources.shape
    device = sources.device
    n = batch * speakers
    length = int(self.rt60_max * SAMPLE_RATE)
    t = torch.arange(length, device=device)

    # One room per item, one position (DRR, reflections) per speaker.
    rt60 = _uniform(batch, RT60_MIN, self.rt60_max, generator, device)
    rt60 = rt60.repeat_interleave(speakers)
    drr_db = _uniform(n, *DRR_DB, generator, device)
    predelay = _uniform(n, *PREDELAY_MS, generator, device) * SAMPLE_RATE / 1000.0

    # -60 dB after rt60 seconds: exp(-ln(1000) * t / rt60).
    decay = torch.exp(-math.log(1000.0) * t / SAMPLE_RATE / rt60[:, None])
    tail = torch.randn(n, length, generator=generator, device=device) * decay
    tail = tail * (t[None] >= predelay[:, None])

    n_fft = _next_pow2(time + length - 1)
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE, device=device)
    cutoff = _uniform(n, *TAIL_CUTOFF_HZ, generator, device)
    lowpass = 1.0 / torch.sqrt(1.0 + (freqs[None] / cutoff[:, None]) ** 2)
    tail_spec = torch.fft.rfft(tail, n=n_fft) * lowpass
    tail = torch.fft.irfft(tail_spec, n=n_fft)[:, :length]

    # Scale the tail to the direct-to-reverberant ratio (direct path = 1).
    tail_energy = tail.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    tail = tail * torch.sqrt(10.0 ** (-drr_db[:, None] / 10.0) / tail_energy)
    rir = tail
    rir[:, 0] = 1.0
    early_rir = rir * (t[None] < EARLY_MS * SAMPLE_RATE / 1000.0)

    flat = sources.reshape(n, time)
    spec = torch.fft.rfft(flat, n=n_fft)
    full = torch.fft.irfft(spec * torch.fft.rfft(rir, n=n_fft), n=n_fft)[:, :time]
    early = torch.fft.irfft(spec * torch.fft.rfft(early_rir, n=n_fft), n=n_fft)[:, :time]

    apply = torch.rand(batch, generator=generator, device=device) < self.reverb_prob
    apply = apply.repeat_interleave(speakers)[:, None]
    full = torch.where(apply, full, flat).reshape(batch, speakers, time)
    early = torch.where(apply, early, flat).reshape(batch, speakers, time)
    return full, early

  def _noise(self, mixture: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    batch, _, time = mixture.shape
    device = mixture.device
    white = torch.randn(batch, time, generator=generator, device=device)
    freqs = torch.fft.rfftfreq(time, 1.0 / SAMPLE_RATE, device=device).clamp_min(20.0)
    # Spectral slope: 0 = white, 1 = pink, 2 = brown (rumble, ventilation...).
    beta = _uniform(batch, 0.0, 2.0, generator, device)
    shaped = torch.fft.rfft(white) / freqs[None] ** (beta[:, None] / 2.0)
    noise = torch.fft.irfft(shaped, n=time)

    snr_db = _uniform(batch, self.noise_snr_min_db, NOISE_SNR_MAX_DB, generator, device)
    speech_power = mixture[:, 0].square().mean(dim=-1)
    noise_power = noise.square().mean(dim=-1).clamp_min(1e-12)
    gain = torch.sqrt(speech_power * 10.0 ** (-snr_db / 10.0) / noise_power)
    noise = noise * gain[:, None]

    apply = torch.rand(batch, generator=generator, device=device) < self.noise_prob
    return (noise * apply[:, None]).unsqueeze(1)
