"""The separation model (DPRNN-TasNet): build, load, and run on a recording."""

from pathlib import Path

from asteroid.models import DPRNNTasNet
import torch
import torch.nn.functional as F

from src.sonara.audio import SAMPLE_RATE

N_SPEAKERS = 2

# Arguments of build_model for each MODEL_SIZE of the training.
MODEL_SIZES = {
    "small": dict(bn_chan=64, hid_size=64, n_repeats=3),
    # "small" with twice as many DPRNN blocks (dprnn_v15). It can start from a
    # "small" checkpoint: the new blocks start as identities (see
    # training.train.load_weights).
    "deep": dict(bn_chan=64, hid_size=64, n_repeats=6),
}


def build_model(bn_chan: int = 64, hid_size: int = 64, n_repeats: int = 6) -> DPRNNTasNet:
  """The network; the defaults are the "deep" size of dprnn_v15."""
  return DPRNNTasNet(
      n_src=N_SPEAKERS,
      n_filters=64,
      kernel_size=16,
      stride=8,
      bn_chan=bn_chan,
      hid_size=hid_size,
      chunk_size=100,
      hop_size=50,
      n_repeats=n_repeats,
      rnn_type="LSTM",
      bidirectional=True,
      sample_rate=SAMPLE_RATE,
  )


def load_model(path: Path, device: str | torch.device = "cpu") -> DPRNNTasNet:
  """Load a checkpoint saved by training. Checkpoints only hold the weights,
  so the network size is read from their shapes."""
  weights = torch.load(path, map_location="cpu", weights_only=True)
  model = build_model(
      bn_chan=weights["masker.bottleneck.1.weight"].shape[0],
      # An LSTM weight stacks its 4 gates on the first dimension.
      hid_size=weights["masker.net.0.intra_RNN.rnn.weight_ih_l0"].shape[0] // 4,
      n_repeats=len({key.split(".")[2] for key in weights if key.startswith("masker.net.")}),
  )
  model.load_state_dict(weights)
  return model.to(device).eval()


@torch.inference_mode()
def suppress_leakage(
    speakers: torch.Tensor,
    frame: int = 256,
    hop: int = 128,
    full_db: float = -20.0,
    none_db: float = -10.0,
    floor_db: float = -12.0,
    hold: int = 4,
) -> torch.Tensor:
  """Attenuate an output on the frames where the other output is much louder.

  While one person talks alone, the other output only holds a faint copy of
  them (leakage). Per 32 ms frame, an output more than `-full_db` dB below the
  other one is attenuated by `floor_db`; between `full_db` and `none_db` the
  gain ramps up to 1. Overlapping speech (both outputs at similar levels) is
  left untouched. The gain is held open for `hold` frames around speech and
  interpolated per sample to avoid clicks.

  Cutting harder (e.g. full_db=-15, floor_db=-20) removes more leakage but
  also quiet speech.
  """
  if speakers.shape[0] != 2 or speakers.shape[1] < frame:
    return speakers
  energy = F.avg_pool1d(speakers[:, None].square(), kernel_size=frame, stride=hop)[:, 0]
  level = 10.0 * torch.log10(energy + 1e-10)
  relative = level - level.flip(0)  # this output vs the other one, in dB
  ramp = ((relative - full_db) / (none_db - full_db)).clamp(0.0, 1.0)
  floor = 10.0 ** (floor_db / 20.0)
  gain = floor + (1.0 - floor) * ramp
  gain = F.max_pool1d(gain[:, None], kernel_size=2 * hold + 1, stride=1, padding=hold)
  gain = F.interpolate(gain, size=speakers.shape[1], mode="linear", align_corners=False)
  return speakers * gain[:, 0]


def match_mixture_levels(estimate: torch.Tensor, mixture: torch.Tensor) -> torch.Tensor:
  """Rescale the two outputs (2, time) so that they best add up to `mixture`.

  The models are trained with a scale-invariant loss: an output can come out
  well separated but 20 dB too quiet (it then sounds empty). The gains of the
  least-squares fit `g0 * out0 + g1 * out1 ~ mixture` give each person back
  their level in the recording.
  """
  basis = estimate.T.double()  # (time, 2)
  gram = basis.T @ basis
  gram = gram + 1e-9 * gram.diagonal().sum() * torch.eye(2, dtype=gram.dtype)
  gains = torch.linalg.solve(gram, basis.T @ mixture.double())
  # Signed: the polarity of an output is arbitrary too (the loss ignores it).
  return estimate * gains.float()[:, None]


@torch.inference_mode()
def separate(
    model: DPRNNTasNet,
    mixture: torch.Tensor,
    leak_gate: bool = False,
    chunk_seconds: float = 30.0,
    overlap_seconds: float = 2.0,
) -> torch.Tensor:
  """Split a mono 8 kHz mixture of shape (time,) into (2, time).

  Long recordings are processed in overlapping chunks (to bound memory),
  stitched with a crossfade. Each output is brought back to its level in the
  mixture (see `match_mixture_levels`). `leak_gate=True` attenuates the faint
  copy of a person left in the other output while they talk alone (see
  `suppress_leakage`).

  The result is kept within [-1, 1].
  """
  device = next(model.parameters()).device
  total = len(mixture)
  chunk = int(chunk_seconds * SAMPLE_RATE)
  overlap = int(overlap_seconds * SAMPLE_RATE)
  fade_in = torch.linspace(0, 1, overlap)
  speakers = torch.zeros(N_SPEAKERS, total)

  for start in range(0, total, chunk - overlap):
    end = min(start + chunk, total)
    piece = mixture[start:end]
    estimate = match_mixture_levels(model(piece[None].to(device))[0].cpu(), piece)

    if start == 0:
      speakers[:, :end] = estimate
    else:
      # The order of the two outputs is arbitrary in each chunk: keep the one
      # that matches the previous chunk on the overlap, then crossfade.
      n = min(overlap, end - start)
      previous, current = speakers[:, start : start + n], estimate[:, :n]
      if (previous * current.flip(0)).sum() > (previous * current).sum():
        estimate = estimate.flip(0)
      speakers[:, start : start + n] = previous * (1 - fade_in[:n]) + estimate[:, :n] * fade_in[:n]
      speakers[:, start + n : end] = estimate[:, n:]
    if end == total:
      break

  if leak_gate:
    speakers = suppress_leakage(speakers)

  peak = speakers.abs().max()
  return speakers / peak if peak > 1.0 else speakers
