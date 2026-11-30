"""DPRNN-TasNet model: construction, loading and inference."""

from pathlib import Path

from asteroid.models import DPRNNTasNet
import torch

from src.sonara.audio import SAMPLE_RATE

N_SPEAKERS = 2


def build_model(
    bn_chan: int = 64, hid_size: int = 64, n_repeats: int = 3
) -> DPRNNTasNet:
  """Build the speaker separation network. Defaults are the "small" model."""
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
  """Load a checkpoint saved by the training script.

  The checkpoints only contain weights, so the network size (small or large) is
  read from the weight shapes.
  """
  state_dict = torch.load(path, map_location="cpu", weights_only=True)

  bn_chan = state_dict["masker.bottleneck.1.weight"].shape[0]
  # An LSTM weight has 4 gates stacked on its first dimension.
  hid_size = state_dict["masker.net.0.intra_RNN.rnn.weight_ih_l0"].shape[0] // 4
  n_repeats = len({key.split(".")[2] for key in state_dict if key.startswith("masker.net.")})

  model = build_model(bn_chan=bn_chan, hid_size=hid_size, n_repeats=n_repeats)
  model.load_state_dict(state_dict)
  return model.to(device).eval()


@torch.no_grad()
def separate(model: DPRNNTasNet, mixture: torch.Tensor) -> torch.Tensor:
  """Split a mono mixture of shape (T,) into speakers of shape (N_SPEAKERS, T).

  The network outputs very quiet signals, so each speaker is rescaled to the
  loudness of the input and the result is kept within [-1, 1].
  """
  device = next(model.parameters()).device
  speakers = model(mixture[None].to(device))[0].cpu()

  speaker_std = speakers.std(dim=-1, keepdim=True) + 1e-12
  speakers = speakers / speaker_std * mixture.std()

  peak = speakers.abs().max()
  if peak > 1.0:
    speakers = speakers / peak
  return speakers
