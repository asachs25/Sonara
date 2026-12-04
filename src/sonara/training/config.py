"""Training settings, read from environment variables (see .env.sample).

The defaults are the settings of dprnn_v15 (the model the API uses), except
INIT_CHECKPOINT: dprnn_v15 started from gs://<bucket>/models/dprnn/dprnn_v12_e8.pth.
"""

from dataclasses import dataclass, fields
import os

from src.sonara.config import env_bool, env_float, env_fraction, env_int, env_str
from src.sonara.model import MODEL_SIZES
from src.sonara.training.augment import RoomAugment


@dataclass
class TrainConfig:
  run_name: str = "dprnn_v15"
  epochs: int = 50
  batch_size: int = 8
  lr: float = 1.5e-4
  seed: int = 42
  # Share of the conversations of each split that is used.
  data_fraction: float = 0.6
  snippet_duration: int = 8  # seconds
  # Epochs without improvement of the val loss before stopping.
  patience: int = 5
  use_amp: bool = True  # bfloat16 on CUDA

  # Local audio cache (/tmp, i.e. memory, on Cloud Run).
  cleanup_cache: bool = False
  max_cache_gb: float = 0.0  # 0 = no limit
  chunk_snippets: int = 8192  # snippets held in memory at once

  # Model.
  model_size: str = "deep"
  init_checkpoint: str = ""  # weights to start from: local path or gs://...

  # Loss (see losses.conversation_loss).
  snr_max_db: float = 30.0
  overlap_weight: float = 3.0
  leak_weight: float = 2.0
  silence_weight: float = 1.0

  # Data augmentation.
  mix_prob: float = 0.5  # share of training snippets remixed from two random speakers
  mix_gain_db: float = 10.0
  # Share of the remixes pairing two voices of close pitch (see pitch.py), and
  # how close (semitones). Val/test also report close_si_sdri: the SI-SDRi on
  # the snippets whose two people are within this distance.
  pair_prob: float = 0.5
  pair_semitones: float = 2.0
  reverb_prob: float = 0.7  # simulated room, see augment.py
  noise_prob: float = 0.7  # background noise, see augment.py
  rt60_max: float = 0.8
  noise_snr_min_db: float = 5.0

  # Optimizer: "adam" or "adamw", with a linear warmup then halving on plateau.
  optimizer: str = "adamw"
  weight_decay: float = 1e-2
  warmup_steps: int = 500

  @classmethod
  def from_env(cls) -> "TrainConfig":
    """Every field can be set by the environment variable of the same name in
    upper case (RUN_NAME, EPOCHS, ...)."""
    on_cloud_run = bool(os.getenv("CLOUD_RUN_JOB"))
    defaults = cls(
        cleanup_cache=on_cloud_run,
        max_cache_gb=14.0 if on_cloud_run else 0.0,
    )
    readers = {bool: env_bool, int: env_int, float: env_float, str: env_str}
    values = {}
    for field in fields(cls):
      default = getattr(defaults, field.name)
      read = env_fraction if field.name == "data_fraction" else readers[type(default)]
      values[field.name] = read(field.name.upper(), default)
    return cls(**values)

  def __post_init__(self) -> None:
    if self.model_size not in MODEL_SIZES:
      raise ValueError(f"MODEL_SIZE must be one of {list(MODEL_SIZES)}, got {self.model_size!r}")
    if self.optimizer not in ("adam", "adamw"):
      raise ValueError(f"OPTIMIZER must be 'adam' or 'adamw', got {self.optimizer!r}")
    for name in ("mix_prob", "pair_prob", "reverb_prob", "noise_prob"):
      if not 0.0 <= getattr(self, name) <= 1.0:
        raise ValueError(f"{name.upper()} must be between 0 and 1")

  @property
  def augment(self) -> RoomAugment:
    return RoomAugment(self.reverb_prob, self.noise_prob, self.rt60_max, self.noise_snr_min_db)
