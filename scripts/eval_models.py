"""Compare models on the same validation snippets, and save audio to listen to.

    uv run python scripts/eval_models.py models/dprnn_v10_e29.pth models/dprnn_v11_best.pth
    uv run python scripts/eval_models.py models/*.pth --augmented   # noisy, reverberant mixtures

Snippets come from the "val" conversations in LOCAL_DATA_DIR (new_flac/ by
default; the same snippets for every model, fixed seed). Each model runs exactly like in the API (see
model.separate) and is scored with the training metrics (losses.py). The
first --n-audio examples are written to --out/exNN/ (mixture, references and
each model's outputs).
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sonara.audio import SAMPLE_RATE, to_mono_8k  # noqa: E402
from src.sonara.config import env_str  # noqa: E402
from src.sonara.model import load_model, separate  # noqa: E402
from src.sonara.training.augment import RoomAugment  # noqa: E402
from src.sonara.training.losses import conversation_metrics  # noqa: E402

SPLITS_CSV = ROOT / "data" / "conversation_splits.csv"
AUDIO_DIR = ROOT / env_str("LOCAL_DATA_DIR", "new_flac")
SNIPPET_SECONDS = 8
SNIPPETS_PER_CONVERSATION = 3
MIN_RMS = 1e-3  # skip snippets where one of the two people is (almost) silent
METRICS = ("si_sdri", "si_sdri_worst", "overlap_si_sdri", "leak_db", "noise_db")


def is_consistent(name: str) -> bool:
  """dprnn_v10 was trained with mixture consistency, v11 and later are not."""
  return name.startswith("dprnn_v10")


def read_excerpt(path: Path, start: int, frames: int) -> np.ndarray:
  audio, sample_rate = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
  return to_mono_8k(audio, sample_rate)


def val_snippets(count: int, seed: int = 0):
  """Yield the two tracks of random val snippets, halved, shape (2, time)."""
  with open(SPLITS_CSV) as f:
    conv_ids = sorted(row["conversation_id"] for row in csv.DictReader(f) if row["split"] == "val")
  rng = random.Random(seed)
  rng.shuffle(conv_ids)
  size = SNIPPET_SECONDS * SAMPLE_RATE
  produced = 0
  for _ in range(SNIPPETS_PER_CONVERSATION):
    for conv_id in conv_ids:
      paths = [AUDIO_DIR / conv_id / f"speaker_{x}.flac" for x in "ab"]
      if not all(path.is_file() for path in paths):
        continue
      infos = [sf.info(path) for path in paths]
      rate = infos[0].samplerate
      frames = SNIPPET_SECONDS * rate
      length = min(info.frames for info in infos)
      if length < frames or infos[1].samplerate != rate:
        continue
      start = rng.randrange(length - frames + 1)
      a, b = (read_excerpt(path, start, frames)[:size] for path in paths)
      if len(a) < size or len(b) < size or min(a.std(), b.std()) < MIN_RMS:
        continue
      yield torch.from_numpy(np.stack([a, b]) / 2.0)
      produced += 1
      if produced >= count:
        return


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("models", nargs="+", type=Path)
  parser.add_argument("--max-examples", type=int, default=200)
  parser.add_argument("--n-audio", type=int, default=10)
  parser.add_argument("--out", type=Path, default=ROOT / "eval_out")
  parser.add_argument("--augmented", action="store_true", help="add room reverberation and noise")
  parser.add_argument("--leak-gate", action="store_true", help="apply the API's leak gate")
  args = parser.parse_args()

  models = {path.stem: load_model(path) for path in args.models}
  augment = RoomAugment(reverb_prob=1.0, noise_prob=1.0)
  generator = torch.Generator().manual_seed(1)
  scores = {name: {metric: [] for metric in METRICS} for name in models}

  examples = 0
  for index, tracks in enumerate(val_snippets(args.max_examples)):
    examples = index + 1
    if args.augmented:
      mixture, targets = augment(tracks[None], generator)
      mixture, targets = mixture[0, 0], targets[0]
    else:
      mixture, targets = tracks.sum(dim=0), tracks

    example_dir = args.out / f"ex{index:02d}"
    if index < args.n_audio:
      example_dir.mkdir(parents=True, exist_ok=True)
      sf.write(example_dir / "mix.wav", mixture.numpy(), SAMPLE_RATE)
      for k, target in enumerate(targets):
        sf.write(example_dir / f"ref{k}.wav", target.numpy(), SAMPLE_RATE)

    for name, model in models.items():
      outputs = separate(model, mixture, consistent=is_consistent(name), leak_gate=args.leak_gate)
      metrics = conversation_metrics(outputs[None], targets[None], mixture[None, None])
      metrics["si_sdri"] = (metrics["si_sdri_best"] + metrics["si_sdri_worst"]) / 2
      for metric in METRICS:
        value = metrics[metric].item()
        if not np.isnan(value):
          scores[name][metric].append(value)
      if index < args.n_audio:
        for k, output in enumerate(outputs):
          sf.write(example_dir / f"{name}_est{k}.wav", output.numpy(), SAMPLE_RATE)

    if examples % 20 == 0:
      print(f"  {examples} examples")

  if examples == 0:
    sys.exit(f"No usable val snippet found in {AUDIO_DIR}.")
  summary = {
      name: {metric: float(np.mean(values)) if values else None for metric, values in model_scores.items()}
      for name, model_scores in scores.items()
  }
  print(f"\n{examples} {'augmented ' if args.augmented else ''}val snippets (dB)")
  print(f"{'model':<24}" + "".join(f"{metric:>17}" for metric in METRICS))
  for name, row in summary.items():
    print(f"{name:<24}" + "".join(f"{row[m]:>17.2f}" if row[m] is not None else f"{'-':>17}" for m in METRICS))

  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
  print(f"\nSummary: {args.out / 'summary.json'} | audio: {args.out}/exNN/")


if __name__ == "__main__":
  main()
