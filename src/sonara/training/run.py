"""Command line entrypoint for training (Cloud Run GPU job or local run)."""

import argparse
from dataclasses import replace
import json

from src.sonara.api.utils import default_train_config, run_training_and_upload


def parse_args(defaults) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Train DPRNN-TasNet and upload the results to GCS."
  )
  parser.add_argument("--run-name", default=defaults.run_name)
  parser.add_argument("--epochs", type=int, default=defaults.epochs)
  parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
  parser.add_argument("--lr", type=float, default=defaults.lr, help="Adam learning rate.")
  parser.add_argument(
      "--fraction",
      type=float,
      default=defaults.fraction,
      help="Share of the conversations used in each split (0-1).",
  )
  parser.add_argument("--snippet-duration", type=int, default=defaults.snippet_duration)
  parser.add_argument("--seed", type=int, default=defaults.seed)
  parser.add_argument(
      "--patience",
      type=int,
      default=defaults.patience,
      help="Epochs without validation improvement before stopping.",
  )
  parser.add_argument(
      "--use-amp",
      action=argparse.BooleanOptionalAction,
      default=defaults.use_amp,
      help="bfloat16 mixed precision on CUDA GPUs.",
  )
  parser.add_argument(
      "--cleanup-cache",
      action=argparse.BooleanOptionalAction,
      default=defaults.cleanup_cache,
      help="Delete the cached audio files when training is over.",
  )
  parser.add_argument(
      "--max-cache-gb",
      type=float,
      default=defaults.max_cache_gb,
      help="Maximum size of the audio cache (0 means no limit).",
  )
  parser.add_argument(
      "--chunk-snippets",
      type=int,
      default=defaults.chunk_snippets,
      help="Maximum number of snippets loaded in memory at once.",
  )
  return parser.parse_args()


def main() -> None:
  defaults = default_train_config()
  config = replace(defaults, **vars(parse_args(defaults)))
  results, model_uri, report_uri = run_training_and_upload(config)
  print(
      json.dumps(
          {
              "status": "ok",
              "model_gcs_uri": model_uri,
              "report_gcs_uri": report_uri,
              "results": results,
          },
          indent=2,
      ),
      flush=True,
  )


if __name__ == "__main__":
  main()
