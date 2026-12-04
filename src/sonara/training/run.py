"""Entry point of the training job: python -m src.sonara.training.run

Everything is configured with environment variables (see .env.sample). The
best checkpoint is uploaded to GCS every time it improves, then a JSON report
when training is over.
"""

import json
from pathlib import Path

from src.sonara.config import env_required, env_str, gcp_project_id
from src.sonara.training.config import TrainConfig
from src.sonara.training.data import open_bucket
from src.sonara.training.train import log, train


def main() -> None:
  bucket_name = env_required("GCS_BUCKET_NAME")
  project_id = gcp_project_id()
  bucket = open_bucket(bucket_name, project_id)
  models_prefix = env_str("GCS_MODELS_PREFIX", "models/dprnn").strip("/")
  out_dir = Path(env_str("SONARA_OUT_DIR", "checkpoints"))

  def upload(path: Path) -> str:
    blob_name = f"{models_prefix}/{path.name}"
    bucket.blob(blob_name).upload_from_filename(str(path))
    return f"gs://{bucket_name}/{blob_name}"

  def on_best_checkpoint(path: Path, epoch: int, val_loss: float) -> None:
    log(f"[sonara] uploaded best checkpoint (epoch={epoch}, val_loss={val_loss:.6f}) -> {upload(path)}")

  config = TrainConfig.from_env()
  results = train(
      config,
      bucket_name,
      project_id,
      splits_csv=Path(env_str("SPLITS_CSV_PATH", "data/conversation_splits.csv")),
      data_prefix=env_str("GCS_DATA_PREFIX", "data/"),
      cache_dir=Path(env_str("SONARA_CACHE_DIR", "/tmp/sonara_cache")),
      out_dir=out_dir,
      on_best_checkpoint=on_best_checkpoint,
  )

  report = out_dir / f"{config.run_name}_report.json"
  report.write_text(json.dumps(results, indent=2), encoding="utf-8")
  log(json.dumps({"model": upload(Path(results["model_local_path"])), "report": upload(report)}))


if __name__ == "__main__":
  main()
