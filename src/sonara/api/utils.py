"""Training job helpers: run a training and publish its results to GCS."""

from dataclasses import asdict
import json
import os
from pathlib import Path

from google.cloud import storage

from src.sonara.config import env_required, env_str, gcp_project_id
from src.sonara.training.dprnn import TrainConfig, train_dprnn_model


def upload_to_gcs(local_file: Path, blob_name: str) -> str:
  """Upload a local file to the configured bucket and return its gs:// URI."""
  bucket_name = env_required("GCS_BUCKET_NAME")
  bucket = storage.Client(project=gcp_project_id()).bucket(bucket_name)
  bucket.blob(blob_name).upload_from_filename(str(local_file))
  return f"gs://{bucket_name}/{blob_name}"


def default_train_config() -> TrainConfig:
  is_cloud_run = bool(os.getenv("CLOUD_RUN_JOB") or os.getenv("K_SERVICE"))
  return TrainConfig.from_env(is_cloud_run)


def run_training_and_upload(config: TrainConfig) -> tuple[dict, str, str]:
  """Train the model, upload the best checkpoint and a JSON report to GCS."""
  models_prefix = env_str("GCS_MODELS_PREFIX", "models/dprnn").strip("/")
  out_dir = Path(env_str("SONARA_OUT_DIR", "checkpoints"))

  def upload_checkpoint(path: Path, epoch: int, val_loss: float) -> None:
    uri = upload_to_gcs(path, f"{models_prefix}/{path.name}")
    print(
        f"[sonara] uploaded best checkpoint (epoch={epoch}, val_loss={val_loss:.6f}) -> {uri}",
        flush=True,
    )

  results = train_dprnn_model(
      config=config,
      splits_csv=Path(env_str("SPLITS_CSV_PATH", "data/conversation_splits.csv")),
      bucket_name=env_required("GCS_BUCKET_NAME"),
      project_id=gcp_project_id(),
      data_prefix=env_str("GCS_DATA_PREFIX", "data/"),
      cache_dir=Path(env_str("SONARA_CACHE_DIR", "/tmp/sonara_cache")),
      out_dir=out_dir,
      on_best_checkpoint=upload_checkpoint,
  )

  model_path = Path(results["model_local_path"])
  model_uri = upload_to_gcs(model_path, f"{models_prefix}/{model_path.name}")

  report_path = out_dir / f"{config.run_name}_report.json"
  report_path.write_text(
      json.dumps({**results, "model_gcs_uri": model_uri}, indent=2), encoding="utf-8"
  )
  report_uri = upload_to_gcs(report_path, f"{models_prefix}/{report_path.name}")

  return results, model_uri, report_uri
