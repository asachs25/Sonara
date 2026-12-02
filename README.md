# Sonara

Sonara takes the recording of a conversation between two people (one
microphone) and returns one audio file per person.

The model is a [DPRNN-TasNet](https://arxiv.org/abs/1910.06379) (from
[asteroid](https://github.com/asteroid-team/asteroid)) working on 8 kHz mono
audio. It is trained on conversations where each person was recorded on their
own track, and served by a small FastAPI app on Cloud Run.

## Layout

```
src/sonara/
  audio.py           read audio, convert to 8 kHz mono
  model.py           build / load the model, separate a recording (long ones in chunks)
  config.py          read settings from the environment (.env)
  api/               the HTTP API (POST /predict)
  training/
    run.py           entry point of the training job
    config.py        every training setting, with its default
    data.py          conversations on GCS -> local cache -> 8 s snippets
    augment.py       simulated room reverberation and background noise
    losses.py        loss and metrics (per 32 ms frame: speech, overlap, leakage, silence)
    train.py         the training loop
scripts/
  eval_models.py     compare models on the same val snippets, save audio to listen to
  fuse_speakers.py   one-off: write speaker_ab.flac (the mixture) on GCS
  downsample_8k.py   one-off: copy the dataset to GCS at 8 kHz
```

## Setup

```bash
uv sync                    # also installs the notebook tools (dev group)
cp .env.sample .env        # then fill in the GCP project and bucket
gcloud auth application-default login
```

## Use the API

```bash
make run-api               # http://localhost:8000/docs
curl -F file=@conversation.flac localhost:8000/predict -o speakers.zip
```

`/predict` takes either an uploaded `file` or a `gcs_uri` (gs://bucket/path,
for long recordings), and returns a zip with `speaker_0.wav` and
`speaker_1.wav`, or writes them to `output_prefix` (gs://bucket/folder).

The model is `MODELS_DIR/MODEL_NAME.pth`. Set `MODEL_MIXTURE_CONSISTENCY=true`
only for models trained with `MIXTURE_CONSISTENCY=true` (dprnn_v10).

## Train

Every setting is an environment variable named like the field of
`TrainConfig` in upper case (`EPOCHS`, `LR`, `REVERB_PROB`...), see
`src/sonara/training/config.py` and `.env.sample`.

```bash
make train_local           # on this machine
make full_job              # build the image, deploy and run the Cloud Run GPU job
```

The job logs one line per epoch: the loss and metrics on the val split, with
augmented mixtures (reverberation + noise, the ones used to keep the best
checkpoint) and with clean ones (comparable with the models trained without
augmentation). The best checkpoint is uploaded to `GCS_MODELS_PREFIX` each
time it improves, the test scores and a JSON report at the end.

Metrics, in dB: `si_sdri` is how much clearer each separated voice is than the
mixture (higher is better; `best` / `worst` output), `ovl_si_sdri` the same
while both people talk, `leak` how much of the other person an output lets
through, `noise` what it lets through while nobody talks (lower is better).

## Evaluate

```bash
make eval_models MODELS="models/dprnn_v10_e29.pth models/dprnn_v11_best.pth"
uv run python scripts/eval_models.py models/*.pth --augmented
```

Scores are printed and saved to `eval_out/summary.json`, with the audio of the
first examples in `eval_out/exNN/` to listen to.
