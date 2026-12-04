# Sonara

Sonara takes the recording of a conversation between two people (one
microphone) and returns one audio file per person.

The model is a [DPRNN-TasNet](https://arxiv.org/abs/1910.06379) (from
[asteroid](https://github.com/asteroid-team/asteroid)) working on 8 kHz mono
audio, trained on conversations where each person was recorded on their own
track. The final model, `models/dprnn_v15_e34.pth` (0.93 M parameters, epoch
34 of the run `dprnn_v15`), is served by a small FastAPI app on Cloud Run.

## Results

On 200 snippets of 8 s from the test conversations, with the leak gate of the
API (`make eval_models`; add `--augmented` for the second line):

| Mixture | SI-SDRi | worse output | both talking | leak |
|---|---|---|---|---|
| clean (sum of the two tracks) | 14.0 dB | 8.6 dB | 10.2 dB | −42.0 dB |
| with room reverberation and noise | 9.4 dB | 4.5 dB | 6.7 dB | −40.3 dB |

SI-SDRi is how much clearer each separated voice is than the mixture (higher
is better), on the frames where both people talk for "both talking". Leak is
how much of the other person an output lets through while they talk alone
(lower is better).

## Layout

```
src/sonara/
  audio.py           read audio, convert to 8 kHz mono
  model.py           build / load the model, separate a recording (long ones in chunks)
  config.py          read settings from the environment (.env)
  api/               the HTTP API (POST /predict)
  training/
    run.py           entry point of the training job
    config.py        every training setting, with its default (those of dprnn_v15)
    data.py          conversations on GCS -> local cache -> 8 s snippets, remixing
    pitch.py         median pitch of a voice, to pair similar voices when remixing
    augment.py       simulated room reverberation and background noise
    losses.py        loss and metrics (per 32 ms frame: speech, overlap, leakage, silence)
    train.py         the training loop
scripts/
  eval_models.py     score models on the same snippets, save audio to listen to
  organize_splits.sh sort the conversations into raw_data/{train,val,test}
annette_notebook/    exploration: inputs (mixture) and targets (two tracks) of each split
heru-jp_notebooks/   exploration: mixing the two tracks of a conversation
Dockerfile.api       API image (CPU torch)
Dockerfile.train     training image (CUDA torch)
```

## Setup

```bash
uv sync                    # also installs the notebook tools (dev group)
cp .env.sample .env        # then fill in the GCP project and bucket
gcloud auth application-default login
```

## Use the API

```bash
make run_api               # http://localhost:8000/docs
curl -F file=@conversation.flac localhost:8000/predict -o speakers.zip
```

`/predict` takes either an uploaded `file` or a `gcs_uri` (gs://bucket/path,
for long recordings), and returns a zip with `speaker_0.wav` and
`speaker_1.wav`, or writes them to `output_prefix` (gs://bucket/folder).

The model is `MODELS_DIR/MODEL_NAME.pth` (`models/dprnn_v15_e34.pth` by
default). `LEAK_GATE` (on by default) attenuates the faint copy of a person
left in the other output while they talk alone.

In Docker, or on Cloud Run:

```bash
make full_local            # build the API image and run it on http://localhost:8001
make full_cloud            # build, push to Artifact Registry and deploy on Cloud Run
```

## Train

Every setting is an environment variable named like the field of
`TrainConfig` in upper case (`EPOCHS`, `LR`, `REVERB_PROB`...), see
`src/sonara/training/config.py`. The defaults, and `.env.sample`, are the
settings of `dprnn_v15`.

```bash
make train_local           # on this machine
make full_job              # build the image, deploy and run the Cloud Run GPU job
make train_logs            # the epoch lines of its latest execution
```

`dprnn_v15` is the last step of a chain of runs, each starting from the
previous one's best checkpoint (`INIT_CHECKPOINT`): it grew the "small" model
`dprnn_v12_e8` (3 DPRNN blocks) into a "deep" one (6 blocks; the new blocks
start as identities, so training resumes exactly where v12 was). It used 60 %
of the conversations and an NVIDIA RTX PRO 6000; epoch 34 had the best val loss.

The job logs one line per epoch: the loss and metrics on the val split, with
augmented mixtures (reverberation + noise, the ones used to keep the best
checkpoint) and with clean ones. The best checkpoint is uploaded to
`GCS_MODELS_PREFIX` each time it improves, the test scores and a JSON report
at the end.

## Evaluate

```bash
make eval_models                                     # dprnn_v15_e34, test split, leak gate
make eval_models MODELS="models/a.pth models/b.pth"  # compare models on the same snippets
uv run python scripts/eval_models.py models/dprnn_v15_e34.pth --split test --leak-gate --augmented
```

Scores are printed and saved to `eval_out/summary.json`, with the audio of the
first examples in `eval_out/exNN/` to listen to.
