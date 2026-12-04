# Every variable comes from .env (loaded into the shell by direnv, see .envrc).

.PHONY: run_api train_local eval_models \
	docker_build_local docker_run docker_build_cloud docker_push docker_deploy \
	docker_build_job docker_push_job job_deploy job_run job_executions train_logs \
	auth_docker create_docker_repo full_local full_cloud full_job

SERVICE_NAME ?= sonara-api

# --- On this machine ---------------------------------------------------------

run_api:
	uv run uvicorn src.sonara.api.fast:app --reload

# Train with the settings of .env (CPU or local GPU).
train_local:
	uv run python -m src.sonara.training.run

# Score models on the same snippets: make eval_models MODELS="models/a.pth models/b.pth"
MODELS ?= models/dprnn_v15_e34.pth
eval_models:
	uv run python scripts/eval_models.py $(MODELS) --split test --leak-gate

# --- Docker images (API: CPU torch, Dockerfile.api; training: CUDA, Dockerfile.train)

auth_docker:
	gcloud auth configure-docker $(GCP_REGION)-docker.pkg.dev

create_docker_repo:
	gcloud artifacts repositories create $(DOCKER_REPO_NAME) \
		--repository-format=docker \
		--location=$(GCP_REGION) \
		--description="Repository for storing Docker images"

docker_build_local:
	docker build -f Dockerfile.api -t sonara-api:dev .

docker_run:
	docker run -p 8001:8080 --env-file .env \
		-v "$(HOME)/.config/gcloud:/tmp/gcloud:ro" \
		-e GOOGLE_APPLICATION_CREDENTIALS=/tmp/gcloud/application_default_credentials.json \
		sonara-api:dev

docker_build_cloud:
	docker build --platform linux/amd64 -f Dockerfile.api -t $(GAR_IMAGE_NAME):prod .

docker_push:
	docker push $(GAR_IMAGE_NAME):prod

docker_build_job:
	docker build --platform linux/amd64 -f Dockerfile.train -t $(GAR_IMAGE_NAME):train .

docker_push_job:
	docker push $(GAR_IMAGE_NAME):train

# --- Cloud Run ---------------------------------------------------------------

docker_deploy:
	gcloud run deploy $(SERVICE_NAME) --image $(GAR_IMAGE_NAME):prod --region $(GCP_REGION) \
		--memory 8Gi --cpu 4 --cpu-boost --timeout 3600 --concurrency 1 \
		--set-env-vars MODEL_NAME=$(MODEL_NAME),LEAK_GATE=$(LEAK_GATE)

# Settings passed to the training job (src/sonara/training/config.py documents them).
JOB_ENV_VARS := GCP_PROJECT_ID GCS_BUCKET_NAME GCS_DATA_PREFIX GCS_MODELS_PREFIX \
	GCS_SPLITS_BLOB_NAME SPLITS_CSV_PATH RUN_NAME EPOCHS BATCH_SIZE LR SEED \
	DATA_FRACTION SNIPPET_DURATION PATIENCE USE_AMP CLEANUP_CACHE MAX_CACHE_GB \
	CHUNK_SNIPPETS MODEL_SIZE INIT_CHECKPOINT SNR_MAX_DB OVERLAP_WEIGHT LEAK_WEIGHT \
	SILENCE_WEIGHT MIX_PROB MIX_GAIN_DB PAIR_PROB PAIR_SEMITONES REVERB_PROB \
	NOISE_PROB RT60_MAX NOISE_SNR_MIN_DB OPTIMIZER WEIGHT_DECAY WARMUP_STEPS
comma := ,
empty :=
space := $(empty) $(empty)
JOB_ENV := $(subst $(space),$(comma),$(strip $(foreach var,$(JOB_ENV_VARS),$(var)=$($(var)))))

job_deploy:
	gcloud beta run jobs deploy $(CLOUD_RUN_JOB_NAME) \
		--image $(GAR_IMAGE_NAME):train \
		--region $(GCP_JOB_REGION) \
		--project $(GCP_PROJECT_ID) \
		--cpu $(JOB_CPU) \
		--memory $(JOB_MEMORY) \
		--gpu $(JOB_GPU) \
		--gpu-type $(JOB_GPU_TYPE) \
		--no-gpu-zonal-redundancy \
		--task-timeout $(JOB_TIMEOUT) \
		--max-retries $(JOB_MAX_RETRIES) \
		--set-env-vars "$(JOB_ENV)"

job_run:
	gcloud run jobs execute $(CLOUD_RUN_JOB_NAME) \
		--region $(GCP_JOB_REGION) \
		--project $(GCP_PROJECT_ID) \
		--wait

job_executions:
	gcloud run jobs executions list \
		--job $(CLOUD_RUN_JOB_NAME) \
		--region $(GCP_JOB_REGION) \
		--project $(GCP_PROJECT_ID)

# Epoch logs of the latest execution of the job: make train_logs [JOB=sonara-train-v15]
JOB ?= $(CLOUD_RUN_JOB_NAME)
train_logs:
	@execution=$$(gcloud run jobs executions list --job $(JOB) --region $(GCP_JOB_REGION) --project $(GCP_PROJECT_ID) --limit 1 --format='value(metadata.name)'); \
	echo "== $$execution"; \
	gcloud logging read "resource.type=cloud_run_job AND labels.\"run.googleapis.com/execution_name\"=$$execution AND (textPayload:\"[sonara]\" OR textPayload:\"[epoch\" OR severity>=ERROR)" \
		--project $(GCP_PROJECT_ID) --freshness=30d --order=asc --limit=1000 \
		--format='value(timestamp.date("%Y-%m-%d %H:%M",tz=LOCAL),textPayload)'

# --- Everything at once ------------------------------------------------------

full_local:
	@$(MAKE) docker_build_local
	@$(MAKE) docker_run

full_cloud:
	@$(MAKE) docker_build_cloud
	@$(MAKE) docker_push
	@$(MAKE) docker_deploy

full_job:
	@$(MAKE) docker_build_job
	@$(MAKE) docker_push_job
	@$(MAKE) job_deploy
	@$(MAKE) job_run
