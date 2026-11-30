run-api:
	uvicorn src.sonara.api.fast:app --reload

docker_image_name:
	@echo $(GAR_IMAGE_NAME)

auth_docker:
	gcloud auth configure-docker ${GCP_REGION}-docker.pkg.dev

create_docker_repo:
	gcloud artifacts repositories create ${DOCKER_REPO_NAME} \
		--repository-format=docker \
		--location=${GCP_REGION} \
		--description="Repository for storing Docker images"

docker_build_local:
	docker build -t sonara-api:dev .

docker_run:
	docker run -p 8001:8080 --env-file .env \
		-v "$(HOME)/.config/gcloud:/tmp/gcloud:ro" \
		-e GOOGLE_APPLICATION_CREDENTIALS=/tmp/gcloud/application_default_credentials.json \
		sonara-api:dev

docker_build_cloud:
	docker build --platform linux/amd64 -t ${GAR_IMAGE_NAME}:prod .

docker_push:
	docker push ${GAR_IMAGE_NAME}:prod

docker_deploy:
	gcloud run deploy --image ${GAR_IMAGE_NAME}:prod --region ${GCP_REGION} \
		--set-env-vars MODEL_NAME=${MODEL_NAME}

job_deploy:
	gcloud beta run jobs deploy ${CLOUD_RUN_JOB_NAME} \
		--image ${GAR_IMAGE_NAME}:prod \
		--region ${GCP_JOB_REGION} \
		--project ${GCP_PROJECT_ID} \
		--command uv \
		--args run,--no-sync,python,-m,src.sonara.training.run \
		--cpu ${JOB_CPU} \
		--memory ${JOB_MEMORY} \
		--gpu ${JOB_GPU} \
		--gpu-type ${JOB_GPU_TYPE} \
		--no-gpu-zonal-redundancy \
		--task-timeout ${JOB_TIMEOUT} \
		--max-retries ${JOB_MAX_RETRIES} \
		--set-env-vars "GCP_PROJECT_ID=${GCP_PROJECT_ID},GCS_BUCKET_NAME=${GCS_BUCKET_NAME},GCS_DATA_PREFIX=${GCS_DATA_PREFIX},GCS_MODELS_PREFIX=${GCS_MODELS_PREFIX},GCS_SPLITS_BLOB_NAME=${GCS_SPLITS_BLOB_NAME},SPLITS_CSV_PATH=${SPLITS_CSV_PATH},RUN_NAME=${RUN_NAME},EPOCHS=${EPOCHS},BATCH_SIZE=${BATCH_SIZE},LR=${LR},SEED=${SEED},DATA_FRACTION=${DATA_FRACTION},SNIPPET_DURATION=${SNIPPET_DURATION},USE_AMP=${USE_AMP},PATIENCE=${PATIENCE},SONARA_CLEANUP_CACHE=${SONARA_CLEANUP_CACHE},SONARA_MAX_CACHE_GB=${SONARA_MAX_CACHE_GB},SONARA_CHUNK_SNIPPETS=${SONARA_CHUNK_SNIPPETS}"

job_run:
	gcloud run jobs execute ${CLOUD_RUN_JOB_NAME} \
		--region ${GCP_JOB_REGION} \
		--project ${GCP_PROJECT_ID} \
		--wait

job_executions:
	gcloud run jobs executions list \
		--job ${CLOUD_RUN_JOB_NAME} \
		--region ${GCP_JOB_REGION} \
		--project ${GCP_PROJECT_ID}

full_local:
	@$(MAKE) docker_build_local
	@$(MAKE) docker_run

full_cloud:
	@$(MAKE) docker_build_cloud
	@$(MAKE) docker_push
	@$(MAKE) docker_deploy

full_job:
	@$(MAKE) docker_build_cloud
	@$(MAKE) docker_push
	@$(MAKE) job_deploy
	@$(MAKE) job_run
