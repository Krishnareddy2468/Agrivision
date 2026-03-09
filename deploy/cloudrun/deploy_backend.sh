#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID=${PROJECT_ID:-}
REGION=${REGION:-us-central1}
SERVICE_NAME=${SERVICE_NAME:-agrivision-backend}
REPO_NAME=${REPO_NAME:-agrivision}
IMAGE_NAME=${IMAGE_NAME:-backend}
MODEL_GCS_BUCKET=${MODEL_GCS_BUCKET:-}
GEMINI_API_KEY=${GEMINI_API_KEY:-}
OPENWEATHER_API_KEY=${OPENWEATHER_API_KEY:-}

if [[ -z "$PROJECT_ID" ]]; then
  echo "PROJECT_ID is required"
  exit 1
fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:latest"

echo "Building backend image: ${IMAGE_URI}"
gcloud builds submit backend --tag "${IMAGE_URI}" --project "${PROJECT_ID}"

ENV_VARS="API_PREFIX=/api"
if [[ -n "$MODEL_GCS_BUCKET" ]]; then
  ENV_VARS+",MODEL_GCS_BUCKET=${MODEL_GCS_BUCKET}"
fi
if [[ -n "$GEMINI_API_KEY" ]]; then
  ENV_VARS+",GEMINI_API_KEY=${GEMINI_API_KEY}"
fi
if [[ -n "$OPENWEATHER_API_KEY" ]]; then
  ENV_VARS+",OPENWEATHER_API_KEY=${OPENWEATHER_API_KEY}"
fi

echo "Deploying backend service: ${SERVICE_NAME}"
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars "${ENV_VARS}" \
  --project "${PROJECT_ID}"

echo "Backend deployed."
