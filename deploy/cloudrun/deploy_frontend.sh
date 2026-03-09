#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID=${PROJECT_ID:-}
REGION=${REGION:-us-central1}
SERVICE_NAME=${SERVICE_NAME:-agrivision-frontend}
REPO_NAME=${REPO_NAME:-agrivision}
IMAGE_NAME=${IMAGE_NAME:-frontend}
BACKEND_API_URL=${BACKEND_API_URL:-}

if [[ -z "$PROJECT_ID" ]]; then
  echo "PROJECT_ID is required"
  exit 1
fi

if [[ -z "$BACKEND_API_URL" ]]; then
  echo "BACKEND_API_URL is required (example: https://agrivision-backend-xxxxx.a.run.app/api)"
  exit 1
fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:latest"

echo "Building frontend image: ${IMAGE_URI}"
gcloud builds submit . \
  --config deploy/cloudrun/cloudbuild.frontend.yaml \
  --substitutions _IMAGE="${IMAGE_URI}",_API_BASE_URL="${BACKEND_API_URL}" \
  --project "${PROJECT_ID}"

echo "Deploying frontend service: ${SERVICE_NAME}"
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --project "${PROJECT_ID}"

echo "Frontend deployed."
