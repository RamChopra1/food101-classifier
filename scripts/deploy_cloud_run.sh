#!/usr/bin/env bash
# Deploy the Food-101 app to Google Cloud Run.
#
# Usage:
#   PROJECT_ID=my-gcp-project ./scripts/deploy_cloud_run.sh
#
# Optional settings:
#   REGION   (default us-central1)   SERVICE (default food101)
#   SKIP_ENABLE=1   don't try to turn on Google Cloud services (they're already on)
#
# GitHub Actions runs this script after every merge to main (.github/workflows/ci.yml).
#
# Cloud Build builds the Docker image in Google Cloud (Intel/AMD, so the
# CPU-only TensorFlow wheel is used), stores it in Artifact Registry, and
# Cloud Run serves it at a public HTTPS URL. Instances scale to zero when
# nobody is using the app. One instance at most: when Cloud Run added a second
# one under load, page files were sent to it before it was ready and failed.
set -euo pipefail

: "${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project id}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-food101}"

cd "$(dirname "$0")/.."

for f in model.keras class_names.json model_fp16.tflite; do
  if [[ ! -f "models/serving/$f" ]]; then
    echo "Missing models/serving/$f. Export a trained model first:"
    echo "  python -m food101.export --model models/<run>/best.keras --out models/serving"
    exit 1
  fi
done

echo "Classes in this model: $(python3 -c 'import json;print(len(json.load(open("models/serving/class_names.json"))))')"

gcloud config set project "$PROJECT_ID" >/dev/null
if [[ "${SKIP_ENABLE:-0}" != 1 ]]; then
  gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
fi
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Deploying commit $COMMIT"

# Turn on the optional AI second opinion if its key is in Secret Manager.
# (docs/DEPLOYMENT.md explains how to add it. The key never goes in this repo.)
SECRET_FLAGS=()
if gcloud secrets describe gemini-api-key >/dev/null 2>&1; then
  SECRET_FLAGS=(--set-secrets "GEMINI_API_KEY=gemini-api-key:latest")
  echo "AI second opinion: on"
else
  echo "AI second opinion: off (no gemini-api-key secret)"
fi

gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --allow-unauthenticated \
  --memory 4Gi \
  --cpu 2 \
  --min-instances 0 \
  --max-instances 1 \
  --concurrency 80 \
  --timeout 60 \
  --cpu-boost \
  --set-env-vars "MODEL_BACKEND=keras,PRELOAD_MODEL=1,MONITOR_SOURCE=cloud-logging,APP_COMMIT=$COMMIT" \
  ${SECRET_FLAGS[@]+"${SECRET_FLAGS[@]}"}

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo
echo "Deployed: $URL"
echo "Health:   $(curl -s "$URL/health")"
