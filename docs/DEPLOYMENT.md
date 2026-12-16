# Deploying to Google Cloud Run

The app (web UI + REST API) runs as one Docker container on
[Cloud Run](https://cloud.google.com/run). Cloud Run gives it a public HTTPS URL, starts
containers when requests arrive, and scales to zero when idle, so an unused demo costs nothing.

## Architecture

```
Browser / API client ──HTTPS──▶ Cloud Run service "food101"
                                 └─ container: uvicorn → FastAPI (/predict, /health, /docs)
                                                        └─ Gradio web UI (/)
                                                        └─ Keras model (loaded once at startup)
```

| Setting | Value | Why |
|---|---|---|
| CPU / memory | 2 vCPU / 4 GiB | With ConvNeXt, the app uses about 1 GB. 2 GiB ran out of memory in testing, so this leaves headroom. |
| Min / max instances | 0 / 1 | Scales to zero when idle. One instance is enough for a demo, keeps costs bounded, and avoids failed page files while a second one starts. |
| Concurrency | 80 | Requests one container handles at once. |
| Startup CPU boost | on | Extra CPU while TensorFlow and the model load (cold start). |
| Image | `python:3.12-slim` + `tensorflow-cpu` | No GPU libraries, runs as a non-root user. |

## One-time setup

1. **Google Cloud account.** Go to [console.cloud.google.com](https://console.cloud.google.com),
   sign in and accept the terms. Google asks for a card even for the free tier. New accounts also
   get free trial credits.
2. **Create a project** (top bar, then *New project*), for example `food101-demo`. Note its
   **project ID**.
3. **Set a budget alert.** Go to *Billing*, then *Budgets & alerts*, then *Create budget*, for
   example $5 with email alerts at 50%, 90% and 100%. This demo should stay inside Cloud Run's
   free monthly allowance, and the alert makes sure you'd hear about any charges early.
4. **Install the CLI and sign in** on your Mac:

   ```bash
   brew install --cask gcloud-cli
   gcloud auth login
   ```

## Deploy

```bash
# 1. Put the exported champion model in models/serving/
#    (from Kaggle's Output tab: serving/<config>/, or run food101.export locally)
# 2. Deploy
PROJECT_ID=<your-project-id> make deploy
```

The script enables the needed Google Cloud APIs. Then Cloud Build builds the image in the cloud
and Cloud Run deploys it. At the end it prints the public URL and the result of `/health`.
Redeploying after a change is the same command.

## Optional: AI second opinion

Lets visitors ask an outside AI (Google's Gemini) about dishes the model doesn't know. It works with
a free API key.

Rules of the [free tier](https://aistudio.google.com/docs/terms): Google may review the photos and
use them to improve its products, users must be 18 or older, and people in the EEA, UK and
Switzerland may only be served by a paid key. The app shows these next to the button.

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey). Use a project **without
   billing** to stay on the free tier, so don't pick the project that runs this app. AI Studio shows
   that project's request limits.
2. Store the key in Secret Manager, in the project that runs the app. Copy the key, run this line
   by itself, paste, and press Enter. Nothing appears while you paste. The key never goes into this
   repo, the Docker image or your shell history.

   ```bash
   gcloud services enable secretmanager.googleapis.com --project <your-project-id>
   ```

   ```bash
   read -rs KEY && printf %s "$KEY" | gcloud secrets create gemini-api-key --data-file=- --project <your-project-id>; unset KEY
   ```

3. Let the app read that one secret:

   ```bash
   PROJECT_ID=<your-project-id>
   NUMBER=$(gcloud projects describe $PROJECT_ID --format 'value(projectNumber)')
   gcloud secrets add-iam-policy-binding gemini-api-key --project $PROJECT_ID \
     --member "serviceAccount:$NUMBER-compute@developer.gserviceaccount.com" \
     --role roles/secretmanager.secretAccessor
   ```

4. Deploy again. The script finds the secret and prints `AI second opinion: on`.

The app stops at 50 requests per day (`SECOND_OPINION_DAILY`). That count is kept in memory and starts
over when the container restarts. To turn the feature off, delete the secret and deploy again.

## Try it

```bash
URL=https://food101-xxxxx-uc.a.run.app
curl $URL/health
curl -F "file=@my_lunch.jpg" $URL/predict
```

Or open the URL in a browser for the web app, and `$URL/docs` for the interactive API docs.

## Local test of the same container

```bash
make docker-build
make docker-run    # http://localhost:8080
```

## Cleaning up

```bash
gcloud run services delete food101 --region us-central1
```

## Automatic deployment (GitHub Actions)

Every merge to `main` deploys itself. The `deploy` job in `.github/workflows/ci.yml` runs only after lint,
both test jobs and the Docker smoke test pass, then:

1. Signs in to Google Cloud with **Workload Identity Federation**: GitHub proves which repository and
   branch it is running for, and Google trusts only `RamChopra1/food101-classifier` on `main`. No key is
   stored in GitHub.
2. Downloads the champion model from the versioned bucket `gs://food101-demo-models/serving/` (model
   files are too big for git).
3. Runs `scripts/deploy_cloud_run.sh`, which records the commit in the app.
4. Tests the live app: `/health` must report 101 classes and the new commit, and `/predict` must answer.

The `github-deployer` service account can only deploy Cloud Run from source, read the model bucket and
check that the Gemini secret exists. It cannot read the secret's value.

One-time setup (already done for `food101-demo`):

```bash
gcloud iam service-accounts create github-deployer
for r in run.sourceDeveloper serviceusage.serviceUsageConsumer secretmanager.viewer run.viewer; do
  gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member serviceAccount:github-deployer@$PROJECT_ID.iam.gserviceaccount.com --role roles/$r
done
gcloud iam service-accounts add-iam-policy-binding $PROJECT_NUMBER-compute@developer.gserviceaccount.com \
  --member serviceAccount:github-deployer@$PROJECT_ID.iam.gserviceaccount.com --role roles/iam.serviceAccountUser
gcloud iam workload-identity-pools create github --location global
gcloud iam workload-identity-pools providers create-oidc food101-repo --location global \
  --workload-identity-pool github --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition "assertion.repository=='RamChopra1/food101-classifier' && assertion.ref=='refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding github-deployer@$PROJECT_ID.iam.gserviceaccount.com \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/RamChopra1/food101-classifier"
```

To ship a newly trained model, export it and upload it to the bucket, then re-run the workflow:

```bash
gcloud storage cp models/serving/{model.keras,class_names.json,model_fp16.tflite,champion.json} gs://food101-demo-models/serving/
gh workflow run CI --ref main
```
