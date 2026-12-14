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

Lets visitors ask an outside AI (Claude) about dishes the model doesn't know. Each request costs a
small amount, so set it up with a spending cap.

1. In the [Claude Console](https://platform.claude.com), add a small amount of prepaid credit with
   auto-reload off, and create an API key. The credit is the real spending cap. The app's own limit
   (50 requests per day) is counted in memory and starts over when the container restarts.
2. Store the key in Google Cloud's Secret Manager. Paste it when the terminal waits for input, then
   press Enter. It never goes into this repo, the Docker image or your shell history.

   ```bash
   PROJECT_ID=<your-project-id>
   gcloud services enable secretmanager.googleapis.com --project $PROJECT_ID
   read -rs KEY && printf %s "$KEY" | gcloud secrets create anthropic-api-key --data-file=- --project $PROJECT_ID; unset KEY
   ```

3. Let the app read that one secret:

   ```bash
   NUMBER=$(gcloud projects describe $PROJECT_ID --format 'value(projectNumber)')
   gcloud secrets add-iam-policy-binding anthropic-api-key --project $PROJECT_ID \
     --member "serviceAccount:$NUMBER-compute@developer.gserviceaccount.com" \
     --role roles/secretmanager.secretAccessor
   ```

4. Deploy again. The script finds the secret and prints `AI second opinion: on`.

To turn it off, delete the secret and deploy again.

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
