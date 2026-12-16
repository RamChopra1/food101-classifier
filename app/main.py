"""Food-101 web app and REST API in one server.

Run locally:
    MODEL_DIR=models/serving uvicorn app.main:app --port 8080

Then open:
    http://localhost:8080/        web app (upload or snap a photo)
    http://localhost:8080/docs    interactive API docs

Settings (environment variables):
    MODEL_DIR        folder written by `python -m food101.export` (default: models/serving)
    MODEL_BACKEND    "keras" (default, supports Grad-CAM) or "tflite"
    TFLITE_VARIANT   "fp16" (default), "fp32" or "int8"
    PRELOAD_MODEL    "1" to load the model at startup instead of on the first request
    GEMINI_API_KEY   turns on the optional "second opinion" (see food101/second_opinion.py)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated

import gradio as gr
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from food101 import __version__, monitor
from food101.dishes import DISHES
from food101.predict import Predictor, load_rgb
from food101.second_opinion import Opinion, SecondOpinion, SecondOpinionError, is_enabled

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Load the model once, on first use, and reuse it for every request."""
    return Predictor(
        os.environ.get("MODEL_DIR", "models/serving"),
        backend=os.environ.get("MODEL_BACKEND", "keras"),
        tflite_variant=os.environ.get("TFLITE_VARIANT", "fp16"),
    )


@lru_cache(maxsize=1)
def get_second_opinion() -> SecondOpinion:
    """One shared instance, so the web app and the API share the daily limit."""
    return SecondOpinion()


# ---------------------------------------------------------------- REST API

app = FastAPI(
    title="Food-101 Classifier API",
    description="Recognize 101 kinds of food from a photo. Upload an image to `/predict`.",
    version=__version__,
)


class PredictionOut(BaseModel):
    label: str
    name: str
    probability: float


class PredictResponse(BaseModel):
    predictions: list[PredictionOut]
    uncertain: bool
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    backend: str
    num_classes: int
    image_size: int
    version: str
    commit: str = ""


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Is the server up and the model loaded?"""
    p = get_predictor()
    return HealthResponse(
        status="ok",
        backend=p.backend,
        num_classes=len(p.class_names),
        image_size=p.image_size,
        version=__version__,
        commit=os.environ.get("APP_COMMIT", ""),
    )


@app.post("/predict", response_model=PredictResponse, tags=["model"])
def predict(file: Annotated[UploadFile, File(description="A JPEG or PNG photo")]):
    """Top-5 dishes for an uploaded photo.

    `uncertain` is true when the top probability is low, which often means the
    photo is not one of the 101 foods the model knows.
    """
    # A plain `def` runs in a worker thread, so a prediction doesn't block other requests.
    content = file.file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 10 MB)")
    try:
        result = get_predictor().predict(content)
    except Exception as exc:  # PIL raises several error types for bad files
        raise HTTPException(400, f"Could not read the image: {exc}") from exc
    monitor.record("api", result)
    return PredictResponse(
        predictions=[
            PredictionOut(label=p.label, name=p.display_name, probability=p.probability)
            for p in result["predictions"]
        ],
        uncertain=result["uncertain"],
        latency_ms=result["latency_ms"],
    )


@app.get("/monitoring/summary", tags=["system"])
def monitoring_summary() -> dict:
    """Recent traffic: number of predictions, confidence, unsure answers and speed,
    next to the same numbers on the test set. No photos are stored."""
    return monitor.summarize(monitor.history())


@app.post("/second-opinion", response_model=Opinion, tags=["outside AI"])
def second_opinion(file: Annotated[UploadFile, File(description="A JPEG or PNG photo")]):
    """Any dish, named by an outside AI (Google's Gemini), not by this project's model.

    The photo is sent to Google, which may review it and use it to improve its products.
    Limited to a number of requests per day.
    """
    if not is_enabled():
        raise HTTPException(503, "The second opinion is not set up on this server")
    content = file.file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 10 MB)")
    try:
        image = load_rgb(content)
    except Exception as exc:
        raise HTTPException(400, f"Could not read the image: {exc}") from exc
    try:
        return get_second_opinion().ask(image)
    except SecondOpinionError as exc:
        raise HTTPException(503, str(exc)) from exc


# ---------------------------------------------------------------- Web UI


NO_PHOTO = (
    "**No photo yet.** Upload one, or open the camera, allow access and press the "
    "**📷 button** on the video to take the picture."
)


FOOD_LIST = " · ".join(DISHES)


def classify(image):
    if image is None:
        return None, None, NO_PHOTO
    p = get_predictor()
    result = p.predict(image)
    monitor.record("web", result)
    label = {pred.display_name: pred.probability for pred in result["predictions"]}
    heatmap = None
    if p.keras_model is not None:
        heatmap, _ = p.explain(image)
    note = f"Answered in {result['latency_ms']:.0f} ms."
    if result["uncertain"]:
        note = (
            "**Not sure about this one.** The model's confidence is low, so this may not be "
            "one of the 101 foods it knows. " + note
        )
    return label, heatmap, note


def refresh_monitoring():
    try:
        df = monitor.history()
    except Exception as exc:  # e.g. logs can't be read
        return f"**Couldn't load the monitoring data:** {type(exc).__name__}", None
    return monitor.report_markdown(monitor.summarize(df)), monitor.plot(df)


def ask_outside_ai(image):
    if image is None:
        return NO_PHOTO
    try:
        opinion = get_second_opinion().ask(image)
    except SecondOpinionError as exc:
        return f"**Second opinion:** {exc}"
    if not opinion.is_food:
        return "**Outside AI (Gemini):** I don't see any food in this photo."
    return (
        f"**Outside AI (Gemini): {opinion.dish}** ({opinion.confidence} confidence)\n\n"
        f"{opinion.reason}"
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Food-101 Classifier") as demo:
        gr.Markdown(
            "# 🍜 What's on the plate?\n"
            "Upload a food photo (or use your camera). The model picks among **101 dishes** "
            "and shows where it looked with a Grad-CAM heatmap.\n\n"
            "**Using the camera:** click the camera icon under the photo box, then "
            "*Click to Access Webcam*, and allow access if your browser asks. Press the 📷 button "
            "on the video to take the picture. The answer appears by itself.\n\n"
            "**Tip:** fill the frame with one dish. A roughly square photo works best."
        )
        with gr.Tabs():
            with gr.Tab("Classify"):
                with gr.Row():
                    with gr.Column():
                        image = gr.Image(
                            type="numpy",
                            label="Your photo",
                            sources=["upload", "webcam"],
                            # Phones: prefer the back camera. No mirroring, so text
                            # and plates look right.
                            webcam_options=gr.WebcamOptions(
                                mirror=False,
                                constraints={"video": {"facingMode": {"ideal": "environment"}}},
                            ),
                        )
                        button = gr.Button("Classify", variant="primary")
                    with gr.Column():
                        label = gr.Label(num_top_classes=5, label="Top 5 guesses")
                        heatmap = gr.Image(
                            label="Where the model looked (Grad-CAM)", interactive=False
                        )
                        note = gr.Markdown()
                button.click(classify, inputs=image, outputs=[label, heatmap, note])
                image.upload(classify, inputs=image, outputs=[label, heatmap, note])
                if is_enabled():
                    with gr.Group():
                        gr.Markdown(
                            "### Not one of the 101 dishes?\n"
                            "An outside AI (Google's Gemini) can name almost any food. "
                            "Its answer is separate from this project's own model.\n\n"
                            "Pressing the button sends your photo to Google, whose staff "
                            "may review it and use it to improve their products. Send food "
                            "only, no people or private details. For visitors 18 or older, "
                            "outside the EEA, UK and Switzerland.",
                            padding=True,
                        )
                        ask = gr.Button("Ask AI for a second opinion")
                        opinion = gr.Markdown(padding=True)
                    ask.click(
                        ask_outside_ai, inputs=image, outputs=opinion, api_visibility="private"
                    )
                    # A new photo makes the old opinion out of date.
                    image.change(lambda: "", outputs=opinion, api_visibility="private")
                with gr.Accordion("Which 101 dishes does it know?", open=False):
                    gr.Markdown(
                        "The model always picks one of these, so a dish that isn't listed "
                        "(penne, for example) gets the closest match.\n\n" + FOOD_LIST
                    )
            with gr.Tab("Monitoring") as monitoring_tab:
                gr.Markdown(
                    "How the live model is doing. Every prediction's top answer, confidence and "
                    "response time is recorded, but never the photo. Updated every minute."
                )
                summary = gr.Markdown()
                charts = gr.Plot(show_label=False)
                refresh = gr.Button("Refresh", size="sm")
            for trigger in (monitoring_tab.select, refresh.click):
                trigger(refresh_monitoring, outputs=[summary, charts], api_visibility="private")
        gr.Markdown(
            "Model: transfer learning on Food-101 · [API docs](/docs) · "
            "[Source code](https://github.com/RamChopra1/food101-classifier)"
        )
    return demo


if os.environ.get("PRELOAD_MODEL") == "1":
    # Load the model while the container starts, so the first visitor doesn't wait.
    get_predictor()

# The API routes above are registered first, so they take priority over the UI at "/".
app = gr.mount_gradio_app(app, build_ui(), path="/", footer_links=["api"])
