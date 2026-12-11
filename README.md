# Food-101 Image Classifier

An end-to-end deep learning system that recognizes 101 kinds of food from a photo.
Built with TensorFlow/Keras, tracked with MLflow, and served through a REST API and web app
in a Docker container on Google Cloud Run.

> **Status:** in progress. Final project for Intro to Neural Networks (demo on 18 Dec 2026).

## Highlights

- **Baseline vs. transfer learning:** a CNN built from scratch compared with fine-tuned pretrained models
  (EfficientNetV2, MobileNetV3, ConvNeXt) on accuracy, model size and speed.
- **Experiment tracking:** every training run is logged to MLflow, and the best model is promoted
  through the MLflow Model Registry.
- **Explainability:** Grad-CAM heatmaps show which part of the photo the model used to decide.
- **Optimized serving:** TensorFlow Lite conversion and quantization for a smaller, faster model.
- **Production-style deployment:** FastAPI + web UI, packaged with Docker, deployed to Google Cloud Run.
- **Testing and CI:** pytest and ruff run on every push with GitHub Actions.

## Pipeline

```
Kaggle dataset → tf.data pipeline + augmentation → training on GPU (Kaggle)
→ MLflow tracking + registry → evaluation + Grad-CAM → export (SavedModel / TFLite)
→ FastAPI + web UI in Docker → Google Cloud Run
```

## Dataset

[Food-101](https://www.kaggle.com/datasets/dansbecker/food-101): 101 food categories with 1,000 images each
(750 training, 250 test), about 5 GB. The test images were manually reviewed. The training images were
intentionally left uncleaned, so some contain label noise.

## Project layout

```
project1/
├── data/              # dataset (not committed)
├── notebooks/         # exploration, training and evaluation notebooks
├── src/               # reusable Python code: data, models, training, prediction
├── models/            # saved models (not committed)
├── results/figures/   # charts used in this README
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/RamChopra1/food101-classifier.git
cd food101-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Results

_Coming soon: model comparison table, training curves, confusion matrix and Grad-CAM examples._

## Live demo

_Coming soon._

## Tech stack

TensorFlow · Keras · MLflow · FastAPI · Docker · Google Cloud Run · GitHub Actions · pytest · Kaggle Notebooks
