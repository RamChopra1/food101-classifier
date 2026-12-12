# Model card: Food-101 classifier (champion, version 1)

| | |
|---|---|
| Task | Recognize which of 101 dishes is in a photo |
| Architecture | ConvNeXt-Tiny pretrained on ImageNet, fine-tuned on Food-101 (27.9M parameters) |
| Input | RGB photo, resized to 224 x 224 |
| Output | A probability for each of the 101 classes |
| Training | 5 epochs with the backbone frozen, then 8 epochs with the top 30% unfrozen ([config](configs/convnexttiny.yaml)) |
| Data | Food-101: 68,175 training, 7,575 validation and 25,250 test photos |

## Results on the test set

| Metric | Value |
|---|---|
| Accuracy | 83.1% |
| Top-5 accuracy | 96.2% |
| Macro precision / recall / F1 | 0.833 / 0.831 / 0.831 |
| Expected calibration error | 0.140 |

- **Easiest classes (F1):** edamame 0.99, macarons 0.97, oysters 0.95, spaghetti carbonara 0.94.
- **Hardest classes (F1):** steak 0.58, bread pudding 0.61, pork chop 0.61, apple pie 0.63.
- [Full confusion matrix](results/figures/convnexttiny_confusion_matrix.png)

## How far to trust the confidence

The model is **underconfident**: it is right more often than its confidence suggests. Predictions
made with about 50% confidence are correct about 73% of the time. A likely cause is label smoothing,
which teaches the model not to be fully certain. The app marks answers below 30% as "not sure".

![Calibration chart](results/figures/convnexttiny_calibration.png)

## Intended use and limits

- Made for learning and demonstration. **Don't use it for allergy, medical or diet decisions.**
- It only knows 101 dishes and always picks one of them, even for a photo of something else.
- It gives one label per photo, so a plate with several dishes gets a single answer.
- The photos came from a food-sharing website, so some cuisines and presentation styles are
  better represented than others. Accuracy was not measured by region or cuisine.
- Training labels contain some mistakes by design of the dataset. The test labels were reviewed by hand.
