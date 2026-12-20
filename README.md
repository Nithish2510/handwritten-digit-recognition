# Handwritten Digit Recognition

A compact AI/ML project that trains a classifier to recognize handwritten digits from 8×8 grayscale images. It uses scikit-learn's built-in digits dataset, so no data download is required.

## What it does

- Loads 1,797 labeled digit images included with scikit-learn.
- Splits the images into stratified training and test sets.
- Trains an RBF support vector machine classifier.
- Reports accuracy, macro precision, macro recall, macro F1, and a confusion matrix.
- Saves the trained model and metrics under `artifacts/`.
- Predicts a digit from an 8×8 JSON pixel matrix or a flat array of 64 values.

## Requirements

- Python 3.10 or newer
- pip

## Setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the packages:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python -m digit_recognizer train
```

This creates `artifacts/digit_model.joblib` and `artifacts/metrics.json`.

## Predict

Train the model first, then run the included example:

```bash
python -m digit_recognizer predict --input-file examples/digit_zero.json
```

Or pass pixels directly as JSON:

```bash
python -m digit_recognizer predict --input "[[0,0,5,13,9,1,0,0],[0,0,13,15,10,15,5,0],[0,3,15,2,0,11,8,0],[0,4,12,0,0,8,8,0],[0,5,8,0,0,9,8,0],[0,4,11,0,1,12,7,0],[0,2,14,5,10,12,0,0],[0,0,6,13,10,0,0,0]]"
```

Each pixel must be between 0 and 16, matching the dataset's grayscale scale. The prediction includes the digit and the model's confidence estimate.

## Project layout

```text
digit_recognizer/    Dataset loading, training, inference, and CLI
examples/            Sample 8×8 digit image
artifacts/           Created model and metrics (ignored by git)
```

## Limitations

The model is trained on small, centered 8×8 images from scikit-learn's demo dataset. It is intended for learning and will not reliably read arbitrary photos or full-size handwriting. For image uploads, a real application would need preprocessing to crop, center, resize, and scale the image consistently.
