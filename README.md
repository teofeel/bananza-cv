# 🍌 Banana Counter: Object Value Estimation with Classical Computer Vision

Estimates the total value of collectible bananas in 1280×720 video game screenshots, using image segmentation, shape analysis and rule-based classification.

Built for a Soft Computing course at the Faculty of Technical Sciences (FTN).

## The Problem

Each screenshot contains a mix of collectibles, and the task is to predict their combined value:

| Object | Value |
|---|---|
| Single banana | 1 |
| Banana bunch | 5 |
| Banana coin | 10 |

Only objects in the game world count. HUD icons must be ignored, and every image has to go through the same processing steps. The metric is **Mean Absolute Error (MAE)** between predicted and true total value.

## Results

| Pipeline | Segmentation | MAE |
|---|---|---|
| `main.py` | HSV color thresholding | **1.64** |
| `advance.py` | K-means clustering in CIELAB | 1.82 |

The assignment's target for full marks was MAE < 2.8. For comparison, always predicting the median value gives an MAE of 21.27.

> **Note:** these scores are measured on the 11 labeled images that were also used to tune the thresholds. There is no held-out test set, so they do not show how well the rules generalize to new screenshots.

## How It Works

```
image → color segmentation → HUD masking → morphology → connected components → shape & color features → classification → sum
```

### 1. Segmentation

- **HSV thresholding** (`main.py`): keeps pixels in a fixed yellow range.
- **K-means** (`advance.py`): converts the image to CIELAB, fits 18 clusters on a random sample of 30,000 pixels (K-means++ initialization, fixed seed), assigns every pixel to its nearest center and keeps the cluster closest to a reference banana yellow.

### 2. Cleanup

The HUD regions are masked out, then morphological opening removes noise and closing fills small gaps.

### 3. Feature extraction

Each connected component with an area of at least 40 px is described by:

- **Shape:** area, circularity, solidity, extent, aspect ratio
- **Color:** mean hue and brightness (plus saturation in `advance.py`)
- **Convexity defects** (`advance.py`): number and depth of the notches in the contour, which helps tell bunches apart from other blobs

### 4. Classification

Hand-tuned decision rules label each component as a coin, bunch, single banana or background. The values are summed to give the prediction for the image.

## Tech Stack

Python · OpenCV · NumPy · pandas · Matplotlib

## Getting Started

```bash
git clone https://github.com/teofeel/bananza-cv.git
cd bananza-cv
pip install opencv-python numpy pandas matplotlib
```

Run either pipeline. Each prints its MAE.

```bash
python main.py          # HSV thresholding
python advance.py .     # K-means segmentation
```

Tested with Python 3.11, OpenCV 4.12, NumPy 2.2 and pandas 2.3.

## Project Structure

```
├── main.py          # HSV thresholding pipeline
├── advance.py       # K-means segmentation pipeline
└── data/
    ├── images/      # game screenshots
    └── count.csv    # ground-truth value per image
```

## Possible Improvements

- Evaluate on a separate set of screenshots
- Replace the hand-tuned rules with a trained classifier (e.g. SVM or Random Forest) on the same features
- Compare against a CNN-based object detector
