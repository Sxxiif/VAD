# VAD_SYSTEM v3.0 — Voice Activity Detector

A machine learning desktop application for detecting human voice activity in `.wav` audio files. Built with a Random Forest classifier using 69 optimised acoustic features.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue) ![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red) ![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)

---

## Features

- **Train** a model on your own noise vs human voice dataset
- **Classify** unlabeled `.wav` files into human / uncertain / noise
- **Dashboard** with confusion matrix, confidence distribution chart, and per-file results
- **Parallel processing** — uses all available CPU cores
- **Feature cache** — only new files are reprocessed on retrain
- **Data augmentation** — noise injection and time stretch for better accuracy
- **Export** results as CSV or uncertain file list

---

## Requirements

- Windows 10 / 11
- Python 3.11 or 3.12 (do NOT use 3.13+)
- pip (comes with Python)

---

## Installation

**1. Clone the repository**

```
git clone https://github.com/Sxxiif/VAD.git
cd VAD
```

**2. Create a virtual environment (recommended)**

```
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```
pip install -r requirements.txt
```

---

## Usage

**Run the app**

```
python app.py
```

**Or train from the command line**

```
python train.py --noise dataset/noise --human dataset/human
```

---

## Dataset Structure

Create two folders with `.wav` files:

```
dataset/
  ├── noise/    ← background noise, static, empty carriers
  └── human/    ← recordings with human voice
```

Recommended: 100+ files per class for good accuracy.

---

## How It Works

1. **Train** — point the app at your noise and human folders, click Train
2. **Classify** — select a folder of unlabeled `.wav` files, click Run Classifier
3. **Review** — results are sorted into:
   - `sorted_output/human/` — confirmed voice (confidence ≥ threshold)
   - `sorted_output/uncertain/` — below threshold, review manually
   - noise files are discarded and not copied

---

## Keyboard Shortcuts

| Key | Action         |
| --- | -------------- |
| F5  | Start Training |
| F6  | Run Classifier |
| F1  | Open Dashboard |
| ESC | Clear Log      |

---

## Files

| File               | Description                           |
| ------------------ | ------------------------------------- |
| `app.py`           | Main GUI application                  |
| `features.py`      | 69-feature acoustic extraction engine |
| `cache.py`         | MD5-keyed feature cache               |
| `train.py`         | CLI training script                   |
| `requirements.txt` | Python dependencies                   |

---

## Technical Specs

- **Algorithm** — Random Forest · 300 trees · balanced class weights
- **Features** — 69 optimised acoustic features (MFCC, spectral, chroma, mel bands, voice band ratio, carrier concentration)
- **Processing** — Parallel via `ProcessPoolExecutor`
- **Cache** — Two-level (original + augmented features)
- **Confidence threshold** — 50–99% adjustable (default 85%)
- **Audio format** — `.wav` (any sample rate, mono/stereo)

---

## License

© 2026 Sxxiif · All Rights Reserved
