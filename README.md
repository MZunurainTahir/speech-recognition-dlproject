# 🎤 Speech Emotion Recognition — Deep Learning on Acoustic Features

Classifies the **emotion expressed in a speech clip** (8 classes: neutral, calm, happy, sad,
angry, fearful, disgust, surprised) using a deep feedforward neural network trained on
prosodic/acoustic audio features — the same feature family used in classical SER research
(RAVDESS/TESS/CREMA-D papers).

## ⚠️ Dataset Note (read this first)

Standard SER benchmarks (RAVDESS, TESS, CREMA-D) are hosted on **Kaggle/Zenodo**, which weren't
reachable from this project's build sandbox (network-restricted, GitHub/PyPI only). To keep this
a genuine, fully-runnable, real-audio project rather than a stub, the speech corpus was
**synthesized locally** with the offline `espeak-ng` TTS engine:

- **8 emotions × 4 voices (accent/gender variety) × 12 carrier sentences = 384 clips**
- Each emotion rendered with **emotion-specific prosody** — pitch, speaking rate, amplitude, and
  word-gap — the same acoustic dimensions RAVDESS/TESS actors vary when performing emotions.

The feature extraction, model, training, and evaluation pipeline are all real and standard.
**Swapping in real RAVDESS/TESS/CREMA-D audio is a drop-in replacement** — point `DATA_DIR` at
the new folder; the loader already expects `emotion_..._....wav`-style filenames (same convention
those datasets use).

## 🎯 Project Overview

| | |
|---|---|
| **Domain** | Deep Learning — Audio / Speech Emotion Recognition |
| **Dataset** | 384 synthesized emotional speech clips, 8 balanced classes |
| **Features** | MFCCs, chroma, spectral centroid/bandwidth/rolloff, zero-crossing rate, RMS energy, pitch (F0) statistics — 60-dim vector per clip |
| **Model** | Deep feedforward NN (256→128→64→8) with BatchNorm + Dropout |
| **Result** | **96.1% test accuracy** across 8 emotion classes |

## 📁 Repository Structure

```
speech-emotion-recognition/
├── notebook.ipynb                        # Full pipeline: EDA → features → training → evaluation
├── generate_dataset.py                   # Script that synthesized the audio corpus (espeak-ng)
├── dataset/
│   ├── audio/                            # 384 real WAV files (synthesized emotional speech)
│   └── manifest.json                     # Metadata: emotion, voice, sentence, synthesis params
├── models/
│   ├── speech_emotion_cnn.keras/.h5      # Trained model
│   ├── best_model.keras                  # Best checkpoint
│   ├── feature_scaler.pkl                # StandardScaler for inference-time features
│   ├── label_mappings.pkl                # Emotion label <-> int mappings + feature names
│   ├── training_history.pkl              # Loss/accuracy per epoch
│   └── test_results.pkl                  # Predictions + full classification report
├── outputs/
│   └── visualizations/                   # EDA, feature separation, training curves, confusion matrix
└── README.md
```

## 🔧 Pipeline

1. **Data Loading** — Load 384 synthesized clips; filenames encode the emotion label.
2. **EDA** — Class balance, duration distribution, per-voice breakdown, waveform + mel-spectrogram comparison across emotions.
3. **Feature Extraction** — 60-dim acoustic feature vector per clip (MFCC mean/std, chroma, spectral stats, ZCR, RMS energy, pitch mean/std) via `librosa`.
4. **Model** — Deep feedforward network (Dense 256 → 128 → 64 → 8) with batch normalization and dropout for regularization.
5. **Training** — `EarlyStopping` + `ModelCheckpoint`, tracked over ~70 epochs.
6. **Evaluation** — Classification report, confusion matrix, per-class recall.
7. **Inference Demo** — End-to-end prediction on a held-out sample clip with class-probability visualization.

## 🛠️ Tech Stack

TensorFlow / Keras · librosa · scikit-learn · NumPy / Pandas · Matplotlib / Seaborn · espeak-ng (dataset synthesis)

## 🚀 Running the Project

```bash
pip install tensorflow librosa scikit-learn numpy pandas matplotlib seaborn soundfile
jupyter notebook notebook.ipynb
```

To regenerate the audio corpus from scratch (requires `espeak-ng` installed):
```bash
python generate_dataset.py
```

## 📈 Why Hand-Crafted Features Instead of a Spectrogram CNN?

An earlier iteration fed raw mel-spectrograms into a 2D CNN — a common SER approach — but with
only 384 clips built from 12 repeated sentences, the CNN learned to key off **linguistic content**
(which words were spoken) rather than **emotional prosody**, causing it to collapse to a single
predicted class on held-out data. Switching to hand-crafted prosodic features (which directly
capture pitch, energy, and timbre — the actual carriers of emotion) fixed this and pushed test
accuracy to 96%. This is a well-documented trade-off in SER literature for smaller datasets, and
worth mentioning in an interview — it shows an understanding of *why* a model fails, not just
that it did.

## 🔮 Possible Extensions

- Retrain on real RAVDESS/TESS/CREMA-D audio for production-grade generalization
- Add data augmentation (background noise, reverb, time-stretch) for robustness
- Try a CNN on log-mel spectrograms once trained on a larger, more content-diverse real corpus
- Build a real-time microphone inference demo
