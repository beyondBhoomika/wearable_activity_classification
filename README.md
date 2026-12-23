# Wearable Activity Recognition

A machine learning project for **12-class human activity recognition** using 5-second, 23-channel wearable sensor windows (250 timesteps sampled at 50 Hz; 5,750 raw features per window). Built as part of **CSL2010 — Introduction to Machine Learning (Project 1)**.

## Highlights
- **Robust Data Cleaning:** String-first CSV loading to safely parse decimal commas, invalid tokens (`?`, `unknown`, `null`, `n/a`, `-`, blanks), and `9999` sentinel values, followed by per-window linear interpolation.
- **Leakage-Free Validation:** Uses 5-fold `StratifiedGroupKFold` (`SEED = 42`) grouped by exact duplicate signal rows so identical windows never leak across train and validation folds. All imputers and scalers are fitted strictly inside each training fold.
- **Domain Feature Engineering:** Extracts time-domain statistics (location, spread, percentiles, RMS, differences, slope, zero-crossing rate) and real-FFT frequency features (dominant frequency, spectral centroid, spectral entropy, and band-power ratios across `0–3`, `3–8`, `8–15`, and `15–25` Hz).
- **Model Comparison:** Evaluates classical ML models against a deep-learning baseline on identical folds and automatically selects the best model using **out-of-fold accuracy** (with **macro-F1** as a tie-breaker).

## Models Evaluated
| Family | Model | Key Details |
| --- | --- | --- |
| Classical ML | **RBF-SVM** | `C = 1, 3, 10` and `C = 3 (balanced)` with fold-fitted `StandardScaler` |
| Classical ML | **Extra Trees** | Balanced ensemble of randomized decision trees on unscaled engineered features |
| Deep Learning | **1D-CNN (TensorFlow/Keras)** | Compact `Conv1D` + `BatchNorm` + `MaxPooling1D` + `GlobalAveragePooling1D` architecture with robust scaling, class weights, early stopping, and 3-model ensembling if selected |

## Tech Stack
- **Python**, **NumPy**, **Pandas**, **Matplotlib**
- **Scikit-learn** (feature pipeline, `StratifiedGroupKFold`, SVM, Extra Trees, metrics)
- **TensorFlow / Keras** (1D-CNN)
- **Google Colab**
