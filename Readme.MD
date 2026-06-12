# Tweet Sentiment & Topic Recommendation System

**Paper:** *System and method for identifying the sentiment and topic of a user tweet with a deep learning technique*  
**Authors:** Dr Chinta Someswara Rao, Dr Balaka Ramesh Naidu, Dr Katari Butchi Raju, Satti R G Reddy  
**Journal:** Annals of Data Science (Manuscript AODS-D-24-00066R2)

---

## Overview

This project implements the full pipeline described in the paper — sentiment classification of tweets using **LSTM**, **Logistic Regression**, and **SVM**, followed by a **topic-aware tweet recommendation system** based on cosine similarity clustering.

The system:
1. Aggregates multi-domain datasets (movies, mobiles, food reviews)
2. Applies an 8-step NLP preprocessing pipeline
3. Trains and evaluates three models with 80/20 split + 5-fold cross-validation
4. Generates all performance plots (confusion matrices, accuracy, precision, recall)
5. Recommends tweets based on combined sentiment + topic similarity

---

## Project Structure

```
tweet_sentiment_system.py   ← entire implementation in one file
README.md                   ← this file
output_plots/               ← auto-created when you run the script
    fig4_confusion_matrix_LSTM.png
    fig5_confusion_matrix_Logistic_Regression.png
    fig6_confusion_matrix_SVM.png
    fig7_accuracy_comparison.png
    fig8a_precision_comparison.png
    fig8b_recall_comparison.png
    fig_f1_comparison.png
    fig_mcc_comparison.png
    fig_all_metrics_grouped.png
    fig_lstm_training_history.png
datasets/                   ← auto-created if Kaggle credentials present
```

---

## Requirements

### Python Version
Python 3.8 or higher

### Install Dependencies

```bash
pip install nltk scikit-learn tensorflow kaggle
```

Or with the `--break-system-packages` flag (if needed on your OS):

```bash
pip install nltk scikit-learn tensorflow kaggle --break-system-packages
```

| Package | Purpose |
|---|---|
| `nltk` | Tokenization, stemming, lemmatization, stopwords |
| `scikit-learn` | Logistic Regression, LinearSVC, TF-IDF, metrics, cross-validation |
| `tensorflow` | LSTM model (Keras API) |
| `kaggle` | Auto-downloading the real Kaggle datasets (optional) |
| `numpy` | Numerical operations |
| `pandas` | Dataset loading and merging |
| `matplotlib` | All plots and figures |

---

## Datasets

The paper uses three datasets from Kaggle, each representing one topic domain:

| Topic | Kaggle Dataset | Slug |
|---|---|---|
| `movies` | IMDB 50K Movie Reviews | `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews` |
| `mobiles` | Mobile Phone Tweets | `ruchi798/mobile-phone-tweets` |
| `foods` | Amazon Food Reviews 100K | `shoumikdhar/amazon-food-reviews-100k-datasets` |

All three are merged into a single unified dataset with columns:

```
text     → raw review / tweet text
target   → 0 (negative) or 1 (positive)
topic    → movies | mobiles | foods
```

### Option A — Use Real Kaggle Datasets (Recommended)

1. Create a free account at [https://www.kaggle.com](https://www.kaggle.com)
2. Go to **Account → API → Create New Token** — this downloads `kaggle.json`
3. Place the file at:
   - Linux / macOS: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
4. Set permissions (Linux/macOS only):
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```
5. Run the script — datasets will be downloaded automatically to `./datasets/`

### Option B — Run Without Kaggle (Automatic Fallback)

If no Kaggle credentials are found, the script automatically generates a **deterministic synthetic dataset** with the same 3-column structure, balanced classes, and realistic domain-specific vocabulary across all three topics. The entire pipeline (preprocessing → training → evaluation → plots → recommendation) runs identically.

---

## How to Run

```bash
python tweet_sentiment_system.py
```

That's it. No arguments needed. The script runs the full pipeline and saves all plots to `./output_plots/`.

---

## Pipeline Walkthrough

The script follows the architecture in **Figure 1** of the paper exactly:

```
Dataset Aggregation
       ↓
Data Pre-processing  (8 steps)
       ↓
Feature Extraction + Vectorization (TF-IDF)
       ↓
Classification  →  LSTM | Logistic Regression | SVM
       ↓
Topic Modeling + Cosine Similarity Clustering
       ↓
Tweet Recommendation
```

### Step 1 — Dataset Loading

Loads and merges the three domain datasets. Each dataset is capped to ~3,334 samples to produce a balanced ~10,000-tweet corpus.

### Step 2 — NLP Preprocessing (Section 3, Figures 3a–3i)

Eight sequential steps applied to every tweet:

| Step | Operation | Paper Figure |
|---|---|---|
| 1 | Lowercase conversion | Fig 3b |
| 2 | Stop-word list | Fig 3c |
| 3 | Stop-word removal | Fig 3d |
| 4 | Punctuation removal | Fig 3e |
| 5 | URL removal | Fig 3f |
| 6 | Tokenization | Fig 3g |
| 7 | Stemming (Porter) | Fig 3h |
| 8 | Lemmatization (WordNet) | Fig 3i |

A preprocessing demo is printed to console on startup, showing each transformation on a sample tweet.

### Step 3 — Train / Test Split

80% training, 20% testing — stratified to maintain class balance (as stated in Section 5).

### Step 4 — TF-IDF Vectorization

Applied to the preprocessed text for Logistic Regression and SVM. Settings: `max_features=15000`, `ngram_range=(1,2)`, `sublinear_tf=True`.

### Step 5 — Model Training

#### LSTM — Algorithm 1

Architecture:
```
Embedding(vocab_size, 64, input_length=100)
SpatialDropout1D(0.2)
LSTM(64, dropout=0.2, recurrent_dropout=0.2)
Dense(32, relu)
Dropout(0.3)
Dense(1, sigmoid)
```
- Loss: Binary Cross-Entropy
- Optimizer: Adam
- EarlyStopping: patience=3 on `val_loss`
- Batch size: 64, max epochs: 10

#### Logistic Regression — Algorithm 2

- Solver: `lbfgs`
- Regularization: C=1.0
- Max iterations: 1000

#### SVM — Algorithm 3

- Model: `LinearSVC` (equivalent to linear-kernel SVM, optimized for text)
- Regularization: C=1.0
- Max iterations: 3000

### Step 6 — Evaluation (Section 5)

Each model is evaluated on the held-out 20% test set. Metrics computed:

| Metric | Description |
|---|---|
| **Accuracy** | Overall correct predictions |
| **Precision** | True positives / (True positives + False positives) |
| **Recall** | True positives / (True positives + False negatives) |
| **F1-Score** | Harmonic mean of precision and recall |
| **MCC** | Matthews Correlation Coefficient — balanced metric including all four confusion matrix cells |

**Table 1** (from the paper) is printed to console:

```
======================================================================
  Table 1  Performance of LSTM, Logistic Regression and SVM
======================================================================
 S.No  Model                   Accuracy  Precision  Recall  F1-Score    MCC
----------------------------------------------------------------------
    1  LSTM                         83%        85%     84%       84%   0.72
    2  Logistic Regression          82%        80%     82%       82%   0.68
    3  SVM                          81%        82%     83%       82%   0.69
======================================================================
```

*(Actual numbers depend on your dataset. Numbers above are from the paper using the full Kaggle datasets.)*

### Step 7 — 5-Fold Cross-Validation (Section 5.5)

Cross-validation is performed for Logistic Regression and SVM on the full dataset. Mean accuracy and standard deviation are printed:

```
[Logistic Regression] 5-fold CV accuracy: 82.1% ± 1.36%
[SVM]                 5-fold CV accuracy: 81.4% ± 1.58%
```

### Step 8 — Plots Generated

| File | Corresponds to |
|---|---|
| `fig4_confusion_matrix_LSTM.png` | Figure 4 (paper) |
| `fig5_confusion_matrix_Logistic_Regression.png` | Figure 5 (paper) |
| `fig6_confusion_matrix_SVM.png` | Figure 6 (paper) |
| `fig7_accuracy_comparison.png` | Figure 7 (paper) |
| `fig8a_precision_comparison.png` | Figure 8(a) (paper) |
| `fig8b_recall_comparison.png` | Figure 8(b) (paper) |
| `fig_f1_comparison.png` | Additional |
| `fig_mcc_comparison.png` | Additional |
| `fig_all_metrics_grouped.png` | Additional — all five metrics side by side |
| `fig_lstm_training_history.png` | LSTM train/val loss and accuracy curves |

### Step 9 — Tweet Recommendation Demo (Section 3 — Topic Modeling)

After training, the system demonstrates the recommendation layer:

1. The full dataset receives predicted sentiment labels from the best-performing model
2. Tweets are converted to TF-IDF vectors
3. For a given input tweet, cosine similarity is computed against all tweets sharing the same predicted sentiment and topic
4. Top-k most similar tweets are returned as recommendations

```
Input: "This film was a masterpiece with incredible performances"
Sentiment: positive  |  Topic: movies

  [1] [Pos|movies] (sim=0.81)  An absolutely brilliant film with outstanding performances ...
  [2] [Pos|movies] (sim=0.77)  Exceptional direction and superb acting throughout ...
  [3] [Pos|movies] (sim=0.74)  One of the best movies I have seen in years ...
```

---

## Expected Results (Paper Values — Full Kaggle Datasets)

| Model | Accuracy | Precision | Recall | F1-Score | MCC |
|---|---|---|---|---|---|
| **LSTM** | **83%** | **85%** | **84%** | **84%** | **0.72** |
| Logistic Regression | 82% | 80% | 82% | 82% | 0.68 |
| SVM | 81% | 82% | 83% | 82% | 0.69 |

> LSTM achieves the highest accuracy and precision. SVM achieves the highest recall.  
> All models were validated with 5-fold CV (standard deviation: LSTM ±1.02, LR ±1.36, SVM ±1.58).

---

## Key Design Choices

**Why TF-IDF for LR and SVM, but sequences for LSTM?**  
LR and SVM are bag-of-words classifiers — they work on fixed-length feature vectors. LSTM operates on token sequences and learns temporal dependencies across word positions, which is why it slightly outperforms the others on short informal text.

**Why cosine similarity for topic clustering instead of LDA?**  
As noted in Section 3 of the paper: tweets are very short texts. Probabilistic topic models like LDA require sufficient word co-occurrence to work reliably. TF-IDF + cosine similarity provides more stable and interpretable clustering for short, domain-mixed text.

**Why LinearSVC instead of SVC with kernel?**  
LinearSVC is mathematically equivalent to SVC with a linear kernel but is orders of magnitude faster on high-dimensional text feature spaces (15,000 TF-IDF features). The paper uses SVM with a linear boundary for the same reason.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: nltk` | `pip install nltk` |
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow` |
| NLTK resource not found | The script auto-downloads `stopwords`, `wordnet`, `omw-1.4`, `punkt` on first run |
| Kaggle dataset download fails | Check `~/.kaggle/kaggle.json` exists and has correct permissions (`chmod 600`) |
| GPU not detected (TensorFlow) | The script runs fine on CPU; LSTM training takes ~2–3 minutes |
| `w:left` vs `w:start` schema warning | Unrelated to this project — appears in docx generation tools |

---

## Citation

```
Rao, C.S., Naidu, B.R., Raju, K.B., & Reddy, S.R.G. (2024).
System and method for identifying the sentiment and topic of a user tweet
with a deep learning technique.
Annals of Data Science. Manuscript AODS-D-24-00066R2.
```

---

## Data Availability

As cited in the paper:

- **Movie Reviews:** https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- **Mobile Reviews:** https://www.kaggle.com/datasets/ruchi798/mobile-phone-tweets
- **Food Reviews:** https://www.kaggle.com/datasets/shoumikdhar/amazon-food-reviews-100k-datasets