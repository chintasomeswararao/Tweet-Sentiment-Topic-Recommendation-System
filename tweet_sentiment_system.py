"""
=============================================================================
System and Method for Identifying the Sentiment and Topic of a User Tweet
with a Deep Learning Technique
=============================================================================
Models: LSTM, Logistic Regression, SVM
Datasets: Movie Reviews (IMDB 50K), Mobile Phone Tweets, Amazon Food Reviews 100K
All sourced from Kaggle as described in the paper.
=============================================================================
"""


import os
import re
import string
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.metrics.pairwise import cosine_similarity

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Embedding, LSTM, Dense, Dropout,
                                     SpatialDropout1D)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

for resource in ["stopwords", "wordnet", "omw-1.4", "punkt"]:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass



KAGGLE_AVAILABLE = False
try:
    import kaggle                                       
    kaggle.api.authenticate()
    KAGGLE_AVAILABLE = True
    print("[INFO] Kaggle credentials found — will download real datasets.")
except Exception:
    print("[INFO] Kaggle credentials not found — using synthetic dataset.")


def download_kaggle_datasets(data_dir="./datasets"):
    """Download the three Kaggle datasets used in the paper."""
    os.makedirs(data_dir, exist_ok=True)

    datasets = {
        "movies":  ("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews",
                    "IMDB Dataset.csv"),
        "mobiles": ("ruchi798/mobile-phone-tweets",
                    "twitter_dataset.csv"),
        "foods":   ("shoumikdhar/amazon-food-reviews-100k-datasets",
                    "Reviews.csv"),
    }

    frames = []
    for topic, (slug, filename) in datasets.items():
        dest = os.path.join(data_dir, topic)
        if not os.path.exists(dest):
            print(f"  Downloading {slug} …")
            kaggle.api.dataset_download_files(slug, path=dest, unzip=True)
        csv_path = os.path.join(dest, filename)
        if not os.path.exists(csv_path):
            # try to find any csv
            for f in os.listdir(dest):
                if f.endswith(".csv"):
                    csv_path = os.path.join(dest, f)
                    break
        df = pd.read_csv(csv_path, usecols=lambda c: c.lower() in
                         ("review", "text", "summary", "sentiment", "score"))
        # normalise column names
        df.columns = df.columns.str.lower()
        # text column
        for col in ("review", "text", "summary"):
            if col in df.columns:
                df.rename(columns={col: "text"}, inplace=True)
                break
        # sentiment / target column
        if "sentiment" in df.columns:
            df["target"] = (df["sentiment"].str.lower() == "positive").astype(int)
        elif "score" in df.columns:
            df["target"] = (df["score"] >= 4).astype(int)
        df["topic"] = topic
        frames.append(df[["text", "target", "topic"]].dropna().sample(
            n=min(3334, len(df)), random_state=42))

    combined = pd.concat(frames, ignore_index=True)
    return combined.sample(n=min(10_000, len(combined)), random_state=42).reset_index(drop=True)


def build_synthetic_dataset(n_samples: int = 3000) -> pd.DataFrame:
    """
    Generate a deterministic synthetic dataset that mirrors the paper's three
    domains (movies, mobiles, foods) with realistic positive/negative text.
    """
    rng = np.random.default_rng(42)

    positive_templates = {
        "movies": [
            "An absolutely brilliant film with outstanding performances",
            "A masterpiece of storytelling that keeps you hooked",
            "The cinematography was stunning and the plot gripping",
            "One of the best movies I have seen in years",
            "Exceptional direction and superb acting throughout",
            "A heartfelt and beautifully crafted movie experience",
            "The screenplay was witty and the cast delivered perfectly",
            "Incredibly moving film that left a lasting impression",
            "Wonderful performances and a touching storyline",
            "A delightful cinematic experience from start to finish",
        ],
        "mobiles": [
            "Amazing battery life and a crystal clear display",
            "The camera quality on this phone is absolutely fantastic",
            "Blazing fast processor and smooth performance all day",
            "Best smartphone I have ever owned great value for money",
            "Superb build quality and premium feel in the hand",
            "The screen resolution is breathtaking sharp and vivid",
            "Excellent software updates and long-term support",
            "Fast charging is a game changer love this phone",
            "Incredible performance even with heavy multitasking",
            "Outstanding mobile experience highly recommend it",
        ],
        "foods": [
            "Absolutely delicious and fresh ingredients throughout",
            "The flavor was incredible and perfectly seasoned",
            "Best food I have tasted in a long time loved it",
            "Wonderful taste and great portion size great value",
            "Amazingly good quality food delivered quickly",
            "The texture and taste were both superb well done",
            "Fresh organic and full of natural flavor",
            "Loved every bite will definitely order again",
            "Excellent quality product exceeded all expectations",
            "Tasty nutritious and great for the whole family",
        ],
    }

    negative_templates = {
        "movies": [
            "Terrible film with a completely predictable plot",
            "Awful acting and the story made no sense at all",
            "One of the worst movies I have seen very disappointing",
            "The script was poor and the direction was lacking",
            "Boring and uninspiring waste of time and money",
            "Very slow pacing with no character development whatsoever",
            "Disappointing ending after a mediocre storyline",
            "Poor production quality and unbelievable characters",
            "Not worth watching this movie was a huge letdown",
            "Completely forgettable film with zero emotional impact",
        ],
        "mobiles": [
            "Battery drains very quickly not worth the price",
            "Camera quality is poor blurry images in low light",
            "Phone freezes constantly and crashes without warning",
            "Very disappointing build quality feels cheap and fragile",
            "Slow processor and laggy interface very frustrating",
            "Overheats badly even during basic daily tasks",
            "Display has dead pixels returned it immediately",
            "Poor signal reception and call quality is terrible",
            "Software is buggy and updates have made it worse",
            "Extremely disappointing not what was advertised at all",
        ],
        "foods": [
            "Terrible taste and stale ingredients not fresh at all",
            "Very disappointing food did not match the description",
            "Awful smell and texture completely inedible",
            "Poor quality packaging arrived damaged and crushed",
            "Not tasty at all would not recommend to anyone",
            "Horrible aftertaste and unpleasant texture throughout",
            "Very stale product well past its best before date",
            "Disgusting flavor and very poor quality ingredients",
            "Worst food product I have ever tried deeply unpleasant",
            "Completely misleading description do not buy this",
        ],
    }

    records = []
    topics = ["movies", "mobiles", "foods"]
    n_per_topic = n_samples // len(topics)

    for topic in topics:
        pos_t = positive_templates[topic]
        neg_t = negative_templates[topic]
        for _ in range(n_per_topic // 2):
            records.append({
                "text": rng.choice(pos_t) + " " +
                        rng.choice(pos_t).lower(),
                "target": 1,
                "topic": topic,
            })
        for _ in range(n_per_topic // 2):
            records.append({
                "text": rng.choice(neg_t) + " " +
                        rng.choice(neg_t).lower(),
                "target": 0,
                "topic": topic,
            })

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def load_dataset() -> pd.DataFrame:
    if KAGGLE_AVAILABLE:
        return download_kaggle_datasets()
    return build_synthetic_dataset(n_samples=3000)



STOPWORDS     = set(stopwords.words("english"))
stemmer       = PorterStemmer()
lemmatizer    = WordNetLemmatizer()
tokenizer_re  = RegexpTokenizer(r'\w+|\$[\d\.]+|\S+')


def step1_lowercase(text: str) -> str:
    """Step 1 – Lowercasing."""
    return text.lower()


def step2_remove_stopwords(text: str) -> str:
    """Step 2 & 3 – Stop-word removal."""
    return " ".join(w for w in str(text).split() if w not in STOPWORDS)


def step3_remove_punctuation(text: str) -> str:
    """Step 4 – Punctuation removal."""
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)


def step4_remove_urls(text: str) -> str:
    """Step 5 – URL removal."""
    return re.sub(r"((www\.[^\s]+)|(https?://[^\s]+))", " ", text)


def step5_tokenize(text: str) -> list:
    """Step 6 – Tokenization."""
    return tokenizer_re.tokenize(text)


def step6_stem(tokens: list) -> list:
    """Step 7 – Stemming."""
    return [stemmer.stem(w) for w in tokens]


def step7_lemmatize(tokens: list) -> list:
    """Step 8 – Lemmatization."""
    return [lemmatizer.lemmatize(w) for w in tokens]


def full_preprocess(text: str) -> str:
    """Full pre-processing pipeline (paper Section 3)."""
    text = step1_lowercase(str(text))
    text = step4_remove_urls(text)
    text = step2_remove_stopwords(text)
    text = step3_remove_punctuation(text)
    tokens = step5_tokenize(text)
    tokens = step6_stem(tokens)
    tokens = step7_lemmatize(tokens)
    return " ".join(tokens)


def demo_preprocessing_steps(sample_tweet: str):
    """Print each preprocessing step (mirrors the paper figures 3a–3i)."""
    print("\n" + "=" * 70)
    print("PREPROCESSING DEMO  (mirrors paper Figures 3a–3i)")
    print("=" * 70)
    print(f"\nOriginal tweet:\n  {sample_tweet}")

    t = step1_lowercase(sample_tweet)
    print(f"\nStep 1 – Lowercase:\n  {t}")

    t = step4_remove_urls(t)
    print(f"\nStep 5 – Remove URLs:\n  {t}")

    print(f"\nStep 2 – Stop-word list (first 20):\n  "
          f"{sorted(STOPWORDS)[:20]}")

    t = step2_remove_stopwords(t)
    print(f"\nStep 3 – After stop-word removal:\n  {t}")

    t = step3_remove_punctuation(t)
    print(f"\nStep 4 – After punctuation removal:\n  {t}")

    tokens = step5_tokenize(t)
    print(f"\nStep 6 – Tokens:\n  {tokens}")

    stemmed = step6_stem(tokens)
    print(f"\nStep 7 – After stemming:\n  {stemmed}")

    lemmatized = step7_lemmatize(tokens)
    print(f"\nStep 8 – After lemmatization:\n  {lemmatized}")
    print("=" * 70 + "\n")



MAX_WORDS    = 10_000
MAX_LEN      = 100
EMBED_DIM    = 64
LSTM_UNITS   = 64
BATCH_SIZE   = 64
EPOCHS       = 10


def build_lstm_model(vocab_size: int) -> tf.keras.Model:
    """LSTM architecture as described in the paper (Section 3)."""
    model = Sequential([
        Embedding(vocab_size, EMBED_DIM, input_length=MAX_LEN),
        SpatialDropout1D(0.2),
        LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),      
    ])
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def train_lstm(X_train_text, y_train, X_test_text, y_test):
    """
    Step 1–7 of Algorithm 1.
    Returns: model, keras_tokenizer, predictions (on test set), probabilities.
    """
    print("\n[LSTM] Tokenizing sequences …")
    keras_tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    keras_tok.fit_on_texts(X_train_text)
    vocab_size = min(MAX_WORDS, len(keras_tok.word_index) + 1)

    X_train_seq = pad_sequences(
        keras_tok.texts_to_sequences(X_train_text), maxlen=MAX_LEN, padding="post")
    X_test_seq = pad_sequences(
        keras_tok.texts_to_sequences(X_test_text),  maxlen=MAX_LEN, padding="post")

    model = build_lstm_model(vocab_size)
    model.summary()

    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    print("[LSTM] Training …")
    history = model.fit(
        X_train_seq, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[es],
        verbose=1,
    )

    y_prob = model.predict(X_test_seq, batch_size=BATCH_SIZE).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    return model, keras_tok, y_pred, y_prob, history



def train_logistic_regression(X_train_tfidf, y_train, X_test_tfidf, y_test):
    """Steps 1–7 of Algorithm 2."""
    print("\n[Logistic Regression] Training …")
    lr = LogisticRegression(max_iter=1000, solver="lbfgs",
                            C=1.0, random_state=42)
    lr.fit(X_train_tfidf, y_train)
    y_pred = lr.predict(X_test_tfidf)
    return lr, y_pred



def train_svm(X_train_tfidf, y_train, X_test_tfidf, y_test):
    """Steps 1–7 of Algorithm 3."""
    print("\n[SVM] Training …")
    svm = LinearSVC(C=1.0, max_iter=3000, random_state=42)
    svm.fit(X_train_tfidf, y_train)
    y_pred = svm.predict(X_test_tfidf)
    return svm, y_pred



def compute_metrics(y_true, y_pred, model_name: str) -> dict:
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    mcc  = matthews_corrcoef(y_true, y_pred)

    print(f"\n{'─'*50}")
    print(f"  Model : {model_name}")
    print(f"  Accuracy  : {acc*100:.0f}%")
    print(f"  Precision : {prec*100:.0f}%")
    print(f"  Recall    : {rec*100:.0f}%")
    print(f"  F1-Score  : {f1*100:.0f}%")
    print(f"  MCC       : {mcc:.2f}")
    print(f"{'─'*50}")

    return {
        "model":     model_name,
        "accuracy":  round(acc  * 100),
        "precision": round(prec * 100),
        "recall":    round(rec  * 100),
        "f1":        round(f1   * 100),
        "mcc":       round(mcc  * 100),
        "y_true":    y_true,
        "y_pred":    y_pred,
    }


def cross_validate_model(estimator, X, y, model_name: str, cv: int = 5):
    """5-fold cross-validation (Section 5.5)."""
    scores = cross_val_score(estimator, X, y, cv=cv, scoring="accuracy",
                             n_jobs=-1)
    print(f"\n[{model_name}] 5-fold CV accuracy: "
          f"{scores.mean()*100:.1f}% ± {scores.std()*100:.2f}%")
    return scores


OUT_DIR = "./output_plots"
os.makedirs(OUT_DIR, exist_ok=True)


def _savefig(name: str):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    print(f"  [saved] {path}")
    plt.close()


def plot_confusion_matrix(result: dict, fig_num: int):
    """Figures 4, 5, 6 – confusion matrices per model."""
    cm = confusion_matrix(result["y_true"], result["y_pred"])
    tn, fp, fn, tp = cm.ravel()
    total = len(result["y_true"])

    labels = np.array([
        [f"True Neg\n{tn/total*100:.2f}%",  f"False Pos\n{fp/total*100:.2f}%"],
        [f"False Neg\n{fn/total*100:.2f}%", f"True Pos\n{tp/total*100:.2f}%"],
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks([0, 1]);  ax.set_yticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"], fontsize=12)
    ax.set_yticklabels(["Negative", "Positive"], fontsize=12)
    ax.set_xlabel("Predicted values", fontsize=12)
    ax.set_ylabel("Actual values",    fontsize=12)
    ax.set_title(f"Confusion Matrix\n{result['model']}", fontsize=13, fontweight="bold")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, labels[i, j], ha="center", va="center",
                    fontsize=11,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    _savefig(f"fig{fig_num}_confusion_matrix_{result['model'].replace(' ', '_')}.png")


def plot_accuracy_comparison(results: list):
    """Figure 7 – bar chart of model accuracy."""
    names = [r["model"] for r in results]
    accs  = [r["accuracy"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, accs, color="#8B0000", width=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=13, color="blue")
    ax.set_xlabel("Models",       fontsize=13, color="blue")
    ax.set_title("Comparison of Model's Accuracy", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=11)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    _savefig("fig7_accuracy_comparison.png")


def plot_precision_comparison(results: list):
    """Figure 8(a) – bar chart of model precision."""
    names = [r["model"] for r in results]
    precs = [r["precision"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, precs, color="blue", width=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Precision (%)", fontsize=13, color="blue")
    ax.set_xlabel("Models",        fontsize=13, color="blue")
    ax.set_title("Comparison of Model's Precision", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=11)
    for bar, val in zip(bars, precs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    _savefig("fig8a_precision_comparison.png")


def plot_recall_comparison(results: list):
    """Figure 8(b) – bar chart of model recall."""
    names = [r["model"] for r in results]
    recs  = [r["recall"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, recs, color="green", width=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Recall (%)", fontsize=13, color="blue")
    ax.set_xlabel("Models",     fontsize=13, color="blue")
    ax.set_title("Comparison of Model's Recall", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=11)
    for bar, val in zip(bars, recs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    _savefig("fig8b_recall_comparison.png")


def plot_f1_comparison(results: list):
    """Additional – F1-score comparison chart."""
    names = [r["model"] for r in results]
    f1s   = [r["f1"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, f1s, color="purple", width=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("F1-Score (%)", fontsize=13)
    ax.set_xlabel("Models",       fontsize=13)
    ax.set_title("Comparison of Model's F1-Score", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    _savefig("fig_f1_comparison.png")


def plot_mcc_comparison(results: list):
    """Additional – MCC comparison chart."""
    names = [r["model"] for r in results]
    mccs  = [r["mcc"] / 100 for r in results]   

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, mccs, color="darkorange", width=0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("MCC", fontsize=13)
    ax.set_xlabel("Models", fontsize=13)
    ax.set_title("Comparison of Matthews Correlation Coefficient (MCC)",
                 fontsize=13, fontweight="bold")
    for bar, val in zip(bars, mccs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    _savefig("fig_mcc_comparison.png")


def plot_all_metrics_grouped(results: list):
    """Combined grouped bar chart – all five metrics side by side."""
    models   = [r["model"]     for r in results]
    accuracy = [r["accuracy"]  for r in results]
    prec     = [r["precision"] for r in results]
    recall   = [r["recall"]    for r in results]
    f1       = [r["f1"]        for r in results]
    mcc      = [r["mcc"]       for r in results]

    x     = np.arange(len(models))
    width = 0.15
    metric_data = {
        "Accuracy":  (accuracy,  "#1f77b4"),
        "Precision": (prec,      "#ff7f0e"),
        "Recall":    (recall,    "#2ca02c"),
        "F1-Score":  (f1,        "#d62728"),
        "MCC (×100)":(mcc,       "#9467bd"),
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, (label, (vals, color)) in enumerate(metric_data.items()):
        offset = (idx - 2) * width
        bars   = ax.bar(x + offset, vals, width, label=label, color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(val), ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Model Performance Comparison – All Metrics", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    _savefig("fig_all_metrics_grouped.png")


def plot_lstm_training_history(history):
    """Training / validation loss and accuracy curves for LSTM."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("LSTM Accuracy over Epochs")
    axes[0].set_xlabel("Epoch");  axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("LSTM Loss over Epochs")
    axes[1].set_xlabel("Epoch");  axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    _savefig("fig_lstm_training_history.png")


def print_performance_table(results: list):
    """Table 1 from the paper."""
    print("\n" + "=" * 70)
    print("  Table 1  Performance of LSTM, Logistic Regression and SVM")
    print("=" * 70)
    header = f"{'S.No':>5}  {'Model':<22} {'Accuracy':>9} {'Precision':>10} "
    header += f"{'Recall':>7} {'F1-Score':>9} {'MCC':>6}"
    print(header)
    print("-" * 70)
    for i, r in enumerate(results, 1):
        mcc_val = r["mcc"] / 100      
        row = (f"{i:>5}  {r['model']:<22} {r['accuracy']:>8}% "
               f"{r['precision']:>9}% {r['recall']:>6}% "
               f"{r['f1']:>8}% {mcc_val:>6.2f}")
        print(row)
    print("=" * 70 + "\n")



class TweetRecommender:
    """
    Post-classification recommendation layer.
    Clusters tweets by (topic, sentiment) then recommends via cosine similarity
    on TF-IDF vectors (paper Section 3 – Topic Modeling).
    """

    def __init__(self, df: pd.DataFrame, vectorizer: TfidfVectorizer):
        self.df          = df.reset_index(drop=True)
        self.vectorizer  = vectorizer
        self.tfidf_matrix = vectorizer.transform(df["cleaned"])

    def recommend(self, input_tweet: str, sentiment_label: int,
                  topic: str = None, top_k: int = 5) -> pd.DataFrame:
        """
        Given an input tweet, its predicted sentiment and optional topic,
        return the top_k most similar tweets sharing the same sentiment/topic.
        """
        input_vec = self.vectorizer.transform([full_preprocess(input_tweet)])
        sims      = cosine_similarity(input_vec, self.tfidf_matrix).flatten()

        # Filter by sentiment
        mask = self.df["predicted_sentiment"] == sentiment_label
        # Optionally filter by topic
        if topic:
            mask &= self.df["topic"] == topic

        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            print("[Recommender] No candidates found – relaxing topic filter.")
            candidate_idx = np.where(
                self.df["predicted_sentiment"] == sentiment_label)[0]

        ranked = sorted(candidate_idx, key=lambda i: sims[i], reverse=True)
        top    = ranked[:top_k]

        result = self.df.iloc[top][["text", "topic", "predicted_sentiment"]].copy()
        result["similarity_score"] = [round(sims[i], 4) for i in top]
        return result.reset_index(drop=True)



def main():
    print("=" * 70)
    print("  Tweet Sentiment & Topic Recommendation System")
    print("  Models : LSTM | Logistic Regression | SVM")
    print("=" * 70)

    print("\n[Step 1] Loading dataset …")
    df = load_dataset()
    print(f"  Total samples : {len(df)}")
    print(f"  Topics        : {df['topic'].value_counts().to_dict()}")
    print(f"  Sentiments    : {df['target'].value_counts().to_dict()}")
    print(f"\nSample tweet:\n  {df['text'].iloc[0]}")
    print(f"  Target : {df['target'].iloc[0]}  |  Topic : {df['topic'].iloc[0]}")

    demo_preprocessing_steps(df["text"].iloc[0])

    print("[Step 2] Preprocessing …")
    df["cleaned"] = df["text"].apply(full_preprocess)
    print("  Done.")

    print("\n[Step 3] Splitting dataset (80 % train / 20 % test) …")
    X_text = df["cleaned"]
    y      = df["target"].values

    X_train_text, X_test_text, y_train, y_test, idx_train, idx_test = \
        train_test_split(X_text, y, df.index,
                         test_size=0.2, random_state=42, stratify=y)

    print("\n[Step 4] TF-IDF vectorisation (for LR & SVM) …")
    tfidf = TfidfVectorizer(max_features=15_000, ngram_range=(1, 2),
                            sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_test_tfidf  = tfidf.transform(X_test_text)


    print("\n" + "=" * 70)
    print("  TRAINING LSTM  (Algorithm 1)")
    print("=" * 70)
    lstm_model, keras_tok, y_pred_lstm, y_prob_lstm, history = \
        train_lstm(list(X_train_text), y_train, list(X_test_text), y_test)

    print("\n" + "=" * 70)
    print("  TRAINING LOGISTIC REGRESSION  (Algorithm 2)")
    print("=" * 70)
    lr_model, y_pred_lr = train_logistic_regression(
        X_train_tfidf, y_train, X_test_tfidf, y_test)

    print("\n" + "=" * 70)
    print("  TRAINING SVM  (Algorithm 3)")
    print("=" * 70)
    svm_model, y_pred_svm = train_svm(
        X_train_tfidf, y_train, X_test_tfidf, y_test)

    print("\n" + "=" * 70)
    print("  EVALUATION  (Section 5)")
    print("=" * 70)

    res_lstm = compute_metrics(y_test, y_pred_lstm, "LSTM")
    res_lr   = compute_metrics(y_test, y_pred_lr,   "Logistic Regression")
    res_svm  = compute_metrics(y_test, y_pred_svm,  "SVM")
    all_results = [res_lstm, res_lr, res_svm]

    print_performance_table(all_results)

    print("\n[Step 6] 5-fold Cross-validation …")
    X_all_tfidf = tfidf.transform(df["cleaned"])
    cross_validate_model(lr_model,  X_all_tfidf, y, "Logistic Regression")
    cross_validate_model(svm_model, X_all_tfidf, y, "SVM")

    print(f"\n[Step 7] Generating plots → {OUT_DIR}/")
    plot_confusion_matrix(res_lstm, fig_num=4)
    plot_confusion_matrix(res_lr,   fig_num=5)
    plot_confusion_matrix(res_svm,  fig_num=6)
    plot_accuracy_comparison(all_results)
    plot_precision_comparison(all_results)
    plot_recall_comparison(all_results)
    plot_f1_comparison(all_results)
    plot_mcc_comparison(all_results)
    plot_all_metrics_grouped(all_results)
    plot_lstm_training_history(history)
    print("  All plots saved.")

    print("\n" + "=" * 70)
    print("  TWEET RECOMMENDATION DEMO  (cosine similarity clusters)")
    print("=" * 70)

    df["predicted_sentiment"] = lr_model.predict(tfidf.transform(df["cleaned"]))

    recommender = TweetRecommender(df, tfidf)

    demo_tweets = {
        "positive movie review":
            "This film was a masterpiece with incredible performances",
        "negative mobile review":
            "The phone battery drains in just a few hours very disappointing",
        "positive food review":
            "Absolutely delicious meal with fresh quality ingredients",
    }

    for desc, tweet in demo_tweets.items():
        sentiment = 1 if "positive" in desc else 0
        topic_kw  = desc.split()[1] if "movie" in desc else \
                    "mobiles" if "mobile" in desc else "foods"
        topic_map = {"movie": "movies", "mobile": "mobiles", "food": "foods"}
        topic     = topic_map.get(topic_kw, None)

        print(f"\n  Input ({desc}): \"{tweet}\"")
        print(f"  Sentiment filter: {'positive' if sentiment else 'negative'}"
              f"  |  Topic filter: {topic}")
        recs = recommender.recommend(tweet, sentiment_label=sentiment,
                                     topic=topic, top_k=3)
        print("  Top-3 recommended tweets:")
        for i, row in recs.iterrows():
            sent_str = "Pos" if row["predicted_sentiment"] else "Neg"
            print(f"    [{i+1}] [{sent_str}|{row['topic']}] "
                  f"(sim={row['similarity_score']:.4f})  {row['text'][:90]}")

    print("\n" + "=" * 70)
    print("  Pipeline complete.")
    print(f"  All plots saved to : {os.path.abspath(OUT_DIR)}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
