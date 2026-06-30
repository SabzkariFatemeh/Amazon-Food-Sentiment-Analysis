"""
Amazon Review Sentiment Analysis — Utility Functions
TF-IDF + classic-ML text classification. Notebook 02 produces a `clean_text`
column; notebook 03 vectorizes it and trains several linear / Naive-Bayes models.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression, RidgeClassifier, PassiveAggressiveClassifier
from sklearn.svm import LinearSVC

try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOPWORDS = set(ENGLISH_STOP_WORDS)

from nltk.stem import WordNetLemmatizer
import nltk

nltk.download("wordnet")
nltk.download("omw-1.4")
# ──────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────
BALANCE_DATA = True
RANDOM_STATE = 42

def load_data(filepath="../data/Reviews.csv"):
    """
    Load Amazon Fine Food Reviews dataset
    Create binary sentiment labels

    Score:
        1-2 -> negative
        3   -> removed
        4-5 -> positive
    """

    df = pd.read_csv(filepath)

    # Keep required columns
    df = df[["Summary", "Text", "Score"]]

    # Remove missing values
    df = df.dropna()

    # Remove neutral reviews
    df = df[df["Score"] != 3]

    # Create label
    df["label"] = df["Score"].apply(
        lambda x: "positive" if x >= 4 else "negative"
    )

    # Merge title and review
    df["text"] = (
        df["Summary"].astype(str)
        + " "
        + df["Text"].astype(str)
    )

    # Keep only required columns
    df = df[["text", "label"]]

    df = df.reset_index(drop=True)

    # Balance Dataset
    if BALANCE_DATA:

        negative = df[df["label"] == "negative"]

        positive = df[df["label"] == "positive"].sample(
            n=len(negative),
            random_state=RANDOM_STATE
        )

        df = pd.concat([positive, negative])

        df = df.sample(
            frac=1,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

    return df
# ──────────────────────────────────────────────
# Text Cleaning
# ──────────────────────────────────────────────

lemmatizer = WordNetLemmatizer()

_URL_RE = re.compile(r"http\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_NONALPHA_RE = re.compile(r"[^a-z\s]")
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text, remove_stopwords=True, min_token_len=2):
    """Lowercase, remove noise, stopwords and lemmatize."""

    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NONALPHA_RE.sub(" ", text)

    tokens = _MULTISPACE_RE.sub(" ", text).strip().split()

    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if len(t) >= min_token_len
        and not (remove_stopwords and t in STOPWORDS)
    ]

    return " ".join(tokens)

# ──────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────

def get_models():
    """Six fast classic-ML text classifiers (all efficient on sparse TF-IDF)."""
    return {
        "Multinomial NB": MultinomialNB(),
        "Complement NB": ComplementNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Linear SVM": LinearSVC(random_state=42),
        "Ridge Classifier": RidgeClassifier(),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
    }


# ──────────────────────────────────────────────
# Model Evaluation
# ──────────────────────────────────────────────

def evaluate_model(model_name, y_true, y_pred):
    """Weighted accuracy / precision / recall / F1 (binary & multi-class)."""
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name, labels=None, ax=None):
    cm = confusion_matrix(y_true, y_pred)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    return ax


def compare_models(results_list):
    return pd.DataFrame(results_list).sort_values("F1 Score", ascending=False).reset_index(drop=True)
