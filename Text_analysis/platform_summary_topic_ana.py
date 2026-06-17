"""
Platform-level topic exploration for VG_Sales_All.csv.

Outputs (written to the same folder):
- platform_ngram_top.csv: top unigrams/bigrams per Platform
- lda_topic_top_words.csv: global LDA topics with top terms
- platform_embeddings_2d.csv: 2D platform centroids for plotting (TF-IDF + SVD + PCA)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


# =========================
# Path configuration
# =========================
BASE = Path(__file__).resolve().parent
CSV_PATH = r"C:\Users\86150\Desktop\humanAI\data\VG_Sales_All.csv"


# =========================
# Text preprocessing
# =========================
def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["Summary", "Platform"]).reset_index(drop=True)
    df["Summary_clean"] = df["Summary"].astype(str).map(normalize_text)
    return df


# =========================
# N-gram statistics per platform
# =========================
def get_top_terms_per_platform(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    vectorizer = CountVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        ngram_range=(1, 2),
        min_df=5,
    )

    X = vectorizer.fit_transform(df["Summary_clean"])
    vocab = np.array(vectorizer.get_feature_names_out())

    records: List[dict] = []

    for platform, sub in df.groupby("Platform"):
        # Skip very small groups to reduce noise
        if len(sub) < 30:
            continue

        idx = sub.index
        counts = X[idx].sum(axis=0).A1
        top_idx = counts.argsort()[::-1][:n]

        for rank, term_idx in enumerate(top_idx, start=1):
            records.append(
                {
                    "Platform": platform,
                    "rank": rank,
                    "term": vocab[term_idx],
                    "count": int(counts[term_idx]),
                    "docs": len(sub),
                }
            )

    return pd.DataFrame.from_records(records)


# =========================
# Global LDA topic model
# =========================
def run_global_lda(
    df: pd.DataFrame, n_topics: int = 12, topn: int = 12
) -> pd.DataFrame:
    vectorizer = CountVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        ngram_range=(1, 2),
        min_df=10,
        max_features=20000,
    )

    X = vectorizer.fit_transform(df["Summary_clean"])
    vocab = np.array(vectorizer.get_feature_names_out())

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        random_state=42,
        n_jobs=1,
    )
    lda.fit(X)

    rows: List[dict] = []

    for topic_idx, topic in enumerate(lda.components_):
        top_idx = topic.argsort()[::-1][:topn]

        for rank, term_idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "topic": topic_idx,
                    "rank": rank,
                    "term": vocab[term_idx],
                    "weight": float(topic[term_idx]),
                }
            )

    return pd.DataFrame(rows)


# =========================
# Platform embedding (TF-IDF → SVD → PCA)
# =========================
def platform_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    tfidf = TfidfVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        ngram_range=(1, 2),
        min_df=5,
    )

    X = tfidf.fit_transform(df["Summary_clean"])

    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_reduced)

    df_coords = pd.DataFrame(X_2d, columns=["dim1", "dim2"])
    df_coords["Platform"] = df["Platform"].values

    centroids = (
        df_coords.groupby("Platform")[["dim1", "dim2"]]
        .mean()
        .reset_index()
    )
    centroids["docs"] = df_coords.groupby("Platform").size().values

    return centroids


# =========================
# Main pipeline
# =========================
def main() -> None:
    df = load_data()

    ngram_df = get_top_terms_per_platform(df)
    lda_df = run_global_lda(df)
    emb_df = platform_embeddings(df)

    ngram_df.to_csv(BASE / "platform_ngram_top.csv", index=False)
    lda_df.to_csv(BASE / "lda_topic_top_words.csv", index=False)
    emb_df.to_csv(BASE / "platform_embeddings_2d.csv", index=False)

    print("Done. Files written:")
    print("- platform_ngram_top.csv")
    print("- lda_topic_top_words.csv")
    print("- platform_embeddings_2d.csv")


if __name__ == "__main__":
    main()
