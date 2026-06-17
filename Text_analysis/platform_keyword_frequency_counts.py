"""
Platform keyword frequency explorer for VG_Sales_All.csv.

Outputs (written next to this script):
- platform_keyword_top_counts.csv   : top unigrams/bigrams per platform by raw frequency
- platform_keyword_top_counts.png   : grid of bar charts for the most frequent platforms
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Use a non-interactive backend for headless runs
matplotlib.use("Agg")

# Paths
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE.parent / "data" / "VG_Sales_All.csv"


def normalize_text(text: str) -> str:
    """Lowercase and strip non-letter characters."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Summary", "Platform"]).reset_index(drop=True)
    df["Summary_clean"] = df["Summary"].astype(str).map(normalize_text)
    return df


def platform_term_counts(df: pd.DataFrame, top_n: int = 15, min_docs: int = 30) -> pd.DataFrame:
    """Compute top terms per platform and return a tidy DataFrame."""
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
        if len(sub) < min_docs:
            continue

        idx = sub.index.to_list()
        counts = X[idx].sum(axis=0).A1
        top_idx = counts.argsort()[::-1][:top_n]

        for rank, term_idx in enumerate(top_idx, start=1):
            term = vocab[term_idx]
            records.append(
                {
                    "Platform": platform,
                    "rank": rank,
                    "term": term,
                    "ngram": "bigram" if " " in term else "unigram",
                    "count": int(counts[term_idx]),
                    "docs": len(sub),
                }
            )

    return pd.DataFrame.from_records(records)


def plot_top_terms(df_terms: pd.DataFrame, max_platforms: int = 6, top_n: int = 10) -> None:
    """Create a grid of horizontal bar charts for the most frequent platforms."""
    top_platforms = (
        df_terms.groupby("Platform")["docs"]
        .max()
        .sort_values(ascending=False)
        .head(max_platforms)
        .index.tolist()
    )

    df_plot = df_terms[df_terms["Platform"].isin(top_platforms)]
    n_platforms = len(top_platforms)
    n_cols = 2
    n_rows = int(np.ceil(n_platforms / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows), constrained_layout=True)
    axes = np.array(axes).reshape(-1)

    for ax_idx, platform in enumerate(top_platforms):
        ax = axes[ax_idx]
        sub = df_plot[df_plot["Platform"] == platform].nsmallest(top_n, columns="rank")
        sub = sub.sort_values("count")

        colors = ["#4C72B0" if n == "unigram" else "#55A868" for n in sub["ngram"]]
        ax.barh(sub["term"], sub["count"], color=colors)
        ax.set_title(f"{platform} (docs: {sub['docs'].iloc[0]})", fontsize=11)
        ax.set_xlabel("Frequency")
        ax.tick_params(axis="y", labelsize=9)

    # Hide unused subplots if any
    for j in range(ax_idx + 1, len(axes)):
        axes[j].axis("off")

    legend_handles = [
        plt.Line2D([0], [0], color="#4C72B0", lw=6, label="Unigram"),
        plt.Line2D([0], [0], color="#55A868", lw=6, label="Bigram"),
    ]
    fig.legend(handles=legend_handles, loc="upper right")
    fig.suptitle("Top Keywords per Platform (local view)", fontsize=13, y=1.02)

    output_png = BASE / "platform_keyword_top_counts.png"
    fig.savefig(output_png, dpi=160, bbox_inches="tight")
    print(f"Saved visualization to {output_png}")


def main() -> None:
    df = load_data()
    term_df = platform_term_counts(df, top_n=15, min_docs=30)

    csv_path = BASE / "platform_keyword_top_counts.csv"
    term_df.to_csv(csv_path, index=False)
    print(f"Saved term table to {csv_path}")

    if not term_df.empty:
        plot_top_terms(term_df, max_platforms=6, top_n=10)
    else:
        print("No platforms met the document threshold; adjust min_docs and retry.")


if __name__ == "__main__":
    main()
