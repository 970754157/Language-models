"""
Platform keyword distinctiveness explorer for VG_Sales_All.csv.

Outputs (written next to this script):
- platform_keyword_top_distinct.csv   : top unigrams/bigrams per platform ranked by distinctiveness
- platform_keyword_top_distinct.png   : grid of bar charts for the most frequent platforms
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


def platform_term_distinctiveness(
    df: pd.DataFrame, top_n: int = 15, min_docs: int = 30
) -> pd.DataFrame:
    """
    Rank terms by how much more common they are on a platform vs others (log-odds with Dirichlet prior).
    Filters out low-information words via custom stoplist.
    """
    custom_stop = {
        "game",
        "games",
        "player",
        "players",
        "play",
        "playing",
        "world",
        "new",
        "action",
        "com",
        "use",
        "feature",
        "features",
        "experience",
        "time",
        "mode",
        "title",
    }

    vectorizer = CountVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        ngram_range=(1, 2),
        min_df=15,
    )

    X = vectorizer.fit_transform(df["Summary_clean"])
    vocab = np.array(vectorizer.get_feature_names_out())

    # Remove custom stop words
    keep_mask = ~np.isin(vocab, list(custom_stop))
    X = X[:, keep_mask]
    vocab = vocab[keep_mask]

    global_counts = np.asarray(X.sum(axis=0)).ravel() + 1  # Laplace prior
    records: List[dict] = []

    for platform, idxs in df.groupby("Platform").groups.items():
        if len(idxs) < min_docs:
            continue

        sub_counts = np.asarray(X[list(idxs)].sum(axis=0)).ravel() + 1
        other_counts = global_counts - sub_counts + 1

        # Log-odds ratio (more stable than raw frequency; larger -> more distinctive)
        log_odds = np.log(sub_counts / sub_counts.sum()) - np.log(
            other_counts / other_counts.sum()
        )
        top_idx = log_odds.argsort()[::-1][:top_n]

        for rank, term_idx in enumerate(top_idx, start=1):
            term = vocab[term_idx]
            records.append(
                {
                    "Platform": platform,
                    "rank": rank,
                    "term": term,
                    "ngram": "bigram" if " " in term else "unigram",
                    "log_odds": float(log_odds[term_idx]),
                    "count": int(sub_counts[term_idx]),
                    "docs": len(idxs),
                }
            )

    return pd.DataFrame.from_records(records)


def plot_top_terms(df_terms: pd.DataFrame, max_platforms: int = 6, top_n: int = 10) -> None:
    """Create a grid of horizontal bar charts for the platforms with most docs."""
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
        sub = sub.sort_values("log_odds")

        colors = ["#4C72B0" if n == "unigram" else "#55A868" for n in sub["ngram"]]
        bars = ax.barh(sub["term"], sub["log_odds"], color=colors)
        ax.set_title(f"{platform} (docs: {sub['docs'].iloc[0]})", fontsize=11)
        ax.set_xlabel("Distinctiveness (log-odds vs. others)")
        ax.tick_params(axis="y", labelsize=9)

        # Annotate counts for reference
        for bar, cnt in zip(bars, sub["count"]):
            ax.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                f" {cnt}",
                va="center",
                ha="left",
                fontsize=8,
                color="#333333",
            )

    # Hide unused subplots if any
    for j in range(ax_idx + 1, len(axes)):
        axes[j].axis("off")

    legend_handles = [
        plt.Line2D([0], [0], color="#4C72B0", lw=6, label="Unigram"),
        plt.Line2D([0], [0], color="#55A868", lw=6, label="Bigram"),
    ]
    fig.legend(handles=legend_handles, loc="upper right")
    fig.suptitle("Top Keywords per Platform (distinctive view)", fontsize=13, y=1.02)

    output_png = BASE / "platform_keyword_top_distinct.png"
    fig.savefig(output_png, dpi=160, bbox_inches="tight")
    print(f"Saved visualization to {output_png}")


def main() -> None:
    df = load_data()
    term_df = platform_term_distinctiveness(df, top_n=15, min_docs=30)

    csv_path = BASE / "platform_keyword_top_distinct.csv"
    term_df.to_csv(csv_path, index=False)
    print(f"Saved term table to {csv_path}")

    if not term_df.empty:
        plot_top_terms(term_df, max_platforms=6, top_n=10)
    else:
        print("No platforms met the document threshold; adjust min_docs and retry.")


if __name__ == "__main__":
    main()
