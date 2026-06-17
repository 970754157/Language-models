from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from sklearn.feature_extraction.text import CountVectorizer

# Paths
BASE = Path(__file__).resolve().parent
CSV_PATH = r"C:\Users\86150\Desktop\humanAI\data\VG_Sales_All_with_shipped.csv"

# Custom stopwords to drop very generic gaming terms
CUSTOM_STOPWORDS = {
    "game", "games", "play", "player", "players", "new", "like", "world",
    "version", "mode", "story", "experience", "time", "year", "set",
}

# === New knobs: control "common high-frequency" removal and distinctiveness ===
COMMON_TOP_K = 60       # If a term ranks in the top K for both high/low, treat it as "common" and remove it.
ALPHA = 0.5             # Smoothing to avoid extreme ratios from very small samples (used for relative frequency).
DELTA_MIN = 0.00005     # Minimum relative-frequency delta threshold (higher => focus more on differences).
MAX_WORDS_CLOUD = 200   # Max number of words to show in each word cloud.


def normalize_text(text: str) -> str:
    """Lowercase and keep alphabetic characters only."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_shipped_column(df: pd.DataFrame) -> str:
    """Find the shipped column by name (case/space insensitive)."""
    candidates = ["total_shipped", "total shipped", "total_shipped_million", "total shipped million"]
    lowered = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    for col in df.columns:
        l = col.lower()
        if "ship" in l and "total" in l:
            return col
    raise ValueError("Could not locate a shipped column (expected something like 'total_shipped').")


def load_and_prepare() -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(CSV_PATH)
    shipped_col = find_shipped_column(df)

    df = df.dropna(subset=["Summary", shipped_col]).reset_index(drop=True)
    df["Summary_clean"] = df["Summary"].map(normalize_text)

    threshold = df[shipped_col].median()
    df["shipped_bucket"] = np.where(df[shipped_col] >= threshold, "high", "low")
    return df, shipped_col


def compute_frequencies_and_distinctive(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, float]]:
    """
    Returns:
      - freq_df: per-term stats (freq, rank, relative freq, delta, common_top flag)
      - wc_high: wordcloud weights for high (distinctive only)
      - wc_low : wordcloud weights for low (distinctive only)
    """
    stopwords = set(STOPWORDS) | CUSTOM_STOPWORDS

    vec = CountVectorizer(
        stop_words=sorted(stopwords),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        min_df=2,
    )
    X = vec.fit_transform(df["Summary_clean"])
    vocab = np.array(vec.get_feature_names_out())
    V = len(vocab)

    mask_high = (df["shipped_bucket"] == "high").to_numpy()
    mask_low = ~mask_high

    counts_high = np.asarray(X[mask_high].sum(axis=0)).ravel().astype(float)
    counts_low = np.asarray(X[mask_low].sum(axis=0)).ravel().astype(float)

    # ranks: 1 is highest frequency
    rank_high = pd.Series(-counts_high).rank(method="min").astype(int).to_numpy()
    rank_low = pd.Series(-counts_low).rank(method="min").astype(int).to_numpy()

    # common-high-frequency terms: topK in BOTH
    common_top = (rank_high <= COMMON_TOP_K) & (rank_low <= COMMON_TOP_K)

    # relative frequency with smoothing (Dirichlet-like)
    total_high = float(counts_high.sum())
    total_low = float(counts_low.sum())
    p_high = (counts_high + ALPHA) / (total_high + ALPHA * V)
    p_low = (counts_low + ALPHA) / (total_low + ALPHA * V)

    delta = p_high - p_low  # >0: more characteristic of high; <0: more characteristic of low

    freq_df = pd.DataFrame({
        "term": vocab,
        "freq_high": counts_high.astype(int),
        "freq_low": counts_low.astype(int),
        "rank_high": rank_high,
        "rank_low": rank_low,
        "p_high": p_high,
        "p_low": p_low,
        "delta_p": delta,
        "common_topK_both": common_top,
    }).sort_values("term").reset_index(drop=True)

    # Build wordcloud weights: keep only distinctive words and drop common_top words
    keep_high = (delta >= DELTA_MIN) & (~common_top)
    keep_low = (delta <= -DELTA_MIN) & (~common_top)

    # Use delta magnitude as weight (scaled for nicer visual separation)
    # WordCloud accepts floats; scaling does not change ranking.
    high_terms = freq_df.loc[keep_high, ["term", "delta_p"]].sort_values("delta_p", ascending=False).head(MAX_WORDS_CLOUD)
    low_terms = freq_df.loc[keep_low, ["term", "delta_p"]].sort_values("delta_p", ascending=True).head(MAX_WORDS_CLOUD)

    wc_high = {t: float(w) * 1e6 for t, w in zip(high_terms["term"], high_terms["delta_p"])}
    wc_low = {t: float(-w) * 1e6 for t, w in zip(low_terms["term"], low_terms["delta_p"])}

    # Make a nicer CSV order for inspection (most distinctive first)
    freq_df = freq_df.sort_values("delta_p", ascending=False).reset_index(drop=True)

    return freq_df, wc_high, wc_low


def make_wordcloud(freqs: Dict[str, float], title: str, out_path: Path) -> None:
    stopwords = set(STOPWORDS) | CUSTOM_STOPWORDS
    wc = WordCloud(
        width=1200,
        height=800,
        background_color="white",
        stopwords=stopwords,
        max_words=MAX_WORDS_CLOUD,
    ).generate_from_frequencies(freqs)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_combined_wordcloud(wc_high: Dict[str, float], wc_low: Dict[str, float], out_path: Path) -> None:
    """Side-by-side word clouds for quick comparison (distinctive terms only)."""
    stopwords = set(STOPWORDS) | CUSTOM_STOPWORDS
    wc1 = WordCloud(
        width=1200,
        height=800,
        background_color="white",
        stopwords=stopwords,
        max_words=MAX_WORDS_CLOUD,
    ).generate_from_frequencies(wc_high)

    wc2 = WordCloud(
        width=1200,
        height=800,
        background_color="white",
        stopwords=stopwords,
        max_words=MAX_WORDS_CLOUD,
    ).generate_from_frequencies(wc_low)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(wc1, interpolation="bilinear")
    axes[0].axis("off")
    axes[0].set_title("High shipped: distinctive words")

    axes[1].imshow(wc2, interpolation="bilinear")
    axes[1].axis("off")
    axes[1].set_title("Low shipped: distinctive words")

    fig.suptitle("Distinctive word clouds (common top words removed)", y=0.98)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df, shipped_col = load_and_prepare()

    freq_df, wc_high, wc_low = compute_frequencies_and_distinctive(df)

    # Save term stats (includes common-top flag + delta)
    freq_df.to_csv(BASE / "total_shipped_wordfreq.csv", index=False)

    # Word clouds (distinctive only)
    make_wordcloud(
        wc_high,
        f"High shipped (>= median of {shipped_col}) — distinctive words",
        BASE / "wordcloud_total_shipped_high.png",
    )
    make_wordcloud(
        wc_low,
        f"Low shipped (< median of {shipped_col}) — distinctive words",
        BASE / "wordcloud_total_shipped_low.png",
    )
    make_combined_wordcloud(wc_high, wc_low, BASE / "wordcloud_total_shipped_compare.png")

    # quick log
    common_removed = int(freq_df["common_topK_both"].sum())
    print("Done.")
    print(f"Rows: {df.shape[0]}, Shipped column: {shipped_col}")
    print(f"High bucket: {(df['shipped_bucket']=='high').sum()} rows; Low bucket: {(df['shipped_bucket']=='low').sum()} rows")
    print(f"Common top words removed (top {COMMON_TOP_K} in both): {common_removed}")
    print(f"Distinctive words in high cloud: {len(wc_high)}; in low cloud: {len(wc_low)}")
    print("Outputs:")
    print("- total_shipped_wordfreq.csv")
    print("- wordcloud_total_shipped_high.png")
    print("- wordcloud_total_shipped_low.png")
    print("- wordcloud_total_shipped_compare.png")


if __name__ == "__main__":
    main()
