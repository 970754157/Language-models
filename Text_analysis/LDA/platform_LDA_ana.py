"""
Global LDA (topic interpretation + platform-topic distribution)
- No predefined semantic lexicon (pure post-hoc)
- Visualize TOP-3 topics per platform (stacked barh)
- NEW: Platform-Platform correlation heatmap (based on platform mean topic mixture)

Input: VG_Sales_All.csv (requires columns: Summary, Platform)

Outputs (written next to this script):
- lda_topic_top_words.csv
- lda_topic_auto_labels.csv
- platform_topic_distribution.csv
- platform_top_topics.csv
- platform_platform_correlation.csv   <-- NEW

Figures:
- fig_topic_top_terms_grid.pdf/.png
- fig_platform_top3_topics.pdf/.png
- fig_platform_correlation_heatmap.pdf/.png   <-- NEW
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


# =========================
# Path configuration
# =========================
BASE = Path(__file__).resolve().parent
CSV_PATH = r"C:\Users\86150\Desktop\humanAI\data\VG_Sales_All.csv"


# =========================
# Parameters
# =========================
N_TOPICS = 12
NGRAM_RANGE = (1, 2)
MIN_DF = 10
MAX_FEATURES = 20000

TOPN_EXPORT = 12
TOPN_PLOT = 10
TOPM_RELEVANCE = 20
LAMBDA_RELEVANCE = 0.6

PLATFORM_MIN_DOCS = 30
TOP_PLATFORMS_FOR_CORR = 30   # ✅ 平台相关性热力图展示前 N 个平台（按 docs 降序）
TOPK_TOPICS_PER_PLATFORM = 3

RANDOM_STATE = 42


# =========================
# Academic-style plotting
# =========================
def set_academic_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.constrained_layout.use": True,
    })


# =========================
# Text preprocessing
# =========================
def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["Summary", "Platform"]).reset_index(drop=True)
    df["Summary_clean"] = df["Summary"].astype(str).map(normalize_text)
    return df


# =========================
# Train global LDA
# =========================
def train_global_lda(df: pd.DataFrame) -> Tuple[CountVectorizer, any, np.ndarray, LatentDirichletAllocation]:
    vectorizer = CountVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_features=MAX_FEATURES,
    )
    X = vectorizer.fit_transform(df["Summary_clean"])
    vocab = np.array(vectorizer.get_feature_names_out())

    lda = LatentDirichletAllocation(
        n_components=N_TOPICS,
        learning_method="batch",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    lda.fit(X)
    return vectorizer, X, vocab, lda


# =========================
# Topic words export
# =========================
def export_topic_top_words(lda: LatentDirichletAllocation, vocab: np.ndarray, topn: int) -> pd.DataFrame:
    rows: List[dict] = []
    for topic_idx, comp in enumerate(lda.components_):
        top_idx = comp.argsort()[::-1][:topn]
        for rank, term_idx in enumerate(top_idx, start=1):
            rows.append({
                "topic": topic_idx,
                "rank": rank,
                "term": vocab[term_idx],
                "weight": float(comp[term_idx]),
            })
    return pd.DataFrame(rows)


# =========================
# Post-hoc topic interpretation (NO predefined lexicon)
# =========================
def compute_topic_distributions(lda: LatentDirichletAllocation) -> np.ndarray:
    comp = lda.components_.astype(float)
    phi = comp / (comp.sum(axis=1, keepdims=True) + 1e-12)  # p(term|topic)
    return phi


def compute_corpus_term_prob(X_counts) -> np.ndarray:
    term_counts = np.asarray(X_counts.sum(axis=0)).ravel().astype(float)
    pw = term_counts / (term_counts.sum() + 1e-12)  # p(term)
    return pw


def topic_relevance_terms(
    phi: np.ndarray,
    pw: np.ndarray,
    vocab: np.ndarray,
    lam: float = LAMBDA_RELEVANCE,
    topm: int = TOPM_RELEVANCE,
) -> List[List[str]]:
    eps = 1e-12
    rel_terms: List[List[str]] = []
    for k in range(phi.shape[0]):
        lift = phi[k] / (pw + eps)
        relevance = lam * np.log(phi[k] + eps) + (1.0 - lam) * np.log(lift + eps)
        idx = np.argsort(relevance)[::-1][:topm]
        rel_terms.append(vocab[idx].tolist())
    return rel_terms


def auto_label_from_terms(terms: List[str]) -> str:
    for t in terms:
        if " " in t:
            return t
    unigrams = [t for t in terms if " " not in t]
    if len(unigrams) >= 3:
        return f"{unigrams[0]} / {unigrams[1]} / {unigrams[2]}"
    if len(unigrams) >= 2:
        return f"{unigrams[0]} / {unigrams[1]}"
    return unigrams[0] if unigrams else "topic"


def build_auto_label_table(
    lda: LatentDirichletAllocation,
    X_counts,
    vocab: np.ndarray,
    topn_prob: int = TOPN_EXPORT,
    topm_rel: int = TOPM_RELEVANCE,
    lam: float = LAMBDA_RELEVANCE,
) -> pd.DataFrame:
    phi = compute_topic_distributions(lda)
    pw = compute_corpus_term_prob(X_counts)
    rel_terms = topic_relevance_terms(phi, pw, vocab, lam=lam, topm=topm_rel)

    rows: List[dict] = []
    for k in range(phi.shape[0]):
        prob_idx = np.argsort(phi[k])[::-1][:topn_prob]
        prob_terms = vocab[prob_idx].tolist()
        label = auto_label_from_terms(rel_terms[k])

        rows.append({
            "topic": k,
            "auto_label": label,
            "top_terms_prob": ", ".join(prob_terms),
            "top_terms_relevance": ", ".join(rel_terms[k][:topn_prob]),
        })

    return pd.DataFrame(rows).sort_values("topic").reset_index(drop=True)


# =========================
# Platform × Topic distribution
# =========================
def platform_topic_distribution(
    df: pd.DataFrame,
    lda: LatentDirichletAllocation,
    X_counts,
    min_docs: int = PLATFORM_MIN_DOCS,
    topk: int = TOPK_TOPICS_PER_PLATFORM,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    doc_topic = lda.transform(X_counts)
    doc_topic = doc_topic / (doc_topic.sum(axis=1, keepdims=True) + 1e-12)

    topic_cols = [f"topic_{i}" for i in range(doc_topic.shape[1])]
    tmp = pd.DataFrame(doc_topic, columns=topic_cols)
    tmp["Platform"] = df["Platform"].values

    sizes = tmp["Platform"].value_counts()
    keep = sizes[sizes >= min_docs].index
    tmp = tmp[tmp["Platform"].isin(keep)].reset_index(drop=True)

    platform_mean = tmp.groupby("Platform")[topic_cols].mean().reset_index()
    platform_mean["docs"] = tmp.groupby("Platform").size().values

    rows = []
    for _, r in platform_mean.iterrows():
        plat = r["Platform"]
        docs = int(r["docs"])
        shares = r[topic_cols].to_numpy(dtype=float)
        order = np.argsort(shares)[::-1][:topk]
        for rank, t in enumerate(order, start=1):
            rows.append({
                "Platform": plat,
                "rank": rank,
                "topic": int(t),
                "mean_share": float(shares[t]),
                "docs": docs,
            })

    top_df = pd.DataFrame(rows).sort_values(["Platform", "rank"]).reset_index(drop=True)
    return platform_mean, top_df


# =========================
# NEW: Platform-Platform correlation (based on platform mean topic mixture)
# =========================
def compute_platform_correlation(platform_mean: pd.DataFrame, top_platforms: int = TOP_PLATFORMS_FOR_CORR) -> pd.DataFrame:
    """
    Correlation between platforms using their mean topic-mixture vectors.
    - Use Pearson correlation by default (standard "relatedness" measure).
    """
    dfp = platform_mean.sort_values("docs", ascending=False).head(top_platforms).copy()
    topic_cols = [c for c in dfp.columns if c.startswith("topic_")]

    mat = dfp.set_index("Platform")[topic_cols]  # rows=platforms, cols=topics
    corr = mat.T.corr(method="pearson")          # correlation across platforms (rows)

    # keep stable order
    corr = corr.loc[mat.index, mat.index]
    return corr


# =========================
# Visualizations
# =========================
def plot_topic_top_terms_grid(
    lda: LatentDirichletAllocation,
    X_counts,
    vocab: np.ndarray,
    auto_df: pd.DataFrame,
    out_prefix: Path,
    topn: int = TOPN_PLOT,
    lam: float = LAMBDA_RELEVANCE,
) -> None:
    phi = compute_topic_distributions(lda)
    pw = compute_corpus_term_prob(X_counts)
    rel_terms = topic_relevance_terms(phi, pw, vocab, lam=lam, topm=max(topn, TOPM_RELEVANCE))

    n_topics = lda.n_components
    ncols = 4
    nrows = int(np.ceil(n_topics / ncols))

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 7))
    axes = np.array(axes).reshape(-1)

    label_map = auto_df.set_index("topic")["auto_label"].to_dict()

    for k in range(len(axes)):
        ax = axes[k]
        if k >= n_topics:
            ax.axis("off")
            continue

        terms = rel_terms[k][:topn]
        idx = [np.where(vocab == t)[0][0] for t in terms]
        vals = phi[k, idx]

        order = np.argsort(vals)
        terms_sorted = [terms[i] for i in order]
        vals_sorted = vals[order]

        ax.barh(np.arange(len(terms_sorted)), vals_sorted, edgecolor="black", linewidth=0.4)
        ax.set_yticks(np.arange(len(terms_sorted)))
        ax.set_yticklabels(terms_sorted)
        ax.set_xlabel("p(term | topic)")
        ax.set_title(f"T{k}: {label_map.get(k, 'topic')}", pad=6)

        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    fig.suptitle("Global LDA topics: top terms (relevance-ranked) with p(term|topic)", y=1.02)
    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"))
    plt.close(fig)


def plot_platform_topk_topics_stacked(
    platform_topk: pd.DataFrame,
    auto_df: pd.DataFrame,
    out_prefix: Path,
    topk: int = TOPK_TOPICS_PER_PLATFORM,
    top_platforms: int = TOP_PLATFORMS_FOR_CORR,
) -> None:
    label_map = auto_df.set_index("topic")["auto_label"].to_dict()

    docs_map = platform_topk.groupby("Platform")["docs"].max()
    keep_platforms = docs_map.sort_values(ascending=False).head(top_platforms).index.tolist()

    dfp = platform_topk[platform_topk["Platform"].isin(keep_platforms)].copy()
    dfp = dfp[dfp["rank"] <= topk].sort_values(["docs", "Platform", "rank"], ascending=[False, True, True])

    plat_order = docs_map.loc[keep_platforms].sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(12, 6))
    y = np.arange(len(plat_order))
    left = np.zeros(len(plat_order), dtype=float)

    for r in range(1, topk + 1):
        sub = dfp[dfp["rank"] == r].set_index("Platform")
        shares = np.array([float(sub.loc[p, "mean_share"]) if p in sub.index else 0.0 for p in plat_order])
        topics = np.array([int(sub.loc[p, "topic"]) if p in sub.index else -1 for p in plat_order])

        bars = ax.barh(y, shares, left=left, edgecolor="black", linewidth=0.4, label=f"Rank {r}")

        for i, (bar, t) in enumerate(zip(bars, topics)):
            if t < 0:
                continue
            if shares[i] < 0.03:
                continue
            cx = left[i] + shares[i] / 2.0
            cy = bar.get_y() + bar.get_height() / 2.0
            ax.text(cx, cy, f"T{t} ({label_map.get(t, 'topic')})", ha="center", va="center", fontsize=8)

        left += shares

    ax.set_yticks(y)
    ax.set_yticklabels(plat_order)
    ax.invert_yaxis()
    ax.set_xlabel(f"Cumulative mean share of Top-{topk} topics")
    ax.set_title(f"Top-{topk} topics per platform (platform-mean topic mixture, stacked)")
    ax.legend(frameon=False, ncol=topk, loc="lower right")

    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"))
    plt.close(fig)


def plot_platform_correlation_heatmap(corr: pd.DataFrame, out_prefix: Path) -> None:
    """
    Academic correlation heatmap:
    - values in [-1, 1]
    - annotate axes with platform labels
    """
    platforms = corr.index.tolist()
    mat = corr.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(mat, aspect="auto", vmin=-1.0, vmax=1.0)  # fixed scale for comparability

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Pearson correlation (platform mean topic mixture)")

    ax.set_xticks(np.arange(len(platforms)))
    ax.set_yticks(np.arange(len(platforms)))
    ax.set_xticklabels(platforms, rotation=90)
    ax.set_yticklabels(platforms)

    ax.set_title("Platform–Platform correlation heatmap")
    ax.set_xlabel("Platform")
    ax.set_ylabel("Platform")

    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"))
    plt.close(fig)


# =========================
# Main
# =========================
def main() -> None:
    set_academic_style()

    df = load_data()
    _, X, vocab, lda = train_global_lda(df)

    # exports
    export_topic_top_words(lda, vocab, topn=TOPN_EXPORT).to_csv(BASE / "lda_topic_top_words.csv", index=False)

    auto_df = build_auto_label_table(
        lda=lda,
        X_counts=X,
        vocab=vocab,
        topn_prob=TOPN_EXPORT,
        topm_rel=TOPM_RELEVANCE,
        lam=LAMBDA_RELEVANCE,
    )
    auto_df.to_csv(BASE / "lda_topic_auto_labels.csv", index=False)

    platform_mean, platform_topk = platform_topic_distribution(df, lda, X)
    platform_mean.to_csv(BASE / "platform_topic_distribution.csv", index=False)
    platform_topk.to_csv(BASE / "platform_top_topics.csv", index=False)

    # NEW: platform-platform correlation
    corr = compute_platform_correlation(platform_mean, top_platforms=TOP_PLATFORMS_FOR_CORR)
    corr.to_csv(BASE / "platform_platform_correlation.csv", index=True)

    # figures
    plot_topic_top_terms_grid(lda, X, vocab, auto_df, BASE / "fig_topic_top_terms_grid", topn=TOPN_PLOT)
    plot_platform_topk_topics_stacked(platform_topk, auto_df, BASE / "fig_platform_top3_topics",
                                      topk=TOPK_TOPICS_PER_PLATFORM, top_platforms=TOP_PLATFORMS_FOR_CORR)
    plot_platform_correlation_heatmap(corr, BASE / "fig_platform_correlation_heatmap")

    print("Done. Files written:")
    print("- lda_topic_top_words.csv")
    print("- lda_topic_auto_labels.csv")
    print("- platform_topic_distribution.csv")
    print("- platform_top_topics.csv")
    print("- platform_platform_correlation.csv")
    print("Figures:")
    print("- fig_topic_top_terms_grid.pdf/.png")
    print("- fig_platform_top3_topics.pdf/.png")
    print("- fig_platform_correlation_heatmap.pdf/.png")
    print("\nSanity checks:")
    print("Docs:", X.shape[0], "Vocab:", X.shape[1], "Topics:", lda.n_components)
    print(f"Platforms kept (>= {PLATFORM_MIN_DOCS} docs): {platform_mean.shape[0]}")
    print(f"Platforms shown in correlation heatmap: {corr.shape[0]}")


if __name__ == "__main__":
    main()
