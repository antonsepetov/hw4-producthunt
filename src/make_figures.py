"""Make the charts and error-analysis tables shown on the webpage.

Reads the files written by train_evaluate.py and writes PNG charts to
docs/figures/ and CSV tables to outputs/.

Usage:
    python src/make_figures.py
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import config  # noqa: E402

ACCENT = "#c2410c"
GREY = "#94a3b8"
DARK = "#0f172a"
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "figure.dpi": 150,
})

SHORT_NAMES = {
    "Random guess": "Random guess",
    "Rule: popular topics": "Rule: popular topics",
    "Rule: launch playbook": "Rule: launch playbook",
    "ML: gradient boosting (topics + timing, no text)": "ML: boosting (no text)",
    "ML: text model (TF-IDF + logistic regression)": "ML: text model",
    "ML: combined (text + boosting)": "ML: combined (final)",
}


def load(name):
    """Read one output CSV, stopping with a clear message if it is missing.

    Args:
        name: File name inside outputs/.

    Returns:
        DataFrame with the file's contents.
    """
    path = config.OUTPUTS_DIR / name
    if not path.exists():
        sys.exit(f"{path} not found. Run `python src/train_evaluate.py` first.")
    return pd.read_csv(path)


def model_comparison_chart(comparison):
    """Bar chart of how often each model's daily top-5 picks really hit top 5.

    Args:
        comparison: DataFrame from outputs/model_comparison.csv.
    """
    data = comparison.iloc[::-1]
    labels = data["model"].map(SHORT_NAMES)
    values = data["test_pick_hit_rate"] * 100
    errors = [values - data["test_pick_hit_rate_low"] * 100, data["test_pick_hit_rate_high"] * 100 - values]
    colors = [ACCENT if name.startswith("ML:") else GREY for name in data["model"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels, values, xerr=errors, color=colors, capsize=3, error_kw={"elinewidth": 1})
    for y, (value, high) in enumerate(zip(values, data["test_pick_hit_rate_high"] * 100)):
        ax.text(high + 0.6, y, f"{value:.0f}%", va="center", fontsize=10, color=DARK)
    ax.set_xlabel("Share of the model's daily top-5 picks that really finished top 5 (2024)")
    ax.set_title("ML picks are hits 1 in 5 times, vs 1 in 8 for the best rule")
    ax.set_xlim(0, max(values) + 6)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_comparison.png")
    plt.close(fig)


def words_chart(weights, n=15):
    """Side-by-side bars of the words that most raise and lower the score.

    Args:
        weights: DataFrame from outputs/word_weights.csv.
        n: Number of words shown on each side.
    """
    series = weights.set_index(weights.columns[0])["weight"]
    up, down = series.tail(n), series.head(n).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].barh([word.replace("_", " ") for word in down.index], down.values, color=GREY)
    axes[0].set_title("Words linked to flops")
    axes[1].barh([word.replace("_", " ") for word in up.index], up.values, color=ACCENT)
    axes[1].set_title("Words linked to hits")
    for ax in axes:
        ax.set_xlabel("Weight in the text model")
    fig.suptitle("What the text model learned from 2021-2023 launches", fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "words.png")
    plt.close(fig)


def decile_chart(predictions):
    """Hit rate in each tenth of 2024 launches, sorted by model score.

    Args:
        predictions: DataFrame from outputs/test_predictions.csv.

    Returns:
        DataFrame with the hit rate per score decile (also saved to outputs/).
    """
    ranks = predictions["final_score"].rank(method="first")
    predictions = predictions.assign(decile=pd.qcut(ranks, 10, labels=range(1, 11)))
    table = predictions.groupby("decile", observed=True)["hit"].agg(["mean", "size"]).reset_index()
    table.columns = ["decile", "hit_rate", "launches"]
    table.to_csv(config.OUTPUTS_DIR / "hit_rate_by_decile.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = [ACCENT if decile == 10 else GREY for decile in table["decile"]]
    ax.bar(table["decile"].astype(int), table["hit_rate"] * 100, color=colors)
    ax.axhline(predictions["hit"].mean() * 100, color=DARK, linestyle="--", linewidth=1)
    ax.text(1, predictions["hit"].mean() * 100 + 0.4, "average launch", fontsize=9)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("2024 launches grouped into tenths by model score (1 = lowest, 10 = highest)")
    ax.set_ylabel("Hit rate (%)")
    ax.set_title("Launches the model likes most are hits far more often")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "deciles.png")
    plt.close(fig)
    return table


def drift_chart(drift):
    """Model vs random-guess hit rate as Product Hunt got more crowded.

    Args:
        drift: DataFrame from outputs/drift.csv.
    """
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = range(len(drift))
    ax.plot(x, drift["pick_hit_rate"] * 100, marker="o", color=ACCENT, label="Model's daily top-5 picks")
    ax.plot(x, drift["hit_rate"] * 100, marker="o", color=GREY, label="Random guess")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{period}\n{per_day:.0f} launches/day"
                        for period, per_day in zip(drift["period"], drift["launches_per_day"])])
    ax.set_ylabel("Hit rate of picks (%)")
    ax.set_ylim(0, drift["pick_hit_rate"].max() * 100 + 5)
    ax.set_title("After 2024 the field got crowded and the model's edge shrank")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "drift.png")
    plt.close(fig)


def error_tables(predictions):
    """Save the biggest misses, false alarms and accuracy by main topic.

    Args:
        predictions: DataFrame from outputs/test_predictions.csv.
    """
    predictions = predictions.copy()
    predictions["model_rank_that_day"] = predictions.groupby("day")["final_score"].rank(ascending=False)
    columns = ["day", "name", "tagline", "votes_count", "day_rank", "model_rank_that_day", "launches_that_day"]
    misses = predictions[predictions["hit"] == 1].sort_values("model_rank_that_day", ascending=False)
    misses[columns].head(25).to_csv(config.OUTPUTS_DIR / "biggest_misses.csv", index=False)
    alarms = predictions[predictions["hit"] == 0].sort_values("final_score", ascending=False)
    alarms[columns].head(25).to_csv(config.OUTPUTS_DIR / "false_alarms.csv", index=False)

    predictions["main_topic"] = predictions["topic_slugs"].fillna("").str.split("|").str[0]
    rows = []
    for topic, part in predictions.groupby("main_topic"):
        if len(part) >= 800 and part["hit"].sum() >= 20:
            rows.append({"main_topic": topic, "launches": len(part), "hit_rate": part["hit"].mean(),
                         "roc_auc": roc_auc_score(part["hit"], part["final_score"])})
    pd.DataFrame(rows).sort_values("roc_auc").to_csv(config.OUTPUTS_DIR / "accuracy_by_topic.csv", index=False)


def main():
    """Build every chart and table."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    predictions = load("test_predictions.csv")
    model_comparison_chart(load("model_comparison.csv"))
    words_chart(load("word_weights.csv"))
    deciles = decile_chart(predictions)
    drift_chart(load("drift.csv"))
    error_tables(predictions)
    print(deciles.round(3).to_string(index=False))
    print(f"Saved charts to {config.FIGURES_DIR} and tables to {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
