"""Train every model, choose settings on validation, and evaluate once on 2024.

Process:
    1. Tune the text model and the boosted model on the validation period
       (Jul-Dec 2023), training on 2021 to Jun 2023.
    2. Fit the combined model's blending weights on the validation period.
    3. Pick the final model by validation PR-AUC.
    4. Score every model once on the untouched 2024 test year, with 95%
       bootstrap confidence intervals.
    5. Check how the final model holds up in 2025-2026, after Product Hunt
       changed how launches are featured.

Usage:
    python src/train_evaluate.py
"""

import pickle
import sys

import numpy as np
import pandas as pd

import config
from evaluate import all_metrics, bootstrap
from models import BoostedModel, CombinedModel, PlaybookBaseline, TextModel, TopicRateBaseline


def load_splits():
    """Load the prepared launches and split them by period.

    Returns:
        Dict mapping train, valid, test and drift to DataFrames.
    """
    if not config.LAUNCHES_PKL.exists():
        sys.exit("Prepared data not found. Run `python src/prepare.py` first.")
    data = pd.read_pickle(config.LAUNCHES_PKL)
    return {name: part.reset_index(drop=True) for name, part in data.groupby("split")}


def evaluate(model, data):
    """Score a model on a period and compute its metrics.

    Args:
        model: Fitted model with a score method.
        data: DataFrame with day and hit columns.

    Returns:
        Tuple (metrics dict, DataFrame with day, hit and score columns).
    """
    frame = data[["day", "hit"]].copy()
    frame["score"] = model.score(data)
    return all_metrics(frame), frame


def tune(splits):
    """Try a few settings for each ML model and keep the best on validation.

    Args:
        splits: Dict of DataFrames from load_splits.

    Returns:
        Tuple (best TextModel, best BoostedModel, DataFrame of tuning results).
    """
    rows, best = [], {}
    candidates = [TextModel(C=c) for c in (0.25, 0.5, 1.0, 2.0)] + \
                 [BoostedModel(learning_rate=lr) for lr in (0.03, 0.06, 0.1)]
    for model in candidates:
        setting = f"C={model.C}" if isinstance(model, TextModel) else f"learning_rate={model.learning_rate}"
        model.fit(splits["train"])
        metrics, _ = evaluate(model, splits["valid"])
        rows.append({"model": model.name, "setting": setting, **metrics})
        print(f"  {model.name:50s} {setting:20s} valid PR-AUC {metrics['pr_auc']:.3f}")
        kind = type(model).__name__
        if kind not in best or metrics["pr_auc"] > best[kind][0]:
            best[kind] = (metrics["pr_auc"], model)
    return best["TextModel"][1], best["BoostedModel"][1], pd.DataFrame(rows)


class RandomGuess:
    """Reference point: scores launches at random."""

    name = "Random guess"

    def score(self, data):
        """Return random scores.

        Args:
            data: DataFrame of launches.

        Returns:
            NumPy array of uniform random numbers.
        """
        return np.random.default_rng(config.RANDOM_STATE).random(len(data))


def main():
    """Run the full training and evaluation and save results to outputs/."""
    splits = load_splits()
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Tuning on the validation period (Jul-Dec 2023)...")
    text_model, boosted_model, tuning = tune(splits)
    tuning.to_csv(config.OUTPUTS_DIR / "tuning.csv", index=False)

    combined = CombinedModel(text_model, boosted_model).fit(splits["valid"])
    models = [
        RandomGuess(),
        TopicRateBaseline().fit(splits["train"]),
        PlaybookBaseline().fit(splits["train"]),
        boosted_model,
        text_model,
        combined,
    ]

    print("\nComparing models...")
    rows, test_scores = [], splits["test"].copy()
    for model in models:
        valid_metrics, _ = evaluate(model, splits["valid"])
        test_metrics, frame = evaluate(model, splits["test"])
        intervals = bootstrap(frame)
        test_scores[model.name] = frame["score"].to_numpy()
        row = {"model": model.name}
        row.update({f"valid_{key}": value for key, value in valid_metrics.items()})
        row.update({f"test_{key}": value for key, value in test_metrics.items()})
        for key, (low, high) in intervals.items():
            row[f"test_{key}_low"], row[f"test_{key}_high"] = low, high
        rows.append(row)
        print(f"  {model.name:50s} valid PR-AUC {valid_metrics['pr_auc']:.3f} | test PR-AUC "
              f"{test_metrics['pr_auc']:.3f}  ROC-AUC {test_metrics['roc_auc']:.3f}  "
              f"daily-pick hit rate {test_metrics['pick_hit_rate']:.3f}")
    comparison = pd.DataFrame(rows)
    comparison.to_csv(config.OUTPUTS_DIR / "model_comparison.csv", index=False)

    ml_rows = comparison[comparison["model"].str.startswith("ML:")]
    final_name = ml_rows.sort_values("valid_pr_auc", ascending=False)["model"].iloc[0]
    final = next(model for model in models if model.name == final_name)
    print(f"\nFinal model (best validation PR-AUC): {final_name}")

    keep = ["name", "tagline", "description", "topic_slugs", "launched_at", "day",
            "votes_count", "day_rank", "launches_that_day", "hit", "ph_url"]
    test_scores["final_score"] = test_scores[final_name]
    test_scores[keep + [model.name for model in models[1:]] + ["final_score"]].to_csv(
        config.OUTPUTS_DIR / "test_predictions.csv", index=False)

    drift = splits["drift"].copy()
    drift["period"] = drift["launched_at"].dt.year.astype(str) + "-H" + \
        np.where(drift["launched_at"].dt.month <= 6, "1", "2")
    drift_rows = []
    for label, part in [("2024 (test)", splits["test"])] + list(drift.groupby("period")):
        metrics, _ = evaluate(final, part)
        drift_rows.append({"period": label, "launches": len(part), "launches_per_day": len(part) / part["day"].nunique(),
                           "hit_rate": part["hit"].mean(), **metrics})
    pd.DataFrame(drift_rows).to_csv(config.OUTPUTS_DIR / "drift.csv", index=False)
    print(pd.DataFrame(drift_rows).round(3).to_string(index=False))

    text_model.word_weights().to_csv(config.OUTPUTS_DIR / "word_weights.csv", header=["weight"])
    with open(config.MODELS_DIR / "final_model.pkl", "wb") as handle:
        pickle.dump({"name": final_name, "model": final,
                     "base_rate": splits["train"]["hit"].mean(),
                     "test_scores": test_scores["final_score"].to_numpy()}, handle)
    print(f"Saved results to {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
