"""Metrics used to compare models, with day-level bootstrap confidence intervals."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import RANDOM_STATE, TOP_K


def daily_pick_metrics(frame, k=TOP_K):
    """Measure how well the model's daily picks match the real top k.

    Each day, the model "picks" the k launches it scores highest.

    Args:
        frame: DataFrame with day, hit and score columns.
        k: Number of launches picked per day.

    Returns:
        Tuple (hit_rate_of_picks, share_of_hits_caught_in_top_2k): the share of
        the model's daily top-k picks that really finished top k, and the share
        of real hits that appear in the model's daily top 2k.
    """
    ranks = frame.groupby("day")["score"].rank(ascending=False, method="first")
    picks = frame.loc[ranks <= k, "hit"].mean()
    caught = frame.loc[frame["hit"] == 1].index
    recall = (ranks.loc[caught] <= 2 * k).mean()
    return picks, recall


def all_metrics(frame):
    """Compute every reported metric for one model on one period.

    Args:
        frame: DataFrame with day, hit and score columns.

    Returns:
        Dict with roc_auc, pr_auc, pick_hit_rate and hits_in_top10.
    """
    picks, recall = daily_pick_metrics(frame)
    return {
        "roc_auc": roc_auc_score(frame["hit"], frame["score"]),
        "pr_auc": average_precision_score(frame["hit"], frame["score"]),
        "pick_hit_rate": picks,
        "hits_in_top10": recall,
    }


def bootstrap(frame, n_boot=500, seed=RANDOM_STATE):
    """Estimate 95% confidence intervals by resampling whole days.

    Days are resampled (not single launches) because launches on the same day
    compete with each other and are not independent.

    Args:
        frame: DataFrame with day, hit and score columns.
        n_boot: Number of bootstrap resamples.
        seed: Random seed for reproducibility.

    Returns:
        Dict mapping each metric name to a (low, high) tuple.
    """
    rng = np.random.default_rng(seed)
    groups = {day: rows for day, rows in frame.groupby("day")}
    days = np.array(list(groups))
    samples = []
    for _ in range(n_boot):
        chosen = rng.choice(days, size=len(days), replace=True)
        parts = []
        for copy, day in enumerate(chosen):
            part = groups[day].copy()
            part["day"] = copy  # keep repeated days distinct for daily picks
            parts.append(part)
        samples.append(all_metrics(pd.concat(parts, ignore_index=True)))
    table = pd.DataFrame(samples)
    return {metric: (table[metric].quantile(0.025), table[metric].quantile(0.975)) for metric in table}
