"""Recommend the best model and a reference dataset from benchmark results.

Why not simply "pick the best dataset"?
    A dataset is not an option we choose between: Wang2016 is easier than
    MAMEM3 because it used research-grade electrodes, so it would always "win"
    without telling us anything about the EPOC. Instead we

    1. choose the best MODEL across all datasets, giving more weight to
       datasets that look like our hardware; and
    2. name a REFERENCE DATASET: the most EPOC-like dataset, whose results we
       should trust most when predicting real-world performance.

How the best model is chosen (kept simple so it can be explained):
    * A "scenario" is one combination of dataset + channel set + window length
      + number of targets. Only channel sets the EPOC can provide are used.
    * In each scenario, every model gets a score based on its ITR. A model
      whose accuracy reaches ``min_acc`` always beats one that does not (too
      inaccurate to be usable), and models are ordered by ITR within each
      group, so a ranking exists even when nobody is usable. A model that
      failed to run is placed last.
    * Models are ranked within each scenario (1 = best).
    * Each model's final score is its weighted average rank over all
      scenarios, with scenario weight = dataset weight. Lower is better.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config

SCENARIO = ["dataset", "channels", "window_s", "n_classes"]

# Added to the score of every usable model so that it outranks any unusable
# one, whatever their ITRs are (ITR is at most a few hundred bits/min).
USABLE_BONUS = 1e6


@dataclass
class Recommendation:
    """Everything the recommendation produced."""

    best_model: str
    reference_dataset: str
    model_ranking: pd.DataFrame     # one row per model, best first
    dataset_summary: pd.DataFrame   # one row per dataset
    best_config: pd.Series          # best channel set / window / targets of the best model
    min_acc: float

    def summary(self) -> str:
        """Short human-readable verdict."""
        c = self.best_config
        setting_dataset = str(c["dataset"]) if "dataset" in c.index else self.reference_dataset
        fallback_note = ""
        if setting_dataset != self.reference_dataset:
            fallback_note = (
                f"\nThe winning model had no successful result on the reference dataset; "
                f"showing its best available setting on {setting_dataset} instead."
            )
        return (
            f"Recommended model: {self.best_model}\n"
            f"Reference dataset (most EPOC-like): {self.reference_dataset}\n"
            f"Best setting for {self.best_model} on {setting_dataset}: "
            f"{c['channels']}, {c['window_s']:g} s window, {int(c['n_classes'])} targets "
            f"-> accuracy {c['acc']:.2f}, ITR {c['itr']:.1f} bits/min\n"
            f"(models below {self.min_acc:.0%} accuracy are scored as unusable)"
            f"{fallback_note}"
        )


def _scenario_table(results: pd.DataFrame, allowed_channel_sets: Optional[List[str]]) -> pd.DataFrame:
    """Average the per-subject results into one row per (scenario, model)."""
    ok = results[results["error"].fillna("") == ""].dropna(subset=["acc"])
    if allowed_channel_sets:
        ok = ok[ok["channels"].isin(allowed_channel_sets)]
    if ok.empty:
        raise ValueError("no usable results to recommend from (check channel sets and errors)")
    return ok.groupby(SCENARIO + ["model"], as_index=False).agg(acc=("acc", "mean"), itr=("itr", "mean"))


def _add_score(table: pd.DataFrame, min_acc: float) -> pd.DataFrame:
    """Score = ITR, plus a large bonus when accuracy reaches ``min_acc``."""
    bonus = np.where(table["acc"] >= min_acc, USABLE_BONUS, 0.0)
    return table.assign(score=table["itr"] + bonus)


def _rank_models(table: pd.DataFrame, all_models: List[str], min_acc: float) -> pd.DataFrame:
    """Rank the models inside every scenario. Returns (scenario x model) ranks."""
    table = _add_score(table, min_acc)
    scores = table.pivot_table(index=SCENARIO, columns="model", values="score")
    # Missing model/scenario results receive the lowest score and rank last.
    scores = scores.reindex(columns=all_models).fillna(-1.0)  # failed/missing model = last place
    return scores.rank(axis=1, ascending=False, method="average")


def recommend(results: pd.DataFrame, cfg: Config) -> Recommendation:
    """Pick the best model and reference dataset (see the module docstring)."""
    if not np.isfinite(cfg.min_acc) or not 0 <= cfg.min_acc <= 1:
        raise ValueError("minimum accuracy must be finite and between 0 and 1")
    table = _scenario_table(results, cfg.epoc_channel_sets)
    # Include models observed in the results, even if a run failed for every setting.
    all_models = sorted(results["model"].unique())
    ranks = _rank_models(table, all_models, cfg.min_acc)

    # Weighted average rank over scenarios; scenario weight = its dataset's weight.
    datasets = ranks.index.get_level_values("dataset")
    weights = np.array([cfg.dataset_weights.get(d, 1.0) for d in datasets])
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("dataset weights used for recommendation must be finite and non-negative")
    total_weight = weights.sum()
    if not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("recommended datasets must have a positive finite total weight")
    mean_rank = ranks.mul(weights, axis=0).sum() / total_weight

    per_model = table.groupby("model").agg(
        mean_acc=("acc", "mean"), mean_itr=("itr", "mean"),
    )
    # Count failed runs as unusable rather than omitting them from the share denominator.
    scenario_results = results
    if cfg.epoc_channel_sets:
        scenario_results = scenario_results[
            scenario_results["channels"].isin(cfg.epoc_channel_sets)
        ]
    run_ok = scenario_results["error"].fillna("").eq("") & scenario_results["acc"].notna()
    scenario_runs = scenario_results.assign(_run_ok=run_ok).groupby(SCENARIO + ["model"]).agg(
        acc=("acc", "mean"),
        all_runs_ok=("_run_ok", "all"),
    )
    scenario_usable = scenario_runs["all_runs_ok"] & (scenario_runs["acc"] >= cfg.min_acc)
    usable_share = scenario_usable.groupby(level="model").mean()
    per_model["usable_share"] = usable_share
    ranking = (per_model.assign(weighted_rank=mean_rank).reindex(all_models)
               .sort_values(["weighted_rank", "mean_itr"], ascending=[True, False])
               .round(3).reset_index())
    # Models with no successful runs still appear in the ranking with zero usable scenarios.
    ranking["usable_share"] = ranking["usable_share"].fillna(0.0)
    best_model = str(ranking.iloc[0]["model"])

    dataset_summary = _summarize_datasets(ranks, table, mean_rank, cfg)
    reference = str(dataset_summary.iloc[0]["dataset"])

    # Best setting of the winning model on the reference dataset.
    mine = table[(table["model"] == best_model) & (table["dataset"] == reference)]
    if mine.empty:
        # Keep the overall winner and reference dataset, but don't index an empty result set.
        mine = table[table["model"] == best_model]
    if mine.empty:
        raise ValueError(f"recommended model {best_model!r} has no successful benchmark results")
    mine = _add_score(mine, cfg.min_acc)
    best_config = mine.sort_values(["score", "acc"], ascending=False).iloc[0]

    return Recommendation(best_model, reference, ranking, dataset_summary, best_config, cfg.min_acc)


def _summarize_datasets(ranks: pd.DataFrame, table: pd.DataFrame, overall_rank: pd.Series,
                        cfg: Config) -> pd.DataFrame:
    """One row per dataset. Sorted so the first row is the reference dataset:
    highest weight first, ties broken by how well the dataset's model ranking
    agrees with the overall ranking (Spearman correlation)."""
    rows: List[Dict] = []
    for name, group in ranks.groupby(level="dataset"):
        dataset_rank = group.mean()
        # Spearman is undefined if either ranking is constant (e.g. everything tied).
        comparable = dataset_rank.nunique() > 1 and overall_rank.nunique() > 1
        # Use rank agreement only when both rankings vary enough for correlation to be meaningful.
        agreement = dataset_rank.corr(overall_rank, method="spearman") if comparable else np.nan
        sub = table[table["dataset"] == name]
        rows.append(dict(
            dataset=name,
            weight=cfg.dataset_weights.get(name, 1.0),
            best_model_here=str(dataset_rank.idxmin()),
            mean_acc_all_models=round(float(sub["acc"].mean()), 3),
            rank_agreement=round(float(agreement), 3) if agreement == agreement else np.nan,
        ))
    out = pd.DataFrame(rows)
    return (out.assign(_agree=out["rank_agreement"].fillna(-2))
               .sort_values(["weight", "_agree"], ascending=False)
               .drop(columns="_agree").reset_index(drop=True))
