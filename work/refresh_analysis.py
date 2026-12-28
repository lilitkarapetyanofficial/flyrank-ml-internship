"""Reproduce the FlyRank starter-sample content-review experiment."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIELDS = [
    "client_id", "days_since_last_update", "ctr", "avg_position",
    "position_tier", "trend_direction", "word_count", "content_age_days",
]
SELECTED_NUMBERS = ["days_since_last_update", "avg_position", "word_count", "content_age_days"]
FEATURES = SELECTED_NUMBERS + ["ctr_gap"]


def project_root():
    here = Path.cwd().resolve()
    for directory in [here, *here.parents]:
        if (directory / "data/raw/content_refresh_anonymized.csv").exists():
            return directory
    raise FileNotFoundError("Open the notebook from your FlyRank repo with its bundled starter CSV.")


def dataset(path=None):
    default_path = project_root() / "data/raw/content_refresh_anonymized.csv" if path is None else Path(path)
    frame = pd.read_csv(default_path, usecols=FIELDS)
    usable = frame["client_id"].notna() & frame["trend_direction"].isin(["down", "stable", "flat", "up"])
    rejected = int((~usable).sum())
    frame = frame.loc[usable].copy().reset_index(drop=True)
    frame["avg_position"] = frame["avg_position"].where(frame["avg_position"] > 0)
    frame["client_id"] = pd.factorize(frame["client_id"], sort=False)[0]
    frame["observed_decline"] = (frame["trend_direction"] == "down").astype(int)
    return frame, rejected


def percentile(train_values, values):
    reference = np.sort(np.asarray(train_values, dtype=float))
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    return np.minimum((left + right + 1) / (2 * len(reference)), 1)


def prepare(train, val):
    medians = train.groupby("position_tier", observed=True)["ctr"].median()
    overall_ctr = train["ctr"].median()
    overall_age = train["days_since_last_update"].median()

    def features(part):
        x = part[SELECTED_NUMBERS].copy()
        expected_ctr = part["position_tier"].map(medians).fillna(overall_ctr)
        x["ctr_gap"] = (expected_ctr - part["ctr"]).clip(lower=0)
        return x

    x_train, x_val = features(train), features(val)
    baseline = percentile(
        x_train["days_since_last_update"].fillna(overall_age),
        x_val["days_since_last_update"].fillna(overall_age),
    ) + percentile(x_train["ctr_gap"].fillna(0), x_val["ctr_gap"].fillna(0))
    return x_train, x_val, baseline


def measurements(truth, score):
    order = np.argsort(-np.asarray(score), kind="stable")
    observed = np.asarray(truth)
    return {
        "p20": float(observed[order[:20]].mean()),
        "p50": float(observed[order[:50]].mean()),
        "ap": float(average_precision_score(observed, score)),
        "roc_auc": float(roc_auc_score(observed, score)),
        "prevalence": float(observed.mean()),
        "n": int(len(observed)),
    }


def evaluate_split(frame, train_index, val_index, features=FEATURES):
    train, val = frame.iloc[train_index], frame.iloc[val_index]
    x_train, x_val, baseline = prepare(train, val)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=500, random_state=17))
    model.fit(x_train[features], train["observed_decline"])
    probability = model.predict_proba(x_val[features])[:, 1]
    output = pd.DataFrame({
        "decline": val["observed_decline"].to_numpy(), "rule": baseline,
        "model": probability, "age": x_val["days_since_last_update"].to_numpy(),
        "gap": x_val["ctr_gap"].to_numpy(), "position": x_val["avg_position"].to_numpy(),
        "tier": val["position_tier"].to_numpy(),
    }, index=val.index)
    results = {
        key: measurements(output["decline"], output[key]) for key in ["rule", "model"]
    }
    results["train_groups"] = int(train["client_id"].nunique())
    results["test_groups"] = int(val["client_id"].nunique())
    results["overlap_groups"] = len(set(train["client_id"]) & set(val["client_id"]))
    coefficients = dict(zip(features, model[-1].coef_[0].round(4)))
    return results, output, coefficients


def group_holdout(frame):
    train, valid = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=17).split(
        frame, frame["observed_decline"], frame["client_id"]))
    results, scores, coef = evaluate_split(frame, train, valid)
    assert results["overlap_groups"] == 0
    return results, scores, coef


def cross_validate(frame, grouped, features=FEATURES):
    if grouped:
        split = GroupKFold(n_splits=5).split(frame, frame["observed_decline"], frame["client_id"])
    else:
        split = StratifiedKFold(n_splits=5, shuffle=True, random_state=17).split(frame, frame["observed_decline"])
    folds = []
    all_scores = []
    for fold, (train, valid) in enumerate(split, 1):
        metrics, scores, _ = evaluate_split(frame, train, valid, features)
        if grouped:
            assert metrics["overlap_groups"] == 0
        folds.append(metrics)
        all_scores.append(scores.assign(fold=fold))
    names = ["p20", "p50", "ap", "roc_auc", "prevalence"]
    average = {
        method: {metric: float(np.mean([fold[method][metric] for fold in folds])) for metric in names}
        for method in ["rule", "model"]
    }
    return {"folds": folds, "mean": average}, pd.concat(all_scores).sort_index()


def failure_examples(scores):
    high = scores.loc[scores["decline"] == 0].nlargest(2, "model")
    low = scores.loc[scores["decline"] == 1].nsmallest(2, "model")
    examples = []
    for kind, records in [("high score, no down label", high), ("low score, down label", low)]:
        for row in records.itertuples():
            examples.append({"error": kind, "score": round(row.model, 3),
                             "staleness_days": None if pd.isna(row.age) else int(row.age),
                             "ctr_gap_points": None if pd.isna(row.gap) else round(row.gap, 2)})
    return examples


def review_queue(scores, use_model):
    method = "model" if use_model else "rule"
    selected = scores.sort_values(method, ascending=False, kind="stable").copy()
    has_gap = selected["gap"].gt(0)
    old = selected["age"].ge(90)
    selected["reason_code"] = np.select(
        [old & has_gap, old, has_gap, selected["age"].isna() | selected["gap"].isna()],
        ["STALE_CTR_GAP", "STALE_ONLY", "CTR_GAP_ONLY", "MISSING_SIGNALS"],
        default="MONITOR_OR_REVIEW",
    )
    selected["review_action"] = selected["reason_code"].map({
        "STALE_CTR_GAP": "Review freshness and title or snippet together",
        "STALE_ONLY": "Check substantive update and seasonal context",
        "CTR_GAP_ONLY": "Check snippet match and compare pages at similar positions",
        "MISSING_SIGNALS": "Request supporting measurements before recommendation",
        "MONITOR_OR_REVIEW": "Monitor and verify any model-based suggestion",
    })
    selected["rank"] = np.arange(1, len(selected) + 1)
    selected["review_score"] = selected[method]
    return selected[["rank", "review_score", "reason_code", "review_action"]]


def write_metrics(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
