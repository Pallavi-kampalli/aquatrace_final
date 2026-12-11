"""Data leakage detection and strict train/val/test splitting guards for AQUATRACE."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SEED,
    FORBIDDEN_LEAKAGE_COLUMNS,
    TRAIN_END_DATE,
    VAL_END_DATE,
)

POST_EVENT_RECOVERY_COLUMNS = {
    "recovery_rate_m_per_hour",
    "recovery_time_min",
    "recovery_threshold_fraction",
    "event_quality",
}


def assert_no_forbidden_features(
    feature_cols: Iterable[str],
    task_name: str = "model",
    allow_auth_status: bool = False,
    forbid_post_event_recovery: bool = False,
) -> None:
    """Raise ValueError if any target-leaking or identifier-leaking column is in feature_cols."""
    cols = list(feature_cols)
    forbidden = set(FORBIDDEN_LEAKAGE_COLUMNS)
    if allow_auth_status:
        forbidden.discard("extraction_authorization_status")

    bad = [c for c in cols if c in forbidden]
    suspicious = [
        c
        for c in cols
        if any(tok in c.lower() for tok in ("scenario_id", "event_id", "event_label", "target"))
        or ((not allow_auth_status) and ("authorization_status" in c.lower()))
    ]
    post_rec = [c for c in cols if forbid_post_event_recovery and c in POST_EVENT_RECOVERY_COLUMNS]
    violations = sorted(set(bad + suspicious + post_rec))
    if violations:
        raise ValueError(f"[LEAKAGE GUARD] Forbidden features detected in {task_name}: {violations}")


def make_chronological_masks(
    date_strings: pd.Series,
    train_end: str = TRAIN_END_DATE,
    val_end: str = VAL_END_DATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create strictly chronological train / validation / test boolean masks."""
    d = date_strings.astype(str).str.slice(0, 10)
    train_mask = (d <= train_end).to_numpy()
    val_mask = ((d > train_end) & (d <= val_end)).to_numpy()
    test_mask = (d > val_end).to_numpy()

    if train_mask.any() and val_mask.any():
        assert d[train_mask].max() < d[val_mask].min(), "Chronological overlap between train and val!"
    if val_mask.any() and test_mask.any():
        assert d[val_mask].max() < d[test_mask].min(), "Chronological overlap between val and test!"
    return train_mask, val_mask, test_mask


def get_leave_wells_out_holdout(
    wells_df: pd.DataFrame,
    holdout_per_region: int = 2,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[str], List[str]]:
    """Select stratified unseen borewells across all regions for Leave-Wells-Out evaluation."""
    rng = np.random.default_rng(seed + 101)
    holdout_wells: List[str] = []
    for _, grp in wells_df.groupby("region_id", sort=True):
        wids = sorted(grp["well_id"].tolist())
        chosen = rng.choice(wids, size=min(holdout_per_region, len(wids)), replace=False).tolist()
        holdout_wells.extend(chosen)
    holdout_set = set(holdout_wells)
    all_wells = sorted(wells_df["well_id"].tolist())
    train_wells = [w for w in all_wells if w not in holdout_set]
    assert set(train_wells).isdisjoint(holdout_set), "Train and holdout wells overlap!"
    return sorted(train_wells), sorted(holdout_wells)


def get_leave_region_out_holdout(
    wells_df: pd.DataFrame,
    holdout_region: str = "TG_REG_WEST",
) -> Tuple[List[str], List[str]]:
    """Split wells into training regions and one completely held-out region."""
    holdout_wells = sorted(wells_df.loc[wells_df["region_id"] == holdout_region, "well_id"].tolist())
    train_wells = sorted(wells_df.loc[wells_df["region_id"] != holdout_region, "well_id"].tolist())
    assert holdout_wells and train_wells, f"Invalid holdout_region={holdout_region}"
    assert set(train_wells).isdisjoint(set(holdout_wells))
    return train_wells, holdout_wells


def assert_disjoint_events(
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
    context: str = "split",
) -> None:
    """Ensure zero event_id overlap across train, validation, and test splits."""
    s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
    assert s_tr.isdisjoint(s_va), f"[LEAKAGE] {context}: event overlap train/val: {len(s_tr & s_va)}"
    assert s_tr.isdisjoint(s_te), f"[LEAKAGE] {context}: event overlap train/test: {len(s_tr & s_te)}"
    assert s_va.isdisjoint(s_te), f"[LEAKAGE] {context}: event overlap val/test: {len(s_va & s_te)}"


def assert_disjoint_record_keys(
    df: pd.DataFrame,
    key_cols: List[str],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    context: str = "records",
) -> None:
    """Ensure zero duplicate primary keys across train, validation, and test splits."""
    k_tr = set(map(tuple, df.loc[train_mask, key_cols].to_numpy()))
    k_va = set(map(tuple, df.loc[val_mask, key_cols].to_numpy()))
    k_te = set(map(tuple, df.loc[test_mask, key_cols].to_numpy()))
    assert k_tr.isdisjoint(k_va), f"[LEAKAGE] {context}: duplicate keys train/val"
    assert k_tr.isdisjoint(k_te), f"[LEAKAGE] {context}: duplicate keys train/test"
    assert k_va.isdisjoint(k_te), f"[LEAKAGE] {context}: duplicate keys val/test"


def run_all_leakage_checks(
    events_df: pd.DataFrame,
    fingerprint_df: pd.DataFrame,
    wells_df: pd.DataFrame,
    model_feature_registry: Dict[str, List[str]],
) -> Dict[str, object]:
    """Audit feature sets and train/val/test partitions for potential leakage."""
    results: Dict[str, object] = {"checks": []}

    # 1. Forbidden column check for every registered model
    for task_name, feat_cols in model_feature_registry.items():
        forbid_rec = task_name in ("event_classifier", "recovery_model")
        assert_no_forbidden_features(feat_cols, task_name=task_name, forbid_post_event_recovery=forbid_rec)
        results["checks"].append({"check": f"forbidden_features_{task_name}", "passed": True, "n_features": len(feat_cols)})

    # 2. Event-level chronological split disjointness
    tr_m, va_m, te_m = make_chronological_masks(events_df["event_start_time"])
    assert_disjoint_events(
        events_df.loc[tr_m, "event_id"],
        events_df.loc[va_m, "event_id"],
        events_df.loc[te_m, "event_id"],
        context="events_chronological",
    )
    results["checks"].append(
        {
            "check": "events_chronological_disjoint",
            "passed": True,
            "train_n": int(tr_m.sum()),
            "val_n": int(va_m.sum()),
            "test_n": int(te_m.sum()),
        }
    )

    # 3. Leave-wells-out disjointness
    tr_wells, te_wells = get_leave_wells_out_holdout(wells_df)
    lwo_tr = events_df["well_id"].isin(tr_wells)
    lwo_te = events_df["well_id"].isin(te_wells)
    assert_disjoint_events(
        events_df.loc[lwo_tr, "event_id"],
        [],
        events_df.loc[lwo_te, "event_id"],
        context="events_leave_wells_out",
    )
    results["checks"].append(
        {
            "check": "events_leave_wells_out_disjoint",
            "passed": True,
            "train_wells": len(tr_wells),
            "holdout_wells": len(te_wells),
        }
    )

    # 4. Daily fingerprint chronological disjointness
    f_tr, f_va, f_te = make_chronological_masks(fingerprint_df["observation_date"])
    assert_disjoint_record_keys(
        fingerprint_df,
        ["well_id", "observation_date"],
        f_tr,
        f_va,
        f_te,
        context="fingerprint_chronological",
    )
    results["checks"].append({"check": "fingerprint_chronological_disjoint", "passed": True})

    results["all_passed"] = all(c["passed"] for c in results["checks"])
    return results
