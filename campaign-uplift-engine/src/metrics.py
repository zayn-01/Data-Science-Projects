import numpy as np
import pandas as pd


def _validate_inputs(
    y_true: np.ndarray, uplift_scores: np.ndarray, treatment: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    scores = np.asarray(uplift_scores, dtype=float)
    raw_treatment = np.asarray(treatment)

    if y.ndim != 1 or scores.ndim != 1 or raw_treatment.ndim != 1:
        raise ValueError("Outcomes, uplift scores, and treatment must be one-dimensional.")
    if not (len(y) == len(scores) == len(raw_treatment)) or len(y) == 0:
        raise ValueError("Inputs must have equal, non-zero lengths.")
    if not np.isfinite(y).all() or not np.isfinite(scores).all():
        raise ValueError("Outcomes and uplift scores must contain only finite values.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Outcomes must be binary values (0 or 1).")
    if not np.isin(raw_treatment, [0, 1]).all():
        raise ValueError("Treatment must be binary values (0 or 1).")
    treated = raw_treatment.astype(int)
    if len(np.unique(treated)) != 2:
        raise ValueError("Both treatment and control observations are required.")
    return y, scores, treated


def _area(curve: np.ndarray) -> float:
    return float(np.sum((curve[:-1] + curve[1:]) / 2.0))


def compute_uplift_metrics(
    y_true: np.ndarray, uplift_scores: np.ndarray, treatment: np.ndarray
) -> dict[str, float | np.ndarray]:
    """Measure ranked uplift using randomized treatment/control outcomes."""
    y, scores, treated = _validate_inputs(y_true, uplift_scores, treatment)
    order = np.argsort(-scores, kind="stable")
    y_sorted = y[order]
    t_sorted = treated[order]

    n_treated = np.cumsum(t_sorted == 1)
    n_control = np.cumsum(t_sorted == 0)
    y_treated = np.cumsum((y_sorted == 1) & (t_sorted == 1))
    y_control = np.cumsum((y_sorted == 1) & (t_sorted == 0))

    control_adjustment = np.divide(
        n_treated,
        n_control,
        out=np.zeros_like(n_treated, dtype=float),
        where=n_control > 0,
    )
    qini = y_treated - y_control * control_adjustment
    rate_treated = np.divide(
        y_treated,
        n_treated,
        out=np.zeros_like(y_treated, dtype=float),
        where=n_treated > 0,
    )
    rate_control = np.divide(
        y_control,
        n_control,
        out=np.zeros_like(y_control, dtype=float),
        where=n_control > 0,
    )
    selected_count = np.arange(1, len(y) + 1)
    uplift_curve = (rate_treated - rate_control) * selected_count

    qini_curve = np.concatenate(([0.0], qini))
    uplift_curve = np.concatenate(([0.0], uplift_curve))
    random_qini = np.linspace(0.0, qini_curve[-1], len(y) + 1)
    random_auuc = np.linspace(0.0, uplift_curve[-1], len(y) + 1)
    scale = float(len(y) ** 2)

    k30 = max(1, int(np.ceil(0.30 * len(y))))
    final_qini = float(qini_curve[-1])
    return {
        "qini_auc": _area(qini_curve - random_qini) / scale,
        "auuc": _area(uplift_curve - random_auuc) / scale,
        "uplift_at_30": float(rate_treated[k30 - 1] - rate_control[k30 - 1]),
        "incremental_visits_at_30": float(qini_curve[k30]),
        "final_incremental_visits": final_qini,
        "qini_curve": qini_curve,
        "random_qini": random_qini,
    }


def compute_decile_table(
    y_true: np.ndarray, uplift_scores: np.ndarray, treatment: np.ndarray
) -> pd.DataFrame:
    """Summarize observed uplift in ten ranked groups; D1 is highest predicted lift."""
    y, scores, treated = _validate_inputs(y_true, uplift_scores, treatment)
    if len(y) < 10:
        raise ValueError("At least 10 rows are required to form ten uplift deciles.")
    labels = [f"D{i}" for i in range(1, 11)]
    frame = pd.DataFrame({"y": y, "t": treated, "uplift": scores})
    ranks = frame["uplift"].rank(method="first", ascending=False)
    frame["decile"] = pd.qcut(ranks, q=10, labels=labels)

    rows = []
    for label, group in frame.groupby("decile", observed=False, sort=False):
        treated_y = group.loc[group["t"] == 1, "y"]
        control_y = group.loc[group["t"] == 0, "y"]
        treated_rate = float(treated_y.mean()) if not treated_y.empty else np.nan
        control_rate = float(control_y.mean()) if not control_y.empty else np.nan
        rows.append(
            {
                "decile": label,
                "customers": int(len(group)),
                "pred_uplift": float(group["uplift"].mean()),
                "treated_visit_rate": treated_rate,
                "control_visit_rate": control_rate,
                "actual_uplift": (
                    treated_rate - control_rate
                    if np.isfinite(treated_rate) and np.isfinite(control_rate)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows).set_index("decile").reindex(labels).reset_index()


def bootstrap_uplift_intervals(
    y_true: np.ndarray,
    uplift_scores: np.ndarray,
    treatment: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> dict[str, float | int | list[dict[str, float]]]:
    """Estimate 95% ranking and top-k policy intervals by profile-group resampling."""
    y, scores, treated = _validate_inputs(y_true, uplift_scores, treatment)
    group_ids = np.asarray(groups)
    if group_ids.ndim != 1 or len(group_ids) != len(y):
        raise ValueError("groups must be one-dimensional and match the observation count.")
    if pd.isna(group_ids).any():
        raise ValueError("groups must not contain missing values.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")

    frame = pd.DataFrame({"group": group_ids, "treatment": treated})
    group_treatment = frame.groupby("group", sort=False)["treatment"].agg(
        has_control=lambda values: bool((values == 0).any()),
        has_treated=lambda values: bool((values == 1).any()),
    )
    group_ids_by_stratum: dict[int, np.ndarray] = {}
    for group_id, row in group_treatment.iterrows():
        stratum = int(row["has_control"]) + 2 * int(row["has_treated"])
        group_ids_by_stratum.setdefault(stratum, []).append(group_id)
    group_ids_by_stratum = {
        stratum: np.asarray(values)
        for stratum, values in group_ids_by_stratum.items()
    }

    rows_by_group = {
        group_id: np.flatnonzero(group_ids == group_id)
        for group_id in group_treatment.index
    }
    rng = np.random.default_rng(random_state)
    qini_values: list[float] = []
    uplift_values: list[float] = []
    fractions = np.arange(0.05, 1.01, 0.05)
    policy_values: dict[float, list[float]] = {
        round(float(fraction), 2): [] for fraction in fractions
    }
    policy_gain_values: dict[float, list[float]] = {
        round(float(fraction), 2): [] for fraction in fractions
    }

    for _ in range(n_bootstrap):
        sampled_groups = np.concatenate(
            [
                rng.choice(values, size=len(values), replace=True)
                for values in group_ids_by_stratum.values()
            ]
        )
        sampled_rows = np.concatenate(
            [rows_by_group[group_id] for group_id in sampled_groups]
        )
        sampled_rows = sampled_rows[rng.permutation(len(sampled_rows))]
        sampled_metrics = compute_uplift_metrics(
            y[sampled_rows],
            scores[sampled_rows],
            treated[sampled_rows],
        )
        qini_values.append(float(sampled_metrics["qini_auc"]))
        uplift_values.append(float(sampled_metrics["uplift_at_30"]))
        curve = sampled_metrics["qini_curve"]
        random_curve = sampled_metrics["random_qini"]
        for fraction in fractions:
            selected = max(1, int(np.ceil(float(fraction) * len(sampled_rows))))
            fraction_key = round(float(fraction), 2)
            scale_to_holdout = len(y) / len(sampled_rows)
            policy_values[fraction_key].append(
                float(curve[selected] * scale_to_holdout)
            )
            policy_gain_values[fraction_key].append(
                float(
                    (curve[selected] - random_curve[selected])
                    * scale_to_holdout
                )
            )

    return {
        "qini_auc_ci_low": float(np.quantile(qini_values, 0.025)),
        "qini_auc_ci_high": float(np.quantile(qini_values, 0.975)),
        "uplift_at_30_ci_low": float(np.quantile(uplift_values, 0.025)),
        "uplift_at_30_ci_high": float(np.quantile(uplift_values, 0.975)),
        "policy_intervals": [
            {
                "target_fraction": fraction,
                "incremental_visits_ci_low": float(np.quantile(values, 0.025)),
                "incremental_visits_ci_high": float(np.quantile(values, 0.975)),
                "incremental_visits_vs_random_ci_low": float(
                    np.quantile(policy_gain_values[fraction], 0.025)
                ),
                "incremental_visits_vs_random_ci_high": float(
                    np.quantile(policy_gain_values[fraction], 0.975)
                ),
            }
            for fraction, values in policy_values.items()
        ],
        "bootstrap_replicates": len(qini_values),
    }
