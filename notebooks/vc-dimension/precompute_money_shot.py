"""Precompute the §10.5 integrative four-panel "money shot".

Outputs (dual-written):
  integrative_monte_carlo.json: {
    config: { seed, replicates, n_test, sample_sizes, ... },
    panel_a_growth: { half_plane: [...], rectangle: [...] },
    panel_b_ftsl_vs_empirical: { half_plane: [...], rectangle: [...] },
    panel_c_sample_complexity: { ... },
    panel_d_rademacher_at_n_20: { half_plane: {...}, rectangle: {...} }
  }

This script reproduces notebook cell 81 (01_vc_dimension.ipynb, §10.5) exactly:
the same single `rng_main = default_rng(20260513)` stream consumed in the same
order, the same ERM fits, the same grids and replicate counts. Panel B stores
the worst-case gap over B = 30 replicates; Panel C uses the notebook's 30-point
log grid on [30, 2000] with 50 trials per n; Panel D uses the notebook's
half-plane angle sweep. `main()` asserts the result against the numbers the
notebook cell prints, so the widget and the article's figure come from one run.

Runtime: ~1–2 min on a 2020-era laptop (Protocol 3 dominates).
"""
from __future__ import annotations

import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import comb
from sklearn.svm import LinearSVC

SEED = 20260513
SLUG = "vc-dimension"
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [
    REPO_ROOT / "src" / "data" / "sampleData" / SLUG,
    REPO_ROOT / "public" / "sample-data" / SLUG,
]

# Numbers printed by notebook cell 81 (the published figure's run).
NOTEBOOK_PROTOCOL_1 = [(5, 22, 26, 23, 31), (10, 92, 176, 136, 386),
                       (15, 212, 576, 602, 1941), (20, 382, 1351, 1744, 6196)]
NOTEBOOK_PROTOCOL_2_HP = [0.094, 0.052, 0.032, 0.017, 0.007, 0.003]
NOTEBOOK_PROTOCOL_2_RECT = [0.164, 0.156, 0.073, 0.030, 0.021, 0.014]
NOTEBOOK_PROTOCOL_3 = {0.10: (30, 72), 0.05: (54, 148), 0.02: (171, 352)}
NOTEBOOK_PROTOCOL_4 = {"hp": 0.2644, "rect": 0.2961}


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"non-finite float in payload: {obj}")
        return obj
    return obj


# -----------------------------------------------------------------------------
# Helpers copied from the notebook (cells 25, 50, 58, 75, 81).
# -----------------------------------------------------------------------------


def pi_halfplane(n: int) -> int:
    return n * n - n + 2 if n >= 1 else 1


def rectangle_realizes(S: np.ndarray, target: np.ndarray) -> bool:
    T_mask = target.astype(bool)
    if not T_mask.any():
        return True
    T_pts = S[T_mask]
    box_min = T_pts.min(axis=0)
    box_max = T_pts.max(axis=0)
    not_T = S[~T_mask]
    if not_T.size == 0:
        return True
    inside = np.all((not_T >= box_min) & (not_T <= box_max), axis=1)
    return not inside.any()


def realized_labelings_rectangle(S: np.ndarray) -> list[np.ndarray]:
    n = S.shape[0]
    realized = []
    for t in itertools.product([0, 1], repeat=n):
        t_arr = np.asarray(t, dtype=int)
        if rectangle_realizes(S, t_arr):
            realized.append(t_arr)
    return realized


def sauer_shelah_bound(n: int, d: int) -> int:
    return int(sum(comb(n, i, exact=True) for i in range(d + 1)))


def ftsl_bound(n: int, d: int, delta: float = 0.05) -> float:
    return float(np.sqrt(8.0 * (d * np.log(2 * np.e * n / d) + np.log(4.0 / delta)) / n))


def n_realizable(eps: float, d: int, delta: float) -> float:
    return 8.0 * (d * np.log(2 * np.e / eps) + np.log(2 / delta)) / eps


def half_plane_data(n: int, rng: np.random.Generator):
    X = rng.uniform(0.0, 1.0, size=(n, 2))
    y = (X[:, 1] > X[:, 0] + 0.2).astype(int)
    return X, y


def rectangle_data(n: int, rng: np.random.Generator):
    X = rng.uniform(0.0, 1.0, size=(n, 2))
    y = ((X[:, 0] >= 0.3) & (X[:, 0] <= 0.7) &
         (X[:, 1] >= 0.3) & (X[:, 1] <= 0.7)).astype(int)
    return X, y


def erm_halfplane(X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LinearSVC(C=1e6, max_iter=10000, dual="auto", tol=1e-6).fit(X, y)
    return clf


def erm_rectangle(X, y):
    if y.sum() == 0:
        return (np.array([1.5, 1.5]), np.array([2.0, 2.0]))
    X_pos = X[y == 1]
    return (X_pos.min(axis=0), X_pos.max(axis=0))


def predict_rectangle(box, X):
    box_min, box_max = box
    return np.all((X >= box_min) & (X <= box_max), axis=1).astype(int)


# -----------------------------------------------------------------------------
# Main protocol orchestrator (notebook cell 81, same RNG order).
# -----------------------------------------------------------------------------


def main() -> None:
    delta = 0.05
    TEST_N = 30000
    rng_main = np.random.default_rng(SEED)
    X_test_hp, y_test_hp = half_plane_data(TEST_N, rng_main)
    X_test_rect, y_test_rect = rectangle_data(TEST_N, rng_main)

    # Protocol 1: growth-function check.
    print("=== Protocol 1: Growth-function check ===")
    panel_a_hp: list[dict[str, Any]] = []
    panel_a_rect: list[dict[str, Any]] = []
    pi_results = []
    for n in (5, 10, 15, 20):
        pi_hp_emp = pi_halfplane(n)
        pi_hp_ss = sauer_shelah_bound(n, 3)
        S_rect = rng_main.uniform(0.0, 1.0, size=(n, 2))
        pi_rect_emp = int(sum(rectangle_realizes(S_rect, np.asarray(t, dtype=int))
                              for t in itertools.product([0, 1], repeat=n)))
        pi_rect_ss = sauer_shelah_bound(n, 4)
        assert pi_hp_emp <= pi_hp_ss and pi_rect_emp <= pi_rect_ss
        pi_results.append((n, pi_hp_emp, pi_hp_ss, pi_rect_emp, pi_rect_ss))
        panel_a_hp.append({"n": n, "Pi": pi_hp_emp, "SS_ceiling_d3": pi_hp_ss})
        panel_a_rect.append({"n": n, "Pi": pi_rect_emp, "SS_ceiling_d4": pi_rect_ss})
        print(f"  n={n:>3d}  HP Pi={pi_hp_emp:>5d}  SS_HP={pi_hp_ss:>5d}  "
              f"rect Pi={pi_rect_emp:>6d}  SS_rect={pi_rect_ss:>6d}")
    assert pi_results == NOTEBOOK_PROTOCOL_1, pi_results

    # Protocol 2: FTSL envelope vs empirical worst-case gap.
    print("\n=== Protocol 2: FTSL envelope vs empirical worst-case gap ===")
    N_GAP_GRID = [30, 60, 120, 250, 500, 1000]
    B_GAP = 30
    gap_hp = np.zeros((len(N_GAP_GRID), B_GAP))
    gap_rect = np.zeros((len(N_GAP_GRID), B_GAP))
    for i, n in enumerate(N_GAP_GRID):
        for b in range(B_GAP):
            X_train, y_train = half_plane_data(n, rng_main)
            clf = erm_halfplane(X_train, y_train)
            train_err = (clf.predict(X_train) != y_train).mean()
            test_err = (clf.predict(X_test_hp) != y_test_hp).mean()
            gap_hp[i, b] = abs(test_err - train_err)
            X_train_r, y_train_r = rectangle_data(n, rng_main)
            box = erm_rectangle(X_train_r, y_train_r)
            train_err_r = (predict_rectangle(box, X_train_r) != y_train_r).mean()
            test_err_r = (predict_rectangle(box, X_test_rect) != y_test_rect).mean()
            gap_rect[i, b] = abs(test_err_r - train_err_r)
    worst_hp = gap_hp.max(axis=1)
    worst_rect = gap_rect.max(axis=1)
    panel_b_hp: list[dict[str, Any]] = []
    panel_b_rect: list[dict[str, Any]] = []
    for i, n in enumerate(N_GAP_GRID):
        b_hp, b_rect = ftsl_bound(n, 3, delta), ftsl_bound(n, 4, delta)
        assert worst_hp[i] <= b_hp + 1e-3 and worst_rect[i] <= b_rect + 1e-3
        panel_b_hp.append({"n": n, "bound": b_hp, "empirical": float(worst_hp[i])})
        panel_b_rect.append({"n": n, "bound": b_rect, "empirical": float(worst_rect[i])})
        print(f"  n={n:>5d}  HP bound={b_hp:.3f} worst={worst_hp[i]:.3f}   "
              f"rect bound={b_rect:.3f} worst={worst_rect[i]:.3f}")
    # Compare as the notebook prints them (f"{v:.3f}").
    assert [f"{v:.3f}" for v in worst_hp] == [f"{v:.3f}" for v in NOTEBOOK_PROTOCOL_2_HP], worst_hp
    assert [f"{v:.3f}" for v in worst_rect] == [f"{v:.3f}" for v in NOTEBOOK_PROTOCOL_2_RECT], worst_rect

    # Protocol 3: realizable sample complexity.
    print("\n=== Protocol 3: Realizable sample-complexity at delta=0.05 ===")
    EPS_LIST = [0.10, 0.05, 0.02]
    N_SC_GRID = np.unique(np.round(np.logspace(np.log10(30), np.log10(2000), 30)).astype(int))
    B_SC = 50
    emp_hp: dict[float, int] = {}
    emp_rect: dict[float, int] = {}
    for n in N_SC_GRID:
        err_hp = []
        err_rect = []
        for _ in range(B_SC):
            X_tr, y_tr = half_plane_data(int(n), rng_main)
            clf = erm_halfplane(X_tr, y_tr)
            err_hp.append((clf.predict(X_test_hp) != y_test_hp).mean())
            X_tr_r, y_tr_r = rectangle_data(int(n), rng_main)
            box = erm_rectangle(X_tr_r, y_tr_r)
            err_rect.append((predict_rectangle(box, X_test_rect) != y_test_rect).mean())
        for eps in EPS_LIST:
            if np.mean(np.array(err_hp) <= eps) >= 1 - delta and eps not in emp_hp:
                emp_hp[eps] = int(n)
            if np.mean(np.array(err_rect) <= eps) >= 1 - delta and eps not in emp_rect:
                emp_rect[eps] = int(n)
    panel_c: list[dict[str, Any]] = []
    for eps in EPS_LIST:
        row = {
            "eps": eps,
            "n_emp_HP": emp_hp.get(eps),
            "n_th_HP": n_realizable(eps, 3, delta),
            "n_emp_rect": emp_rect.get(eps),
            "n_th_rect": n_realizable(eps, 4, delta),
        }
        panel_c.append(row)
        print(f"  eps={eps:.3f}  HP emp={row['n_emp_HP']} theo={row['n_th_HP']:.0f}   "
              f"rect emp={row['n_emp_rect']} theo={row['n_th_rect']:.0f}")
        assert (row["n_emp_HP"], row["n_emp_rect"]) == NOTEBOOK_PROTOCOL_3[eps], row

    # Protocol 4: empirical Rademacher at n = 20.
    PROTOCOL_4_HP_NOTE = (
        "90 fixed angles, matching notebook cell 81; finds 368 of the n^2 - n + 2 = 382 labelings "
        "an exact enumeration gives at n = 20, so the half-plane empirical Rademacher is a slight underestimate"
    )
    print("\n=== Protocol 4: Rademacher complexity at n = 20 ===")
    N_RAD = 20
    S_hp_rad = rng_main.uniform(0.0, 1.0, size=(N_RAD, 2))
    S_rect_rad = rng_main.uniform(0.0, 1.0, size=(N_RAD, 2))
    hp_labelings = set()
    # Approximate: 90 fixed angles (as in notebook cell 81) miss a few of the
    # n² − n + 2 = 382 half-plane labelings at n = 20; recorded in config below.
    for w_angle in np.linspace(0, np.pi, 90, endpoint=False):
        w = np.array([np.cos(w_angle), np.sin(w_angle)])
        proj = S_hp_rad @ w
        for off in np.unique(np.concatenate([[proj.min() - 0.1, proj.max() + 0.1],
                                              (proj[:, None] + proj[None, :]).ravel() / 2])):
            labels = (proj >= off).astype(int)
            hp_labelings.add(tuple(labels))
            hp_labelings.add(tuple(1 - labels))
    hp_arr = np.array(list(hp_labelings))
    rect_arr = np.array(realized_labelings_rectangle(S_rect_rad))
    sigmas = rng_main.choice([-1, 1], size=(2000, N_RAD))
    rad_hp = float((sigmas @ hp_arr.T).max(axis=1).mean() / N_RAD)
    rad_rect = float((sigmas @ rect_arr.T).max(axis=1).mean() / N_RAD)
    ss_hp = float(np.sqrt(2 * 3 * np.log(np.e * N_RAD / 3) / N_RAD))
    ss_rect = float(np.sqrt(2 * 4 * np.log(np.e * N_RAD / 4) / N_RAD))
    print(f"  half-planes:  empirical={rad_hp:.4f}  SS bound={ss_hp:.4f}  |H_S|={len(hp_arr)}")
    print(f"  rectangles:   empirical={rad_rect:.4f}  SS bound={ss_rect:.4f}  |H_S|={len(rect_arr)}")
    assert f"{rad_hp:.4f}" == f"{NOTEBOOK_PROTOCOL_4['hp']:.4f}", rad_hp
    assert f"{rad_rect:.4f}" == f"{NOTEBOOK_PROTOCOL_4['rect']:.4f}", rad_rect
    assert rad_hp <= ss_hp and rad_rect <= ss_rect
    panel_d = {
        "n": N_RAD,
        "half_plane": {"empirical": rad_hp, "restricted_size": int(len(hp_arr)), "ss_bound": ss_hp},
        "rectangle": {"empirical": rad_rect, "restricted_size": int(len(rect_arr)), "ss_bound": ss_rect},
    }

    payload = {
        "config": {
            "seed": SEED,
            "source": "notebook cell 81 (01_vc_dimension.ipynb, §10.5), same RNG stream",
            "replicates_protocol_2": B_GAP,
            "protocol_2_statistic": "worst-case gap over replicates",
            "trials_protocol_3": B_SC,
            "protocol_3_grid": [int(v) for v in N_SC_GRID],
            "B_rademacher": 2000,
            "n_test": TEST_N,
            "delta": delta,
            "protocol_4_half_plane_enumeration": PROTOCOL_4_HP_NOTE,
        },
        "panel_a_growth": {"half_plane": panel_a_hp, "rectangle": panel_a_rect},
        "panel_b_ftsl_vs_empirical": {"half_plane": panel_b_hp, "rectangle": panel_b_rect},
        "panel_c_sample_complexity": panel_c,
        "panel_d_rademacher_at_n_20": panel_d,
    }
    payload = _to_jsonable(payload)
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "integrative_monte_carlo.json"
        out_file.write_text(json.dumps(payload, allow_nan=False, indent=2))
        print(f"\n  wrote {out_file}")


if __name__ == "__main__":
    main()
