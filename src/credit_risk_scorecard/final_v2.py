"""Phase B, steps 4 to 6: score the test part once, with the choice already locked.

Run:  python -m credit_risk_scorecard.final_v2

Before it reads any test row it checks reports/v2_protocol.json: the status must be
"test set not yet scored", the feature list and the out-of-fold files must match the
hashes in it, and reports/v2_final.json must not exist yet. Then it:

  4. refits every arm on the full train part and scores the test part once: base,
     current, version 2 LightGBM and version 2 blend. If base or current does not
     reproduce its number in reports/history_check.json to 3 decimals it stops.
     Paired bootstrap on the test rows (1,000 resamples, seed 42) for the differences.
  5. decision metrics at the repo's operating point (decline the riskiest 20%, with the
     threshold taken from the calibration part as in model.py), expected loss as in
     expected_loss.py, and calibration with isotonic regression fitted on the train
     out-of-fold predictions.
  6. LightGBM gain by feature family and the top 10 features.

Writes reports/v2_final.json and data/features/v2_scores_{cal,test}.parquet (the scores the
numbers come from, so nothing has to be rescored).
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, roc_auc_score

from . import ablation_v2 as A
from . import evaluate as E
from . import features as F
from . import features_v2 as V
from . import history as H
from . import history_check as HC
from . import model as M
from . import tune_v2 as T
from .calibrate import CALIBRATORS
from .config import DATA_DIR, RANDOM_STATE, TARGET
from .expected_loss import expected_loss_table

FINAL_NAME = "v2_final.json"
SCORES_NAME = "v2_scores.parquet"
N_BOOT = 1000
ARMS = ("base", "current", "v2 lightgbm", "v2 blend")
PAIRS = (
    ("v2 blend", "current"),
    ("v2 blend", "base"),
    ("v2 lightgbm", "current"),
    ("v2 blend", "v2 lightgbm"),
)
CALIBRATED = ("current", "v2 lightgbm", "v2 blend")
HISTORY_PREFIXES = {"BUR_": "history_bureau", "PREV_": "history_previous", "INST_": "history_inst"}


class ReproductionError(RuntimeError):
    """base or current did not reproduce the number already in reports/history_check.json."""


class ProtocolError(RuntimeError):
    """The protocol file is missing, changed, or the test part was already scored."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol(reports: Path, out_dir: Path) -> dict[str, Any]:
    """Read reports/v2_protocol.json and refuse to go on if the lock is not intact."""
    path = reports / T.PROTOCOL_NAME
    if not path.exists():
        raise ProtocolError(f"{path} is missing: choose the model first (tune_v2.py)")
    if (reports / FINAL_NAME).exists():
        raise ProtocolError(f"{reports / FINAL_NAME} exists: the test part is scored once")
    p: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if p["status"] != T.NOT_SCORED:
        raise ProtocolError(f"protocol status is {p['status']!r}")
    for key, name in T.OOF_FILES.items():
        if sha256_file(out_dir / name) != p["oof_files_sha256"][key]:
            raise ProtocolError(f"{name} changed since the protocol was written")
    return p


def ecdf(reference: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Map scores to the share of the reference scores that are at or below them."""
    ref = np.sort(np.asarray(reference, dtype=np.float64))

    def apply(x: np.ndarray) -> np.ndarray:
        return np.asarray(
            np.searchsorted(ref, np.asarray(x, dtype=np.float64), side="right")
        ) / len(ref)

    return apply


def blend_scores(
    lgb_score: np.ndarray,
    cb_score: np.ndarray,
    lgb_ref: np.ndarray,
    cb_ref: np.ndarray,
    w: float,
) -> np.ndarray:
    """The rank average, with ranks taken against the train out-of-fold predictions."""
    return w * ecdf(lgb_ref)(lgb_score) + (1 - w) * ecdf(cb_ref)(cb_score)


def check_reproduction(
    got: dict[str, float], expected: dict[str, float], decimals: int = 3
) -> dict[str, dict[str, float]]:
    """Raise ReproductionError unless every arm matches to `decimals` places."""
    out = {k: {"expected": expected[k], "got": got[k]} for k in expected}
    bad = [k for k in expected if round(got[k], decimals) != round(expected[k], decimals)]
    if bad:
        raise ReproductionError(f"did not reproduce: {bad} {out}")
    return out


def assign_families(names: list[str], family_columns: dict[str, list[str]]) -> list[str]:
    """The family of each feature name. Current-block names carry a num__ or cat__ prefix."""
    owner = {c: fam for fam, cols in family_columns.items() for c in cols}
    out = []
    for n in names:
        if n in owner:
            out.append(owner[n])
            continue
        bare = n.split("__", 1)[-1]
        out.append(
            next((f for p, f in HISTORY_PREFIXES.items() if bare.startswith(p)), "application")
        )
    return out


def gain_by_family(names: list[str], gain: np.ndarray, families: list[str]) -> dict[str, Any]:
    """Share of total LightGBM gain by family, and the 10 features with the most gain."""
    g = np.asarray(gain, dtype=np.float64)
    total = float(g.sum())
    share: dict[str, float] = {}
    for fam, v in zip(families, g, strict=True):
        share[fam] = share.get(fam, 0.0) + float(v) / total
    order = np.argsort(-g)[:10]
    top = [
        {
            "feature": names[i].split("__", 1)[-1],
            "family": families[i],
            "gain_share": float(g[i]) / total,
        }
        for i in order
    ]
    return {
        "family_gain_share": dict(sorted(share.items(), key=lambda kv: -kv[1])),
        "top10": top,
        "n_features": len(names),
        "n_features_with_gain": int((g > 0).sum()),
    }


def paired_auc_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    pairs: tuple[tuple[str, str], ...] = PAIRS,
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """95% percentile intervals from resampling the test rows, the same rows for every arm."""
    rng = np.random.default_rng(seed)
    n = len(y)
    draws: dict[str, list[float]] = {k: [] for k in scores}
    diffs: dict[str, list[float]] = {f"{a} minus {b}": [] for a, b in pairs}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yi = y[i]
        if yi.min() == yi.max():  # a one-class resample has no AUC
            continue
        v = {k: roc_auc_score(yi, s[i]) for k, s in scores.items()}
        for k, x in v.items():
            draws[k].append(x)
        for a, b in pairs:
            diffs[f"{a} minus {b}"].append(v[a] - v[b])

    def ci(d: list[float]) -> dict[str, float]:
        lo, hi = np.percentile(d, [2.5, 97.5])
        return {"lo": float(lo), "hi": float(hi)}

    point = {k: float(roc_auc_score(y, s)) for k, s in scores.items()}
    return {
        "arms": {k: {"roc_auc": point[k], "ci": ci(d)} for k, d in draws.items()},
        "differences": {
            name: {
                "diff": point[name.split(" minus ")[0]] - point[name.split(" minus ")[1]],
                "ci": ci(d),
                "share_of_resamples_above_zero": float(np.mean(np.asarray(d) > 0)),
            }
            for name, d in diffs.items()
        },
    }


def decision_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    """Decline every applicant whose score is at or above the threshold (as in evaluate.py)."""
    declined = score >= threshold
    tp = float((declined & (y == 1)).sum())
    fp = float((declined & (y == 0)).sum())
    fn = float((~declined & (y == 1)).sum())
    tn = float((~declined & (y == 0)).sum())
    recall = tp / (tp + fn)
    return {
        "threshold": float(threshold),
        "decline_share": float(declined.mean()),
        "recall": recall,
        "precision_declined": tp / (tp + fp),
        "default_rate_approved": fn / (fn + tn),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (recall + tn / (tn + fp)) / 2,
        "accuracy_approve_everyone": float(1 - y.mean()),
        "default_rate_all": float(y.mean()),
    }


def decision_bootstrap(
    y: np.ndarray,
    ead: np.ndarray,
    first: tuple[np.ndarray, float],
    second: tuple[np.ndarray, float],
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
    lgd: float = 0.45,
) -> dict[str, dict[str, float]]:
    """Paired 95% intervals for second minus first on the same resampled rows.

    Each arm is a (score, threshold) pair. The threshold stays fixed across resamples.
    Returns the differences in recall, default rate among approved, and realised loss
    on approved loans (default flag x LGD x amount).
    """
    d1, d2 = first[0] >= first[1], second[0] >= second[1]
    loss = y * lgd * ead
    rng = np.random.default_rng(seed)
    n = len(y)
    out: dict[str, list[float]] = {"recall": [], "default_rate_approved": [], "realised_loss": []}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yi = y[i]
        if yi.min() == yi.max():
            continue
        vals = []
        for dec in (d1[i], d2[i]):
            vals.append(
                (
                    float((dec & (yi == 1)).sum() / yi.sum()),
                    float((~dec & (yi == 1)).sum() / (~dec).sum()),
                    float(loss[i][~dec].sum()),
                )
            )
        for j, name in enumerate(out):
            out[name].append(vals[1][j] - vals[0][j])
    res = {}
    for name, draws in out.items():
        lo, hi = np.percentile(draws, [2.5, 97.5])
        res[name] = {"lo": float(lo), "hi": float(hi)}
    return res


def calibration_view(
    y_te: np.ndarray, oof_score: np.ndarray, y_oof: np.ndarray, test_score: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """Isotonic regression fitted on the train out-of-fold scores, applied to the test scores."""
    iso = CALIBRATORS["isotonic"]().fit(oof_score, y_oof)
    p = iso.predict(test_score)
    return {
        "brier": E.brier(y_te, p),
        "ece": E.ece(y_te, p),
        "mean_pd": float(np.mean(p)),
        "observed_default_rate": float(np.mean(y_te)),
    }, p


def refit_lgbm(
    X: np.ndarray, y: np.ndarray, protocol: dict[str, Any], evals: list[np.ndarray]
) -> tuple[list[np.ndarray], np.ndarray]:
    """The locked LightGBM setting, one fit per seed. Returns the mean scores and mean gain."""
    cfg = protocol["lightgbm"]["config"]
    n_trees = int(protocol["lightgbm"]["n_estimators_for_refit"])
    preds = [np.zeros(len(e)) for e in evals]
    gain = np.zeros(X.shape[1])
    seeds = protocol["lightgbm"]["seeds"]
    for s in seeds:
        booster = lgb.train(
            T.lgb_params(cfg, y, int(s)), lgb.Dataset(X, label=y), num_boost_round=n_trees
        )
        for k, e in enumerate(evals):
            preds[k] += np.asarray(booster.predict(e)) / len(seeds)
        gain += booster.feature_importance("gain") / len(seeds)
        del booster
        gc.collect()
    return preds, gain


def refit_catboost(
    X: np.ndarray, y: np.ndarray, protocol: dict[str, Any], evals: list[np.ndarray]
) -> list[np.ndarray]:
    """The locked CatBoost setting, fitted once on the train part."""
    c = protocol["catboost"]
    clf = CatBoostClassifier(
        depth=int(c["depth"]),
        learning_rate=float(c["learning_rate"]),
        iterations=int(c["n_estimators_for_refit"]),
        auto_class_weights=None,
        thread_count=T.THREADS,
        random_seed=int(c["seed"]),
        verbose=0,
        allow_writing_files=False,
    )
    clf.fit(Pool(X, y))
    return [np.asarray(clf.predict_proba(e)[:, 1]) for e in evals]


def fit_base(
    parts: tuple[Any, Any, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """The headline model: application columns only, repo defaults. Returns cal and test scores."""
    (X_tr, y_tr), (X_cal, _), (X_te, _) = parts
    pre = F.build_preprocessor(X_tr)
    Xtr = pre.fit_transform(X_tr).astype(np.float32)
    model = M.train_boosted(Xtr, y_tr, params={"n_jobs": T.THREADS})
    out = []
    for part in (X_cal, X_te):
        out.append(model.predict_proba(pre.transform(part).astype(np.float32))[:, 1])
    return out[0], out[1]


def history_matrices(
    parts: tuple[Any, Any, Any], history: list[pd.DataFrame]
) -> tuple[list[np.ndarray], list[str]]:
    """Application columns plus history tables, preprocessed: train, calibration, test."""
    frames = [H.add_history(p[0], history) for p in parts]
    pre = F.build_preprocessor(frames[0])
    out = [pre.fit_transform(frames[0]).astype(np.float32)]
    out += [pre.transform(f).astype(np.float32) for f in frames[1:]]
    return out, [str(n) for n in pre.get_feature_names_out()]


def main(
    data_dir: Path = DATA_DIR,
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_boot: int = N_BOOT,
    decimals: int = 3,
) -> dict[str, Any]:
    t0 = time.time()
    protocol = load_protocol(reports, out_dir)
    expected_json = json.loads((reports / "history_check.json").read_text(encoding="utf-8"))
    tuned = json.loads((reports / "history_tuning.json").read_text(encoding="utf-8"))[
        "tuned_params"
    ]
    print(f"[start] free RAM {A.free_ram_mb()} MB", flush=True)

    df = pd.read_csv(data_dir / "application_train.csv")
    parts = M.split(df)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = parts
    y = y_tr.to_numpy()
    scores_cal: dict[str, np.ndarray] = {}
    scores_te: dict[str, np.ndarray] = {}

    scores_cal["base"], scores_te["base"] = fit_base(parts)
    print("[base] scored", flush=True)

    # "current" is the arm history_check.py already scored. It is refitted by that code, on
    # the raw frame with the history tables joined before the split, so that the column
    # order and every setting match and it reproduces the committed number.
    exact = {g: H.history_table(g, data_dir) for g in H.GROUPS}
    f = HC.fit_arm(df, exact, HC.ARMS[HC.UNTUNED], tuned)
    if not f["test_index"].equals(X_te.index):
        raise ProtocolError("current has a different test part from the other arms")
    scores_cal["current"], scores_te["current"] = f["p_cal"], f["p_te"]
    del f, exact, df
    gc.collect()
    print("[current] scored", flush=True)

    arms = expected_json["arms"]
    reproduction = check_reproduction(
        {
            "base": float(roc_auc_score(y_te, scores_te["base"])),
            "current": float(roc_auc_score(y_te, scores_te["current"])),
        },
        {"base": arms["base"]["roc_auc"], "current": arms["all, tuned"]["roc_auc"]},
        decimals,
    )
    print(f"[reproduction] ok {reproduction}", flush=True)

    cur, cur_names = history_matrices(parts, A.history_cache(data_dir, out_dir))
    fam_cols: dict[str, list[str]] = {}
    mats = [[m] for m in cur]
    for fam in V.FAMILIES:
        table = V.read_family(fam, out_dir)
        for j, part in enumerate((X_tr, X_cal, X_te)):
            att = V.attach(part[A.ID_COL], table)
            fam_cols[fam] = [str(c) for c in att.columns]
            mats[j].append(att.to_numpy(dtype=np.float32))
    del cur
    gc.collect()
    names = cur_names + [c for f in V.FAMILIES for c in fam_cols[f]]
    if T.feature_hash(names) != protocol["features"]["sha256_of_ordered_names"]:
        raise ProtocolError("the feature list differs from the one in the protocol")
    Xtr, Xcal, Xte = (np.hstack(m) for m in mats)
    del mats
    gc.collect()

    (p_cal, p_te), gain = refit_lgbm(Xtr, y, protocol, [Xcal, Xte])
    scores_cal["v2 lightgbm"], scores_te["v2 lightgbm"] = p_cal, p_te
    print("[v2 lightgbm] scored", flush=True)
    c_cal, c_te = refit_catboost(Xtr, y, protocol, [Xcal, Xte])
    print("[catboost] scored", flush=True)
    oof = {k: V.read_table(out_dir / f) for k, f in T.OOF_FILES.items()}
    w = float(protocol["blend"]["weight_lgbm"])
    lg_ref, cb_ref = oof["lgbm"]["oof"].to_numpy(), oof["catboost"]["oof"].to_numpy()
    scores_cal["v2 blend"] = blend_scores(p_cal, c_cal, lg_ref, cb_ref, w)
    scores_te["v2 blend"] = blend_scores(p_te, c_te, lg_ref, cb_ref, w)
    del Xtr, Xcal, Xte
    gc.collect()

    yt = y_te.to_numpy()
    ead = X_te["AMT_CREDIT"].to_numpy(dtype=np.float64)
    boot = paired_auc_bootstrap(yt, scores_te, PAIRS, n_boot)
    for k, s in scores_te.items():
        boot["arms"][k]["pr_auc"] = float(average_precision_score(yt, s))

    # Step 5. The decline threshold is the calibration-part quantile, as in model.run.
    thr = {k: float(np.quantile(scores_cal[k], 1 - M.FLAG_RATE)) for k in ARMS}
    decision = {k: decision_metrics(yt, scores_te[k], thr[k]) for k in ARMS}
    oof_map = {
        "current": oof["current"]["oof"].to_numpy(),
        "v2 lightgbm": lg_ref,
        "v2 blend": blend_scores(lg_ref, cb_ref, lg_ref, cb_ref, w),
    }
    y_oof = oof["lgbm"][TARGET].to_numpy()
    calibration: dict[str, Any] = {}
    for k in CALIBRATED:
        calibration[k], pd_te = calibration_view(yt, oof_map[k], y_oof, scores_te[k])
        calibration[k]["expected_loss"] = expected_loss_table(yt, ead, scores_te[k], pd_te, thr[k])
    paired_decision = decision_bootstrap(
        yt, ead, (scores_te["current"], thr["current"]), (scores_te["v2 blend"], thr["v2 blend"]),
        n_boot,
    )  # fmt: skip

    families = assign_families(names, fam_cols)
    importance = gain_by_family(names, gain, families)

    for split, sc, yy in (("cal", scores_cal, y_cal.to_numpy()), ("test", scores_te, yt)):
        frame = pd.DataFrame({k: v.astype("float32") for k, v in sc.items()})
        frame[TARGET] = yy.astype("int8")
        frame["split"] = split
        if split == "test":
            frame["AMT_CREDIT"] = ead.astype("float32")
        V.write_table(frame, out_dir / f"v2_scores_{split}.parquet")

    final = {
        "scored_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol_sha256": sha256_file(reports / T.PROTOCOL_NAME),
        "test_rows": int(len(yt)),
        "default_rate_test": float(yt.mean()),
        "n_boot": n_boot,
        "bootstrap_seed": RANDOM_STATE,
        "reproduction": reproduction,
        "n_features_v2": len(names),
        "arms": boot["arms"],
        "differences": boot["differences"],
        "decision": {
            "operating_point": f"decline the riskiest {M.FLAG_RATE:.0%}; threshold from the "
            "calibration part",
            "arms": decision,
            "current_to_v2_blend_paired_interval": paired_decision,
        },
        "calibration_isotonic_fitted_on_train_oof": calibration,
        "importance": importance,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (reports / FINAL_NAME).write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[saved] {reports / FINAL_NAME}", flush=True)
    return final


DECISION_NAME = "v2_decision.json"


def decision_differences(
    out_dir: Path = V.FEATURES_DIR,
    reports: Path = M.REPORTS_DIR,
    n_boot: int = N_BOOT,
    first: str = "current",
    second: str = "v2 blend",
) -> dict[str, Any]:
    """Write reports/v2_decision.json: `second` minus `first` at the 20% decline rule.

    Reads the saved scores (v2_scores_cal.parquet, v2_scores_test.parquet), so nothing is
    refitted and the test part is not scored again. The threshold of each arm comes from
    its calibration-part scores, as in main().
    """
    cal = V.read_table(out_dir / "v2_scores_cal.parquet")
    te = V.read_table(out_dir / "v2_scores_test.parquet")
    y = te[TARGET].to_numpy()
    ead = te["AMT_CREDIT"].to_numpy(dtype=np.float64)
    thr = {k: float(np.quantile(cal[k], 1 - M.FLAG_RATE)) for k in (first, second)}
    m = {k: decision_metrics(y, te[k].to_numpy(), thr[k]) for k in thr}
    ci = decision_bootstrap(
        y, ead, (te[first].to_numpy(), thr[first]), (te[second].to_numpy(), thr[second]), n_boot
    )
    point = {
        k: m[second][k] - m[first][k]
        for k in ("recall", "default_rate_approved", "precision_declined", "accuracy",
                  "balanced_accuracy")
    }  # fmt: skip
    loss = {
        k: float((y * 0.45 * ead)[te[k].to_numpy() < thr[k]].sum()) for k in thr
    }  # realised loss on approved loans, LGD 45% as in expected_loss.py
    point["realised_loss"] = loss[second] - loss[first]
    out = {
        "operating_point": f"decline the riskiest {M.FLAG_RATE:.0%}; thresholds from the "
        "calibration part",
        "test_rows": int(len(y)),
        "defaulters_in_test": int(y.sum()),
        "arms": m,
        "realised_loss_on_approved": loss,
        f"{second} minus {first}": {
            k: {"diff": point[k], **ci[k]} if k in ci else {"diff": point[k]} for k in point
        },
        "defaulters_caught_per_1000": {k: 1000 * m[k]["recall"] for k in m},
        "defaults_per_1000_approved": {k: 1000 * m[k]["default_rate_approved"] for k in m},
        "n_boot": n_boot,
    }
    (reports / DECISION_NAME).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
    decision_differences()
