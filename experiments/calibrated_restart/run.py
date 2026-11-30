"""Calibrate 4 kinetics on days 0-20, then estimate the state from day 20 on.

Protocol per series (no generator truth is used before scoring):

1. **Start state of the fit.** The nominal UKF estimate at hour 48 (it has only
   seen hours 0-48). For test series it is the stored ``ukf_x_hat``; validation
   series run the nominal UKF over their first 48 h.
2. **Calibration.** Powell search of the log-factors of the 4 best identifiable
   kinetics, starting from the default (nominal) values, on the noise-scaled
   sensor residuals of hours 48-480 (:func:`forward.calibrate` of the final test).
3. **Estimation from day 20.** Every estimator starts at hour 480 with the
   calibrated kinetics. The UKF starts either from the nominal UKF estimate at
   hour 480 (``ukf_start``) or from the end state of the calibrated simulation
   (``sim_start``). PINN B gets the calibrated factors as inputs
   (``FeatureSpec(kinetic_keys=...)``) and starts cold at hour 480.
4. **Scoring.** Median-over-states NRMSE per series, averaged over the series,
   on ``[480 + burn-in, 1440)``; the burn-in leaves out the hours in which the
   restarted estimators settle. References: the nominal UKF and the
   kinetics-blind PINN B, both run from hour 0 and scored on the same hours.

Subcommands, in order:

    python experiments/calibrated_restart/run.py select
    python experiments/calibrated_restart/run.py calibrate --split val --workers 8
    python experiments/calibrated_restart/run.py calibrate --split test --workers 8
    python experiments/calibrated_restart/run.py ukf --workers 8
    python experiments/calibrated_restart/run.py train-observer --workers 5
    python experiments/calibrated_restart/run.py eval-observer
    python experiments/calibrated_restart/run.py score

``select`` needs the training-split screening for the 20-day window:

    python experiments/final_test/screen_kinetics.py --window 20 --k 26 \\
        --out results_calibrated/screening_train.json

Results go to ``results_calibrated/`` (not committed). Every step skips work
whose output already exists, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "final_test"))

OUT = REPO / "results_calibrated"
SCREENING = OUT / "screening_train.json"
KEYS_FILE = OUT / "keys.json"

N_KEYS = 4
FIT_HOURS = (48, 480)
RESTART = 480
END = 1440
BUDGET = 300
LOG_BOUND = float(np.log(4.0))
GAMMA_MAX = 10.0
SEEDS = (10, 11, 12, 13, 14)
BURNINS = (0, 48, 120, 240)
UKF_VARIANTS = {
    "ukf_nom_restart": ("nominal", "ukf_start"),
    "ukf_cal_ukf_start": ("calibrated", "ukf_start"),
    "ukf_cal_sim_start": ("calibrated", "sim_start"),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def init_worker() -> None:
    """One thread per worker process; the pool provides the parallelism."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    warnings.filterwarnings("ignore")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def dataset():
    """The benchmark with the pool split as every estimator uses it."""
    from pyadm1ode_estimation.estimation.filter_tuning import get_dataset

    return get_dataset("benchmark")


def split_series(ds, split: str) -> list:
    """Series of ``split`` (``val`` or ``test``) in a fixed order."""
    if split == "test":
        return list(ds.test)
    _, val_idx, _ = ds.split_indices(0.2, seed=0)
    return [ds.pool[i] for i in val_idx]


def keys() -> list[str]:
    """The calibrated kinetics chosen by ``select``."""
    return list(json.loads(KEYS_FILE.read_text(encoding="utf-8"))["keys"])


def true_factors(s) -> dict[str, float]:
    """Generator factors of a series (diagnostics and observer training only)."""
    return {
        str(k): float(f)
        for k, f in zip(s.aux["kinetic_keys"], s.aux["kinetic_factors"])
    }


def calib_path(split: str, i: int) -> Path:
    return OUT / "calib" / split / f"s{i:02d}.json"


def traj_path(variant: str, i: int) -> Path:
    return OUT / "traj" / variant / f"s{i:02d}.npz"


def calibrated(split: str, i: int) -> dict:
    return json.loads(calib_path(split, i).read_text(encoding="utf-8"))


def nrmse(x: np.ndarray, t: np.ndarray) -> float:
    """Median over states of RMSE / RMS(true)."""
    x, t = np.asarray(x, float), np.asarray(t, float)
    e = np.sqrt(np.mean((x - t) ** 2, axis=0))
    return float(np.median(e / (np.sqrt(np.mean(t**2, axis=0)) + 1e-12)))


def run_pool(fn, jobs: list, workers: int) -> None:
    """Run ``fn(*job)`` for every job in a process pool and report progress."""
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            print(
                f"  [{n}/{len(jobs)}] {futs[fut]}: {fut.result()}  ({time.time() - t0:.0f}s)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# select: the 4 kinetics that are identified best together
# ---------------------------------------------------------------------------
def joint_se(gram: np.ndarray, sub: tuple[int, ...]) -> np.ndarray:
    """Standard errors of the log-factors of ``sub`` estimated together."""
    g = gram[np.ix_(sub, sub)]
    try:
        d = np.diag(np.linalg.inv(g))
    except np.linalg.LinAlgError:
        return np.full(len(sub), np.inf)
    return np.sqrt(np.where(d > 0, d, np.inf))


def gamma(gram: np.ndarray, sub: tuple[int, ...]) -> float:
    """Brun collinearity index of ``sub`` from the Gram matrix."""
    g = gram[np.ix_(sub, sub)]
    n = np.sqrt(np.diag(g))
    if np.any(n <= 0):
        return float("inf")
    lam = float(np.min(np.linalg.eigvalsh(g / np.outer(n, n))))
    return float("inf") if lam <= 1e-14 else 1.0 / np.sqrt(lam)


def cmd_select(a) -> None:
    rep = json.loads(SCREENING.read_text(encoding="utf-8"))
    names = rep["per_series"][0]["keys"]
    grams = [np.asarray(r["windows"]["20"]["gram"], float) for r in rep["per_series"]]
    rows = []
    for sub in itertools.combinations(range(len(names)), N_KEYS):
        se = np.array([joint_se(g, sub) for g in grams])  # (series, N_KEYS)
        gam = float(np.median([gamma(g, sub) for g in grams]))
        if not np.all(np.isfinite(se)) or gam > GAMMA_MAX:
            continue
        # worst parameter of the subset, geometric mean over the screened series
        worst = float(np.exp(np.mean(np.log(se.max(axis=1)))))
        rows.append((worst, gam, sub, np.exp(np.mean(np.log(se), axis=0))))
    rows.sort(key=lambda r: r[0])
    worst, gam, sub, se = rows[0]
    best = [names[j] for j in sub]
    out = {
        "keys": best,
        "criterion": "smallest largest joint standard error (log units) over the 20-day "
        "window, geometric mean over the screened training series, median gamma <= 10",
        "joint_se": {names[j]: float(s) for j, s in zip(sub, se)},
        "gamma_median": gam,
        "runner_up": [
            {"keys": [names[j] for j in r[2]], "worst_se": r[0], "gamma": r[1]}
            for r in rows[1:6]
        ],
        "screened_series": rep["series"],
    }
    KEYS_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"keys: {best}  (largest joint SE {worst:.3f} log units, gamma {gam:.1f})")
    for r in out["runner_up"]:
        print(f"  next: {r['keys']}  SE {r['worst_se']:.3f}  gamma {r['gamma']:.1f}")


# ---------------------------------------------------------------------------
# calibrate: days 0-20 of every series
# ---------------------------------------------------------------------------
def fit_start(ds, s) -> np.ndarray:
    """Nominal UKF estimate at hour 48 (the filter has seen hours 0-48 only)."""
    h0 = FIT_HOURS[0]
    if "ukf_x_hat" in s.aux:
        return np.asarray(s.aux["ukf_x_hat"][h0], float)
    from pyadm1ode_estimation.estimation.estimators import UkfEstimator

    head = replace(
        s,
        measurements=s.measurements[: h0 + 1],
        feed=s.feed[: h0 + 1],
        time=s.time[: h0 + 1],
        truth=s.truth[: h0 + 1],
        aux={},
    )
    return np.asarray(UkfEstimator(ds).run(head).x_hat[h0], float)


def calibrate_one(split: str, i: int) -> str:
    path = calib_path(split, i)
    if path.exists():
        return "skip"
    from forward import ForwardModel, calibrate

    ds = dataset()
    s = split_series(ds, split)[i]
    k = keys()
    x_start = fit_start(ds, s)
    res = calibrate(
        ds.meta, s.measurements, s.feed, x_start, k, FIT_HOURS, BUDGET, LOG_BOUND
    )
    # end state of the calibrated simulation: a start state for the restart
    fm = ForwardModel.build(ds.meta)
    fm.set_factors(res["factors"])
    h0, h1 = FIT_HOURS
    states, _ = fm.simulate(x_start, np.asarray(s.feed, float)[h0 : h1 + 1], h1 - h0)
    truth = true_factors(s)
    res.update(
        split=split,
        i=i,
        keys=k,
        label=s.label,
        x_sim_end=states[-1].tolist(),
        log_error={key: float(np.log(res["factors"][key] / truth[key])) for key in k},
        log_error_nominal={key: float(-np.log(truth[key])) for key in k},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res), encoding="utf-8")
    return (
        f"chi2 {res['chi2_start']:.2f} -> {res['chi2_best']:.2f}, {res['n_evals']} sims"
    )


def cmd_calibrate(a) -> None:
    n = len(split_series(dataset(), a.split))
    run_pool(calibrate_one, [(a.split, i) for i in range(n)], a.workers)


# ---------------------------------------------------------------------------
# ukf: restart at day 20
# ---------------------------------------------------------------------------
def ukf_one(variant: str, i: int) -> str:
    path = traj_path(variant, i)
    if path.exists():
        return "skip"
    from pyadm1ode_estimation.estimation.estimators import UkfEstimator
    from pyadm1ode_estimation.estimation.filter_tuning import slice_series

    ds = dataset()
    s = ds.test[i]
    kin_mode, start = UKF_VARIANTS[variant]
    cal = calibrated("test", i)
    kin = cal["factors"] if kin_mode == "calibrated" else {}
    x0 = (
        np.asarray(cal["x_sim_end"], float)
        if start == "sim_start"
        else np.asarray(s.aux["ukf_x_hat"][RESTART], float)
    )
    t0 = time.time()
    tr = UkfEstimator(ds).run(slice_series(s, RESTART), i, kinetics=kin, x0=x0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x_hat=np.asarray(tr.x_hat, float), std=np.asarray(tr.std, float))
    return f"{time.time() - t0:.0f}s"


def cmd_ukf(a) -> None:
    variants = a.variants or list(UKF_VARIANTS)
    run_pool(ukf_one, [(v, i) for v in variants for i in range(20)], a.workers)


# ---------------------------------------------------------------------------
# PINN B with the calibrated kinetics as inputs
# ---------------------------------------------------------------------------
def calibration_sigma() -> float:
    """Calibration error of the validation series in log units (robust, pooled keys)."""
    errs = [
        abs(v)
        for f in sorted((OUT / "calib" / "val").glob("s*.json"))
        for v in json.loads(f.read_text(encoding="utf-8"))["log_error"].values()
    ]
    if not errs:
        raise SystemExit("calibrate the validation split first")
    return float(np.median(errs) / 0.6745)


def train_one(seed: int, sigma: float) -> str:
    path = OUT / "observer" / f"b_cal_{seed}.pt"
    if path.exists():
        return "skip"
    from pyadm1ode_estimation.estimation.estimators import ObserverEstimator
    from pyadm1ode_estimation.estimation.observer import FeatureSpec, PinnData

    data = PinnData.build(
        dataset(),
        val_frac=0.2,
        seed=0,
        feature_spec=FeatureSpec(kinetic_keys=tuple(keys())),
    )
    t0 = time.time()
    est, res = ObserverEstimator.train(data, kinetic_noise=sigma, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    est.save(path)
    return f"best epoch {res.best_epoch}, {time.time() - t0:.0f}s"


def cmd_train_observer(a) -> None:
    sigma = calibration_sigma()
    print(f"kinetic_noise = {sigma:.3f} (validation calibration error)")
    run_pool(train_one, [(sd, sigma) for sd in SEEDS], a.workers)


def cmd_eval_observer(a) -> None:
    init_worker()
    from pyadm1ode_estimation.estimation.estimators import (
        ObserverEstimator,
        build_estimator,
    )
    from pyadm1ode_estimation.estimation.filter_tuning import slice_series

    ds = dataset()
    members = [
        ObserverEstimator.load(OUT / "observer" / f"b_cal_{sd}.pt", ds) for sd in SEEDS
    ]
    blind = build_estimator("observer", ds)
    for i, s in enumerate(ds.test):
        cut = slice_series(s, RESTART)
        kin = calibrated("test", i)["factors"]
        runs = {
            "b_cal_restart": np.mean(
                [m.run(cut, i, kinetics=kin).x_hat for m in members], axis=0
            ),
            "b_nom_restart": np.mean(
                [m.run(cut, i, kinetics={}).x_hat for m in members], axis=0
            ),
            "b_blind_full": blind.run(s, i).x_hat[RESTART:],
            "b_blind_restart": blind.run(cut, i).x_hat,
        }
        for v, x in runs.items():
            p = traj_path(v, i)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, x_hat=np.asarray(x, float))
        print(f"  series {i} done", flush=True)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
LABELS = {
    "ukf_nominal_full": "UKF nominal, from day 0 (reference)",
    "ukf_nom_restart": "UKF nominal, restart day 20",
    "ukf_cal_ukf_start": "UKF calibrated, restart day 20 (start: UKF estimate)",
    "ukf_cal_sim_start": "UKF calibrated, restart day 20 (start: calibrated simulation)",
    "b_blind_full": "PINN B blind, from day 0 (reference)",
    "b_blind_restart": "PINN B blind, restart day 20",
    "b_nom_restart": "PINN B kinetic inputs, nominal, restart day 20",
    "b_cal_restart": "PINN B kinetic inputs, calibrated, restart day 20",
}


def cmd_score(a) -> None:
    ds = dataset()
    truth = [np.asarray(s.truth, float)[RESTART:END] for s in ds.test]
    labels = [s.label for s in ds.test]
    traj = {
        "ukf_nominal_full": [
            np.asarray(s.aux["ukf_x_hat"], float)[RESTART:END] for s in ds.test
        ]
    }
    for v in LABELS:
        files = [traj_path(v, i) for i in range(20)]
        if all(f.exists() for f in files):
            traj[v] = [np.load(f)["x_hat"][: END - RESTART] for f in files]
    report = {"burnins_hours": list(BURNINS), "variants": {}}
    head = "".join(f"  ab Tag {20 + b / 24:4.1f}" for b in BURNINS)
    print(f"{'':66s}{head}")
    for v, xs in traj.items():
        rec = {}
        for b in BURNINS:
            per = [nrmse(x[b:], t[b:]) for x, t in zip(xs, truth)]
            modes = {
                m: float(np.mean([p for p, lab in zip(per, labels) if lab == m]))
                for m in sorted(set(labels))
            }
            rec[str(b)] = {
                "mean": float(np.mean(per)),
                "per_mode": modes,
                "per_series": per,
            }
        report["variants"][v] = rec
        print(
            f"{LABELS[v]:66s}"
            + "".join(f"  {100 * rec[str(b)]['mean']:10.1f}%" for b in BURNINS)
        )
    cal = [calibrated("test", i) for i in range(20)]
    report["calibration"] = {
        "keys": keys(),
        "median_abs_log_error": {
            k: float(np.median([abs(c["log_error"][k]) for c in cal])) for k in keys()
        },
        "median_abs_log_error_nominal": {
            k: float(np.median([abs(c["log_error_nominal"][k]) for c in cal]))
            for k in keys()
        },
    }
    print("\ncalibration, median |ln(factor / true)|  (nominal start in brackets):")
    for k in keys():
        print(
            f"  {k:10s} {report['calibration']['median_abs_log_error'][k]:.3f}"
            f"  ({report['calibration']['median_abs_log_error_nominal'][k]:.3f})"
        )
    (OUT / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    p = sub.add_parser("calibrate")
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("ukf")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--variants", nargs="*", choices=list(UKF_VARIANTS))
    p = sub.add_parser("train-observer")
    p.add_argument("--workers", type=int, default=5)
    sub.add_parser("eval-observer")
    sub.add_parser("score")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    {
        "select": cmd_select,
        "calibrate": cmd_calibrate,
        "ukf": cmd_ukf,
        "train-observer": cmd_train_observer,
        "eval-observer": cmd_eval_observer,
        "score": cmd_score,
    }[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
