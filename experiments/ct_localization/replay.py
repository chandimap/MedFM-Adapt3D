"""Patient-paired uncertainty and simulated temporal replay from aggregate tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence/ct_localization"
GROUPS = ("siemens", "toshiba")
N = 10_000
PRE = 60
HORIZON = 180


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def patient_interval(differences):
    """Percentile interval stratified by manufacturer. Resample the paired unit once."""
    rng = np.random.Generator(np.random.PCG64(818))
    total = np.zeros(N)
    n = 0
    wins = 0
    ties = 0
    for group in GROUPS:
        d = np.asarray(differences[group], dtype=np.float64)
        if d.ndim != 1 or len(d) < 1 or not np.isfinite(d).all() or (np.abs(d) > 1).any():
            raise ValueError("Invalid patient contrast")
        total += rng.choice(d, size=(N, len(d)), replace=True).sum(axis=1)
        n += len(d)
        wins += int((d > 0).sum())
        ties += int((d == 0).sum())
    estimate = sum(sum(differences[g]) for g in GROUPS) / n
    return {
        "patients": n,
        "mean_difference": round(estimate, 8),
        "percentile_95": np.quantile(total / n, [0.025, 0.975]).round(8).tolist(),
        "higher": wins,
        "equal": ties,
        "lower": n - wins - ties,
        "resamples": N,
        "seed": 818,
    }


def resample(table, seed):
    """One row per sampled patient, all contours averaged within patient before simulation."""
    x = np.asarray(table, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != 7 or not len(x) or x.min() < 0 or x.max() > 10000:
        raise ValueError("Expected a clean loss and six paired perturbations")
    rng = np.random.Generator(np.random.PCG64(seed))
    shape = (HORIZON, N)
    patient = rng.integers(len(x), size=shape, dtype=np.int16)
    reviews = rng.integers(4, size=shape, dtype=np.int16) == 0
    axes = rng.integers(1, 7, size=shape, dtype=np.int16)
    affected = rng.integers(2, size=shape, dtype=np.int16) == 1
    affected[:PRE] = False
    base = x[patient, 0]
    alt = x[patient, axes]
    alt[:PRE] = base[:PRE]
    return base, reviews, alt, affected


def cusum(loss, seen, k, limit=None):
    """Integer one-sided chart. Unreviewed arrivals preserve state and still count in delay."""
    state = np.zeros(loss.shape[1], dtype=np.int64)
    result = np.zeros_like(state)
    for t, v in enumerate(loss):
        delta = v - k if seen is None else np.where(seen[t], v - k, 0)
        state = np.maximum(state + delta, 0)
        if limit is None:
            result = np.maximum(result, state)
        else:
            result[(result == 0) & (state > limit)] = t + 1
    return result


def calibration(table):
    x = np.asarray(table, dtype=float)[:, 0]
    stable, quarter, _, _ = resample(table, 401)
    k = round(float(x.mean() + 0.5 * x.std()))
    limits = {}
    for key, review in (("all", None), ("quarter", quarter)):
        maxima = cusum(stable, review, k)
        threshold = int(np.sort(maxima)[(95 * N + 99) // 100 - 1])
        limits[key] = {
            "k": k,
            "limit": threshold,
            "calibration_crossings": int((maxima > threshold).sum()),
        }
    return limits


def outcomes(first, stable):
    """Time from the change, including patient arrivals with no review and censoring."""
    early = (first > 0) & (first <= PRE)
    if not np.array_equal(np.where(early, first, 0), np.where(stable <= PRE, stable, 0)):
        raise ValueError("Pre-change crossing mismatch")
    n = int((~early).sum())
    delays = np.sort(first[first > PRE] - PRE)
    med = None
    if n and len(delays) * 2 >= n:
        med = int(delays[(n - 1) // 2])
    # E[min(T, 120)] with uniform administrative censoring and T starting at one.
    capped = np.where(first[~early] > PRE, first[~early] - PRE, HORIZON - PRE)
    delta = (first[~early] > 0).astype(int) - (stable[~early] > 0).astype(int)
    return {
        "any_alarm": int((first > 0).sum()),
        "prefix_alarms": int(early.sum()),
        "eligible": n,
        "no_alarm": int((first == 0).sum()),
        "after_change": int(len(delays)),
        "conditional_p_by": {
            str(t): round(float((delays <= t).sum() / n), 6) if n else None for t in (30, 60, 120)
        },
        "median_arrivals": med,
        "post_hoc_mean_arrivals_capped_at_120": round(float(capped.mean()), 4) if n else None,
        "paired_excess_vs_stable": round(float(delta.mean()), 6) if n else None,
        "paired_mc_se": round(float(delta.std(ddof=1) / np.sqrt(n)), 6) if n > 1 else None,
    }


def monitoring(banks):
    limits = calibration(banks["calibration"])
    result = {}
    for group, seed in zip(GROUPS, (409, 419), strict=True):
        stable, quarter, alt, mix = resample(banks[group], seed)
        result[group] = {}
        for key, seen in (("all", None), ("quarter", quarter)):

            def chart(vals, reviewed=seen, setting=limits[key]):
                return cusum(vals, reviewed, setting["k"], setting["limit"])

            null = chart(stable)
            result[group][key] = {
                "stable": outcomes(null, null),
                "offset_50": outcomes(chart(np.where(mix, alt, stable)), null),
                "offset_100": outcomes(chart(alt), null),
            }
    return {
        "setting": "Simulated order, review and location errors on empirical CT losses",
        "streams": N,
        "stable_prefix": PRE,
        "arrivals": HORIZON,
        "nominal_p_any_stable": 0.05,
        "limits": limits,
        "evaluation": result,
    }


def compute(summary):
    return {
        "primary": patient_interval(summary["primary_paired_dice"]),
        "synthetic_temporal": monitoring(summary["loss_units_1e4"]),
    }


def verify(folder=EVIDENCE):
    manifest = json.loads((folder / "checks.json").read_text(encoding="utf-8"))
    for path in ("design.json", "study.json", "replay.json", "validation.csv"):
        if digest(folder / path) != manifest["data"][path]:
            raise ValueError("Evidence changed: " + path)
    for name in ("cohort", "features", "probe", "run", "report", "replay", "crosscheck"):
        if digest(Path(__file__).with_name(name + ".py")) != manifest["code"][name]:
            raise ValueError("Analysis script changed: " + name)
    summary = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    fresh = compute(summary)
    if fresh != json.loads((folder / "replay.json").read_text(encoding="utf-8")):
        raise ValueError("Resampling or monitoring output changed")
    print("Reproduced the paired interval and synthetic temporal analysis from aggregate scores.")
    print(
        "Image fitting requires the separate source-data run. No clinical timeline was evaluated."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    verify(parser.parse_args().evidence)
