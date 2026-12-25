"""Aggregate private records without identifiers, mask arrays or individual observation rows."""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from probe import ARMS, schedules
from replay import GROUPS, compute, digest, verify
from run import DESIGN, DESIGN_HASH

from medfm_adapt3d.baseline.artifacts import file_hash, fingerprint, read_sealed, write_json

FIELDS = (
    "dice",
    "voxel_sensitivity",
    "absolute_volume_error_mm3",
    "empty_rate",
    "zero_overlap_rate",
)
FITS = list(schedules())
PRIMARY = FITS.index((5, 0))
MAIN = ARMS.index("suprem_center")
CONTROL = ARMS.index("random_center")


def read_private(folder):
    meta = read_sealed(folder / "lock.json")
    complete = read_sealed(folder / "finished.json")
    if meta["design_sha256"] != DESIGN_HASH or meta["test_access"] is not False:
        raise ValueError("Wrong study or unauthorized split")
    if complete["run"] != fingerprint(meta) or complete["records"] != fingerprint(
        [file_hash(p) for p in sorted(folder.glob("*/*.json"))]
    ):
        raise ValueError("Incomplete or changed result")
    result = {}
    for group in ("calibration", *GROUPS):
        rows = []
        for i in range(meta["groups"][group]["patients"]):
            record = read_sealed(folder / group / f"{i:03d}.json")
            if (
                record["order"] != i
                or record["group"] != group
                or record["fit"] != meta["fixed_heads_sha256"]
            ):
                raise ValueError("Patient role or model changed")
            r = {
                k: np.asarray(record[k])
                for k in ("reader", "volume", "outside", "stress", "metrics")
            }
            n = len(r["reader"])
            if n < 1 or r["stress"].shape != (n, 7) or (r["volume"] <= 0).any():
                raise ValueError("Missing or invalid targets")
            if group != "calibration":
                if r["metrics"].shape != (n, len(ARMS), len(FITS), len(FIELDS)):
                    raise ValueError("Incomplete experiment")
                r["hd"] = np.array(record["hd"], dtype=float)
                if not np.array_equal(r["metrics"][:, MAIN, PRIMARY, 0], r["stress"][:, 0]):
                    raise ValueError("Clean scores differ")
                if not np.array_equal(np.isnan(r["hd"]), r["metrics"][:, :, PRIMARY, 3] > 0):
                    raise ValueError("Undefined distances must match empties")
            rows.append(r)
        if sum(len(r["reader"]) for r in rows) != meta["groups"][group]["marks"]:
            raise ValueError("Missing marks")
        result[group] = rows
    return meta, result


def arm_means(rows):
    # Patient x arm x fit x metric, with no pooling of voxels across people.
    return np.stack([r["metrics"].mean(axis=0) for r in rows])


def average(d):
    return round(float(np.mean(d)), 8)


def tables(rows, group):
    data = arm_means(rows)
    balanced = np.stack(
        [
            np.mean(
                [r["metrics"][r["reader"] == slot].mean(0) for slot in np.unique(r["reader"])],
                axis=0,
            )
            for r in rows
        ]
    )
    summaries = []
    for k in (1, 5, 10):
        selector = [i for i, (budget, _) in enumerate(FITS) if k == budget]
        for a, arm in enumerate(ARMS):
            v = data[:, a, selector, :]
            means = v.mean(axis=(0, 1))
            dice = v[:, :, 0].mean(axis=0)
            summaries.append(
                {
                    "group": group,
                    "k": k,
                    "arm": arm,
                    "patients": len(rows),
                    "marks": sum(len(r["volume"]) for r in rows),
                    "fits": len(selector),
                    **{name: round(float(m), 8) for name, m in zip(FIELDS, means, strict=True)},
                    "min_fit_dice": round(float(dice.min()), 8),
                    "max_fit_dice": round(float(dice.max()), 8),
                    "reader_balanced_dice": average(balanced[:, a, selector, 0]),
                    "first_fit_dice": average(v[:, 0, 0]),
                }
            )
    return summaries


def primary(rows):
    fits = [i for i, (k, _) in enumerate(FITS) if k == 5]
    by_patient = arm_means(rows)[:, :, fits, 0].mean(axis=2)
    return sorted(round(float(v), 10) for v in by_patient[:, MAIN] - by_patient[:, CONTROL])


def robustness(rows):
    """Post hoc summaries. Hold all predictions, patient weights and rotations fixed."""
    fits = [j for j, (k, _) in enumerate(FITS) if k == 5]
    data = arm_means(rows)[:, :, fits, 0]
    delta = data[:, MAIN] - data[:, CONTROL]
    if len(rows) < 2:
        raise ValueError("Need at least two validation patients")
    means = delta.mean(axis=1)
    deleted = (means.sum() - means) / (len(rows) - 1)
    return {
        "scope": "Post hoc sensitivity to support choice and individual validation patients",
        "k5_by_rotation": {
            arm: data[:, i, :].mean(axis=0).round(8).tolist() for i, arm in enumerate(ARMS)
        },
        "paired_delta_by_rotation": delta.mean(axis=0).round(8).tolist(),
        "median_patient_delta": round(float(np.median(means)), 8),
        "leave_one_patient_out_range": [
            round(float(deleted.min()), 8),
            round(float(deleted.max()), 8),
        ],
    }


def size_results(rows):
    result = {}
    for category in ("at_most_150", "over_150"):
        means = []
        count = 0
        for row in rows:
            use = (row["volume"] <= 150) if category == "at_most_150" else (row["volume"] > 150)
            if use.any():
                count += int(use.sum())
                means.append(row["metrics"][use][:, :, :, 0].mean(axis=0))
        if not means:
            result[category] = {"patients": 0, "marks": 0}
            continue
        data = np.mean(means, axis=0)
        result[category] = {
            "patients": len(means),
            "marks": count,
            "dice_k5": {
                name: average(data[i, [j for j, (k, _) in enumerate(FITS) if k == 5]])
                for i, name in enumerate(ARMS)
            },
        }
    return result


def hd_results(rows):
    result = {}
    for i, name in enumerate(ARMS):
        values = [r["hd"][:, i] for r in rows]
        missing = sum(int(np.isnan(v).sum()) for v in values)
        finite = [v[np.isfinite(v)].mean() for v in values if np.isfinite(v).any()]
        result[name] = {
            "undefined_marks": missing,
            "fully_defined_patients": sum(int(np.isfinite(v).all()) for v in values),
            "patient_macro_mm": None if missing else average(finite),
            "conditional_macro_mm": average(finite) if finite else None,
        }
    return result


def stress(rows):
    values = np.stack([r["stress"].mean(0) for r in rows])
    # Anonymous empirical loss distribution. Sort directions within each patient
    # because perturbation direction is uniformly sampled, then sort the rows.
    units = np.rint((1 - values) * 10000).astype(int)
    bank = sorted([[int(r[0]), *sorted(map(int, r[1:]))] for r in units])
    return bank, {
        "clean_mean_dice": average(values[:, 0]),
        "offset_mean_dice": average(values[:, 1:]),
        "change_in_dice": average(values[:, 1:].mean(1) - values[:, 0]),
        "patients_lower": int((values[:, 1:].mean(1) < values[:, 0]).sum()),
    }


def export(folder, out):
    meta, groups = read_private(folder)
    validation = groups["siemens"] + groups["toshiba"]
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(DESIGN, out / "design.json")
    summary = {
        "run": meta,
        "primary_paired_dice": {g: primary(groups[g]) for g in GROUPS},
        "reference_size_mm3": size_results(validation),
        "post_hoc_checks": robustness(validation),
        "fixed_k5_hd95": hd_results(validation),
        "marks_extending_outside_window": sum(int((r["outside"] > 0).sum()) for r in validation),
        "outside_reference_voxels": sum(int(r["outside"].sum()) for r in validation),
        "validation_reference_voxels": sum(int(r["volume"].sum()) for r in validation),
        "loss_units_1e4": {},
        "location_stress": {},
    }
    for g, rows in groups.items():
        bank, changes = stress(rows)
        summary["loss_units_1e4"][g] = bank
        summary["location_stress"][g] = changes
    summary["location_stress"]["pooled"] = stress(validation)[1]
    csv_rows = tables(validation, "pooled")
    for g in GROUPS:
        csv_rows += tables(groups[g], g)
    with (out / "validation.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    write_json(out / "study.json", summary)
    write_json(out / "replay.json", compute(summary))
    checks = {
        "data": {
            n: digest(out / n)
            for n in ("study.json", "replay.json", "validation.csv", "design.json")
        },
        "code": {
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in ("cohort", "features", "probe", "run", "report", "replay", "crosscheck")
        },
    }
    write_json(out / "checks.json", checks)
    verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.output)
