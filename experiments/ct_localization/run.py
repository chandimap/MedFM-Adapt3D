"""Fit locked probes, save a private run, and export no patient identifiers."""

import argparse
import platform
from collections import Counter
from pathlib import Path

import monai
import numpy as np
import SimpleITK as sitk
import torch
from cohort import CAT_HASH, ROOT, XML_HASH, arrays, load
from features import SOURCES, cached
from probe import ARMS, BLOCKS, evaluate_patient, fit, schedules, signature, support_moments

from medfm_adapt3d.baseline.artifacts import (
    file_hash,
    fingerprint,
    implementation_fingerprint,
    read_sealed,
    seal,
    write_json,
)
from medfm_adapt3d.foundation.provenance import CHECKPOINT_SHA256

DESIGN = ROOT / "evidence/ct_localization/design.json"
DESIGN_HASH = "f3ed53d875d34ed3f6d3acd52d6b6f07d42022ebabea58ec469c3fb1a7f46cdb"
ENCODERS = {
    "random": "653ef804271d875bdb3170f3d6481796bf8fd0bf6717fdbff87f074c21f3c2b6",
    "suprem": "334343192f91d8f7be5282c5c25e713b42973a9127bdf5e46b1dbe614adb9d00",
}


def cache(root, key, record):
    receipt = read_sealed(root / "features" / key / "cache.json")
    if receipt["encoders"] != ENCODERS or receipt["input"] != fingerprint(record):
        raise ValueError("Feature cache identity differs")
    if not max(receipt["readback_max_error"].values()) < 1e-4:
        raise ValueError("Feature probe does not match")
    return receipt


def samples(root, record, allowed):
    key = record["key"]
    if key not in allowed or not record["targets"]:
        raise ValueError("Patient access denied")
    receipt = cache(root, key, record)
    for i, (image, mask) in enumerate(arrays(root, record)):
        features = {s: cached(root, key, receipt, s, i) for s in SOURCES}
        yield image, mask, features


def membership(groups):
    roles = {"support", "calibration", "siemens", "toshiba"}
    if set(groups) != roles or len(groups["support"]) != 10 or len(groups["calibration"]) != 8:
        raise ValueError("Invalid patient groups")
    seen = set()
    for name, keys in groups.items():
        prefix = "T" if name == "toshiba" else "S"
        for key in keys:
            if key in seen or not key.startswith(prefix):
                raise ValueError("Duplicate or misplaced patient")
            seen.add(key)
    return seen


def demographics(records, groups):
    result = {}
    for name, keys in groups.items():
        cases = [records[k] for k in keys]
        targets = [t for r in cases for t in r["targets"]]
        result[name] = {
            "patients": len(keys),
            "marks": len(targets),
            "reader_sessions_with_marks": sum(
                len({t["reader"] for t in r["targets"]}) for r in cases
            ),
            "slice_spacing_range_mm": [f(r["spacing_z"] for r in cases) for f in (min, max)],
            "min_crop_retention": min(t["retention"] for t in targets),
            "max_centroid_shift_mm": max(t["shift"] for t in targets),
        }
    return result


def run(root, destination):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    if file_hash(DESIGN) != DESIGN_HASH:
        raise ValueError("Study design changed")
    records, groups = load(root)
    eligible = membership(groups)
    if eligible != {k for k, r in records.items() if r["status"] == "eligible"}:
        raise ValueError("Eligibility changed")
    destination.mkdir(parents=True, exist_ok=False)
    pool = []
    for key in groups["support"]:
        pool.append(support_moments(samples(root, records[key], groups["support"])))
        print("Fitted support moments", len(pool), flush=True)
    models, error = fit(pool)
    lock = signature(models)
    plan = schedules()
    receipt = {
        "study": "Exploratory LIDC-IDRI reader-specific localization. No clinical deployment.",
        "test_access": False,
        "pretraining_overlap": "NOT_ESTABLISHED",
        "design_sha256": DESIGN_HASH,
        "source_package": implementation_fingerprint(),
        "catalog_sha256": CAT_HASH,
        "annotation_archive_sha256": XML_HASH,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "frozen_encoders": ENCODERS,
        "counts_by_status": {
            m: dict(Counter(r["status"] for r in records.values() if r["make"] == m))
            for m in ("SIEMENS", "TOSHIBA")
        },
        "partition_fingerprint": fingerprint(groups),
        "source_series_fingerprint": fingerprint([r["dicom_sha256"] for r in records.values()]),
        "image_and_mask_fingerprint": fingerprint(
            [t["sha256"] for r in records.values() for t in r["targets"]]
        ),
        "groups": demographics(records, groups),
        "trainable_parameters": {a: sum(BLOCKS[a]) + 1 for a in ARMS},
        "fit_count": len(plan) * len(ARMS),
        "frozen_encoder_parameters": 4399344,
        "support_marks_per_fit": {
            str(k): [
                sum(len(records[groups["support"][i]]["targets"]) for i in ids)
                for (budget, _), ids in plan.items()
                if k == budget
            ]
            for k in (1, 5, 10)
        },
        "largest_solve_residual": error,
        "largest_projection_error": max(
            max(cache(root, k, records[k])["readback_max_error"].values()) for k in eligible
        ),
        "fixed_heads_sha256": lock,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "monai": monai.__version__,
            "simpleitk": sitk.Version_VersionString(),
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
    }
    write_json(destination / "lock.json", seal(receipt))
    for group in ("calibration", "siemens", "toshiba"):
        for i, key in enumerate(groups[group]):
            results = evaluate_patient(
                models,
                samples(root, records[key], groups[group]),
                calibration=group == "calibration",
            )
            rows = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in results.items()}
            rows["reader"] = [t["reader"] for t in records[key]["targets"]]
            rows.update({"group": group, "order": i, "fit": lock})
            write_json(destination / group / f"{i:03d}.json", seal(rows))
            print(group, i + 1, "of", len(groups[group]), flush=True)
    if signature(models) != lock:
        raise ValueError("Head changed after fitting")
    write_json(
        destination / "finished.json",
        seal(
            {
                "run": fingerprint(receipt),
                "records": fingerprint(
                    [file_hash(p) for p in sorted(destination.glob("*/*.json"))]
                ),
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
