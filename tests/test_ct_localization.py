"""Regression checks for the localization controls, empirical metrics and simulated alarms."""

import csv
import importlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from medfm_adapt3d.baseline.artifacts import file_hash
from medfm_adapt3d.data.lidc_schema import ROIReference
from medfm_adapt3d.preprocessing import CandidatePreprocessor, load_preprocessing_protocol
from medfm_adapt3d.preprocessing.geometry import build_axis_aligned_lps_reference
from medfm_adapt3d.preprocessing.lidc_mask import RasterizedReaderNodule

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "experiments/ct_localization"
EVIDENCE = ROOT / "evidence/ct_localization"


@pytest.fixture(scope="module")
def ex():
    names = ("cohort", "features", "probe", "replay", "run", "report", "crosscheck")
    old = {n: sys.modules.pop(n, None) for n in names}
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.syspath_prepend(str(FOLDER))
            yield SimpleNamespace(**{n: importlib.import_module(n) for n in names})
    finally:
        torch.set_num_threads(threads)
        for n, v in old.items():
            sys.modules.pop(n, None)
            if v is not None:
                sys.modules[n] = v


def test_enrollment_excludes_entire_earlier_cohort(ex, tmp_path, monkeypatch):
    cases = []
    for i in range(57):
        cases.append(
            {
                "PatientID": f"subject{i:03d}",
                "Manufacturer": "SIEMENS" if i < 45 else "TOSHIBA",
                "StudyInstanceUID": str(i),
                "SeriesInstanceUID": str(i + 100),
                "ImageCount": 110,
            }
        )
    # Duplicate patient, a disallowed scan size, and a missing annotation.
    cases.append({**cases[20], "SeriesInstanceUID": "888"})
    cases[21]["ImageCount"] = 170
    (tmp_path / "catalog.json").write_text(json.dumps(cases), encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "xml.zip", "w") as z:
        for i in range(57):
            if i != 22:
                z.writestr(
                    f"{i}.xml",
                    f"<StudyInstanceUid>{i}</StudyInstanceUid>"
                    f"<SeriesInstanceUid>{i + 100}</SeriesInstanceUid><characteristics>",
                )
    with pytest.raises(ValueError, match="snapshot"):
        ex.cohort.roster(tmp_path)
    monkeypatch.setattr(ex.cohort, "CAT_HASH", file_hash(tmp_path / "catalog.json"))
    monkeypatch.setattr(ex.cohort, "XML_HASH", file_hash(tmp_path / "xml.zip"))
    roster = ex.cohort.roster(tmp_path)
    selected = [int(r["StudyInstanceUID"]) for r, _ in roster.values()]
    assert len(selected) == 44
    assert not set(selected).intersection([*range(10), 20, 21, 22])


def test_patient_disjointness(ex):
    records = {prefix + str(i): {"status": "eligible"} for prefix in "ST" for i in range(30)}
    records["S9"]["status"] = "rejected"
    groups = ex.cohort.split(records)
    assert groups == ex.cohort.split(dict(reversed(list(records.items()))))
    assert "S9" not in ex.run.membership(groups)
    groups["siemens"].append(groups["support"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        ex.run.membership(groups)


def test_reject_missing_support(ex):
    with pytest.raises(ValueError, match="access denied"):
        next(ex.run.samples(None, {"key": "T00", "targets": [{}]}, ["S01"]))
    with pytest.raises(ValueError):
        ex.cohort.split({})


def test_reader_packing_and_half_voxel_boundaries(ex):
    scan = sitk.Image([23, 19, 16], sitk.sitkFloat32)
    scan.SetSpacing((0.75, 0.75, 2.5))
    scan.SetOrigin((-151.0001, -13.6, 41.0))
    ref = build_axis_aligned_lps_reference(scan, (1.0,) * 3)
    sources = []
    for i in range(19):
        pix = np.zeros((5, 6, 7), dtype=np.uint8)
        pix[1:4, 1:4, 1:4] = 1
        pix[3, 4, 4] = i % 2
        mask = sitk.GetImageFromArray(pix)
        start = (i % 11, 3, 3)
        mask.CopyInformation(sitk.RegionOfInterest(scan, mask.GetSize(), start))
        sources.append(RasterizedReaderNodule(mask, mask.GetOrigin(), 1, str(i), ()))
    resized = ex.cohort.packed_targets(scan, ref, sources)
    for i, target in enumerate(resized):
        full = sitk.Image(scan.GetSize(), sitk.sitkUInt8)
        full.CopyInformation(scan)
        mask = sources[i].mask
        full = sitk.Paste(full, mask, mask.GetSize(), [0] * 3, [i % 11, 3, 3])
        expected = sitk.Resample(full, ref, sitk.Transform(), sitk.sitkNearestNeighbor)
        actual = sitk.Resample(target, ref, sitk.Transform(), sitk.sitkNearestNeighbor)
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(expected)
        )
    assert i == 18


def test_small_local_crop_matches_full_preprocessing(ex):
    proto = load_preprocessing_protocol(ex.cohort.CONFIG)
    array = np.full((72, 72, 72), -850, dtype=np.float32)
    array[34:37, 32:39, 32:39] = 100
    scan = sitk.GetImageFromArray(array)
    scan.SetOrigin((-27.125, 9.0, 50.25))
    mask = sitk.GetImageFromArray((array > 0).astype(np.uint8))
    mask.CopyInformation(scan)
    center = scan.TransformIndexToPhysicalPoint((35, 35, 35))
    raster = RasterizedReaderNodule(mask, center, 1, "one", ())
    full = CandidatePreprocessor(proto.preprocessing, proto.geometry_qc)(
        scan, candidate_center_mm_lps=center, mask=mask
    )
    ref = build_axis_aligned_lps_reference(scan, (1.0,) * 3)
    resized = next(ex.cohort.packed_targets(scan, ref, [raster]))
    ct, truth, audit = ex.cohort.extract(scan, ref, raster, resized, proto)
    np.testing.assert_array_equal(ct, full.image.numpy()[0])
    np.testing.assert_array_equal(truth, full.mask.numpy()[0])
    assert audit.passed


def test_invalid_polygon_fails(ex):
    from medfm_adapt3d.data.lidc_schema import ReaderNoduleAnnotation

    r = ROIReference("slice", 1.0, True, ((5, 4), (6, 5)))
    a = ReaderNoduleAnnotation(1, "mark", None, (r,))
    with pytest.raises(ValueError, match="three points"):
        ex.cohort.native_target(
            sitk.Image([10] * 3, sitk.sitkFloat32), a, ["a", "slice", *"bcdefghi"]
        )


def test_balanced_nested_sets(ex):
    fits = ex.probe.schedules()
    assert len(fits) == 21
    for i in range(10):
        assert set(fits[1, i]) < set(fits[5, i]) < set(fits[10, 0])
        assert sum(i in fits[5, j] for j in range(10)) == 5
    with pytest.raises(ValueError):
        ex.probe.schedules(9)


def test_ridge_against_augmented_least_squares(ex):
    x = torch.randn(25, 5, generator=torch.Generator().manual_seed(82), dtype=torch.float64)
    x[:, 2] = 5
    y = torch.sign(x[:, 0] + x[:, 4])
    w = torch.linspace(0.1, 1, 25, dtype=torch.float64)
    w /= w.sum()
    normal = ex.probe.moment(x.T, y, w)
    coef, residual = ex.probe.solve(normal, (2, 3))
    z = x - (w @ x)
    z /= torch.sqrt((w @ z.square()).clamp_min(1e-12) * torch.tensor([2, 2, 3, 3, 3]))
    design = torch.cat([z, torch.ones(25, 1, dtype=z.dtype)], 1)
    penalty = torch.eye(6, dtype=z.dtype) * np.sqrt(ex.probe.RIDGE)
    penalty[-1, -1] = 0
    direct = torch.linalg.lstsq(
        torch.cat([w.sqrt()[:, None] * design, penalty]),
        torch.cat([w.sqrt() * y, torch.zeros(6, dtype=z.dtype)]),
    ).solution
    torch.testing.assert_close(design @ direct, x @ coef[:-1] + coef[-1], atol=2e-7, rtol=2e-7)
    assert residual < 1e-10


def test_weights_and_degenerate_cases(ex):
    p = torch.tensor([False, True, True, False, False])
    w = ex.probe.weights(p, torch.arange(1, 6, dtype=torch.float64))
    assert float(w[p].sum()) == pytest.approx(0.5)
    assert float(w[~p].sum()) == pytest.approx(0.5)
    assert w[-1] > w[0]
    for b in (p | ~p, p & ~p):
        with pytest.raises(ValueError):
            ex.probe.weights(b, w)


def test_location_offsets_can_only_change_cued_arms(ex):
    v = torch.ones((240, 25**3), dtype=torch.float32)
    x = ex.probe.radial()
    y = ex.probe.radial(ex.probe.OFFSETS[1])
    for arm in ("random", "suprem", "random_center", "suprem_center", "center"):
        b = torch.ones((1, sum(ex.probe.BLOCKS[arm]) + 1), dtype=torch.float64)
        a = ex.probe.score(arm, b, None, {"random": v, "suprem": v}, x)
        c = ex.probe.score(arm, b, None, {"random": v, "suprem": v}, y)
        assert torch.equal(a, c) == (not arm.endswith("center"))


def test_cube_accounting_and_distance(ex):
    y = np.zeros((65,) * 3, bool)
    y[32, 32, 32] = y[32, 32, 48] = True
    pred = np.zeros((2, 25, 25, 25), bool)
    pred[0, 12, 12, 12] = True
    metrics = ex.probe.observations(pred, y)
    np.testing.assert_allclose(metrics[0], [2 / 3, 0.5, 1, 0, 0])
    np.testing.assert_allclose(metrics[1], [0, 0, 2, 1, 1])
    assert ex.probe.physical(pred[1], y).hd95_mm is None
    assert ex.probe.physical(pred[0], y).dice == pytest.approx(2 / 3)


def test_cached_grid_projection(ex, tmp_path):
    gen = torch.Generator().manual_seed(19)
    pyramid = [
        torch.randn((1, c, s, s, s), generator=gen)
        for c, s in zip((16, 32, 64, 128), (40, 20, 10, 5), strict=True)
    ]
    base = tmp_path / "features" / "case"
    base.mkdir(parents=True)
    p = base / "random-0000.npz"
    np.savez(p, pyramid[0][0, :, 4:29, 4:29, 4:29].numpy(), *[v[0].numpy() for v in pyramid[1:]])
    record = {"files": {p.name: file_hash(p)}}
    observed = ex.features.cached(tmp_path, "case", record, "random", 0)
    w = [torch.randn(x.shape[1], generator=gen) for x in pyramid]
    direct = sum(
        F.interpolate(
            (x * coef[None, :, None, None, None]).sum(1, keepdim=True),
            size=(40,) * 3,
            mode="trilinear",
            align_corners=False,
        )
        for x, coef in zip(pyramid, w, strict=True)
    )
    torch.testing.assert_close(
        torch.cat(w) @ observed, direct[0, 0, 4:29, 4:29, 4:29].flatten(), atol=4e-5, rtol=1e-5
    )
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        ex.features.cached(tmp_path, "case", record, "random", 0)


def test_patient_not_mark_weighting(ex):
    def row(n, score):
        return {
            "metrics": np.full((n, 6, 21, 5), score),
            "volume": np.ones(n),
            "reader": np.ones(n),
        }

    records = [row(1, 1.0), row(10, 0.0)]
    result = ex.report.tables(records, "test")
    assert all(r["dice"] == 0.5 for r in result)
    assert len(result) == 18


def test_paired_bootstrap_fixed_stratum_weights(ex):
    result = ex.replay.patient_interval({"siemens": [0.2, 0.2], "toshiba": [-0.1]})
    assert result["mean_difference"] == 0.1
    assert result["percentile_95"] == [0.1, 0.1]


def test_independent_cusum_identity(ex):
    rng = np.random.default_rng(444)
    losses = rng.integers(0, 10000, size=(180, 150))
    seen = rng.random(losses.shape) < 0.25
    raw = np.cumsum(np.where(seen, losses - 5500, 0), axis=0)
    chart = raw - np.minimum(0, np.minimum.accumulate(raw, axis=0))
    crossed = chart > 9000
    expected = np.where(crossed.any(0), crossed.argmax(0) + 1, 0)
    np.testing.assert_array_equal(ex.replay.cusum(losses, seen, 5500, 9000), expected)
    np.testing.assert_array_equal(ex.replay.cusum(losses, seen, 5500), chart.max(0))


def test_strict_limit_and_missing(ex):
    losses = np.array([[7, 7], [0, 6], [6, 5]])
    seen = np.array([[True, True], [False, True], [True, True]])
    np.testing.assert_array_equal(ex.replay.cusum(losses, seen, 5, 2), [3, 2])


def test_censoring_and_prefix(ex):
    stable = np.array([60, 0, 0, 0, 0, 0])
    chart = np.array([60, 61, 90, 180, 0, 0])
    out = ex.replay.outcomes(chart, stable)
    assert out["eligible"] == 5 and out["median_arrivals"] == 120
    assert out["conditional_p_by"]["30"] == 0.4
    assert ex.replay.outcomes(stable, stable)["median_arrivals"] is None
    with pytest.raises(ValueError, match="mismatch"):
        ex.replay.outcomes(chart, stable * 0)


def test_stream_replay_and_evidence(ex):
    ex.replay.verify(EVIDENCE)
    report = json.loads((EVIDENCE / "study.json").read_text(encoding="utf-8"))
    estimates = json.loads((EVIDENCE / "replay.json").read_text(encoding="utf-8"))
    with (EVIDENCE / "validation.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 54
    k5 = {r["arm"]: float(r["dice"]) for r in rows if r["group"] == "pooled" and r["k"] == "5"}
    diff = k5["suprem_center"] - k5["random_center"]
    assert estimates["primary"]["mean_difference"] == pytest.approx(diff, abs=2e-8)
    assert report["run"]["test_access"] is False
    assert report["run"]["fit_count"] == 126
    for group, charts in estimates["synthetic_temporal"]["evaluation"].items():
        assert len(report["loss_units_1e4"][group]) == report["run"]["groups"][group]["patients"]
        for chart in charts.values():
            assert len({v["eligible"] for v in chart.values()}) == 1
            for v in chart.values():
                assert v["no_alarm"] + v["after_change"] == v["eligible"]


def test_capped_time_includes_misses(ex):
    first = np.array([60, 61, 90, 180, 0, 0])
    null = np.array([60, 0, 0, 0, 0, 0])
    key = "post_hoc_mean_arrivals_capped_at_120"
    assert ex.replay.outcomes(first, null)[key] == (1 + 30 + 120 * 3) / 5
    assert ex.replay.outcomes(null, null)[key] == 120
    assert ex.replay.outcomes(np.array([60]), np.array([60]))[key] is None


def test_cross_checks_of_exported_scores(ex):
    result = json.loads((EVIDENCE / "study.json").read_text(encoding="utf-8"))
    summary = result["run"]
    assert summary["design_sha256"] == ex.run.DESIGN_HASH == file_hash(EVIDENCE / "design.json")
    assert summary["frozen_encoders"] == ex.run.ENCODERS
    assert summary["checkpoint_sha256"] == ex.run.CHECKPOINT_SHA256
    assert summary["catalog_sha256"] == ex.cohort.CAT_HASH
    assert summary["annotation_archive_sha256"] == ex.cohort.XML_HASH
    assert sum(v["patients"] for v in summary["groups"].values()) == 40
    assert sum(v["marks"] for v in summary["groups"].values()) == 360
    assert sum(v["marks"] for v in result["reference_size_mm3"].values()) == 177
    checks = result["post_hoc_checks"]
    with (EVIDENCE / "validation.csv").open(encoding="utf-8") as f:
        rows = {(r["group"], r["arm"], int(r["k"])): r for r in csv.DictReader(f)}
    assert len(rows) == 54
    for (group, arm, k), r in rows.items():
        if group != "pooled":
            continue
        for field in ex.report.FIELDS:
            pair = [float(rows[g, arm, k][field]) for g in ex.replay.GROUPS]
            assert np.mean(pair) == pytest.approx(float(r[field]), abs=1.1e-8)
        if k == 5:
            means = checks["k5_by_rotation"][arm]
            for name, x in [
                ("dice", np.mean(means)),
                ("min_fit_dice", min(means)),
                ("max_fit_dice", max(means)),
                ("first_fit_dice", means[0]),
            ]:
                assert x == pytest.approx(float(r[name]), abs=1.1e-8)
    deltas = np.concatenate(list(result["primary_paired_dice"].values()))
    dropped = [np.delete(deltas, i).mean() for i in range(len(deltas))]
    np.testing.assert_allclose(
        [min(dropped), max(dropped)], checks["leave_one_patient_out_range"], atol=1e-8, rtol=0
    )
    assert np.median(deltas) == pytest.approx(checks["median_patient_delta"], abs=1e-8)
    diffs = np.subtract(
        checks["k5_by_rotation"]["suprem_center"], checks["k5_by_rotation"]["random_center"]
    )
    np.testing.assert_allclose(diffs, checks["paired_delta_by_rotation"], atol=1.6e-8, rtol=0)
    assert diffs.mean() == pytest.approx(deltas.mean(), abs=1.1e-8)
    alignment = json.loads((EVIDENCE / "alignment.json").read_text(encoding="utf-8"))
    assert alignment["cases"] == len(ex.crosscheck.CASES)
    assert alignment["marks"] == 11 and alignment["voxel_positions"] == 11 * 65**3
    assert alignment["mask_disagreements"] == alignment["maximum_normalized_ct_error"] == 0


def test_detect_changed_csv(ex, tmp_path):
    for name in ("checks.json", "study.json", "replay.json", "design.json", "validation.csv"):
        (tmp_path / name).write_bytes((EVIDENCE / name).read_bytes())
    with (tmp_path / "validation.csv").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="validation.csv"):
        ex.replay.verify(tmp_path)
