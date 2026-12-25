"""Reconstruct the public, development-only LIDC-IDRI sample. Raw files stay local."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import SimpleITK as sitk
import torch

from medfm_adapt3d.baseline.artifacts import file_hash, fingerprint, read_sealed, seal, write_json
from medfm_adapt3d.baseline.candidates import candidate_identity
from medfm_adapt3d.data.lidc_manifest import build_lidc_manifest
from medfm_adapt3d.preprocessing import (
    GeometryPreservationError,
    LIDCContourError,
    load_ct_dicom_series,
    load_preprocessing_protocol,
    rasterize_reader_nodule,
)
from medfm_adapt3d.preprocessing.dicom import DICOMValidationError
from medfm_adapt3d.preprocessing.geometry import (
    assert_same_geometry,
    build_axis_aligned_lps_reference,
    crop_around_physical_point,
    orient_to_lps,
    resample_ct,
)
from medfm_adapt3d.preprocessing.pipeline import window_and_scale_ct
from medfm_adapt3d.preprocessing.quality import audit_mask_geometry, enforce_geometry_audit

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/preprocessing/lidc_candidate.yaml"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
CATALOG = API + "getSeries?Collection=LIDC-IDRI&Modality=CT&format=json"
XML = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"
CAT_HASH = "f83ee343f229240226e6e554a2a4ce9a73a414b88cb6ee0cbddc2eef4cf968e0"
XML_HASH = "644557a3aa305602609c718b0cae33a93be762e8901a80bcd9df735b0ec6ab90"
LIMITS = {"SIEMENS": 32, "TOSHIBA": 12}


def acquire(source, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with urlopen(source, timeout=300) as incoming, temp.open("wb") as output:
        shutil.copyfileobj(incoming, output)
    temp.replace(path)


def roster(root):
    """Pick series before reading pixels. Require one unambiguous XML per CT."""
    catalog, archive = root / "catalog.json", root / "xml.zip"
    if file_hash(catalog) != CAT_HASH or file_hash(archive) != XML_HASH:
        raise ValueError("Catalog or XML archive differs from the study snapshot")
    rows = json.loads(catalog.read_bytes())
    multiplicity = Counter(r["PatientID"] for r in rows)
    matches = defaultdict(list)
    selected = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.lower().endswith(".xml"):
                continue
            with z.open(name) as xml:
                header = xml.read(4096)
            tags = [
                re.search(b"<" + tag + b">([^<]+)<", header, re.I)
                for tag in (b"StudyInstanceUid", b"SeriesInstanceUid")
            ]
            if all(tags):
                matches[tuple(t[1].decode().strip() for t in tags)].append(name)
        for make, limit in LIMITS.items():
            cases = sorted(
                (
                    r
                    for r in rows
                    if multiplicity[r["PatientID"]] == 1 and r["Manufacturer"] == make
                ),
                key=lambda r: r["PatientID"],
            )
            # Remove the entire earlier cohort before applying acquisition filters.
            if make == "SIEMENS":
                cases = cases[10:]
            slot = 0
            for r in cases:
                files = matches[r["StudyInstanceUID"], r["SeriesInstanceUID"]]
                if len(files) != 1 or not 95 <= r["ImageCount"] <= 160:
                    continue
                if b"<characteristics>" not in z.read(files[0]):
                    continue
                selected[f"{make[0]}{slot:02d}"] = (r, files[0])
                slot += 1
                if slot == limit:
                    break
            if slot != limit:
                raise ValueError("Insufficient eligible cases")
    if len({r["PatientID"] for r, _ in selected.values()}) != sum(LIMITS.values()):
        raise ValueError("Patient repeated in screening roster")
    return selected


def native_target(scan, annotation, uids):
    """Rasterize on the smallest native subgrid enclosing all contour vertices plus a rim."""
    order = {uid: i for i, uid in enumerate(uids)}
    points = [(x, y, order[r.sop_instance_uid]) for r in annotation.rois for x, y in r.edge_points]
    if not points:
        raise LIDCContourError("No vertices")
    lower = np.maximum(0, np.min(points, axis=0) - 2)
    upper = np.minimum(scan.GetSize(), np.max(points, axis=0) + 3)
    start, size = lower.tolist(), (upper - lower).tolist()
    sub = sitk.RegionOfInterest(scan, size, start)
    rois = tuple(
        replace(r, edge_points=tuple((x - start[0], y - start[1]) for x, y in r.edge_points))
        for r in annotation.rois
    )
    return rasterize_reader_nodule(
        replace(annotation, rois=rois),
        source_image=sub,
        ordered_sop_instance_uids=uids[start[2] : start[2] + size[2]],
    )


def subgrid(full, start, size):
    grid = sitk.Image(size, sitk.sitkUInt8)
    grid.SetSpacing(full.GetSpacing())
    grid.SetDirection(full.GetDirection())
    grid.SetOrigin(full.TransformIndexToPhysicalPoint(start))
    return grid


def packed_targets(scan, ref, marks):
    """Use one bit per reader mask, with nearest-neighbor sampling on the full CT grid.

    A shifted origin can change ITK's tie breaking at half-voxel boundaries.
    Packing on the native grid retains the full transform for every reader.
    """
    for start in range(0, len(marks), 16):
        batch = marks[start : start + 16]
        packed = np.zeros(scan.GetSize()[::-1], dtype=np.uint16)
        for bit, r in enumerate(batch):
            pos = scan.TransformPhysicalPointToIndex(r.mask.GetOrigin())
            extent = tuple(slice(p, p + s) for p, s in zip(pos, r.mask.GetSize(), strict=True))
            packed[extent[::-1]] |= sitk.GetArrayViewFromImage(r.mask).astype(np.uint16) << bit
        native = sitk.GetImageFromArray(packed)
        native.CopyInformation(scan)
        del packed
        aligned = sitk.Resample(
            orient_to_lps(native),
            ref,
            sitk.Transform(3, sitk.sitkIdentity),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt16,
        )
        del native
        volume = sitk.GetArrayViewFromImage(aligned)
        for bit, r in enumerate(batch):
            local = build_axis_aligned_lps_reference(r.mask, ref.GetSpacing())
            low = np.array(ref.TransformPhysicalPointToContinuousIndex(local.GetOrigin()))
            a = np.maximum(0, np.floor(low).astype(int) - 2)
            b = np.minimum(ref.GetSize(), np.ceil(low).astype(int) + np.array(local.GetSize()) + 2)
            area = tuple(slice(x, y) for x, y in zip(a, b, strict=True))
            target = sitk.GetImageFromArray(((volume[area[::-1]] >> bit) & 1).astype(np.uint8))
            target.CopyInformation(subgrid(ref, a.tolist(), (b - a).tolist()))
            yield target
        del volume, aligned


def extract(scan, ref, raster, mask, protocol):
    """Retain the original 1 mm alignment, including its rounding and edge padding."""
    cfg = protocol.preprocessing
    center = raster.candidate_center_mm_lps
    pos = np.array(ref.TransformPhysicalPointToContinuousIndex(center))
    index = np.floor(pos + 0.5).astype(int)
    size = cfg.crop_size_voxels(ref.GetSpacing())
    if size != (65, 65, 65) or tuple(ref.GetSpacing()) != (1.0, 1.0, 1.0):
        raise ValueError("Unexpected study grid")
    start = (index - 32).tolist()
    crop = subgrid(ref, start, list(size))
    scaled = window_and_scale_ct(
        resample_ct(scan, crop, outside_hu=cfg.hu_window[0]),
        hu_window=cfg.hu_window,
        output_range=cfg.output_range,
    )
    patch, error = crop_around_physical_point(
        mask, center_lps_mm=center, size_xyz=size, outside_value=0, output_pixel_id=sitk.sitkUInt8
    )
    assert_same_geometry(scaled, patch)
    audit = audit_mask_geometry(raster.mask, mask, patch, criteria=protocol.geometry_qc)
    enforce_geometry_audit(audit)
    if error > 0.867:
        raise ValueError("Unexpected centroid rounding")
    image = sitk.GetArrayFromImage(scaled)
    truth = sitk.GetArrayFromImage(patch)
    if not np.isfinite(image).all() or image.min() < -1.000001 or image.max() > 1.000001:
        raise ValueError("Invalid CT values")
    return image, truth, audit


def prepare(root, key, item):
    row, xml = item
    path = root / "zips" / (key + ".zip")
    folder = root / "aligned" / key
    receipt = folder / "record.json"
    if receipt.exists():
        return read_sealed(receipt)
    folder.mkdir(parents=True, exist_ok=True)
    acquire(API + "getImage?SeriesInstanceUID=" + row["SeriesInstanceUID"], path)
    config = load_preprocessing_protocol(CONFIG)
    record = {
        "identity": fingerprint(row),
        "key": key,
        "make": row["Manufacturer"],
        "config": file_hash(CONFIG),
        "status": "eligible",
        "targets": [],
    }
    raw = hashlib.sha256()
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            source = Path(tmp)
            with zipfile.ZipFile(path) as z, zipfile.ZipFile(root / "xml.zip") as xmlzip:
                slices = sorted(n for n in z.namelist() if n.endswith(".dcm"))
                if len(slices) != row["ImageCount"]:
                    raise ValueError("Incomplete series")
                for i, n in enumerate(slices):
                    data = z.read(n)
                    raw.update(data)
                    (source / f"{i:06d}.dcm").write_bytes(data)
                (source / "target.xml").write_bytes(xmlzip.read(xml))
            record["dicom_sha256"] = raw.hexdigest()
            (one,) = build_lidc_manifest(dicom_root=source, xml_root=source)
            if (
                one.patient_id != row["PatientID"]
                or one.dicom.manufacturer != row["Manufacturer"]
                or one.series_instance_uid != row["SeriesInstanceUID"]
                or one.study_instance_uid != row["StudyInstanceUID"]
                or not one.qc.passed
            ):
                raise ValueError("Patient, series or contour links differ")
            scan, meta = load_ct_dicom_series(
                source, series_instance_uid=one.series_instance_uid, policy=config.dicom
            )
            uids = meta.ordered_sop_instance_uids
            if meta.study_instance_uid != one.study_instance_uid or set(uids) != set(
                one.dicom.sop_instance_uids
            ):
                raise ValueError("SOP membership changed")
        record["spacing_z"] = float(meta.spacing_mm_xyz[2])
        targets = [a for a in one.annotations if a.is_large_nodule]
        if not targets:
            raise LIDCContourError("No eligible target")
        ref = build_axis_aligned_lps_reference(
            orient_to_lps(scan), config.preprocessing.target_spacing_mm
        )
        marks = [native_target(scan, ann, uids) for ann in targets]
        resized = packed_targets(scan, ref, marks)
        for i, (ann, mark, aligned) in enumerate(zip(targets, marks, resized, strict=True)):
            image, mask, qc = extract(scan, ref, mark, aligned, config)
            cid = candidate_identity(
                one.patient_id,
                one.study_instance_uid,
                one.series_instance_uid,
                ann.reader_slot,
                ann.reader_annotation_id,
            )
            blob = folder / f"{i:04d}.npz"
            np.savez_compressed(blob, image=image, mask=mask)
            record["targets"].append(
                {
                    "cid": cid,
                    "reader": ann.reader_slot,
                    "center": mark.candidate_center_mm_lps,
                    "file": blob.name,
                    "ratio": qc.resampled_volume_ratio,
                    "shift": qc.centroid_shift_mm,
                    "retention": qc.crop_volume_retention,
                    "sha256": file_hash(blob),
                }
            )
    except (GeometryPreservationError, LIDCContourError, DICOMValidationError) as e:
        record["status"] = type(e).__name__
        record["targets"] = []
    write_json(receipt, seal(record))
    return record


def split(records):
    """Patient allocation before any fitting. The earlier held-out partition has no role."""
    s, t = (
        sorted(k for k, r in records.items() if k.startswith(prefix) and r["status"] == "eligible")
        for prefix in ("S", "T")
    )
    if len(s) < 23 or len(t) < 5:
        raise ValueError("Insufficient patients after QC")
    order = [s[i] for i in torch.randperm(len(s), generator=torch.Generator().manual_seed(101))]
    pool = sorted(order[:10])
    support = [pool[i] for i in torch.randperm(10, generator=torch.Generator().manual_seed(211))]
    return {"support": support, "calibration": order[10:18], "siemens": order[18:], "toshiba": t}


def load(root):
    plan = roster(root)
    records = {}
    ids = set()
    for key, (row, _) in plan.items():
        record = read_sealed(root / "aligned" / key / "record.json")
        if (
            record["key"] != key
            or record["make"] != row["Manufacturer"]
            or record["config"] != file_hash(CONFIG)
            or record["identity"] != fingerprint(row)
        ):
            raise ValueError("Wrong patient or acquisition settings")
        if (record["status"] == "eligible") != bool(record["targets"]):
            raise ValueError("Inconsistent QC")
        for t in record["targets"]:
            if t["cid"] in ids:
                raise ValueError("Repeated candidate")
            ids.add(t["cid"])
        records[key] = record
    return records, split(records)


def arrays(root, record):
    if record["status"] != "eligible":
        raise ValueError("Case did not pass QC")
    for i, t in enumerate(record["targets"]):
        path = root / "aligned" / record["key"] / f"{i:04d}.npz"
        if file_hash(path) != t["sha256"]:
            raise ValueError("Crop changed")
        with np.load(path, allow_pickle=False) as obj:
            image, mask = obj["image"], obj["mask"]
        if (
            image.shape != mask.shape
            or image.shape != (65, 65, 65)
            or not mask.any()
            or not np.isin(mask, [0, 1]).all()
            or not np.isfinite(image).all()
        ):
            raise ValueError("Corrupt crop")
        yield image, mask.astype(bool)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    acquire(CATALOG, args.root / "catalog.json")
    acquire(XML, args.root / "xml.zip")
    for slot, spec in roster(args.root).items():
        res = prepare(args.root, slot, spec)
        print(slot, res["status"], len(res["targets"]), flush=True)
    print("Patient counts", {p: len(v) for p, v in load(args.root)[1].items()})
