"""Compare optimized preprocessing with the original full-volume candidate builder."""

import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from cohort import CONFIG, arrays, roster

from medfm_adapt3d.baseline.artifacts import read_sealed, write_json
from medfm_adapt3d.baseline.candidates import CandidateIndex, prepare_lidc_candidates

CASES = ("S01", "S02", "T01")


def compare(root, full):
    masks = 0
    voxels = 0
    different = 0
    peak = 0.0
    for key in CASES:
        index = CandidateIndex(full / key / "index.json")
        item = read_sealed(root / "aligned" / key / "record.json")
        ids = [t["cid"] for t in item["targets"]]
        if not ids or set(ids) != set(index.by_id):
            raise ValueError("Full-volume and local mark membership differ")
        for cid, (ct, mask) in zip(ids, arrays(root, item), strict=True):
            # Development-only preprocessing readback, with no patient partition changes.
            image, ref = index.load(cid)
            peak = max(peak, float(np.abs(ct - image[0].numpy()).max()))
            different += int((mask != ref[0].numpy()).sum())
            masks += 1
            voxels += mask.size
    if different or peak > 1e-6:
        raise ValueError("Geometry equivalence check failed")
    return {
        "cases": len(CASES),
        "marks": masks,
        "voxel_positions": voxels,
        "mask_disagreements": different,
        "maximum_normalized_ct_error": peak,
        "scope": "Selected engineering checks only. No model outcomes compared.",
    }


def reproduce(root, output):
    plan = roster(root)
    output.mkdir(exist_ok=False, parents=True)
    for key in CASES:
        _, name = plan[key]
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            path = Path(tmp)
            with zipfile.ZipFile(root / "zips" / (key + ".zip")) as z:
                for i, n in enumerate(sorted(n for n in z.namelist() if n.endswith(".dcm"))):
                    (path / f"{i:06d}.dcm").write_bytes(z.read(n))
            with zipfile.ZipFile(root / "xml.zip") as z:
                (path / "annotations.xml").write_bytes(z.read(name))
            prepare_lidc_candidates(
                dicom_root=path, xml_root=path, preprocessing_path=CONFIG, output=output / key
            )
    result = compare(root, output)
    write_json(output / "alignment.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.root, args.output)
