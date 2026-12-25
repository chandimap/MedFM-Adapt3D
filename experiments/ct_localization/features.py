"""Cache frozen multiscale features. Image data only, with no head fitting or labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cohort import ROOT, load

from medfm_adapt3d.baseline.artifacts import file_hash, fingerprint, read_sealed, seal, write_json
from medfm_adapt3d.foundation.model import build_frozen_model
from medfm_adapt3d.foundation.provenance import load_model_record

CONFIG = ROOT / "configs/foundation/suprem_segresnet.yaml"
BATCH = 4
SOURCES = ("random", "suprem")
WIDTHS = (16, 32, 64, 128)


def encoders(checkpoint):
    models = {}
    record = load_model_record(CONFIG)
    for source in SOURCES:
        model, receipt = build_frozen_model(
            record,
            arm=source + "_frozen",
            head_seed=991,
            checkpoint=checkpoint if source == "suprem" else None,
        )
        model.eval()
        model.encoder.to(memory_format=torch.channels_last_3d)
        digest = receipt["encoder_initial_sha256"]
        model.assert_frozen(digest)
        models[source] = (model, digest)
    return models


def crop(image):
    if image.shape != (65, 65, 65) or image.dtype != np.float32 or not np.isfinite(image).all():
        raise ValueError("Expected a normalized CT crop")
    return image[16:49, 16:49, 16:49]


def inputs(images):
    x = torch.from_numpy(np.stack([crop(image) for image in images]))[:, None]
    return F.pad(x, (0, 7, 0, 7, 0, 7), mode="replicate").contiguous(
        memory_format=torch.channels_last_3d
    )


def maps(features):
    """Match projection then trilinear interpolation on the padded grid, at indices 4..28."""
    out = []
    for f, width in zip(features, WIDTHS, strict=True):
        full = (
            f
            if width == 16
            else F.interpolate(f, size=(40,) * 3, mode="trilinear", align_corners=False)
        )
        out.append(full[:, :, 4:29, 4:29, 4:29].flatten(2))
    return torch.cat(out, 1)


def image_only(root, key, i, t):
    path = root / "aligned" / key / f"{i:04d}.npz"
    if file_hash(path) != t["sha256"]:
        raise ValueError("CT file changed")
    with np.load(path, allow_pickle=False) as data:
        return data["image"]


@torch.no_grad()
def cache_patient(root, key, record, models):
    if record["status"] != "eligible" or record["key"] != key:
        raise ValueError("Ineligible scan")
    out = root / "features" / key
    out.mkdir(exist_ok=True, parents=True)
    receipt = out / "cache.json"
    ids = {s: m[1] for s, m in models.items()}
    if receipt.exists():
        saved = read_sealed(receipt)
        if saved["encoders"] != ids or saved["input"] != fingerprint(record):
            raise ValueError("Cached computation differs")
        return
    files = {}
    checks = {}
    targets = record["targets"]
    for start in range(0, len(targets), BATCH):
        group = targets[start : start + BATCH]
        images = [image_only(root, key, i, t) for i, t in enumerate(group, start)]
        data = inputs(images)
        for source, (model, _) in models.items():
            pyramid = model.encoder(data)
            if start == 0:
                # Linear projection commutes with interpolation. Check against the original head.
                w = torch.cat([p.weight.flatten() for p in model.head.projections])
                direct = model.head(pyramid, (40,) * 3)[:1, 0, 4:29, 4:29, 4:29].flatten()
                other = w @ maps([x[:1] for x in pyramid])[0] + model.head.bias.flatten()[0]
                checks[source] = float((direct - other).abs().max())
                if not checks[source] < 1e-4:
                    raise ValueError("Dense probe alignment changed")
            for i in range(len(group)):
                file = out / f"{source}-{start + i:04d}.npz"
                # Store only the used stride-one block, plus coarser native maps.
                arrays = [
                    pyramid[0][i, :, 4:29, 4:29, 4:29].numpy(),
                    *[v[i].numpy() for v in pyramid[1:]],
                ]
                np.savez(file, *arrays)
                files[file.name] = file_hash(file)
    for model, digest in models.values():
        model.assert_frozen(digest)
    write_json(
        receipt,
        seal(
            {
                "input": fingerprint(record),
                "encoders": ids,
                "files": files,
                "readback_max_error": checks,
            }
        ),
    )


def cached(root, key, receipt, source, i):
    path = root / "features" / key / f"{source}-{i:04d}.npz"
    if file_hash(path) != receipt["files"][path.name]:
        raise ValueError("Feature integrity check failed")
    with np.load(path, allow_pickle=False) as data:
        first = torch.from_numpy(data["arr_0"]).flatten(1)
        coarser = [torch.from_numpy(data[f"arr_{j}"])[None] for j in range(1, 4)]
    blocks = [first] + [
        F.interpolate(
            v.contiguous(memory_format=torch.channels_last_3d),
            size=(40,) * 3,
            mode="trilinear",
            align_corners=False,
        )[0, :, 4:29, 4:29, 4:29].flatten(1)
        for v in coarser
    ]
    matrix = torch.cat(blocks)
    if matrix.shape != (240, 25**3) or not matrix.isfinite().all():
        raise ValueError("Invalid feature matrix")
    return matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    enc = encoders(args.checkpoint)
    records, _ = load(args.root)
    for key, record in records.items():
        if record["status"] == "eligible":
            cache_patient(args.root, key, record, enc)
            print("Encoded", key, flush=True)
