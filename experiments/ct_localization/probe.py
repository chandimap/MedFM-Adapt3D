"""Closed-form patient-balanced probes on a common local lattice. No validation fitting."""

import hashlib
import math

import numpy as np
import torch

from medfm_adapt3d.baseline.metrics import segmentation_metrics

ARMS = ("center", "hu_center", "random", "random_center", "suprem", "suprem_center")
BLOCKS = {
    "center": (3,),
    "hu_center": (1, 3),
    "random": (240,),
    "random_center": (240, 3),
    "suprem": (240,),
    "suprem_center": (240, 3),
}
RIDGE = 0.01
OFFSETS = ((0, 0, 0), (3, 0, 0), (-3, 0, 0), (0, 3, 0), (0, -3, 0), (0, 0, 3), (0, 0, -3))
LOCAL = (slice(20, 45),) * 3
RADIUS = (2.0, 4.0, 8.0)


def schedules(n=10):
    """Ten equally weighted cyclic support sets per small budget, one full fit."""
    if n != 10:
        raise ValueError("The support pool must have ten patients")
    return {
        (k, start): tuple((start + i) % n for i in range(k))
        for k in (1, 5, 10)
        for start in range(n if k < n else 1)
    }


def radial(offset=(0, 0, 0)):
    coords = torch.arange(-12, 13, dtype=torch.float64)
    grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), 0).flatten(1)
    r2 = (grid - torch.tensor(offset)[:, None]).square().sum(0)
    return torch.stack([torch.exp(-r2 / (2 * s * s)) for s in RADIUS])


def weights(positive, kernel):
    """Each class has mass one half. Half the background mass is local."""
    p = positive.double()
    b = 1 - p
    if not 0 < float(p.sum()) < p.numel():
        raise ValueError("Both classes required within training window")
    return 0.5 * p / p.sum() + 0.25 * b / b.sum() + 0.25 * (b * kernel) / (b * kernel).sum()


def moment(matrix, target, weight):
    # The last two rows are intercept and response. Keep uncentered moments for pooling.
    a = torch.cat([matrix.double(), torch.ones_like(weight)[None], target[None]])
    a = a * weight.sqrt()
    return a @ a.T


def solve(moments, widths):
    """Normalize on the selected support only, then return raw-scale slopes and bias."""
    width = sum(widths)
    if moments.shape != (width + 2, width + 2) or abs(float(moments[-2, -2]) - 1) > 1e-7:
        raise ValueError("Malformed sufficient statistics")
    mu = moments[:width, -2]
    ybar = moments[-2, -1]
    cov = moments[:width, :width] - mu[:, None] * mu[None, :]
    xy = moments[:width, -1] - mu * ybar
    # Equivalent to a unit-variance transform followed by division by sqrt(block width).
    penalty = torch.tensor([n for n in widths for _ in range(n)], dtype=torch.float64)
    scale = cov.diag().clamp_min(1e-12) * penalty
    lhs = cov / scale.sqrt()[:, None] / scale.sqrt()[None, :] + RIDGE * torch.eye(
        width, dtype=torch.float64
    )
    rhs = xy / scale.sqrt()
    z = torch.linalg.solve(lhs, rhs)
    residual = float((lhs @ z - rhs).abs().max())
    beta = z / scale.sqrt()
    coef = torch.cat([beta, (ybar - mu @ beta).reshape(1)])
    if not torch.isfinite(coef).all() or not residual < 1e-8:
        raise ValueError("Ridge solve failed")
    return coef, residual


def support_moments(items):
    """One mean per patient regardless of the number of reader contours."""
    center = radial()
    sums = {}
    count = 0
    for image, target, features in items:
        count += 1
        pos = torch.from_numpy(target[LOCAL].copy()).flatten()
        w = weights(pos, center[1])
        y = pos.double() * 2 - 1
        hu = torch.from_numpy(image[LOCAL].copy()).reshape(1, -1)
        current = {
            "center": moment(center, y, w),
            "hu_center": moment(torch.cat([hu, center]), y, w),
        }
        for source in ("random", "suprem"):
            full = moment(torch.cat([features[source], center]), y, w)
            current[source + "_center"] = full
            # Remove exactly the three location channels, preserving intercept and target.
            keep = list(range(240)) + [243, 244]
            current[source] = full[keep][:, keep]
        for name, a in current.items():
            sums[name] = sums.get(name, 0) + a
    if not count:
        raise ValueError("An empty patient cannot contribute to fitting")
    return {name: x / count for name, x in sums.items()}


def fit(pool):
    plan = schedules(len(pool))
    result = {}
    errors = []
    for name in ARMS:
        matrices = []
        for selected in plan.values():
            mean = sum(pool[i][name] for i in selected) / len(selected)
            beta, resid = solve(mean, BLOCKS[name])
            matrices.append(beta)
            errors.append(resid)
        result[name] = torch.stack(matrices)
    return result, max(errors)


def signature(models):
    digest = hashlib.sha256()
    for name in ARMS:
        digest.update(name.encode())
        digest.update(models[name].contiguous().numpy().tobytes())
    return digest.hexdigest()


def score(name, coef, image, features, channel):
    """No reference or target-derived size is available in the prediction function."""
    n = channel.shape[1]
    if name == "center":
        values = coef[:, -1, None].expand(-1, n)
    elif name == "hu_center":
        hu = torch.from_numpy(image[LOCAL].copy()).reshape(1, -1)
        values = coef[:, :1] * hu + coef[:, -1, None]
    else:
        matrix = features[name.split("_")[0]]
        values = coef[:, :240] @ matrix.double() + coef[:, -1, None]
    if name.endswith("center"):
        values = values + coef[:, -4:-1] @ channel
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    return values


def observations(predictions, truth):
    """All voxels outside the local window are scored as background."""
    flat = truth[LOCAL].reshape(-1)
    pred = predictions.reshape(-1, flat.size)
    if truth.dtype != np.bool_ or pred.dtype != np.bool_ or not truth.any():
        raise ValueError("Expected binary predictions and positive references")
    tp = pred[:, flat].sum(axis=1)
    total = pred.sum(axis=1)
    n = int(truth.sum())
    return np.stack([2 * tp / (n + total), tp / n, abs(total - n), total == 0, tp == 0], axis=-1)


def physical(prediction, truth):
    full = np.zeros_like(truth)
    full[LOCAL] = prediction.reshape((25,) * 3)
    # Joint bounding box preserves all surfaces. The metric pads with background.
    idx = np.where(full | truth)
    box = tuple(slice(int(d.min()), int(d.max()) + 1) for d in idx)
    return segmentation_metrics(
        full[box], truth[box], spacing_mm_xyz=(1.0,) * 3, patient_id="local", candidate_id="local"
    )


def evaluate_patient(models, items, calibration=False):
    """Fixed fits only. Every annotated mark enters the patient average."""
    plan = list(schedules())
    index = plan.index((5, 0))
    cues = torch.stack([radial(d) for d in OFFSETS])
    metrics = []
    hd = []
    stress = []
    volume = []
    out_of_window = []
    for image, truth, features in items:
        row = []
        distances = []
        for arm in ("suprem_center",) if calibration else ARMS:
            coef = models[arm]
            logits = score(arm, coef, image, features, cues[0])
            if arm == "suprem_center":
                altered = logits[index] + (coef[index, -4:-1] @ (cues - cues[0]))
                stress.append(observations((altered >= 0).numpy(), truth)[:, 0])
            if not calibration:
                pred = (logits >= 0).numpy()
                measured = observations(pred, truth)
                row.append(measured)
                check = physical(pred[index], truth)
                if not math.isclose(check.dice, measured[index, 0], abs_tol=1e-12):
                    raise ValueError("Full-grid readback failed")
                distances.append(check.hd95_mm)
        if not calibration:
            metrics.append(np.stack(row))
            hd.append(distances)
        volume.append(int(truth.sum()))
        out_of_window.append(int(truth.sum() - truth[LOCAL].sum()))
    if not volume:
        raise ValueError("No observations")
    return {
        "metrics": np.array(metrics),
        "hd": hd,
        "stress": np.stack(stress),
        "volume": np.array(volume),
        "outside": np.array(out_of_window),
    }
