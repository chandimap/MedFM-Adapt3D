# MedFM-Adapt3D

**Trustworthy, Label-Efficient Adaptation of 3D Medical Models for Pulmonary-Nodule Analysis under Annotation Scarcity and Distribution Shift.**

MedFM-Adapt3D is a Python 3.12, PyTorch, and MONAI research codebase for
auditable 3D thoracic-CT experiments.

## Implemented Research Safeguards

- patient-level leakage prevention,
- reproducible nested few-shot cohorts,
- dataset-lineage checks,
- trainable-parameter accounting,
- reproducibility and runtime provenance,
- exact LIDC-IDRI DICOM/XML identity reconciliation,
- reader-specific annotation preservation,
- SOP-linked reader-contour rasterization without consensus collapse,
- explicit DICOM stored-value-to-HU conversion,
- physical-coordinate image/mask alignment checks,
- LPS orientation and 1 mm isotropic spacing normalization,
- linear CT and nearest-neighbour mask interpolation,
- physical candidate-centred 3D crops, and
- size-aware tiny-nodule volume, centroid, and crop-preservation gates.

LUNA16 is derived from LIDC-IDRI and is not represented as an independent
external dataset.

## Preprocessing Contract

The version-controlled preprocessing protocol is
[`configs/preprocessing/lidc_candidate.yaml`](configs/preprocessing/lidc_candidate.yaml).
It fixes coordinate convention, spacing, HU window, interpolation semantics,
crop extent, and mask-preservation thresholds before model experiments.

## Conventional Random Reference

The baseline implements **oracle-centred localized 3D pulmonary-nodule
segmentation** with randomly initialized MONAI SegResNet. Reference annotations
supply candidate centres. Nested budgets count 1, 5, 10, or 20 labelled patients;
five prespecified initialization seeds share locked partitions and support sets.
Patient-balanced reader rotation, step-based optimization, validation-only
checkpoint selection, pre-test adequacy gates, physical metrics, and immutable local artifacts provide
inspectable reference-model evidence.

Real-data engineering uses train/validation only. Definitive testing requires
a common frozen recipe calibrated at the smallest/largest feasible K. A run
still improving at its optimizer-step cap cannot release test. Input metadata
contains CT geometry and the declared oracle centre; additional mask QC remains
restricted to authorized target loads. Spatial reflections are disabled.

Repeated model seeds quantify initialization/optimization variability conditional
on one fixed patient partition and one fixed nested support ordering. They do
not quantify alternative partitions, alternative K-patient support samples, or
patient/population uncertainty. All seeds remain inspectable. The small pilot can
verify software without satisfying every label budget.

See the [baseline protocol](docs/random_baseline_protocol.md),
[Windows local release gate](docs/random_baseline_local_release.md), and
[verification evidence](docs/random_baseline_verification.md).

This establishes a conventional reference, not whole-scan detection, screening,
malignancy diagnosis, clinical deployability, or evidence that any K is clinically
sufficient. Comparisons with different architectures or trainability cannot
attribute performance differences solely to pretraining. No real LIDC
baseline performance has been measured in the supplied verification environment.

Raw medical images, generated manifests, caches, model weights and private
runs stay local. Published summaries and synthetic fixtures support
reproducibility checks.

## Audited Frozen Representation

One pretrained family is integrated: the pinned **SuPreM SegResNet 2100-CT
encoder**, with a newly initialized 241-parameter multiscale dense linear
segmentation head. Every encoder tensor must load exactly; parameters and
buffers remain frozen. An architecture-matched frozen random encoder uses
identical head initialization, patient partitions, support sets, and optimization.
The existing fully trainable conventional reference remains a separate comparator.

Exact checkpoint bytes are identified and verified. **Patient-level pretraining
overlap with LIDC-IDRI is NOT_ESTABLISHED.** Engineering and train/validation
adaptation are enabled; held-out test access, clean-generalization claims, and
clinical-performance claims are disabled for this integration. Both arms retain
the indexed thoracic preprocessing; compatibility with the source input recipe
is unestablished. Published VoCo 10k pretraining includes LIDC/LUNA16 and is
excluded from a clean LIDC comparison.

See the [representation protocol](docs/frozen_representation_protocol.md),
[source audit](configs/foundation/suprem_segresnet.yaml), and
[verification record](docs/frozen_representation_verification.md). No upstream
code, pretrained tensors, or adapted encoder tensors are distributed here.

## Parameter-efficient feature adaptation

A 128-parameter residual adapter trains alongside a 241-parameter segmentation
probe on frozen convolutional SuPreM features. A ten-patient LIDC-IDRI pilot
compared four arms at one- and five-patient label budgets. After 256 updates,
the pretrained adapter reached selected validation Dice of 0.02286 and 0.01596.
The matched head scored zero at both budgets. Each pretrained pair failed the
prespecified optimization-adequacy comparison rule. The evidence supports
correct task-parameter adaptation and leaves a performance advantage unresolved.
[Methods, clinical diagnostics, original runs and reproduction commands](docs/research_evidence.md)

## Label efficiency with a supplied nodule location

How much does a pretrained encoder add when a reader supplies the nodule
center? We compared six probes on 40 additional LIDC-IDRI patients. Ten
formed a training pool, eight supplied alarm calibration, and 22 supplied
development validation. The study fitted 126 probes across three label budgets.

With five labeled patients and explicit location features, mean validation
Dice was **0.5753 with SuPreM and 0.5284 with a matched random encoder**.
The paired difference was +0.0469 (95% patient bootstrap interval +0.0190
to +0.0777). CT intensity and location alone reached 0.5402. Without
explicit distance features the random encoder scored higher at this budget.
All probes received a reader-centered crop. This limits inference to
segmentation of known candidates.

Shifting the location features by 3 mm reduced mean Dice by 0.0508 for
one fixed fit. A separate simulation using the measured losses found
frequent missed changes under a fixed alarm rule. The study uses internal
validation and simulated time. Clinical monitoring remains unevaluated.

[Results and reproduction](docs/ct_localization.md) ·
[Study design](docs/ct_localization_protocol.md) ·
[Validation scores](evidence/ct_localization/validation.csv)

## Development Checks

```bash
python -m pytest
ruff check .
python -m compileall -q src scripts tests experiments/ct_localization
python scripts/validate_research_contract.py
python scripts/validate_preprocessing_contract.py
python scripts/validate_random_baseline_contract.py
python scripts/smoke_random_baseline.py
python scripts/validate_frozen_representation_contract.py
python scripts/validate_feature_evidence.py
python experiments/ct_localization/replay.py
```

## Licence and Use Restrictions

Copyright (c) 2026 Chandima Liyana. All rights reserved.

This repository is source-available for limited research evaluation; it is not
open-source software and is not licensed for clinical use, redistribution,
derivative works, or incorporation into another project without prior written
permission. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
