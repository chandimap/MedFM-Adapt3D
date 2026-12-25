# How much does the supplied nodule location matter?

A reader who outlines a pulmonary nodule also tells us where to look. Can a pretrained encoder improve segmentation with five labeled patients once a comparison model has the same location information?

**The answer depended on how the model received the location.** With explicit distance features, a linear probe on frozen SuPreM features scored 0.5753 mean Dice, compared with 0.5284 for the same probe on matched random features. The paired difference was **+0.0469** (95% patient bootstrap interval **+0.0190 to +0.0777**). Without those distance features, the same comparison favored the random encoder. Both models still saw a reader-centered image.

This exploratory analysis uses 40 LIDC-IDRI patients distinct from the [earlier pilot](research_evidence.md). Of 44 screened patients, four failed contour checks. Ten supplied the training pool, eight supplied alarm calibration and 22 supplied validation. The counts are 90, 93 and 177 reader marks respectively. The protocol treats the patient as the unit of analysis. No held-out test data entered this study.

[Methods and source credit](ct_localization_protocol.md) · [Design recorded before fitting](../evidence/ct_localization/design.json) · [Validation table](../evidence/ct_localization/validation.csv) · [Experiment record](../evidence/ct_localization/study.json) · [Statistical results](../evidence/ct_localization/replay.json)

## Segmentation on real CT scans

Each entry is mean validation Dice across 22 patients, weighting patients equally. At each of ten starting positions in the training pool, we fit each probe with the first patient and with the first five. We averaged the ten results per budget. The ten-patient column uses one fit per probe. The 126 fits used CPU PyTorch and frozen MONAI SegResNet features for the encoder arms. The two smaller controls used the same fitting procedure.

| Input to the probe | 1 patient | 5 patients | 10 patients |
|---|---:|---:|---:|
| Location alone | 0.4514 | 0.4520 | 0.4511 |
| CT intensity + location | 0.4905 | 0.5402 | 0.5413 |
| Random encoder | 0.2834 | 0.4782 | 0.4929 |
| Random + location | 0.4756 | 0.5284 | 0.5337 |
| SuPreM encoder | 0.3703 | 0.4449 | 0.4442 |
| SuPreM + location | 0.5281 | 0.5753 | 0.5771 |

![Dice by training budget and patient-level differences for the primary comparison](../evidence/ct_localization/controls.png)

**Primary comparison.** At five patients, the SuPreM probe with location scored higher for 14 validation patients and lower for eight. Its mean advantage over random features with location was +0.0485 for 11 Siemens patients and +0.0452 for 11 Toshiba patients. The interval above resamples patients within these two groups. It conditions on a fixed training pool and one random encoder seed. The two groups come from the same collection, and scanner manufacturer does not establish hospital identity.

**What changes the interpretation?**

- The five-coefficient intensity and location control scored 0.5402, exceeding the random encoder with location. The SuPreM advantage over this simple control was 0.0351. The encoder comparison without explicit distance channels gave −0.0333. These are descriptive contrasts. The primary result alone cannot establish a general advantage for pretraining.
- Five labeled patients meant 30–60 marks across training sets. At that budget the SuPreM + location score ranged from 0.5546 to 0.5957. The ten-patient score lies inside that range. These data do not establish that five patients suffice or that adding labels has no value.
- Giving each reading session equal weight within a patient yielded 0.5829 for SuPreM + location and 0.5416 for random + location. Different readers may have annotated different nodules. Reader agreement on individual lesions remains unmeasured.

Two **post hoc checks** examined the influence of the chosen patients. The primary difference ranged from +0.0312 to +0.0641 across the ten overlapping five-patient training sets. Omitting one validation patient at a time gave +0.0380 to +0.0506. These ranges describe sensitivity to this sample. They are not additional confidence intervals.

## Where masks still fail

| Resampled reference volume | Patients | Marks | Location | Intensity + location | Random + location | SuPreM + location |
|---|---:|---:|---:|---:|---:|---:|
| ≤150 mm³ | 12 | 64 | 0.1882 | 0.2528 | 0.2966 | 0.3494 |
| >150 mm³ | 22 | 113 | 0.5135 | 0.6112 | 0.5935 | 0.6278 |

These are descriptive five-patient Dice means. Patients can contribute to both rows. Even with the reader's location, small masks remained difficult. All arms predicted only inside a central 25³ grid. Ten validation marks extended beyond this grid. Consequently, 27,202 of 192,997 reference foreground voxels (14.1%) were unreachable. They stayed in the metric denominator.

Across five-patient fits, SuPreM + location gave mean voxel sensitivity 0.8250 and mean absolute volume error 1,165.3 mm³. Random + location gave 0.7643 and 1,268.9 mm³. Both had zero empty predictions. For the first five-patient fit only, patient-mean HD95 was 3.77 and 3.93 mm respectively, defined for all 177 marks. Overlap alone cannot establish accurate volumetry.

## Stress test on the same images

We displaced only the distance features by 3 mm along each signed axis for the first five-patient SuPreM + location fit. The CT, labels and output grid stayed fixed. Mean Dice fell from **0.5569 to 0.5061**, a decrease of 0.0508. All 22 patients had a lower mean across the six perturbations. This tests a specific artificial error in a model input. It does not measure how often a reader or detector mislocalizes nodules.

## Simulated monitoring

Would a cumulative sum (CUSUM) of reviewed segmentation errors detect that deterioration? We sampled patient losses with replacement. Arrival order, review availability, direction of error and change time are simulated. No deployment timeline was available.

Each row represents 10,000 sequences per scenario. False alarm is the probability of at least one alarm over 180 unchanged arrivals. The two detection columns count an alarm within 120 arrivals after onset, conditional on no alarm in the first 60. They differ in the fraction of subsequent arrivals affected by the 3 mm shift. The last column caps waiting time at 120 arrivals, including missed changes, in the 100% affected scenario.

| Patient pool | Reviews | False alarms | Eligible streams | 50% affected | 100% affected | Mean wait, capped at 120 |
|---|---:|---:|---:|---:|---:|---:|
| Siemens | All | 0.99% | 9,971 | 3.92% | 17.69% | 110.46 |
| Siemens | 25% | 1.29% | 9,980 | 3.02% | 8.52% | 116.11 |
| Toshiba | All | 0.00% | 10,000 | 0.00% | 0.00% | 120.00 |
| Toshiba | 25% | 0.01% | 10,000 | 0.01% | 0.01% | 120.00 |

**No change scenario reached a median alarm time within follow-up.** In the Siemens pool with full review and every arrival affected, 1,764 of 9,971 eligible sequences signaled. The other 8,207 did not. Over the same 120 arrivals, 70 of the paired unchanged sequences signaled. This gives an excess of 16.99 percentage points (Monte Carlo standard error 0.38 points). The capped waiting time is a post hoc description. It cannot recover the uncensored mean delay.

The chart targeted 5% false alarms on the eight calibration patients and achieved 4.96% and 5.00% on the calibration simulations. Both validation groups had lower false-alarm probabilities and frequent missed changes. In particular, Toshiba mean loss after perturbation was 0.4452, still below the chart allowance of 0.5696. This helps explain why the transferred limit rarely signaled. Only 11 patients supplied each validation distribution. A zero count here leaves the population rate unknown. We kept both thresholds fixed.

## Scope of inference

The model receives a location derived from the same annotation used for scoring. This estimates segmentation given a known candidate. Whole-scan detection, negative scans, independent sites, clinical reliability and downstream decisions remain outside the experiment. Upstream patient overlap is unresolved. The earlier adapter comparison remains blocked by its own optimization rule. The different cohort, field of view, fit and features prevent a before-and-after performance claim.

A useful next comparison would fix the crop independently of the scored reader, match nodules across readers, and test the same frozen probes on new patients. The intensity control and the observed failures on small or truncated masks provide concrete benchmarks for that experiment.


## Reproduce the analysis

Run from the repository root. The first command needs only Python and NumPy. It checks the recorded analysis scripts and tables, then recalculates the paired bootstrap and simulated monitoring. The second command exercises the project methods and evidence checks using the development environment. Neither command reads raw images or model weights.

```powershell
python experiments/ct_localization/replay.py
python -m pytest -q tests/test_ct_localization.py
```

### Refit from public scans

Use Python 3.12, the project installed in editable mode with development dependencies, and the [pinned checkpoint](../configs/foundation/suprem_segresnet.yaml) in the local checkpoints directory. The recorded run used Python 3.12.16, PyTorch 2.13.0+cpu, MONAI 1.6.0, NumPy 2.5.5 and SimpleITK 2.5.6 on Linux. No GPU is required.

Review the [data and model sources](ct_localization_protocol.md#source-credit) before beginning. The first command downloads about 1.5 GiB of public CT series plus the catalog and XML. Allow several additional GiB for temporary files, arrays and cached features. These paths hold sensitive source material and run records. Keep them local. Use new output directories for each full reproduction. Run the commands individually, stopping on any error.

```powershell
python experiments/ct_localization/cohort.py --root outputs/ct07_input
python experiments/ct_localization/crosscheck.py --root outputs/ct07_input --output outputs/ct07_fullcheck
python experiments/ct_localization/features.py --root outputs/ct07_input --checkpoint checkpoints/supervised_suprem_segresnet_2100.pth
python experiments/ct_localization/run.py --root outputs/ct07_input --output outputs/ct07_private
python experiments/ct_localization/report.py --run outputs/ct07_private --output outputs/ct07_report
python experiments/ct_localization/replay.py --evidence outputs/ct07_report
```

If the catalog or XML digest differs, stop and reconcile the source snapshot. Check the partition fingerprint, counts and source series fingerprint in `study.json` against the saved evidence. Compare all 54 rows of `validation.csv` and the [geometry check](../evidence/ct_localization/alignment.json) to the recorded run. File compression, numerical libraries and CPU kernels can affect hashes and decisions near zero. Investigate discrepancies before pooling any results. The full refit and the statistical replay answer different reproducibility questions.

The optional plot uses Matplotlib (3.10.8 for the published figure). The destination must be new.

```powershell
python experiments/ct_localization/figure.py --evidence outputs/ct07_report --output outputs/ct07_report/controls.png
```
