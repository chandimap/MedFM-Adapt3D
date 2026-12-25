# What does the model learn when we supply the nodule location?

This is an exploratory development study of label-efficient adaptation. The endpoint is the overlap of a predicted 3D nodule mask with a reader's contour when the nodule center is supplied. The [original CT pilot](research_evidence.md) found that the pretrained head could fit a training mark yet fail to localize validation nodules. A second question follows from that observation. If a localized probe recovers overlap, how much discrimination does pretraining add after controlling for the information in the center itself?

The [design record](../evidence/ct_localization/design.json) was written after inspecting catalog metadata, annotation counts and preprocessing feasibility, before fitting the study probes. It is an internal record. This study has no public preregistration. Its intervention, support sets, cohort and fitting method differ from the earlier pilot. The earlier optimization gate remains in force for that comparison.

## Cohort and unit of analysis

The source is the public [LIDC-IDRI collection](https://www.cancerimagingarchive.net/collection/lidc-idri/). The [screening code](../experiments/ct_localization/cohort.py) pins the CT catalog and XML archive by SHA-256. It requires exactly one CT series per patient and excludes the first ten eligible Siemens patients in the catalog **before** applying any further criteria. All ten patients of the earlier pilot are therefore outside the new experiment. No previous test arrays are used.

For a CPU-sized sample we required 95–160 DICOM instances, exactly one XML header matching both study and series, and a characteristics element. Among these patients we screened the first 32 Siemens and 12 Toshiba cases in lexical identifier order. This choice limits the acquisition protocols represented. A nodule mark requires nonempty reader characteristics under the original parser. A contour or geometry failure excludes the whole patient. No replacement scans were drawn. A catalog identity mismatch or incomplete series stops processing.

| Group | Patients | Reader marks | Scan-local reading sessions with marks | Slice spacing, mm |
|---|---:|---:|---:|---:|
| Siemens training pool | 10 | 90 | 34 | 3.0–5.0 |
| Siemens alarm calibration | 8 | 93 | 29 | 3.0–5.0 |
| Siemens validation | 11 | 103 | 42 | 1.8–3.0 |
| Toshiba validation | 11 | 74 | 43 | 2.0–3.0 |

Four screened patients had contours with fewer than three distinct vertices. Three were from the Siemens group and one from Toshiba. Their exclusion removes cases with difficult annotation geometry and can change the case mix. The 360 retained marks include reader annotations that may describe the same lesion. The number of unique lesions is unknown. Reader slots are local to a scan. No reader consensus, cross-reader lesion matching or persistent reader identity is assumed.

Seed 101 permutes the sorted eligible Siemens patients. The first ten supply labels, the next eight calibrate alarms and the remainder enter development validation. All eligible Toshiba patients enter a separate development stratum. Each patient's scans and marks stay together. Scanner manufacturer is an observational grouping within one collection. Slice spacing, reconstruction, case mix and manufacturer can be confounded. Hospital identity is unavailable.

## Spatial processing and error controls

DICOM rescale parameters convert pixels to HU. A contour must reference a valid SOP instance at the corresponding slice position. The [original protocol](../configs/preprocessing/lidc_candidate.yaml) governs physical geometry, LPS orientation, 1 mm resampling, interpolation and small-nodule tolerances. HU values are clipped to [−1000, 400] and scaled to [−1, 1]. Each crop is centered using the source reader mask's physical centroid. This is a strong label-derived localization cue.

Rasterization uses a bounded native region with the original slice associations. For efficiency, up to 16 binary masks occupy separate bits of a native-grid integer image. Nearest-neighbor resampling of that image on the full reference grid preserves the individual bits. A preliminary attempt to resample masks after shifting the grid origin disagreed at a half-voxel boundary. Those arrays were discarded from the analysis. The final method keeps the full-grid transform, then separates the masks and runs volume, centroid and retention checks. CT intensities use trilinear interpolation on the corresponding 65³ grid.

A separate [full-volume cross-check](../experiments/ct_localization/crosscheck.py) uses the original candidate builder on three selected cases from the two manufacturers. Across 11 marks and 3,020,875 voxel positions the normalized CT arrays matched exactly and the binary masks had zero disagreements. This is a sampled implementation check. The measured minimum crop retention and maximum centroid shifts of all retained patients are in the [run record](../evidence/ct_localization/study.json).

## What the six probes control

The [frozen feature extraction](../experiments/ct_localization/features.py) uses the project’s MONAI SegResNet encoder and CPU PyTorch. The [pinned SuPreM model](../configs/foundation/suprem_segresnet.yaml) is compared with a single random encoder from the same implementation, initialized with seed 887. Encoder parameters and buffers are checked before and after caching. Four scales contribute 16, 32, 64 and 128 channels. The projection/interpolation order is cross-checked against the existing multiscale head on the first mark of each patient. The model is frozen during extraction. The encoder sees only the centered CT, with no mask channel.

| Probe | Features supplied to the linear fit | Fitted coefficients including intercept |
|---|---|---:|
| Location | Three radial functions of distance | 4 |
| CT intensity + location | Normalized voxel intensity and three radial functions | 5 |
| Random | Random encoder features | 241 |
| Random + location | Random encoder features and radial functions | 244 |
| SuPreM | Pretrained encoder features | 241 |
| SuPreM + location | Pretrained encoder features and radial functions | 244 |

Each encoder contains 4,399,344 frozen parameters. The 241- and 244-coefficient variants fit 0.005478% and 0.005546% of their respective parameter totals. All parameters in the two small non-encoder controls are fitted. The adaptation step fits a dense linear probe. No residual adapter, decoder or encoder update is used.

All arms share the same localized field of view. The encoder receives a central 33³ input with right-side replicate padding to 40³ for stride alignment. Linear features are read on the central 25³ lattice after trilinear interpolation with `align_corners=False`. All predictions outside that lattice are background. Metrics use the entire 65³ reference. Reference foreground outside the lattice is counted as missed. The intensity and radial controls have exactly the same prediction support. Even the arms without radial features benefit from the centered crop and output restriction.

For the location channels, use `exp(−distance² / (2σ²))` at σ = 2, 4 and 8 mm relative to the central grid voxel. Each local target has ±1 labels. Foreground and background each receive half the loss weight. Background weights mix equal parts uniform and a 4 mm Gaussian restricted to background. Each patient's marks share weight equally, and patients have equal total weight.

The [PyTorch solver](../experiments/ct_localization/probe.py) pools weighted moments only from the selected patients, centers each channel, divides by its weighted standard deviation with variance floor 10⁻¹², then divides each feature block by the square root of its width. It minimizes the weighted squared error plus 0.01 times the squared slope norm, with an unpenalized intercept. It checks the normal-equation residual and maps coefficients back to the raw scale. A score of zero or more yields foreground. This score is not a calibrated probability. No validation threshold search or checkpoint selection takes place.

## Label budgets and comparisons

Seed 211 orders the ten training patients. At each of ten circular starting positions, the first patient gives K = 1 and the first five give K = 5. The full ten give one common K = 10 fit. Every patient appears once at K = 1 and five times at K = 5. All six probes see identical patients at each rotation. The ten rotations overlap, and their means cannot serve as independent replicates. Single-patient fits contain 2–21 marks, five-patient fits contain 30–60, and the ten-patient fit contains 90. Calibration adds eight separately labeled patients for the monitoring analysis.

The [fit and evaluation code](../experiments/ct_localization/run.py) locks all coefficients before validation. The primary contrast is SuPreM + location minus random + location at K = 5. Compute Dice per mark, average within patient and across the ten rotations, then compute the paired patient difference. Pool the 22 patients with equal weight. A 95% percentile interval resamples paired patient differences within each manufacturer, preserving both group sizes across 10,000 draws (seed 818). It conditions on one cohort design, fixed training pool, acquisition sample and encoder initialization. It does not account for uncertainty in the pretraining population or alternate training pools.

All other contrasts are descriptive. The [aggregate tables](../evidence/ct_localization/validation.csv) give ranges across support sets and a sensitivity analysis that weights scan-local reading sessions equally within patient. The [study record](../evidence/ct_localization/study.json) breaks down Dice by volume using a 150 mm³ cutoff on the resampled mask. The preprocessing check uses the same numeric cutoff on the source mask. A patient may enter both size groups. These summaries cannot quantify agreement on the same lesion. Empty predictions have zero Dice and sensitivity. HD95 is the maximum of directed 95th-percentile surface distances in mm for the first K = 5 fit. An empty mask makes its HD95 undefined. The primary macro HD95 then remains undefined, with conditional summaries and counts reported separately.

After reviewing the primary results we added descriptive checks of each five-patient training set, the median patient difference and the range of differences with each validation patient omitted once. These summaries reuse the fixed predictions.

## Monitoring under a specified location error

For the first K = 5 SuPreM + location fit, displace the radial channels by 3 mm along each of six signed axes while keeping the crop, prediction lattice and reference fixed. This isolates sensitivity to the supplied location channels. The model still receives a centered image. An actual localization error could also move the image crop.

Each patient contributes the mean 1 − Dice across their reader marks for each condition. [Replay inputs](../evidence/ct_localization/study.json) are rounded to 0.0001, sorted without identifiers, and retain the pairing between the original and six shifted scores. Axis order is exchangeable under uniform sampling. We release the primary paired differences separately, sorted within manufacturer and unlinked to the loss rows.

- **Calibration.** Sample 10,000 unchanged sequences of 180 patients with replacement from the eight calibration patients. Update a one-sided cumulative sum as `S = max(0, S + loss − k)`. Compute `k` as the calibration mean plus half its population standard deviation. Round the sum once in integer units. Use the 9,500th smallest maximum as the limit for each review policy. Only a strict crossing signals.
- **Scenarios.** Replay 10,000 sequences per manufacturer. The first 60 arrivals are unchanged. In two scenarios a randomly oriented offset affects 50% or 100% of subsequent arrivals. A third remains unchanged. Assign immediate reference review to everyone or to a random 25%. Missing reviews preserve the current sum. Within each manufacturer the scenarios share patient draws and review decisions. Seeds are 401 for calibration, 409 for Siemens and 419 for Toshiba.
- **Reporting.** Count any alarm by arrival 180 under unchanged sampling. For each change, exclude streams with an alarm during arrivals 1–60. Arrival 61 counts as delay one. Measure cumulative crossing probabilities among all eligible streams, including non-crossings, by 30, 60 and 120 arrivals. Report the first time half the eligible streams have crossed, or leave the median undefined. The paired excess compares crossing by the end of follow-up with the corresponding unchanged sequence. Monte Carlo standard errors use the paired indicator differences.

As a post hoc summary when fewer than half of the streams signal, report the mean of the time to first crossing capped at 120 arrivals. Assign 120 to a stream still without an alarm at the end. This integrates the empirical non-crossing probability over a common follow-up window.

The temporal order, review frequency, perturbations and onset are simulated. Each evaluation distribution contains only 11 distinct patients. Repeating draws improves Monte Carlo precision alone. The target 5% refers to at least one crossing in an unchanged 180-arrival sequence. Calibration may transfer poorly even between Siemens groups. A change in the score distribution cannot identify the clinical cause of an alarm.

## Source credit

The CT images and reader annotations are from [Armato et al., LIDC-IDRI, The Cancer Imaging Archive](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The derived analyses use resampled, localized images and masks. See the [collection design](https://doi.org/10.1118/1.3528204) and [SuPreM study](https://proceedings.iclr.cc/paper_files/paper/2024/file/47360925c45a166c96f652589265dee9-Paper-Conference.pdf). Pretraining and model-selection overlap with LIDC-IDRI remains unestablished. The repository distributes no patient images, annotations, feature tensors or model weights.
