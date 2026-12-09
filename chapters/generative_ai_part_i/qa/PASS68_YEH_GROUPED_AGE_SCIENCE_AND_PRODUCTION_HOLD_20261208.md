# Chapter 6 — Pass 68: genuine Yeh concrete grouped-uncertainty scientific remediation

**Scientific review date:** 2026-12-08. **Source:** actual current `JLondon11/AppliedML` files, not a reconstructed chapter manuscript. **Master QA:** proportional R1–R10, authentic observed inputs, actual saved held-out predictions, scientifically appropriate error accounting, source-linked publication figures and separately held production approval.

## New independent scientific findings on original measured concrete strength

The retained genuine Yeh/UCI original data contain **1,030 observed laboratory measurements** and a group-separated **645/156/229** train/validation/held-out split. The held-out results file has **229 original measured strengths and their saved 5-neighbor model predictions**, associated with only **86 distinct seven-ingredient material recipes**. The original training+validation split has no exact shared seven-ingredient mix formulation with the held-out set.

The independent numeric audit directly reopened all three actual GitHub source files and recomputed the source experiment without inventing or retraining models:

| Evidence source | Verified Git blob |
|---|---|
| `Concrete_Data_Yeh.csv` | `93f829fc160bac648bc84d034574a18b3685a2ef` |
| `heldout_test_predictions.csv` | `3bd101919ec0a55f28afce6bfe1af8131bb99c67` |
| `benchmark_summary.json` | `ed2ee1a415c17a06e5402b0072b122f3085cad18` |

Verified overall **RMSE 7.4161222813 MPa**, **MAE 5.2884765899 MPa**, mean signed prediction-minus-measurement error **−0.4141885422 MPa**. The last signed statistic and the following curing-age analysis are **new direct calculations on genuinely saved measurements**, not published-model benchmark inventions:

| Curing age | Original test rows | RMSE (MPa) | Mean prediction-minus-measured bias (MPa) |
|---|---:|---:|---:|
| ≤7 days | 69 | 5.381673 | +0.590300 |
| 8–28 days | 97 | 7.719575 | −0.088105 |
| 29–90 days | 34 | **10.245456** | **−2.752430** |
| >90 days | 29 | 6.557357 | −1.153484 |

Observed 29–90-day results show the largest age-band RMSE and negative average bias **within this one held-out evaluation**. The subgroup counts are modest, age bins were exploratory and no multiple-testing claim is justified.

The original 28-day subset had **86 observed strength records**; **29** satisfied the exploratory low-cement/water-binder composition screen; **0/29** reached measured ≥40 MPa. That negative finding is preserved. All newly proposed model-generated material recipes remain **computational predictions only**, with **0 independently physically cast and laboratory-tested specimens**.

## Formulation-group uncertainty instead of fictitious independent repetitions

Using actual source formulation keys, a **3,000-resample nonparametric cluster bootstrap** samples **86 actual mix-recipe groups** with replacement while preserving all corresponding held-out curing-age observations per sampled group. Deterministic 32-bit LCG seed **20261208**, with fixed 229-row test source and fixed trained model predictions. The independently calculated descriptive percentile intervals are:

| Source-based metric | Group-resampling 95% interval |
|---|---|
| Held-out RMSE | **6.0790–8.7694 MPa** |
| Held-out MAE | **4.3369–6.2760 MPa** |
| Mean signed prediction error | **−2.0987 to +1.3165 MPa** |

These are **conditional fixed-model/split diagnostic intervals**, *not* independent generalization confidence for different plants, unknown new recipes, new randomized train/test splits, or physical strength of newly formulated candidates. The 229 rows must not be called 229 independent material formulations. No group-size-ignorant IID interval, new field/laboratory experiment or model-training-seed variability was invented.

## Scientific reproducibility and new book assets

All committed in `chapters/generative_ai_part_i/code/section_6_engineering_concrete_mix_generation/`:

- `audit_grouped_test_uncertainty.py` — exact original Git blob SHA checks, 7-ingredient group keys and train/test leakage rejection, source-row verification, age-binned RMSE/MAE/bias, 28-day screening, and reproducible 3,000 formulation-group bootstrap.
- `grouped_holdout_science/original_229_grouped_age_uncertainty.json` — original-source numerical results and inference limitations.
- `plot_concrete_grouped_error.js` — NUL-correct Git blob-identity checked source-derived figure renderer.
- `grouped_holdout_science/concrete_age_group_error_468pt.svg` — source-derived **468pt native-width** scientific two-panel figure presenting measured age-specific errors and formulation-group interval. Figure is **not assigned a manuscript figure number**.
- `test_grouped_concrete_uncertainty.py` — seven Python software tests including genuine source reconciliation, corrupted-source rejection and mathematical checks.
- `README.md` — scientific numerical results and corrected **scoped Level A certified versus broad physically unvalidated parent HOLD** wording.
- `qa/validate_scoped_ch6_certifications.py` now recomputes the real grouped-age uncertainty from the authentic data as part of the existing CH6-D05 scope verification; the Chapter 6 CI workflow reruns complete original-source calculations and requires the figure to regenerate without byte drift.

**Execution distinction:** the real numerical analysis and source reconciling were executed directly from actual fetched GitHub text using a separately implemented JavaScript calculation in the available GitHub integration runtime. The newly committed Python standard-library replay and Node figure generator are now configured for true GitHub Actions execution; do **not** claim their CI check passed without verifying the resulting completed workflow. Software tests are tests, not new empirical measurements.

## Scientific and production decision

**CH6-D05 remains narrowly Level A SCIENTIFIC_CERTIFIED** for genuine retrospective Yeh strength prediction and numerical formula proposal. This new result strengthens the error/uncertainty evidence under R6 and the validity limits under R7/R10; no new parent application is certified. The broad physical mix-design or independently verified generated high-strength candidate remains **SCIENTIFIC_HOLD**.

The canonical GitHub Chapter 6 root still lacks the actual complete current chapter LaTeX/PDF. The user's Pass37 text handoff reports Figure 6.20 placement, but it does not make the final manuscript asset inspectable. The **14 full parent applications, 48 historical figures, 17 tables, 11 listings and end-of-chapter placement** cannot be finally production certified without the latest source and rendered chapter; the actual current manuscript counts must be verified rather than assumed. True synthetic-driving perception gains require representative multi-scene driving data and held-out downstream evaluation. Independent physical generated-concrete tests remain absent.

**Master QA overall Chapter 6 scientific/production decision: HOLD.** No invented data, fabricated material strengths, unverified CI claim or premature full-release certification.

## Confirmed original-source GitHub Actions replay

After the initial write, GitHub Actions run **48238724139** for the Chapter 6 scoped Level A/B scientific certificates workflow was independently inspected. Its job `independently-execute-original-industrial-data` (job ID **148080205522**) is **completed: SUCCESS**. In particular, the step **“Independently verify original Yeh formulation clusters and real strength errors”** concluded **SUCCESS**, running the committed seven-test original-data suite, the full Python grouped audit from actual Yeh data, reconciliation to the source-derived JSON, and deterministic Node regeneration of the 468pt scientific figure with a clean `git diff --exit-code`.

The same completed job separately reports **SUCCESS** for the scoped scientific register and release-gate regression steps. This is a verified **CI code/evidence replay**, not an independent materials laboratory result, external generalization test, or final manuscript production certificate.

**Observed CI provenance:** https://github.com/JLondon11/AppliedML/actions/runs/48238724139
