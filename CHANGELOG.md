# Changelog

## 0.1.23

Complete-trial quotas per model, input and objective. Pruned trials are replenished on resume. F1 and F2 select configurations and F3 evaluates the frozen assignments.

## 0.1.21

The ADA training profile verifies CUDA for neural models and NVIDIA OpenCL for LightGBM before HPO and final fitting. Checkpoints record the backend for each component. This release also includes the linear MLP family and supports causal MAD and historical percentile bounds for the three-component forecasting task.

## 0.1.16

Validate matched observations, origins, scale, inventory and component coverage before scoring. Compare HPO candidates on their common sample and use full finalist predictions for operational CV.

## 0.1.15

Configurable HPO sampling by budget and full-population finalist evaluation.

## 0.1.14

- Share verified MAC source data, population and daily MAD labels across family runs. Persist stage timings and reuse verified future forecasts during postprocessing. The SAC example evaluates four variants with 24 trials per target.

## 0.1.13

- Explain Athena operations, frozen history, trial results, six component assignments and zero-shot provenance in the ADA notebook. Report raw crossing rates and magnitudes by objective and currency, and distinguish local deliveries from publication.


## 0.1.12

- Learn causal lower MAD, observed point and upper MAD trajectories independently in the seven example profiles. Score individual series in native units with equal-weight trajectory MAE and RMSE; normalize across series for HPO.
- Route each target and component separately. Preserve raw forecasts and mark crossed operational limits projected to the midpoint.
- Add three SAC variants and entropy-temperature tuning. Share prepared daily Athena extracts across projects under the same workspace using content signatures.

## 0.1.11

- Add the one-step Gaussian encoder_sac actor–critic, seeded sampling and a matched encoder_decoder comparison profile.

- Add six independent MAC profiles with validated per-objective trial budgets and balanced input allocation.
- Add encoder–decoder residuals over fixed and learned baselines and a global LightGBM forecaster.
- Preserve the MAD envelopes and MAC 2 layouts. Use registered model definitions for capabilities, search, construction and fit.

# 0.1.9

- Extend MAD point training to NHITS, NBEATS, TiDE and Encoder–Decoder with MLP, GRU or compact TFT searched inside one family.
- Search ReLU, GELU and Tanh across families with fixed configured dropout. Support integer DLinear moving averages from 2 to 20 in the ADA profile.
- Allocate six trials per compatible input for the 24-trial multi-input ADA studies. Retain the MAD envelope and original MAC 2 / Engine 3 alert pipeline.

# 0.1.8

- Add RLinear with reversible input normalization and an X0-only point-forecast profile for NLinear, DLinear and RLinear.
- Add causal MAD envelopes around the prior close (or the prior forecast for horizons beyond H=1) and around zero for variation. Train and rank on normalized point MAE.
- Feed MAD limits into the original MAC 2 rules and publish confirmed Engine 3 decisions in Observatory. Keep the legacy layouts and percentile mode.
- Include the three historical band views in Observatory.

# 0.1.7

- Add MAC HPO mode family_objective with a shared budget across compatible input aliases.
- Reserve configurable startup coverage per input, then allow free input choice via TPE.
- Preserve fixed-input schedules and existing project identities. Record each trial's actual input and keep retry parameters across interruptions.

# 0.1.6

- Derive MAC model input widths and ordered feature projections from the frozen calendar. Add declarative input aliases, family compatibility checks and a preflight HPO plan.
- Share the numerical training, scoring, ranking and batch inference code between MAC and the generic API. Preserve MAC folds, accounting rules and Engine 2/3 schemas.
- Freeze MAC segmentation, normalization, ranking, zero-shot fallback and final fit settings in the publication.
- Publish presentation metadata and show individual objective winners in Observatory. Support opening publications created before presentation metadata was introduced.
- Export typed Engine 2/3 Parquet and CSV through the SDK. Download complete published CSV from Observatory, including segments exceeding 100,000 rows.
- Add synthetic tests for date-only X0, variable calendar dimensions, custom feature groups, objective routing, legacy recovery and a generic single-target neural workflow.

# 0.1.5

- Independent MAC HPO, pruning and single-target global networks for saldo/variation.
- Finalists and winner routing per entity/target, including zero-shot fallback.
- Per-target alert provenance; unchanged Engine2/3 schemas and legacy frozen projects.
- New ADA runs: 750 candidates /2250 fold fits at 25 trials per family/input/objective.

# Changelog

## 0.1.10

- Add six independent MAC profiles with validated per-objective trial budgets and balanced input allocation.
- Add encoder–decoder residuals over fixed and learned baselines and a global LightGBM forecaster.
- Keep the MAD envelope and MAC 2 layouts. Use registered model definitions for capabilities, search, construction and fit.

## 0.1.4

- Register complete TiDE/NHITS/NLinear/DLinear/NBEATS/NBEATS architectures through pinned NeuralForecast forward adapters.
- Add family-specific HPO, per-model budgets, covariate capability guards, joint target selection and upstream provenance checks.
- Integrate complete families into the MAC lifecycle while retaining its output layouts and legacy opt-in behavior.

## 0.1.3

- Compare MLP, GRU and compact TFT encoders with the same joint-target quantile decoder.
- Add balanced, resume-safe family allocation within each input's trial budget.
- Retain a complete reference per encoder/input before patience pruning.
- Preserve TFT defaults, frozen historical projects and existing MAC output layouts.

## 0.1.2

- Accept Calendar Studio artifacts, artifact directories, external Parquet/CSV and DataFrame calendars through an explicit MAC adapter.
- Freeze calendar data, source metadata and hashes in each new project; preserve existing project snapshots.
- Publish calendar provenance as an additive dataset and expose an on-demand provenance view in Observatory.
- Generate calendars explicitly in the Slow System notebook from deployment holiday inputs.
- Add optional fold-local Optuna pruning with exact consecutive-epoch patience, fixed validation reports, partial-curve retention and a complete-reference safeguard.
- Configure new ADA deployments with 15 maximum HPO epochs, patience 4 and 15 COMPLETE/PRUNED attempts per input; keep 75 final epochs.
- Publish every trial state and parameters in an additive hpo_trials dataset; never rank pruned candidates as complete three-fold candidates.
- Preserve model mathematics, selection, alerting rules and Engine 2/3 schemas.

## 0.1.1

- Store per-account epoch losses and per-fit histories as atomic Zstandard Parquet, preserving Float64.
- Read detailed loss datasets in batches for publication; reuse immutable raw deliveries with hardlinks when possible.
- Add configurable disk reserve checks, one-writer project locks, and exact-parameter retry for disk-interrupted candidates.
- Package the local read-only loss dashboard with input/fold/budget/account filters, chart/table views and Parquet download.
- Provide explicit verified conversion for unpublished SDK 0.1 runs, retaining completed weights, predictions and HPO state.
- Keep model mathematics, scaling, winner selection and accounting alert rules unchanged.
- Update installed-SDK notebooks to 0.1.1 and test installed wheels in CI before publishing.

## 0.1

Initial complete SDK installation with generic forecasting APIs, MAC compatibility profile and Observatory.
