# Model Arena

Explicit forecasting competition and observable learning histories.

[Guía ADA y presupuestos de HPO](LEEME.md)

Version **0.1.23**. Install the complete SDK with `python -m pip install "model-arena-sdk==0.1.23"`.
Source: https://github.com/JacoboGGLeon/model_arena · PyPI: https://pypi.org/project/model-arena-sdk/.

The import remains `model_arena`. Default dependencies cover training, AWS publication and Observatory; no extras are required for the ADA workflow. This release includes a generic forecasting core and a MAC migration adapter. Previous releases exercised the storage profile end-to-end in ADA, including S3/Athena publication. The MAD profile is tested locally with synthetic data.

```python
from model_arena import ModelArena

arena = ModelArena.from_config('arena.yaml')
study = arena.tune(df=history, static_df=metadata)
selection = arena.select(study)
arena.fit(df=history, static_df=metadata, selection=selection, epochs=75)
forecasts = arena.predict(futr_df=known_future)
release = arena.postprocess(forecasts)
publication = arena.publish(release, destination='publications')
```

`fit` does not launch HPO or publish. `predict` never trains. Temporal selection folds are not an independent test. A global configuration can serve multiple entities; zero-shot entities are excluded from parameter fitting. Every target retains its own output head and learning history.

## ADA accounting workflow

`notebooks/10_ADA_Slow_System_End_to_End.ipynb` uses `model_arena.profiles.mac.MacProject` to preserve the established accounting engines and Athena dashboard during migration. `00_ADA_Fast_System_Observatory.ipynb` opens that monitor without training. Deployment configurations and the calendar are supplied separately, outside the public repository. See the implementation status for the explicit migration boundary.

## Installation

The default installation includes the complete forecasting and monitoring runtime. In ADA, retain the corporate pip/Artifactory configuration. Do not print `pip config list` or embed tokens in notebooks.

```bash
python -m pip install "model-arena-sdk==0.1.23"
```

In ADA, keep the existing Artifactory indexes and approved CUDA-compatible PyTorch installation. No package index or CUDA build is forced by the SDK. Default installation includes PyTorch and the dashboard dependencies; imports remain lazy and reading results does not initialize CUDA. Existing extras remain available for compatibility.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check src/model_arena tests scripts --exclude _mac_runtime
python -m build
python -m twine check dist/*
```

See `docs/INSTALL_ADA.md`, `docs/RELEASE.md` and `docs/IMPLEMENTATION_STATUS.md`. Notebooks contain no credentials, internal endpoints or datasets. Corporate configuration is provided as a local file excluded from git.

## Storage and local loss monitor (0.1.1)

Loss details and summaries use atomic Zstandard Parquet with Float64 precision. A configurable disk reserve and project writer lock protect sequential runs. Trials stopped by the disk guard are retried with their original parameters and candidate identity. Completed checkpoints are reused; incomplete fits restart from scratch.

```python
from model_arena.profiles.loss_monitor import launch
monitor = launch("runs/my_project")
```

This read-only monitor filters fixed training/validation curves by input, fold, budget and account, and offers chart/table views and Parquet downloads. It does not require publication or GPU.

An explicit upgrade of an unpublished SDK 0.1 run is available through `model_arena.profiles.storage_upgrade.upgrade(path)`. It verifies the old runtime, backs up identity metadata and runtime, validates CSV-to-Parquet conversion before removing CSVs, and retains models/trials. Existing published releases do not need conversion. For a tested ADA bundle project, `MacProject(path)` can reuse its runtime snapshot unchanged.

The disk reserve is a point-in-time guard, not a guarantee of capacity for an entire run. The model mathematics, target scaling and accounting rules are unchanged.

## Calendar Studio integration (0.1.3)

The complete SDK installation includes Calendar Studio. Its use is explicit: Model Arena still accepts external CSV/Parquet calendars and the generic forecasting core does not prescribe a calendar rule engine.

```python
from calendar_studio import CalendarStudio, load_holidays
from model_arena.profiles.mac import MacProject

calendar = CalendarStudio.from_profile("mac_legacy_v1").generate(
    start="2022-01-01", end="2027-12-31",
    holidays=load_holidays("private/festivos.csv", date_col="fecha"),
).view("mac_legacy_v1")

project = MacProject.create(
    "runs/my_project", training_config="private/training.json",
    publication_config="private/publication.json", calendar=calendar, device="cuda",
)
print(project.calendar_provenance())
```

Pass exactly one of `calendar` (a validated artifact-like provider or a DataFrame) and `calendar_path` (CSV, Parquet or a Calendar Studio artifact directory). MAC requires `fecha` and exactly the configured binary feature count; the current MAC runtime uses 243 features. Full Calendar Studio outputs have 245 features and must be projected explicitly using `.view("mac_legacy_v1")`. No columns are silently discarded.

Each new project freezes source bytes/metadata and a Zstandard `calendar/features.parquet`, while retaining an exact CSV compatibility snapshot for its existing training runtime. Provenance records generator/version, profile/view, input rules and holidays, date coverage, ordered feature names and hashes. Project verification detects changed provenance or frozen input files. CSV input bytes are preserved exactly.

Historical projects without structured provenance remain supported and retain their original runtime and calendar snapshots. Installing a newer library does not regenerate their calendars. To use corrected holidays, create a new project. The supplied deployment holiday list includes 2026-11-02; review its coverage before extending to other years.

New publications add a separate `calendar_provenance` dataset and include frozen calendar sources in their raw deliveries. Observatory's provenance expander queries it on demand; older publications without that table/row remain usable. Existing Engine 2/3 layouts are unchanged.

For other projects, `model_arena.calendar.to_features(calendar, time_col="ds")` returns an independent date-feature table. DataFrames require an explicit `date_col`; continuous finite numeric calendar features are permitted outside the MAC adapter. Join/broadcast this table to the panel as required by your schema.

## Optional HPO patience (0.1.3)

The new ADA deployment uses 15 trials per input, at most 15 epochs per fold, and four consecutive epochs without improvement on fixed temporal validation. The first trial of each input completes all selection folds to retain a complete reference; subsequent stagnant trials are marked `PRUNED`. The patience counter resets for each fold. A pruned candidate is discarded as a whole; partial fold results do not enter winner selection. The final fit still runs 75 epochs from scratch, without pruning.

```python
from model_arena import PruningSpec, SearchSpec, TrainingSpec

training = TrainingSpec(epochs=15, final_epochs=75)
search = SearchSpec(n_trials=15, pruner=PruningSpec(
    kind="patience", patience=4, min_delta=0.0, min_completed_trials=1,
))
```

Supply these contracts in `ArenaSpec(training=training, search=search, ...)`. Generic HPO reports the mean validation pinball over declared targets and training entities. The MAC deployment uses `model.epochs=15` and `curvas.pruner={"kind":"patience","patience":4,"min_delta":0.0,"min_completed_trials":1}` in `training.json`; it reports the mean normalized validation pinball for saldo/variación on the fixed monitored training accounts. Configurations without an explicit pruning policy remain unpruned.

One step is one reported epoch. With the first best value at epoch 1, unchanged losses at epochs 2–5 prune at the end of epoch 5. Any strictly lower loss resets patience when `min_delta=0`; ties count as no improvement. Reports use distinct step ranges per fold, and the pruner compares values only inside the current fold. `FoldPatiencePruner` implements this exact policy through Optuna's `BasePruner`; it is not Optuna's `PatientPruner` wrapper or a cross-trial Median/Hyperband rule. No smoothing is applied to the reported curves.

The 15-attempt limit counts `COMPLETE` plus `PRUNED`. Disk-interrupted retries retain their original identity and parameters. Trial state, pruning fold/epoch and parameters are retained in Parquet; only complete trials have a final objective value. New publications add `hpo_trials`, accessible on demand in Observatory, while their partial epoch curves remain available. Reopening an old run does not modify its configuration or frozen runtime.

## Interchangeable encoders (0.1.3)

Use `ModelSpec(alias="X3", kind="encoder_decoder", historical_features=[...], future_features=[...])`
with `SearchSpec(n_trials=25, encoder_kind=["mlp", "gru", "tft_compact"], pruner=PruningSpec(kind="patience"))`.
`encoder_kind` selects architecture; `encoder_design` selects shared versus independent encoders across targets. Every target retains its own horizon/quantile head. The MAC adapter keeps saldo and variación.

MAC configuration uses `curvas.encoder_kinds=["mlp","gru","tft_compact"]` and `curvas.trials=25`.
This is **25 total trials per input**, balanced 9/8/8 in declared order. For 25 per encoder use 75 total trials per input. Each encoder/input retains its first complete reference before pruning. One TPE study per input samples the remaining hyperparameters across the balanced family allocation; these are not isolated per-encoder studies. All 4 inputs use at most 100 candidates / 300 fold fits at the 25-total setting. Failed disk retries retain identity and do not consume another completed/pruned candidate slot.

Existing projects keep frozen code/configuration and default to TFT when encoder_kind is absent. Use a new project to explore all three families. Stored candidate JSON and trial parameter JSON identify the architecture. No model quality or runtime advantage is claimed without a real ADA comparison.

## Complete forecasting families (0.1.4)

`ModelSpec(kind="tide" | "nhits" | "nlinear" | "dlinear" | "nbeats", alias=..., trials=25)` declares a complete model family, not a TFT encoder. Each target has an independent upstream network inside the candidate; selection combines target scores using the existing policy. The registered families use NeuralForecast **3.1.2**, with Lightning 2.5.x for compatibility with tested PyTorch 2.6. Architecture forwards are trained by Model Arena's AdamW/window/epoch loop, not a Lightning Trainer. Quantile outputs are monotonically rearranged. History uses linear window normalization for these families; Encoder–Decoder keeps its original transform.

NLinear/DLinear/NBEATS support **X0 only**. Supplying covariates raises an error. TiDE/NHITS support past and future covariates. The historical portion of the future-covariate channel is explicitly zero-masked; past calendar enters the separate historical channel. No observed future targets enter inference. Complete families have their own typed parameter container (`lr`, `weight_decay`, `architecture`); encoder-layer/shared flags are not applied to them.

```python
models = [
    ModelSpec(alias="ED_X0", kind="encoder_decoder", trials=25),
    ModelSpec(alias="TiDE_X0", kind="tide", trials=25),
    ModelSpec(alias="NHITS_X0", kind="nhits", trials=25),
    ModelSpec(alias="NLinear_X0", kind="nlinear", trials=25),
    ModelSpec(alias="DLinear_X0", kind="dlinear", trials=25),
    ModelSpec(alias="NBEATS_X0", kind="nbeats", trials=25),
]
```

Each `ModelSpec` has a separate TPE study and budget; `tune(n_trials=...)` explicitly overrides those budgets. Spaces tune TiDE dense/temporal widths and depths; NHITS block counts, pooling, MLP widths/activation; DLinear moving-average length; NBEATS block counts, dense widths, activation and shared weights; all families tune AdamW LR/weight decay. NLinear has no invented depth/activation dimensions.

MAC deployment opts in through `curvas.families={"encoder_decoder":25,"tide":25,"nhits":25,"nlinear":25,"dlinear":25,"nbeats":25}`. X0-only families run only on X0; all other configured inputs are retained for the other families. This means up to **375 candidates / 1125 fold fits** for X0–X3, before pruning; final fits remain 75 epochs. Missing `families` preserves the old Encoder–Decoder-only behavior. Capabilities and budgets are explicit, not inferred from entropy budgets. Checkpoints record upstream version and architecture-source hashes; changed upstream code is rejected when restoring. Create a new MAC project for this protocol.

NBEATS `shared_weights` controls reuse between blocks, not sharing between saldo and variación networks.

## Independent MAC objectives (0.1.5)

New MacProject runs use `curvas.objectives=["saldo","variacion"]` and `selection_scope="entity_target"`. Each input/family/objective has its own TPE study and pruning evidence. Each candidate trains one target only; the MAC encoder shared/independent dimension is removed. Finalists and winners are resolved separately per account and objective, including seen-only fallback for zero-shot accounts. The global model remains shared across accounts, never across objectives.

With 25 trials per supported input/family/objective: **750 candidates /2250 F1–F3 fits**, before pruning. Final selected configurations use 75 epochs. Budgets may be lowered before project creation. This supersedes the joint MAC counts above for new projects; legacy snapshots remain unchanged. Inventory candidate/selection_source strings encode mappings by target; daily and Engine2 retain a scalar candidate per target row.

For the generic API, create a ModelArena per objective with `PanelSchema(target_cols=[target])`; arbitrary multi-target configurations remain supported explicitly. No hidden joint-to-independent conversion occurs in the generic API.

## MAC feature contract and deliveries (0.1.6)

The calendar determines the model input widths. Omit `model.calendar_features` to derive the width from the calendar. An explicit value still validates legacy deployments. The project records feature names, order, types, dates and hashes. X0 needs only the calendar's dates for the operating schedule.

Add named input configurations through `curvas.inputs` and `curvas.input_specs`. Aliases use letters, digits and hyphens. Each configuration lists its ordered `historical` and `future` calendar features. When `input_specs` is omitted, X0–X3 keep the default combinations. Set `curvas.family_inputs` to restrict a family to explicit aliases. The plan rejects invalid explicit combinations before tuning.

```python
plan = project.plan()
print(plan["hpo_fits"], plan["final_epochs"])
project.export_layout("exports/engine2_future.parquet", engine="engine2", fold="FUTURO")
project.export_layout("exports/engine3_f3.csv", engine="engine3", fold="F3")
```

`export_layout` uses the prepared release, or prepares it from completed predictions. Observatory exports the published Engine 2 or Engine 3 segment as a complete CSV. New MAC manifests declare policies, targets, units, metrics, quantiles and routing. Earlier publications use compatibility defaults. See [ADR 0009](docs/adr/0009-schema-driven-mac-profiles.md).


## Shared input search in MAC (0.1.7)

Set `curvas.input_search` before creating an ADA project:

```json
{"mode": "family_objective", "startup_trials_per_input": 4}
```

In this mode, `curvas.families` budgets apply once to each family and objective.
Only compatible inputs enter the categorical search. With four compatible inputs
and a budget of 25, Optuna first evaluates four recipes per input, then has nine
trials with free input choice. For families with only one compatible input, the
budget and scheduling are the same as before. Pruned trials consume budget.
The per-account, per-target ranking operates on completed candidates as before.

The ADA bundle enables this mode with TiDE, NHITS, NLinear, DLinear and NBEATS at
25 trials each. That is 250 HPO trials (750 maximum fold fits). Select TiDE or NHITS
alone for 50 trials, or both for 100. Use `project.plan()` to inspect the resolved
schedule. An existing configuration with no `input_search` retains `per_input`.
To switch modes, create a new project. See [ADR 0010](docs/adr/0010-shared-input-hpo.md).

## MAC point forecasts with MAD envelopes (0.1.8)

The ADA profile runs NLinear, DLinear and RLinear on X0 for saldo and variacion. Each independent TPE study has 25 trials with a per-fold validation patience of three epochs. Point forecasts use normalized MAE. For each forecast origin, MAD uses the 19 adjacent balance changes across the 20 most recent closes. At H=1 the saldo band is anchored to the previous observed close. At H>1 it is anchored to the previous model-predicted close. The variacion band is symmetric around zero. The model point can fall outside the reference band.

Engine 3 keeps the original MAC 2 rules and confirmation step. The Athena event table is populated from those decisions for MAD runs. Engine 2/3 layouts are preserved. MAD limits are robust reference bounds without a nominal 95% coverage claim. Existing percentile-mode projects retain their protocol; create a new ADA project for the MAD experiment.

## ADA MAD architecture search (0.1.9)

The ADA profile compares NLinear, DLinear, RLinear, NBEATS, NHITS, TiDE and Encoder–Decoder. There is one study per family and target. NHITS, TiDE and Encoder–Decoder use X0–X3 with six attempts assigned to each input in a 24-trial study. The other families use X0. Encoder–Decoder samples MLP, GRU or compact TFT as `encoder_kind`. Initial trials ensure the three encoders are tried for each input.

ReLU, GELU and Tanh are searched for all seven families. For NLinear and DLinear the activation is applied to input deviations from the last value before the upstream linear model. For RLinear it acts on the reversibly normalized input. These are activated variants of the linear families. Dropout stays fixed at 0.1 in the ADA profile. DLinear searches each integer moving-average width from 2 to 20, including even widths with length-preserving padding.

The models emit one point per horizon, fit with normalized MAE. The MAD envelope and the original MAC 2 Engine 3 confirmation rules use the same protocol as 0.1.8. Create a new project to run the expanded search.

## Independent MAC runs (0.1.13)

Pick one YAML from `examples/mac_groups` per run. Use a unique project directory for each. The project freezes its search plan, calendar, configuration, runtime and input provenance. The notebook in the ADA bundle uses the same API.

```python
from model_arena import RunSpec
from model_arena.profiles.mac import MacProject

run = RunSpec.from_yaml("examples/mac_groups/04_residual_baseline.yaml")
project = MacProject.create(
    "runs/mac_residual_baseline",
    training_config="private/training.json",
    publication_config="private/publication.json",
    calendar_path="private/calendar_authoritative.csv",
    device="cuda",
    run_spec=run,
)
print(project.plan()["trials_by_objective"])
project.prepare().tune().select().fit()
forecast = project.predict()
delivery = project.postprocess()
```

| Group | Search budget per target |
| --- | --- |
| Linears | NLinear, DLinear and RLinear each get eight X0 trials |
| Neural blocks | NBEATS gets eight X0 trials. NHITS and TiDE each get two per X0–X3 |
| Direct encoder–decoder | Six per X0–X3 |
| Fixed baseline with learned residual | Six per X0–X3 |
| Learned baseline with learned residual | Six per X0–X3 |
| Global LightGBM | Six per X0–X3 on CPU |

The encoder–decoder profiles search MLP, GRU and compact TFT. The first three slots of each input cover the three encoders. Optuna TPE searches the remaining hyperparameters. For the fixed baseline group, saldo learns a residual from the last observed balance and variación uses zero as a control. For the learned baseline group, the residual decoder receives detached copies of the encoder representation and point prediction. The two weighted MAE terms train the base and correction. Selection uses the corrected point. LightGBM shares a model across all accounts and horizons for each target and incorporates the horizon as a feature. During HPO, early stopping uses a tail inside the training history when enough data is available.

The run profiles declare model names, compatible inputs, budget per target and optional model-specific parameters. Installed extensions can register a model definition through the `model_arena.mac_models` entry-point group. The definition implements the `ForecasterDefinition` protocol for feature capabilities, study validation, parameter suggestions, construction and training. A model can validate its own YAML `options` without changing the run schema. The MAC profile supports its accounting-specific saldo and variación outputs. The generic `ModelArena` API accepts its own target schema and forecaster registry.

### Causal approximation profiles in 0.1.13

The seven example profiles set `approximation: true`. For each account, forecast origin and target, three fits share a candidate configuration and learn the observed point and the two historical MAD limits. Each label uses the balance window strictly before its observation. Limits are anchored to the previous observed balance for saldo and to zero for variación. Legacy field names Q2.5/Q50/Q97.5 carry lower/point/upper respectively.

Scores are computed per account, target, component and fold as half MAE plus half RMSE over the horizon. HPO divides by the historical target scale before averaging. Seen accounts select the best candidate in native units for each component. Zero-shot assignments use the configured fallback order. The operational output retains original forecasts in raw_forecast, flags limits_crossed and projects a crossed pair to its midpoint. A point outside the limits remains visible. The local scores and winner Parquets retain individual metrics and component routing. The three selection folds are reused during tuning; use a separate period for comparative performance claims.

The SAC profile compares encoder_decoder and four combinations of future return and replay. Each family gets 24 trials per target across X0–X3. Optuna tunes temperature logarithmically from 0.005 to 0.5. Future transitions stay within each fold and advance one forecast horizon. Replay buffers are local to each fit. Three fits per trial/fold increase training work versus the point-only configuration.

Athena preparation fingerprints the canonical rows by date, checks cached daily Parquet shards shared within the workspace, and exports missing or changed days. The cache includes source-load provenance, FX and classifications. A change in provenance can trigger refresh even when the balance is identical. Engine 1 is read-only. A fresh ADA run records its own immutable prepared input and dates.

Use project.prepare(preparation_id="new") to freeze a shared MAC preparation. Pass its ID to another project under the same parent directory to use the same source, eligible population and folds.

## GRU global con heads por serie

La versión 0.1.24 expone `GlobalTripletGRU` y `GlobalTripletSpec`.
El preset interpreta los targets como curvas históricas descriptivas. Con
`historical_mad`, el centro es el saldo observado. Con
`historical_percentiles`, el centro es la mediana móvil de los 20 cierres
previos. Se ajusta un modelo global por objetivo, con heads por identificador.

```python
from model_arena import GlobalTripletGRU, GlobalTripletSpec

spec = GlobalTripletSpec(objective="historical_mad", device="cuda",
                         calendar_features=["weekday", "payday"])
model = GlobalTripletGRU(spec).fit(history, calendar=calendar)
model.save("model")
loaded = GlobalTripletGRU.load("model", device="cpu")
forecast = loaded.predict(history, calendar=calendar, future_dates=next_dates)
```

El histórico debe contener una fila por serie y fecha, con el mismo eje de
cierres para las series incluidas. El calendario lleva una fila por fecha y
las columnas declaradas en el spec. En inferencia se pueden solicitar uno o
varios IDs ajustados y se deben proporcionar los 20 próximos cierres en orden.

### Entradas y salidas de SageMaker Pipelines

- En TrainingStep, monta el histórico y el calendario en Parquet y la
  configuración en JSON. Ejecuta
  `python -m model_arena.triplet_job fit --history history.parquet --calendar calendar.parquet --config spec.json`.
  En SageMaker el bundle queda en SM_MODEL_DIR.
- En un ProcessingStep distinto, monta el bundle extraído y ejecuta
  `python -m model_arena.triplet_job predict --history history.parquet --calendar calendar.parquet --model-dir model --future-dates future.parquet --output forecasts.parquet`.
  El Parquet de fechas contiene la columna ds, o la columna de fecha del spec.
- Para backtest, el histórico de fit termina antes de F1. Las referencias de
  F1 se calculan aparte. El pipeline de ADA gestiona roles, recursos y destinos
  S3. Los componentes de una banda histórica deben conservar su semántica
  antes de cualquier conversión a layouts operativos MAC.
