"""TFT de doble cabeza para pronosticar las curvas móviles del Observatorio."""

from model_arena.timing import timed
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace

from model_arena.profiles.encoder_sac import VARIANTS
from model_arena.approximation import series_references, trajectory_loss
from model_arena.mad import mad_envelopes, point_forecast
from model_arena.models.engine import predict_batches, train_quantiles
from model_arena.profiles.forecasters import model_definitions
from agentic_forecasting.data import batch
from agentic_forecasting.backbones import TFTTemporalBackbone

TARGETS = ("saldo", "variacion")

CURVE_PROBS = (.025, .5, .975)


def persistence(history, horizon):
    values = np.quantile(history, CURVE_PROBS, axis=1).transpose(1, 2, 0)
    return np.repeat(values[:, None], horizon, axis=1)


def legacy_tft_encoder(targets, width, depth, dropout, activation):
    """Preserve MAC's seeded initialization sequence."""
    encoder = TFTTemporalBackbone(width, dropout)
    encoder.input = nn.Linear(targets, width)
    encoder.encoder = nn.LSTM(width, width, depth, batch_first=True)
    for block in (encoder.history_grn, encoder.state_grn, encoder.query_grn, encoder.output_grn):
        block.activation = activation()
    return encoder


class CurveTFT(nn.Module):
    def __init__(self, spec, candidate, dropout):
        super().__init__()
        self.label_index = getattr(candidate, "label_index", None)
        self.target_names = (candidate.target,) if getattr(candidate, "target", None) else TARGETS
        targets = len(self.target_names)
        declared = getattr(candidate, "input_features", None)
        past = len(declared["historical"]) if declared is not None else (
            spec.calendar_features if candidate.inputs in ("X1", "X3") else 0
        )
        future = len(declared["future"]) if declared is not None else (
            spec.calendar_features if candidate.inputs in ("X2", "X3") else 0
        )
        definition = model_definitions()[getattr(candidate, "family", "encoder_decoder")]
        model = definition.network(spec, candidate, dropout, targets=targets, past=past, future=future,
                                   legacy_encoder=legacy_tft_encoder)
        if definition.encoder_search:
            self.network = model
        else:
            self.external = model

    @property
    def encoders(self):
        return self.network.encoders

    @property
    def quantiles(self):
        return self.network.quantiles

    def forward(self, features):
        model = self.external if hasattr(self, "external") else self.network
        return model(features["history_y"], features.get("history_calendar"), features.get("future_calendar"))


@timed("batch")
def make_batch(series, refs, spec, candidate, device, calendar, observed):
    declared = getattr(candidate, "input_features", None)
    if declared is None:
        batch_candidate = candidate
    else:
        legacy_input = {(False, False): "X0", (True, False): "X1",
                        (False, True): "X2", (True, True): "X3"}
        batch_candidate = SimpleNamespace(inputs=legacy_input[bool(declared["historical"]), bool(declared["future"])])
    features = batch(series, refs, spec, batch_candidate, device, {}, observed=False,
                     calendar_table=calendar)
    if declared is not None:
        for key, period in (("history_calendar", "historical"), ("future_calendar", "future")):
            if declared[period]:
                features[key] = features[key][..., [calendar.names.index(name) for name in declared[period]]]
    if getattr(candidate, "transform", None) == "linear_history" and getattr(candidate, "family", "encoder_decoder") in ("encoder_decoder", *VARIANTS):
        features["history_y"] = features["history_y"].sinh()
    for key in ("history_calendar", "future_calendar"):
        if key in features:
            features[key] = torch.as_tensor(features[key], dtype=torch.float32, device=device)
    anchor_native = None
    if not observed and not point_forecast(candidate):
        history = np.stack([series[i].values[end-spec.horizon:end] for i, end in refs])
        anchor_native = persistence(history, spec.horizon)
    scale = features['scales'][:, None, :, None]

    truth = None
    if observed:
        future = np.stack([series[i].values[end:end+spec.horizon] for i, end in refs])
        truth = torch.as_tensor(future, dtype=torch.float32, device=device) / scale.squeeze(-1)
    if getattr(candidate, 'target', None):
        index = TARGETS.index(candidate.target)
        features['history_y'] = features['history_y'][..., index:index+1]
        features['scales'] = features['scales'][..., index:index+1]
        if truth is not None:truth = truth[..., index:index+1]
        if anchor_native is not None:anchor_native = anchor_native[..., index:index+1, :]
    if observed and hasattr(candidate, "label_index"):
        labels = [series_references(series[i], origin, spec.horizon, target=candidate.target,
                             window=candidate.interval["window"], multiplier=candidate.interval["multiplier"], method=candidate.interval["method"])
                  [:, candidate.label_index] for i, origin in refs]
        truth = torch.as_tensor(np.stack(labels), dtype=torch.float32, device=device).unsqueeze(-1)
        truth = truth / features["scales"][:, None, :]
    return features, anchor_native, truth


def component_candidate(candidate, index):
    return SimpleNamespace(**dict(vars(candidate), label_index=index))


class ApproximationModel(nn.Module):
    def __init__(self, spec, candidate, dropout):
        super().__init__()
        self.heads = nn.ModuleList(CurveTFT(spec, component_candidate(candidate, i), dropout) for i in range(3))

    def forward(self, features):
        return torch.cat([head(features) for head in self.heads], dim=-1)


def restore_network(spec, candidate, dropout):
    if getattr(candidate, "approximation", False):
        return ApproximationModel(spec, candidate, dropout)
    return CurveTFT(spec, candidate, dropout)


def fit_curves(series, end, spec, candidate, device, calendar, config, on_epoch=None, monitor=None):
    definition = model_definitions()[getattr(candidate, "family", "encoder_decoder")]
    if getattr(candidate, "approximation", False) and not hasattr(candidate, "label_index"):
        result = ApproximationModel(spec, candidate, config["dropout"])
        histories = []
        for i in range(3):
            member = component_candidate(candidate, i)
            rows = []
            result.heads[i] = timed("component_fit")(fit_curves)(series, end, spec, member, device, calendar, config,
                                         on_epoch=rows.append, monitor=monitor)
            histories.append(rows)
        if on_epoch:
            for epoch in range(max(map(len, histories))):
                rows = [history[min(epoch, len(history)-1)] for history in histories]
                combined = {k: np.mean([r[k] for r in rows]) if rows[0][k] is not None else None
                            for k in rows[0]}
                combined["epoch"] = epoch + 1
                on_epoch(combined)
        return result
    return definition.fit(
        fit_neural=fit_neural, make_network=CurveTFT, make_batch=make_batch, series=series, end=end,
        spec=spec, candidate=candidate, device=device, calendar=calendar, config=config,
        on_epoch=on_epoch, monitor=monitor,
    )


def fit_neural(*, series, end, spec, candidate, device, calendar, config, on_epoch, monitor,
               make_network, make_batch):
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    model = make_network(spec, candidate, config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=getattr(candidate, "lr", spec.learning_rate),
                                  weight_decay=getattr(candidate, "weight_decay", .01))
    first_origin = max(spec.window, spec.horizon)
    last_origin = end - spec.horizon
    if first_origin > last_origin:
        raise ValueError("Historia insuficiente")
    samples = max(spec.samples_per_epoch, len(series))
    def schedule():
        accounts = np.concatenate((np.arange(len(series)), rng.integers(len(series), size=samples-len(series))))
        refs = np.column_stack((accounts, rng.integers(first_origin, last_origin+1, size=samples)))
        rng.shuffle(refs)
        return refs

    def batch_training(refs):
        features, _, truth = make_batch(series, refs, spec, candidate, device, calendar, True)
        return (features,), truth

    def record(epoch, loss, averages):
        if on_epoch is not None:
            by_target = dict(zip(model.target_names, map(float, averages)))
            row = dict(epoch=epoch, train_loss=loss, validation_loss=None,
                       **{f"train_loss_{target}": by_target.get(target) for target in TARGETS})
            if monitor is not None:
                row.update(monitor(model))
            on_epoch(row)
        print(f'Época {epoch}/{spec.epochs} · pérdida {loss:.6g}', flush=True)

    loss = None
    hybrid = hasattr(candidate, "label_index")
    criterion = trajectory_loss if hybrid else torch.abs
    if hybrid:
        def loss(features, truth):
            return criterion(model(features) - truth)
    residual = getattr(candidate, "residual", {})
    if residual.get("baseline") == "learned":
        def loss(features, truth):
            corrected, base = model.network.forecasts(features["history_y"], features.get("history_calendar"),
                                                       features.get("future_calendar"))
            weight = residual["base_weight"]
            return weight * criterion(truth - base) + (1 - weight) * criterion(truth - corrected)

    train_quantiles(model, optimizer, schedule, epochs=spec.epochs, batch_size=spec.batch_size,
                    quantiles=CURVE_PROBS, batch=batch_training, on_epoch=record, accumulate_double=False,
                    point=point_forecast(candidate), point_loss=loss)
    return model


def predict_curves(model, series, end, spec, candidate, device, calendar):
    def batch_prediction(refs):
        features, native, _ = make_batch(series, refs, spec, candidate, device, calendar, False)
        return (features,), features["scales"].cpu().numpy()[:, None, :, None], native

    values, baseline = predict_batches(model, [(i, end) for i in range(len(series))],
                                       batch_size=spec.batch_size, batch=batch_prediction)
    if not point_forecast(candidate):
        return values, baseline
    interval = candidate.interval
    history = np.stack([s.values[max(0, end - interval['window']):end, 0] for s in series])
    baseline = np.zeros_like(values[..., :1])
    if candidate.target == "saldo":
        baseline[:, :, 0, 0] = history[:, -1, None]
    if getattr(candidate, "approximation", False) and interval["method"] == "percentiles":
        idx = TARGETS.index(candidate.target)
        prior = np.stack([s.values[end-interval["window"]:end,idx] for s in series])
        lo, hi = np.quantile(prior, [.025,.975], axis=1)
        bounds = np.broadcast_to(lo[:, None, None, None], baseline.shape), np.broadcast_to(hi[:, None, None, None], baseline.shape)
        return values, np.concatenate((bounds[0],baseline,bounds[1]),axis=-1)
    arguments = dict(target=candidate.target, window=interval['window'], multiplier=interval['multiplier'])
    baseline = mad_envelopes(baseline, history, **arguments)
    if getattr(candidate, "approximation", False):
        return values, baseline
    return mad_envelopes(values, history, **arguments), baseline


def predict_sac_sample(model, series, end, spec, candidate, device, calendar, *, seed):
    """Evaluate one sampled action from the same checkpoint in native units."""
    if candidate.family not in VARIANTS:
        raise ValueError("Sampling requires an encoder_sac checkpoint")
    generator = torch.Generator(device=device).manual_seed(seed)

    class Sample(nn.Module):
        def forward(self, features):
            if isinstance(model, ApproximationModel):
                centers = [head(features) for head in model.heads]
                return torch.cat([center + torch.randn(center.shape, generator=generator, device=center.device)
                                  * head.network.log_std.clamp(-6, 2).exp()
                                  for center, head in zip(centers, model.heads)], dim=-1)
            center = model(features)
            noise = torch.randn(center.shape, generator=generator, device=center.device, dtype=center.dtype)
            return center + noise * model.network.log_std.clamp(-6, 2).exp()

    previous = model.training
    model.eval()
    try:
        return predict_curves(Sample(), series, end, spec, candidate, device, calendar)
    finally:
        model.train(previous)
