"""Global GRU for descriptive rolling triplets, separate from predictive quantiles."""
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


class GlobalTripletSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: Literal["historical_mad", "historical_percentiles"] = "historical_mad"
    id_col: str = "unique_id"
    date_col: str = "ds"
    value_col: str = "saldo"
    budget_col: str | None = None
    calendar_features: list[str] = Field(default_factory=list)
    width: int = Field(default=128, ge=1)
    head_width: int = Field(default=64, ge=1)
    epochs: int = Field(default=50, ge=1)
    batch_size: int = Field(default=256, ge=1)
    seed: int = 420
    lr: float = Field(default=.001, gt=0.)
    device: str = "cpu"
    patience: int = Field(default=3, ge=0)
    gradient_clip: float = Field(default=1., gt=0.)


def historical_triplets(values, objective):
    """One triplet per close after a strictly prior window of 20 closes."""
    windows = np.lib.stride_tricks.sliding_window_view(values, 20, axis=1)[:, :-1]
    if objective == "historical_percentiles":
        return np.quantile(windows, (.025, .5, .975), axis=-1, method="linear").transpose(1, 2, 0)
    moves = np.diff(windows, axis=-1)
    radius = 2 * 1.4826 * np.median(np.abs(moves - np.median(moves, axis=-1, keepdims=True)), axis=-1)
    point = values[:, 20:]
    return np.stack([point-radius, point, point+radius], axis=-1)


class GlobalTripletGRU:
    """Fit once on aligned series and forecast one or more fitted IDs."""
    def __init__(self, spec=None):
        self.spec = spec if isinstance(spec, GlobalTripletSpec) else GlobalTripletSpec.model_validate(spec or {})
        self.model = None
        self.learning_curve = []

    @property
    def components(self):
        if self.spec.objective == "historical_mad":
            return ("mad_inferior", "saldo", "mad_superior")
        return ("p025", "p50", "p975")

    def _panel(self, data):
        s = self.spec
        frame = data.copy()
        frame[s.date_col] = pd.to_datetime(frame[s.date_col], errors="raise")
        if frame[[s.id_col, s.date_col]].isna().any().any():
            raise ValueError("Every close requires a series ID and a date")
        frame[s.id_col] = frame[s.id_col].astype(str)
        panel = frame.pivot(index=s.id_col, columns=s.date_col, values=s.value_col).sort_index(axis=1)
        values = panel.to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Provide a finite, aligned panel with one close per series and date")
        budgets = ["all"] * len(panel)
        if s.budget_col:
            groups = frame.groupby(s.id_col)[s.budget_col]
            if (groups.nunique(dropna=False) != 1).any() or frame[s.budget_col].isna().any():
                raise ValueError("Budget must be present and constant per series")
            budgets = groups.first().reindex(panel.index).astype(str).tolist()
        return panel.index.tolist(), panel.columns, values, budgets

    def _calendar(self, calendar, dates):
        s = self.spec
        if not s.calendar_features:
            return np.zeros((len(dates), 1), dtype=np.float32)
        frame = calendar.copy()
        frame[s.date_col] = pd.to_datetime(frame[s.date_col], errors="raise")
        values = frame.set_index(s.date_col, verify_integrity=True).reindex(dates)[s.calendar_features].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Calendar features must be finite and cover every required date")
        return values

    def _network(self, accounts):
        from .models._triplet_network import GlobalTriplet03
        s = self.spec
        return GlobalTriplet03(
            accounts, len(s.calendar_features) or 1, s.width, "gru", s.seed,
            architecture=dict(encoder_depth=2, decoder_depth=2, head_width=s.head_width,
                              head_depth=2, activation="gelu", position_at_input=False),
            layer_norm=True, origin_asinh=True, account_heads=True,
        ).to(s.device)

    def fit(self, df, *, calendar=None, checkpoint=None):
        import tempfile
        import torch
        from .models._triplet_training import fit_sliding

        ids, dates, values, budgets = self._panel(df)
        if len(dates) < 60:
            raise ValueError("Training requires 60 closes: 20 for the bands, 20 input and 20 targets")
        s = self.spec
        flags = torch.tensor(self._calendar(calendar, dates[20:]), device=s.device)
        truth = torch.tensor(historical_triplets(values, s.objective), device=s.device)
        dispersion = truth[..., 1].std(dim=1, correction=0)
        active = dispersion[dispersion > 0]
        pooled = active.quantile(.5) if active.numel() else dispersion.new_tensor(1.)
        scale = dispersion.clone()
        for budget in sorted(set(budgets)):
            mask = torch.tensor([item == budget for item in budgets], device=s.device)
            group = dispersion[mask & (dispersion > 0)]
            scale[mask] = dispersion[mask].clamp_min(group.quantile(.5) if group.numel() else pooled)
        torch.manual_seed(s.seed)
        if truth.is_cuda:
            torch.set_float32_matmul_precision("high")
        self.model = self._network(len(ids))
        self.learning_curve = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(checkpoint) if checkpoint is not None else Path(tmp) / "training.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            fit_sliding(self.model, flags, truth, scale[:, None, None], signal="saldo", enhanced=True,
                        epochs=s.epochs, lr=s.lr, clip=s.gradient_clip, patience=s.patience,
                        checkpoint=path, account_ids=ids, batch_size=s.batch_size,
                        on_epoch=lambda epoch, loss: self.learning_curve.append({"epoch": epoch, "loss": loss}))
        self.ids = ids
        self.cutoff = dates[-1]
        return self

    def predict(self, df, *, future_dates, calendar=None):
        import torch
        if self.model is None:
            raise ValueError("Fit or load a model before predicting")
        ids, dates, values, _ = self._panel(df)
        future = pd.DatetimeIndex(pd.to_datetime(future_dates, errors="raise"))
        if len(dates) < 40 or dates[-1] < self.cutoff:
            raise ValueError("Prediction requires at least 40 closes and an origin at or after training")
        if len(future) != 20 or future.hasnans or not future.is_unique or not future.is_monotonic_increasing or future[0] <= dates[-1]:
            raise ValueError("Provide exactly 20 ordered future closes after the origin")
        lookup = {key: i for i, key in enumerate(self.ids)}
        if set(ids) - lookup.keys():
            raise ValueError("Series IDs absent from the fitted model require training")
        s = self.spec
        selected = torch.tensor([lookup[key] for key in ids], device=s.device)
        flags = torch.tensor(self._calendar(calendar, future), device=s.device)
        history = torch.tensor(historical_triplets(values[:, -40:], s.objective), device=s.device)
        self.model.eval()
        chunks = []
        with torch.inference_mode():
            for index in range(0, len(ids), 64):
                batch = slice(index, index+64)
                raw = history[batch, None]
                head_ids = selected[batch]
                center, scale = self.model.network.origin_stats(raw, self.model.scale[head_ids])
                encoded = ((raw-center)/scale).asinh().float()
                batch_flags = flags[None].expand(len(raw), -1, -1)
                z = self.model.network(batch_flags, encoded.transpose(0, 1), head_ids=head_ids)
                chunks.append(center.squeeze(1) + scale.squeeze(1) * z.reshape(len(raw), 20, 3).double().sinh())
            values = torch.cat(chunks).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite forecast")
        result = pd.MultiIndex.from_product([ids, future, self.components], names=[s.id_col, s.date_col, "component"])
        output = result.to_frame(index=False)
        output["origin"] = dates[-1]
        output["step"] = np.tile(np.repeat(np.arange(1, 21), 3), len(ids))
        output["value"] = values.reshape(-1)
        return output

    def save(self, directory):
        import torch
        if self.model is None:
            raise ValueError("Fit before saving")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1, "spec": self.spec.model_dump(), "ids": self.ids,
                    "cutoff": self.cutoff.isoformat(), "weights": self.model.state_dict()},
                   directory / "global_triplet_gru.pt")

    @classmethod
    def load(cls, directory, *, device="cpu"):
        import torch
        payload = torch.load(Path(directory) / "global_triplet_gru.pt", map_location="cpu", weights_only=True)
        if payload["format_version"] != 1:
            raise ValueError("Unsupported global triplet bundle")
        self = cls(payload["spec"] | {"device": device})
        self.ids = payload["ids"]
        self.cutoff = pd.Timestamp(payload["cutoff"])
        self.model = self._network(len(self.ids))
        self.model.load_state_dict(payload["weights"], strict=True)
        return self
