"""Direct multi-horizon projection with a learned nonlinear correction."""
from torch import nn

from .forecasters import TorchDefinition


class LinearMLP(nn.Module):
    def __init__(self, window, horizon, width):
        super().__init__()
        self.linear = nn.Linear(window, horizon)
        self.correction = nn.Sequential(nn.Linear(window, width), nn.GELU(), nn.Linear(width, horizon))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, history, past=None, future=None):
        # The MAC loader supplies asinh(value / scale) for external networks.
        values = history.transpose(1, 2).sinh()
        forecast = self.linear(values) + self.correction(values)
        return forecast.transpose(1, 2).unsqueeze(-1)


class LinearMLPDefinition(TorchDefinition):
    def supports(self, historical, future):
        if historical or future:
            raise ValueError("linear_mlp requires history-only input")

    def validate_study(self, study, curves, spec):
        super().validate_study(study, curves, spec)
        if not curves.get("approximation"):
            raise ValueError("linear_mlp requires the approximation protocol")

    def suggest(self, trial, config, search, *, window):
        return dict(encoder_kind=self.name, encoder_design="independent",
                    width=trial.suggest_categorical("hidden_width", config["widths"]),
                    lr=trial.suggest_float("lr", *config["lr_range"], log=True),
                    weight_decay=trial.suggest_float("weight_decay", *config["wd_range"], log=True))

    def network(self, spec, candidate, dropout, *, targets, past, future, legacy_encoder):
        self.supports(past, future)
        return LinearMLP(spec.window, spec.horizon, candidate.width)
