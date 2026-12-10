"""Direct global GRU and point-only adaptation of the Triplete objective."""
import torch
from torch import nn

from .models.tft import Network, TFTParameters


class DirectGRU(nn.Module):
    def __init__(self, flags, width, depth, horizon, dropout):
        super().__init__()
        self.history = nn.GRU(flags + 1, width, depth, batch_first=True,
                              dropout=dropout if depth > 1 else 0)
        self.position = nn.Embedding(horizon, min(16, width))
        self.decoder = nn.Sequential(nn.Linear(width + flags + self.position.embedding_dim, width),
                                     nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, history, past, future):
        _, state = self.history(torch.cat((history, past), dim=-1))
        horizon = future.shape[1]
        context = state[-1, :, None].expand(-1, horizon, -1)
        position = self.position.weight[None, :horizon].expand(len(history), -1, -1)
        return self.decoder(torch.cat((context, future, position), dim=-1)).squeeze(-1)


def original_gru(flags, width, depth, window, horizon, dropout, anchoring):
    """The same point GRU, transform and MAE as post2 profile 03, restricted to X3."""
    params = TFTParameters(encoder_kind="gru", width=width, depth=depth, decoder_depth=1,
                           activation="GELU", dropout=dropout)
    residual = {"baseline": "last" if anchoring else "zero"}
    return Network(1, horizon, flags, flags, params, window=window, point=True, residual=residual)


def original_scale(history):
    return torch.maximum(history.abs().quantile(.5, dim=1),
                         history.quantile(.75, dim=1) - history.quantile(.25, dim=1)).clamp_min(1)


def encode(history, fit_scale, signal, method):
    if method == "post2":
        scale = original_scale(history)
        return (history / scale[:, None]).asinh(), torch.zeros_like(scale), scale
    scale = torch.maximum(history.std(dim=1, correction=0), .05 * fit_scale).clamp_min(1e-8)
    if method == "affine":
        center = history.mean(dim=1)
    else:
        center = history[:, -1] if signal == "saldo" else torch.zeros_like(scale)
    return (history - center[:, None]) / scale[:, None], center, scale


def movement(values, last, signal):
    if signal == "saldo":
        return torch.diff(values, dim=1, prepend=last[:, None])
    return values


def triplete(prediction, truth, last, center, local_scale, fit_scale, threshold, signal):
    """Return one loss per account/window. Level in affine space, motion in native scaled units."""
    def rmse(error):
        return torch.linalg.vector_norm(error, dim=1) / error.shape[1]**.5

    error = prediction - truth
    level = rmse(error / local_scale[:, None])
    p = movement(prediction, last, signal) / fit_scale[:, None]
    y = movement(truth, last, signal) / fit_scale[:, None]
    trajectory = rmse(p - y)
    if signal == "variacion":
        steps = torch.arange(1, error.shape[1] + 1, device=error.device, dtype=error.dtype)
        cumulative = error.cumsum(dim=1) / fit_scale[:, None] / steps.sqrt()
        trajectory = .5 * (trajectory + rmse(cumulative))
    magnitude = (p.abs() - y.abs()).abs().mean(dim=1)
    threshold = threshold[:, None]
    direction = torch.where(y.abs() > threshold, (threshold - y.sign() * p).relu(),
                            (p.abs() - threshold).relu()).mean(dim=1)
    return level + .5 * trajectory + .25 * magnitude + .25 * direction
