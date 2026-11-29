"""One-step maximum-entropy actor–critic for historical forecast windows."""
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .forecasters import TorchDefinition


class EncoderSAC(TorchDefinition):
    def validate_study(self, study, curves, spec):
        super().validate_study(study, curves, spec)
        if spec.residuals or curves.get("interval", {}).get("method") != "mad":
            raise ValueError("encoder_sac requires direct point forecasts with MAD intervals")

    def suggest(self, trial, config, search, *, window):
        params = super().suggest(trial, config, search, window=window)
        options = config.get("model_options", {}).get(self.name, {})
        alpha = float(options.get("temperature", 0.05))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("temperature must be finite and positive")
        return dict(params, sac_temperature=alpha)

    def network(self, spec, candidate, dropout, **kwargs):
        actor = super().network(spec, candidate, dropout, **kwargs)
        actor.log_std = nn.Parameter(torch.full((spec.horizon, kwargs["targets"], 1), -1.0))
        return actor

    def fit(self, *, fit_neural, make_network, make_batch, series, end, spec, candidate,
            device, calendar, config, on_epoch, monitor):
        torch.manual_seed(spec.seed)
        rng = np.random.default_rng(spec.seed)
        model = make_network(spec, candidate, config["dropout"]).to(device)
        first, last = max(spec.window, spec.horizon), end - spec.horizon
        if last < first or not series:
            raise ValueError("Insufficient causal training windows")
        actor_opt = torch.optim.AdamW(model.parameters(), lr=candidate.lr, weight_decay=candidate.weight_decay)
        critics = None
        samples = max(spec.samples_per_epoch, len(series))
        for epoch in range(1, spec.epochs + 1):
            model.train()
            accounts = np.concatenate((np.arange(len(series)), rng.integers(len(series), size=samples-len(series))))
            rng.shuffle(accounts)
            origins = rng.integers(first, last + 1, size=samples)
            error_sum = 0.0
            for start in range(0, samples, spec.batch_size):
                sl = slice(start, start + spec.batch_size)
                refs = list(zip(accounts[sl], origins[sl]))
                features, _, truth = make_batch(series, refs, spec, candidate, device, calendar, True)
                state = torch.cat([features[k].flatten(1) for k in
                                   ("history_y", "history_calendar", "future_calendar")
                                   if features.get(k) is not None], dim=1)
                mean = model(features)
                policy = Normal(mean, model.network.log_std.clamp(-6, 2).exp())
                action = policy.rsample()
                if critics is None:
                    dim = state.shape[1] + action[0].numel()
                    critics = nn.ModuleList(nn.Sequential(nn.Linear(dim, candidate.width), nn.ReLU(),
                                            nn.Linear(candidate.width, 1)) for _ in range(2)).to(device)
                    critic_opt = torch.optim.AdamW(critics.parameters(), lr=candidate.lr,
                                                   weight_decay=candidate.weight_decay)
                reward = -(action.detach().squeeze(-1) - truth).abs().mean(dim=(1, 2))
                logged = torch.cat((state, action.detach().flatten(1)), dim=1)
                critic_loss = sum(nn.functional.smooth_l1_loss(q(logged).flatten(), reward) for q in critics)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()
                critics.requires_grad_(False)
                proposed = torch.cat((state, action.flatten(1)), dim=1)
                value = torch.minimum(*(q(proposed).flatten() for q in critics))
                log_prob = policy.log_prob(action).flatten(1).mean(1)
                actor_loss = (candidate.sac_temperature * log_prob - value).mean()
                if not torch.isfinite(actor_loss + critic_loss):
                    raise ValueError("Non-finite SAC objective")
                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                actor_opt.step()
                critics.requires_grad_(True)
                error_sum += (mean.detach().squeeze(-1) - truth).abs().mean().item() * len(refs)
            if on_epoch:
                loss = error_sum / samples
                row = dict(epoch=epoch, train_loss=loss, validation_loss=None)
                row.update({f"train_loss_{target}": loss if target == candidate.target else None
                            for target in ("saldo", "variacion")})
                if monitor:
                    row.update(monitor(model))
                on_epoch(row)
        return model
