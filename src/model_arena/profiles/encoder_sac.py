"""One-step maximum-entropy actor–critic for historical forecast windows."""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from ..approximation import trajectory_loss
from .forecasters import TorchDefinition


VARIANTS = {
    "encoder_sac": (False, False),
    "encoder_sac_future": (True, False),
    "encoder_sac_replay": (False, True),
    "encoder_sac_future_replay": (True, True),
}


def state_tensor(features):
    return torch.cat([features[k].flatten(1) for k in
                      ("history_y", "history_calendar", "future_calendar")
                      if features.get(k) is not None], dim=1)


class Replay:
    """Fold-local ring: keep references to immutable windows and detached behavior actions."""
    def __init__(self, capacity, action_shape):
        self.capacity = capacity
        self.refs = np.empty((capacity, 2), dtype=np.int64)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.writes = 0

    def add_and_sample(self, refs, actions, rewards, rng):
        size = min(len(refs), self.capacity)
        slots = (self.writes + np.arange(len(refs)-size, len(refs))) % self.capacity
        self.refs[slots] = refs[-size:]
        self.actions[slots] = actions[-size:].detach().cpu().numpy()
        self.rewards[slots] = rewards[-size:].detach().cpu().numpy()
        self.writes += len(refs)
        sample = rng.integers(min(self.writes, self.capacity), size=len(refs))
        return (self.refs[sample], torch.as_tensor(self.actions[sample], device=actions.device),
                torch.as_tensor(self.rewards[sample], device=rewards.device))


class EncoderSAC(TorchDefinition):
    def validate_study(self, study, curves, spec):
        super().validate_study(study, curves, spec)
        if spec.residuals or (not curves.get("approximation") and curves.get("interval", {}).get("method") != "mad"):
            raise ValueError("encoder_sac requires direct point forecasts with MAD intervals")

    def suggest(self, trial, config, search, *, window):
        params = super().suggest(trial, config, search, window=window)
        options = config.get("model_options", {})
        if "temperature_range" in options:
            lo, hi = map(float, options["temperature_range"])
            if "temperature" in options or not 0 < lo < hi or not math.isfinite(hi):
                raise ValueError("Declare one positive increasing temperature_range or a fixed temperature")
            alpha = trial.suggest_float("sac_temperature", lo, hi, log=True)
        else:
            alpha = float(options.get("temperature", 0.05))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("temperature must be finite and positive")
        future, replay = VARIANTS[self.name]
        params["sac_temperature"] = alpha
        if future:
            gamma = float(options.get("discount", 0.9))
            if not 0 < gamma < 1:
                raise ValueError("discount must be between zero and one")
            params["sac_discount"] = gamma
        if replay:
            capacity = options.get("replay_capacity", 8192)
            if type(capacity) is not int or capacity < 1:
                raise ValueError("replay_capacity must be a positive integer")
            params["sac_replay_capacity"] = capacity
        return params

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
        future, replay = VARIANTS[self.name]
        replay_rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 1]))
        buffer = target_critics = critics = None
        if future and first + spec.horizon > last:
            raise ValueError("Future reward requires two complete horizons inside the training fold")

        def distribution(center):
            return Normal(center, model.network.log_std.clamp(-6, 2).exp())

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
                state = state_tensor(features)
                mean = model(features)
                policy = distribution(mean)
                action = policy.rsample()
                if critics is None:
                    dim = state.shape[1] + action[0].numel()
                    critics = nn.ModuleList(nn.Sequential(nn.Linear(dim, candidate.width), nn.ReLU(),
                                            nn.Linear(candidate.width, 1)) for _ in range(2)).to(device)
                    critic_opt = torch.optim.AdamW(critics.parameters(), lr=candidate.lr,
                                                   weight_decay=candidate.weight_decay)
                    if future:
                        target_critics = deepcopy(critics).requires_grad_(False)
                error = action.detach().squeeze(-1) - truth
                reward = -(trajectory_loss(error) if hasattr(candidate, "label_index")
                           else error.abs()).mean(dim=(1, 2))
                logged_action = action.detach()
                if replay:
                    if buffer is None:
                        buffer = Replay(candidate.sac_replay_capacity, action.shape[1:])
                    refs, logged_action, reward = buffer.add_and_sample(refs, action, reward, replay_rng)
                    features, _, _ = make_batch(series, refs, spec, candidate, device, calendar, True)
                    state = state_tensor(features)
                    policy = distribution(model(features))
                    action = policy.rsample()
                if future:
                    # One action forecasts H observations. Advance only after its reward is observable.
                    idx = [i for i, (_, origin) in enumerate(refs) if origin + spec.horizon <= last]
                    if idx:
                        next_refs = [(refs[i][0], refs[i][1] + spec.horizon) for i in idx]
                        with torch.no_grad():
                            nxt, _, _ = make_batch(series, next_refs, spec, candidate, device, calendar, True)
                            next_policy = distribution(model(nxt))
                            next_action = next_policy.sample()
                            pair = torch.cat((state_tensor(nxt), next_action.flatten(1)), dim=1)
                            next_value = torch.minimum(*(q(pair).flatten() for q in target_critics))
                            entropy_term = next_policy.log_prob(next_action).flatten(1).mean(1)
                            reward[idx] += candidate.sac_discount * (
                                next_value - candidate.sac_temperature * entropy_term)
                logged = torch.cat((state, logged_action.flatten(1)), dim=1)
                critic_loss = sum(nn.functional.smooth_l1_loss(q(logged).flatten(), reward) for q in critics)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()
                if future:
                    with torch.no_grad():
                        for target, online in zip(target_critics.parameters(), critics.parameters()):
                            target.lerp_(online, 0.005)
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
