"""Shared Triplete weights with account-specific causal normalization."""
import torch
from torch import nn

from ._triplet_calendar import AccountHead, AdjustedHead, CalendarOnly03, SeriesLinear
from ._triplet_temporal import TemporalTriplet03


def trajectory_error(error, signal):
    """Return a per-window trajectory RMSE for each of the three outputs."""
    if signal == "saldo":
        daily = torch.cat((error[:, :1],error.diff(dim=1)),dim=1)
        daily_rmse = (daily.square().mean(dim=1)+1e-12).sqrt()
        displacement_rmse = (error.square().mean(dim=1)+1e-12).sqrt()
        return (daily_rmse + displacement_rmse) / 2
    horizon = torch.arange(1,error.shape[1]+1,device=error.device,dtype=error.dtype)
    prefix_error = error.cumsum(dim=1) / horizon.sqrt()[None,:,None]
    return (prefix_error.square().mean(dim=1)+1e-12).sqrt()


class GlobalTriplet03(nn.Module):
    anchored_point = False
    accounts_per_batch = 32
    origins_per_batch = 4

    def __init__(self, accounts, features, width, backbone, seed, *, anchored=False, layer_norm=False, architecture=None, origin_asinh=False, direct_rollout=False, account_heads=False, incremental_point=False, historical_calendar=False):
        super().__init__()
        self.seed = seed
        self.anchored = anchored
        self.origin_asinh = origin_asinh
        if anchored and origin_asinh:
            raise ValueError("Use either anchored or origin-asinh normalization")
        self.register_buffer("center", torch.zeros(accounts, 1, 1, dtype=torch.float64))
        self.register_buffer("scale", torch.ones_like(self.center))
        self.account_heads = account_heads
        self.historical_calendar = historical_calendar
        if historical_calendar and (backbone != "mlp" or direct_rollout):
            raise ValueError("Aligned historical calendar requires the recursive Triplete MLP")
        if incremental_point and (backbone != "mlp" or not origin_asinh):
            raise ValueError("Incremental point requires the LocalAsinh MLP")
        if account_heads and backbone != "mlp" and (
                account_heads is not True or backbone not in ("gru", "tft")):
            raise ValueError("This backbone does not support the requested account heads")
        if direct_rollout and backbone != "mlp":
            raise ValueError("Direct rollout is available for the Triplete MLP")
        if backbone == "mlp":
            future_position = (architecture or {}).get("future_position", True)
            self.network = CalendarOnly03(
                1, features, width, 20, True, future_position="embedding" if future_position else False,
                autoregressive="triplet",
                direct_rollout=direct_rollout, incremental_point=incremental_point,
                architecture=dict(encoder_depth=2, decoder_depth=2, head_depth=3,
                                  layer_norm=layer_norm, dropout=.1, position_at_input=True) | (architecture or {}))
            if historical_calendar:
                self.network.autoregressive = "triplet_calendar"
                self.network.feedback_date_encoder = nn.Sequential(SeriesLinear(1,features,4),nn.GELU())
            if account_heads == "adjusted":
                self.network.heads = nn.ModuleList(AdjustedHead(head, accounts) for head in self.network.heads)
            elif account_heads:
                self.network.heads = nn.ModuleList(
                    AccountHead(head, accounts, last_only=account_heads == "last") for head in self.network.heads)
        else:
            self.network = TemporalTriplet03(1, features, width, "gru" if backbone == "gru_vae" else backbone if backbone in ("gru", "gru_bidirectional", "gru_vae", "tft", "tft_expanded", "tft_bidirectional", "tft_vae") else "gpt",
                                             sliding=backbone == "gpt_sliding", layer_norm=layer_norm,
                                             latent_width=16 if backbone in ("gru_vae", "tft_vae") else None,
                                             architecture=architecture, account_count=accounts if account_heads else None)

    def fit_dates(self, calendar, truth, *, steps, lr, weight_decay, loss_weights, validate=None, clip=None, train_plateau=False, movement_weight=0., movement_target="saldo", plateau_patience=2, adjustment_penalty=0., increment_loss=False, trajectory_weight=0., symmetric_trajectory_scale=None, **kwargs):
        self.train()
        point = truth[..., 1:2]
        center = point.mean(dim=1, keepdim=True)
        scale = point.std(dim=1, keepdim=True, correction=0)
        self.center.copy_(center)
        self.scale.copy_(torch.where(scale > 0, scale, center.abs().clamp_min(1.)))
        labels = ((truth-self.center)/self.scale).float()
        generator = torch.Generator(device=truth.device).manual_seed(self.seed)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=plateau_patience) if validate or train_plateau else None
        self.clipped_updates = 0
        loss_window = 0.
        offsets = torch.arange(20, device=truth.device)
        alpha, beta = loss_weights
        accounts = len(truth)
        order = torch.randperm(accounts, device=truth.device, generator=generator)
        offset = 0
        for step in range(steps):
            if offset == accounts:
                order = torch.randperm(accounts, device=truth.device, generator=generator)
                offset = 0
            ids = order[offset:offset+self.accounts_per_batch]
            offset += len(ids)
            origin = torch.randint(20, len(calendar)-19, (len(ids), self.origins_per_batch),
                                   device=truth.device, generator=generator)
            future = origin.flatten()[:, None] + offsets
            past = future - 20
            batch_ids = ids.repeat_interleave(self.origins_per_batch)
            if self.origin_asinh:
                raw_history = truth[batch_ids[:, None], past]
                center, scale = CalendarOnly03.origin_stats(raw_history, self.scale[batch_ids, 0])
                history = ((raw_history-center)/scale).asinh().float()
                target = ((truth[batch_ids[:, None], future]-center)/scale).asinh().float()
            else:
                history = labels[batch_ids[:, None], past]
                target = labels[batch_ids[:, None], future]
            if self.anchored:
                anchor = history[:, -1:, 1:2]
                history, target = history-anchor, target-anchor
            optimizer.zero_grad(set_to_none=True)
            head_args = {"head_ids": batch_ids} if self.account_heads else {}
            if self.historical_calendar:
                head_args["history_calendar"] = calendar[past]
            prediction = self.network(calendar[future], history.unsqueeze(0), **head_args).reshape_as(target)
            error = prediction-target
            distance = (error.square().mean(dim=1)+1e-12).sqrt() + alpha*error.abs().mean(dim=1)
            lower, point, upper = distance.unbind(dim=1)
            crossing = (prediction[..., 0]-prediction[..., 2]).relu().mean()
            loss = (point+beta*(lower+upper)).mean()+crossing
            if increment_loss:
                normalized_error = (prediction[...,1].sinh()-target[...,1].sinh())
                if movement_target == "saldo":
                    drift_error = torch.cat((normalized_error[:, :1],normalized_error.diff(dim=1)),dim=1)
                else:
                    drift_error = normalized_error.cumsum(dim=1) / offsets.add(1).sqrt()
                loss = loss + movement_weight * (drift_error.square().mean(dim=1)+1e-12).sqrt().mean()
            elif movement_weight:
                # Compute signed changes after reversing asinh, in units of the
                # origin scale. The first predicted and observed move share an origin.
                point_error = (prediction[..., 1].sinh()-target[..., 1].sinh()
                               if self.origin_asinh else error[..., 1])
                if movement_target == "saldo":
                    daily_error = torch.cat((point_error[:, :1], point_error.diff(dim=1)), dim=1)
                    total_error = point_error[:, -1]
                else:
                    daily_error = point_error
                    total_error = point_error.sum(dim=1)
                daily = (daily_error.square().mean(dim=1)+1e-12).sqrt()
                loss = loss + movement_weight * ((daily + total_error.abs()) / 2).mean()
            if symmetric_trajectory_scale is not None:
                error_original = (prediction.double().sinh()-target.double().sinh()) * scale
                trajectory = (error_original / symmetric_trajectory_scale[batch_ids]).diff(dim=1)
                per_output = (trajectory.square().mean(dim=1)+1e-12).sqrt()
                loss = loss + trajectory_weight * per_output.sum(dim=1).mean()
            elif trajectory_weight:
                level_error = prediction.sinh()-target.sinh() if self.origin_asinh else error
                loss = loss + trajectory_weight * trajectory_error(level_error, movement_target).mean()
            vae_loss = getattr(self.network, "vae_loss", None)
            if vae_loss is not None:
                loss = loss + vae_loss
                self.network.vae_loss = None
            if adjustment_penalty:
                loss = loss + adjustment_penalty * torch.stack([head.penalty() for head in self.network.heads]).mean()
            loss.backward()
            if clip is not None:
                grad = nn.utils.clip_grad_norm_(self.parameters(), clip)
                if not torch.isfinite(grad):
                    raise FloatingPointError("Gradiente no finito")
                self.clipped_updates += int(grad > clip)
            optimizer.step()
            if train_plateau:
                loss_window += loss.detach()
            if scheduler and (step+1)%5 == 0:
                if validate:
                    self.eval()
                    with torch.inference_mode():
                        score = validate(step+1, self)
                    self.train()
                else:
                    score = loss_window / 5
                    loss_window = 0.
                scheduler.step(score)
            if (step+1)%30 == 0:
                print(f"Global update {step+1}/{steps}: {loss.item():.5f}", flush=True)

    def predict(self, calendar, history, history_calendar=None):
        predictions = []
        for start in range(0, len(history), 64):
            batch = slice(start, start+64)
            center, scale = self.center[batch], self.scale[batch]
            if self.origin_asinh:
                center, scale = CalendarOnly03.origin_stats(history[batch], scale)
                context = ((history[batch]-center)/scale).asinh().float()
                center, scale = center.squeeze(1), scale.squeeze(1)
            else:
                context = ((history[batch]-center.unsqueeze(-1))/scale.unsqueeze(-1)).float()
            calendar_batch = calendar.unsqueeze(0).expand(len(context), -1, -1)
            anchor = context[:, :, -1:, 1:2] if self.anchored else 0.
            head_args = ({"head_ids": torch.arange(start, start+len(context), device=history.device)}
                         if self.account_heads else {})
            if self.historical_calendar:
                if history_calendar is None or history_calendar.shape[-2] != history.shape[-2]:
                    raise ValueError("Expected one calendar row per observed context close")
                head_args["history_calendar"] = history_calendar.expand(len(context),-1,-1)
            forecast = self.network(calendar_batch, (context-anchor).transpose(0, 1),
                                    **head_args).reshape(len(context), -1, 3)
            if self.anchored:
                forecast = forecast + anchor.reshape(len(context), 1, 1)
            predictions.append(center+scale*(forecast.double().sinh() if self.origin_asinh else forecast))
        return torch.cat(predictions)
