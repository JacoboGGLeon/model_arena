"""Independent per-series MLP encoder-decoders evaluated in parallel."""
import math

import torch
from torch import nn


class SeriesLinear(nn.Module):
    def __init__(self, series, inputs, outputs):
        super().__init__()
        bound = math.sqrt(6. / (inputs + outputs))
        self.weight = nn.Parameter(torch.empty(series, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(series, 1, outputs))

    def forward(self, x):
        return torch.matmul(x, self.weight) + self.bias


class AccountHead(nn.Module):
    """Copies a shared head's initial linear maps into account-specific maps."""
    def __init__(self, head, accounts, *, last_only=False):
        super().__init__()
        self.head = head
        self.local_indices = tuple(index for index, layer in enumerate(head)
                                   if isinstance(layer, SeriesLinear)
                                   and (not last_only or index == len(head)-1))
        for index in self.local_indices:
            layer = head[index]
            layer.weight = nn.Parameter(layer.weight.detach().expand(accounts, -1, -1).clone())
            layer.bias = nn.Parameter(layer.bias.detach().expand(accounts, -1, -1).clone())

    def forward(self, decoded, account_ids):
        x = decoded.reshape(len(account_ids), -1, decoded.shape[-1])
        for index, layer in enumerate(self.head):
            if index in self.local_indices:
                x = torch.bmm(x, layer.weight[account_ids]) + layer.bias[account_ids]
            else:
                x = layer(x)
        return x.reshape(*decoded.shape[:-1], 1)


class AdjustedHead(nn.Module):
    """Shared head with a zero-initialized linear residual for each account."""
    def __init__(self, head, accounts):
        super().__init__()
        self.features = head[:-1]
        self.output = head[-1]
        self.residual_weight = nn.Parameter(torch.zeros(accounts, head[-1].weight.shape[1], 1))
        self.residual_bias = nn.Parameter(torch.zeros(accounts, 1, 1))

    def forward(self, decoded, account_ids):
        features = self.features(decoded)
        rows = features.reshape(len(account_ids), -1, features.shape[-1])
        residual = torch.bmm(rows, self.residual_weight[account_ids]) + self.residual_bias[account_ids]
        return self.output(features) + residual.reshape(*decoded.shape[:-1], 1)

    def penalty(self):
        return self.residual_weight.square().sum(dim=1).mean() + self.residual_bias.square().mean()


class CalendarOnly03(nn.Module):
    origin_normalization = False

    def __init__(self, series, features, width, history_window=0, early_fusion=False, normalization="train",
                 anchored_point=False, historical_position=None, future_position=False,
                 autoregressive=False, fixed_history=False, separate_calendar=False, architecture=None, shared_weights=False, direct_rollout=False, incremental_point=False):
        super().__init__()
        if anchored_point and (not history_window or normalization != "train"):
            raise ValueError("The anchored point requires history and fixed Train normalization")
        self.origin_normalization = normalization in ("origin_local", "origin_asinh")
        if self.origin_normalization and (not early_fusion or autoregressive not in ("triplet", "triplet_calendar")):
            raise ValueError("Origin normalization requires recursive triplets with early fusion")
        self.early_fusion = early_fusion
        self.normalization = normalization
        self.anchored_point = anchored_point
        self.historical_position = historical_position
        self.future_position = future_position
        self.autoregressive = autoregressive
        self.direct_rollout = direct_rollout
        self.incremental_point = incremental_point
        if incremental_point and (direct_rollout or autoregressive != "triplet"):
            raise ValueError("Incremental point requires recursive triplets")
        model_series = 1 if shared_weights else series
        position_rows = 20 if future_position == "embedding" else 1
        self.position_weight = nn.Parameter(torch.zeros(model_series, position_rows, width)) if future_position else None
        if separate_calendar and (not early_fusion or autoregressive != "triplet_calendar" or historical_position):
            raise ValueError("Separate calendar requires aligned recursive triplets")
        self.separate_calendar = separate_calendar
        encoder_inputs = (0 if separate_calendar else features) + (history_window if early_fusion else 0)
        if historical_position:
            per_date = 1 + (features if historical_position == "x1" else 0)
            self.date_encoder = nn.Sequential(SeriesLinear(model_series, per_date, 4), nn.GELU())
            encoder_inputs = history_window * 4
        self.encoder = nn.Sequential(SeriesLinear(model_series, encoder_inputs, width), nn.GELU(),
                                     SeriesLinear(model_series, width, width), nn.GELU())
        self.decoder = nn.Sequential(SeriesLinear(model_series, width + int(bool(historical_position)), width), nn.GELU())
        self.heads = nn.ModuleList(SeriesLinear(model_series, width, 1) for _ in range(3))
        if fixed_history and (not early_fusion or normalization != "train" or autoregressive != "triplet"):
            raise ValueError("Fixed history requires the recursive Triplet with Train normalization")
        self.fixed_history_weight = (nn.Parameter(torch.zeros(model_series, 3 * history_window, width))
                                     if fixed_history else None)
        self.history_window = history_window
        self.band_input_weight = (
            nn.Parameter(torch.zeros(model_series, 2 * history_window, width))
            if autoregressive in ("triplet", "triplet_calendar") else None
        )
        if autoregressive == "triplet_calendar":
            self.feedback_date_encoder = nn.Sequential(SeriesLinear(model_series, features, 4), nn.GELU())
            if separate_calendar:
                self.calendar_encoder = nn.Sequential(
                    SeriesLinear(model_series, (history_window + 1) * 4, width), nn.GELU(),
                    SeriesLinear(model_series, width, width),
                )
            else:
                self.feedback_calendar_weight = nn.Parameter(torch.zeros(model_series, history_window * 4, width))
        self.history_encoder = (
            nn.Sequential(SeriesLinear(model_series, history_window, width), nn.GELU())
            if history_window and not early_fusion and not historical_position else None
        )
        if architecture is not None:
            self.configure_architecture(model_series, width, encoder_inputs, features, architecture)
        self.register_buffer("center", torch.zeros(series, 1, 1, dtype=torch.float64))
        self.register_buffer("scale", torch.ones_like(self.center))

    def configure_architecture(self, series, width, encoder_inputs, features, architecture):
        def stack(inputs, depth, output=None, hidden_width=width):
            layers = []
            for index in range(depth):
                final = index == depth - 1 and output is not None
                layers.append(SeriesLinear(series, inputs, output if final else hidden_width))
                if not final:
                    layers.append(nn.LayerNorm(hidden_width, elementwise_affine=False) if architecture["layer_norm"]
                                  else nn.Identity())
                    layers.append({"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[architecture.get("activation", "gelu")]())
                    if architecture.get("dropout"):
                        layers.append(nn.Dropout(architecture["dropout"]))
                inputs = hidden_width
            return nn.Sequential(*layers)

        enc, dec, head = (architecture[name] for name in ("encoder_depth", "decoder_depth", "head_depth"))
        self.position_at_input = architecture.get("position_at_input", False)
        self.uses_future_calendar = architecture.get("future_calendar", True)
        self.future_to_heads = dec == 0 and self.uses_future_calendar
        if not self.uses_future_calendar or self.future_to_heads:
            encoder_inputs -= features
        self.encoder = stack(encoder_inputs + (16 if self.position_at_input else 0), enc)
        self.decoder = stack(width, dec)
        head_inputs = width + (features if self.future_to_heads else 0)
        if dec == 0 and self.future_position:
            head_inputs += 16
        self.heads = nn.ModuleList(stack(head_inputs, head, 1, architecture.get("head_width", width))
                                   for _ in range(3))
        # Keep 16 position features, then map them to the decoder's width.
        self.position_weight = nn.Parameter(torch.zeros(series, 20, 16)) if self.future_position else None
        if dec and self.position_weight is not None and not self.position_at_input:
            self.position_projection = SeriesLinear(series, 16, width)
        # Preserve the existing four calendar coordinates per date.
        if self.separate_calendar:
            self.calendar_encoder = stack((self.history_window+1)*4, enc)
        else:
            self.feedback_calendar_weight = nn.Parameter(torch.zeros(series, self.history_window*4, width))

    def forward(self, calendar, history=None, history_calendar=None, head_ids=None):
        if not self.autoregressive:
            return self._decode(calendar, history, history_calendar, head_ids=head_ids)
        origins = history.shape[1]
        if self.origin_normalization:
            center, scale = self.origin_stats(history, self.scale)
            history = self.encode_origin(history, center, scale)
        if self.direct_rollout:
            return self._decode(calendar, history, history_calendar, head_ids=head_ids)
        calendar_context = None
        if self.autoregressive == "triplet_calendar":
            # The dates advance with the triplets, including known dates of predicted closes.
            horizon, features = calendar.shape[-2:]
            dates = torch.cat((history_calendar, calendar.reshape(origins, horizon, features)), dim=1)
            encoded = self.feedback_date_encoder(dates.flatten(0, 1).unsqueeze(0).expand(len(history), -1, -1))
            windows = encoded.reshape(len(history), origins, self.history_window + horizon, encoded.shape[-1])
            length = self.history_window + int(self.separate_calendar)
            windows = windows.unfold(2, length, 1)[:, :, :horizon].transpose(-1, -2)
            inputs = windows.reshape(len(history), origins * horizon, length * encoded.shape[-1])
            if self.separate_calendar:
                calendar_context = self.calendar_encoder(inputs)
            else:
                calendar_context = torch.bmm(inputs, self.feedback_calendar_weight)
            calendar_context = calendar_context.reshape(len(history), origins, horizon, -1)
        fixed_effect = None
        if self.fixed_history_weight is not None:
            initial = ((history - self.center.unsqueeze(-1)) / self.scale.unsqueeze(-1)).flatten(2).float()
            fixed_effect = torch.bmm(initial, self.fixed_history_weight)
        outputs = []
        for step in range(calendar.shape[-2]):
            date = calendar[..., step:step+1, :]
            historical_effect = fixed_effect if calendar_context is None else calendar_context[:, :, step]
            triplet = self._decode(date, history, history_calendar, step_offset=step,
                                   historical_effect=historical_effect, head_ids=head_ids)
            if self.incremental_point:
                previous = history[..., -1, 1].sinh()
                level = (previous + triplet[..., 1].sinh()).asinh()
                triplet = torch.stack((triplet[..., 0],level,triplet[..., 2]),dim=-1)
            outputs.append(triplet)
            if self.band_input_weight is None:
                next_point = self.center + self.scale * triplet[..., 1:2]
                history = torch.cat((history[..., 1:], next_point), dim=-1)
            else:
                next_triplet = (triplet if self.origin_normalization else self.center + self.scale * triplet).unsqueeze(-2)
                history = torch.cat((history[..., 1:, :], next_triplet), dim=-2)
        return torch.stack(outputs, dim=2).reshape(len(history), origins * len(outputs), 3)

    def _decode(self, calendar, history, history_calendar, *, step_offset=0, historical_effect=None, head_ids=None):
        if self.historical_position:
            series, origins, window = history.shape
            horizon = calendar.shape[-2]
            values = ((history - self.center) / self.scale).float().unsqueeze(-1)
            if self.historical_position == "x1":
                flags = history_calendar.unsqueeze(0).expand(series, -1, -1, -1)
                values = torch.cat((values, flags), dim=-1)
            rows = self.date_encoder(values.flatten(1, 2)).reshape(series, origins, window * 4)
            context = self.encoder(rows).repeat_interleave(horizon, dim=1)
            position = torch.arange(1, horizon + 1, device=context.device, dtype=context.dtype) / 20.
            position = position.repeat(origins).view(1, -1, 1).expand(series, -1, -1)
            decoded = self.decoder(torch.cat((context, position), dim=-1))
            return torch.cat([head(decoded) for head in self.heads], dim=-1)
        dates = calendar.reshape(-1, calendar.shape[-1])
        x = dates.unsqueeze(0).expand(len(self.center), -1, -1)
        if self.early_fusion:
            center, scale = self.center, self.scale
            if self.band_input_weight is not None:
                bands = torch.stack((history[..., 0], history[..., 2]), dim=-1)
                normalized_bands = bands if self.origin_normalization else (
                    (bands - center.unsqueeze(-1)) / scale.unsqueeze(-1))
                band_context = normalized_bands.flatten(2).float()
                history = history[..., 1]
            if self.normalization != "train" and not self.origin_normalization:
                mean = history.mean(dim=-1, keepdim=True)
                if self.normalization != "train_center_local_scale":
                    center = history[..., -1:] if self.normalization == "last" else mean
                std = (history - mean).square().mean(dim=-1, keepdim=True).sqrt()
                if self.normalization != "local_center_train_scale":
                    scale = torch.maximum(std, .05 * self.scale)
            context = history if self.origin_normalization else (history - center) / scale
            if self.normalization == "asinh":
                context = context.asinh()
            context = context.float()
            context = context.repeat_interleave(calendar.shape[-2], dim=1)
            x = (context if self.separate_calendar or not getattr(self, "uses_future_calendar", True)
                 or getattr(self, "future_to_heads", False)
                 else torch.cat((x, context), dim=-1))
        position_at_input = getattr(self, "position_at_input", False)
        if position_at_input:
            horizon = calendar.shape[-2]
            positions = self.position_weight[:, step_offset:step_offset+horizon]
            x = torch.cat((x, positions.repeat(1, x.shape[1] // horizon, 1)), dim=-1)
        if self.band_input_weight is None:
            features = self.encoder(x)
        else:
            band_effect = torch.matmul(band_context.repeat_interleave(calendar.shape[-2], dim=1),
                                    self.band_input_weight)
            if historical_effect is not None and not self.separate_calendar:
                band_effect = band_effect + historical_effect
            features = self.encoder[1:](self.encoder[0](x) + band_effect)
        if self.separate_calendar:
            features = features + historical_effect
        if self.history_encoder is not None:
            normalized = ((history - self.center) / self.scale).float()
            context = self.history_encoder(normalized)
            features = features + context.repeat_interleave(calendar.shape[-2], dim=1)
        if self.position_weight is not None and not position_at_input:
            horizon = calendar.shape[-2]
            origins = dates.shape[0] // horizon
            if self.future_position == "embedding":
                position = self.position_weight[:, step_offset:step_offset+horizon].repeat(1, origins, 1)
            else:
                steps = torch.arange(1, horizon + 1, device=features.device, dtype=features.dtype) / 20.
                position = steps.repeat(origins).view(1, -1, 1) * self.position_weight
            if hasattr(self, "position_projection"):
                position = self.position_projection(position) - self.position_projection.bias
            if len(self.decoder):
                decoded = self.decoder[1:](self.decoder[0](features) + position)
            else:
                decoded = torch.cat((features, position.expand(features.shape[0],-1,-1)), dim=-1)
        else:
            decoded = self.decoder(features)
        if getattr(self, "future_to_heads", False):
            decoded = torch.cat((decoded, dates.unsqueeze(0).expand(decoded.shape[0],-1,-1)), dim=-1)
        forecast = torch.cat([head(decoded, head_ids) if head_ids is not None else head(decoded)
                              for head in self.heads], dim=-1)
        if self.anchored_point:
            anchor = ((history[..., -1:] - self.center) / self.scale).float()
            anchor = anchor.repeat_interleave(calendar.shape[-2], dim=1)
            forecast = torch.cat((forecast[..., :1], forecast[..., 1:2] + anchor,
                                  forecast[..., 2:]), dim=-1)
        if self.origin_normalization or self.normalization in ("train", "train_center_local_scale", "local_center_train_scale"):
            return forecast
        # Return to the fixed Train scale before comparing losses across origins.
        if self.normalization == "asinh":
            forecast = forecast.double().sinh()
        horizon = calendar.shape[-2]
        return ((center - self.center) / self.scale).repeat_interleave(horizon, dim=1) + (
            scale / self.scale).repeat_interleave(horizon, dim=1) * forecast

    @staticmethod
    def origin_stats(history, fit_scale):
        point = history[..., 1]
        center = point.mean(dim=-1, keepdim=True)
        scale = (point - center).square().mean(dim=-1, keepdim=True).sqrt()
        scale = torch.maximum(scale, .05 * fit_scale)
        return center.unsqueeze(-1), scale.unsqueeze(-1)

    def encode_origin(self, values, center, scale):
        normalized = (values - center) / scale
        return (normalized.asinh() if self.normalization == "origin_asinh" else normalized).float()

    def predict(self, calendar, history=None, history_calendar=None):
        prediction = self(calendar, history, history_calendar)
        if self.origin_normalization:
            center, scale = self.origin_stats(history, self.scale)
            shape = (*history.shape[:2], calendar.shape[-2], 3)
            origin_values = prediction.reshape(shape).double()
            if self.normalization == "origin_asinh":
                origin_values = origin_values.sinh()
            return (center + scale * origin_values).reshape(prediction.shape)
        return self.center + self.scale * prediction

    def fit_dates(self, calendar, truth, *, steps, lr, weight_decay, movement_weight=0., loss_variant="control",
                  loss_weights=None, return_optimizer=False, plateau=False, evaluate_epoch=None, series_chunk=None, full_epochs=False,
                  symmetric_local=False, local_origins=4, local_seed=420,
                  local_trajectory_scale=None, local_plateau_patience=None):
        self.train()
        point = truth[..., 1:2]
        center = point.mean(dim=1, keepdim=True)
        scale = (point - center).square().mean(dim=1, keepdim=True).sqrt()
        self.center.copy_(center)
        self.scale.copy_(torch.where(scale > 0, scale, center.abs().clamp_min(1.)))
        labels = ((truth - self.center) / self.scale).float()
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=.5, patience=4, min_lr=lr/32
        ) if plateau else None
        weights = loss_weights if loss_weights is not None else (
            (1., 1.) if loss_variant == "unit_weights" else (.25, .125))
        mae_weight, lower_weight = weights[:2]
        upper_weight = weights[-1]
        if self.history_window:
            horizon = torch.arange(20, device=calendar.device)
            past = torch.arange(-self.history_window, 0, device=calendar.device)
            origins = torch.arange(self.history_window, len(calendar) - len(horizon) + 1, device=calendar.device)
        if symmetric_local:
            if not self.origin_normalization or not self.history_window or full_epochs:
                raise ValueError("Symmetric local loss needs sampled LocalAsinh triplet windows")
            generator = torch.Generator(device=calendar.device).manual_seed(local_seed)
        if local_plateau_patience is not None:
            rates = torch.ones(len(truth),device=truth.device)
            best = torch.full_like(rates,float("inf"))
            bad = torch.zeros(len(truth),device=truth.device,dtype=torch.long)
            loss_window = torch.zeros_like(rates)
            params = tuple(self.parameters())
            has_reduced = False
        for step in range(steps):
            if symmetric_local:
                sampled = origins[torch.randint(len(origins),(local_origins,),device=calendar.device,generator=generator)]
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = labels.new_zeros(())
            size = series_chunk or len(truth)
            for begin in range(0, len(truth), size):
                sl = slice(begin, begin+size)
                if size >= len(truth):
                    forward = self
                else:
                    from torch.func import functional_call
                    state = {name: value[sl] for name, value in self.named_parameters()}
                    state.update({name: value[sl] for name, value in self.named_buffers()})
                    def forward(*args):
                        return functional_call(self, state, args)
                if not self.history_window:
                    forecast = forward(calendar)
                    target = labels[sl]
                else:
                    # Final fits use every valid origin in each epoch. The pilot samples eight.
                    if symmetric_local:
                        batch = sampled
                    else:
                        batch = (origins if full_epochs else
                                 origins[(step * 8 + torch.arange(8, device=calendar.device)) % len(origins)])
                    future_dates = batch[:, None] + horizon
                    history_dates = batch[:, None] + past
                    history = (truth[sl, history_dates, :] if self.autoregressive in ("triplet", "triplet_calendar")
                               else truth[sl, history_dates, 1])
                    uses_past_calendar = self.historical_position == "x1" or self.autoregressive == "triplet_calendar"
                    history_calendar = calendar[history_dates] if uses_past_calendar else None
                    forecast = forward(calendar[future_dates], history, history_calendar)
                    if self.origin_normalization:
                        center, scale = self.origin_stats(history, self.scale[sl])
                        target = self.encode_origin(truth[sl, future_dates], center, scale).flatten(1, 2)
                    else:
                        target = labels[sl, future_dates].flatten(1, 2)
                error = forecast - target
                if symmetric_local:
                    shape = (len(history),len(batch),len(horizon),3)
                    z_pred, z_target = forecast.reshape(shape), target.reshape(shape)
                    level = (error.reshape(shape).square().mean(dim=2)+1e-12).sqrt().sum(dim=2)
                    local_scale = self.scale if local_trajectory_scale is None else local_trajectory_scale
                    change = ((z_pred.double().sinh()-z_target.double().sinh()) *
                              (scale / local_scale[sl].unsqueeze(1))).diff(dim=2)
                    motion = (change.square().mean(dim=2)+1e-12).sqrt().sum(dim=2)
                    crossing = (z_pred[...,0]-z_pred[...,2]).relu().mean(dim=2)
                    account_loss = (level + motion + crossing).mean(dim=1)
                    if local_plateau_patience is not None:
                        loss_window[sl] += account_loss.detach().float()
                    loss = account_loss.sum()
                    loss.backward()
                    epoch_loss += loss.detach()
                    continue
                distance = (error.square().mean(dim=1) + 1e-12).sqrt() + mae_weight * error.abs().mean(dim=1)
                lower, point, upper = distance.unbind(dim=1)
                if loss_variant == "huber":
                    point = nn.functional.huber_loss(forecast[...,1], target[...,1], reduction="none").mean(dim=1)
                crossing = (forecast[..., 0] - forecast[..., 2]).relu().mean(dim=1)
                band_loss = (lower_weight * (lower + upper) if lower_weight == upper_weight
                             else lower_weight * lower + upper_weight * upper)
                per_series = point + band_loss + crossing
                if movement_weight or loss_variant == "multistep":
                    point_error = error[..., 1].reshape(error.shape[0], len(batch), len(horizon))
                    # The first predicted and observed moves start at the same real close.
                    delta_error = torch.cat((point_error[..., :1], point_error.diff(dim=-1)), dim=-1)
                    def movement_distance(errors):
                        return ((errors.square().mean(dim=(1, 2)) + 1e-12).sqrt()
                                + .25 * errors.abs().mean(dim=(1, 2)))
                    if loss_variant == "multistep":
                        # h=5 starts at the observed origin. Never difference across origins.
                        delta_five = torch.cat((point_error[..., 4:5],
                                                point_error[..., 5:] - point_error[..., :-5]), dim=-1)
                        per_series = per_series + .125 * (movement_distance(delta_error)
                                                          + movement_distance(delta_five))
                    else:
                        per_series = per_series + movement_weight * movement_distance(delta_error)
                if loss_variant == "width":
                    width_error = error[..., 2] - error[..., 0]
                    per_series = per_series + .125 * (
                        (width_error.square().mean(dim=1) + 1e-12).sqrt()
                        + .25 * width_error.abs().mean(dim=1))
                loss = per_series.sum()
                loss.backward()
                epoch_loss += loss.detach()
            if symmetric_local:
                grads = [parameter.grad for parameter in self.parameters() if parameter.grad is not None]
                squared_norm = sum(grad.reshape(len(truth),-1).square().sum(dim=1) for grad in grads)
                if not squared_norm.isfinite().all():
                    raise FloatingPointError("Nonfinite per-account gradient")
                factor = squared_norm.sqrt().clamp_min(1.).reciprocal()
                for grad in grads:
                    grad.mul_(factor.reshape(len(truth), *([1]*(grad.ndim-1))))
            if local_plateau_patience is not None and has_reduced:
                # AdamW with zero decay uses LR only for the parameter update.
                # Scale that update per account while keeping its moments independent.
                with torch.no_grad():
                    before = tuple(parameter.detach().clone() for parameter in params)
                    optimizer.step()
                    for parameter, old in zip(params,before):
                        weight = (1-rates).reshape(len(truth),*([1]*(parameter.ndim-1)))
                        parameter.lerp_(old,weight)
            else:
                optimizer.step()
            if local_plateau_patience is not None and (step+1)%5==0:
                improved = loss_window < best * (1-1e-4)
                best = torch.where(improved,loss_window,best)
                bad = torch.where(improved,0,bad+1)
                reduce = bad > local_plateau_patience
                updated = rates * .5
                rates = torch.where(reduce & ((rates-updated)*lr>1e-8),updated,rates)
                bad = torch.where(reduce,0,bad)
                has_reduced = has_reduced or bool(reduce.any())
                loss_window.zero_()
            score = evaluate_epoch(step+1, self) if evaluate_epoch is not None else epoch_loss
            if scheduler is not None:
                scheduler.step(score)

        if return_optimizer:
            return optimizer


class ShardedCalendar03(nn.Module):
    """Fit independent per-account models in groups sized for one accelerator."""

    def __init__(self, series, features, width, *args, **kwargs):
        super().__init__()
        architecture = kwargs["architecture"]
        complexity = (architecture["encoder_depth"] + architecture["decoder_depth"]
                      + 3 * (architecture["head_depth"] - 1))
        size = min(128, max(8, 64 * 256 * 7 // (width * max(7, complexity))))
        self.models = nn.ModuleList(
            CalendarOnly03(min(size, series - start), features, width, *args, **kwargs)
            for start in range(0, series, size)
        )
        self.anchored_point = self.models[0].anchored_point

    def fit_dates(self, calendar, truth, **kwargs):
        start = 0
        for model in self.models:
            end = start + len(model.center)
            model.to(calendar.device)
            block_args = dict(kwargs)
            if block_args.get("local_trajectory_scale") is not None:
                block_args["local_trajectory_scale"] = block_args["local_trajectory_scale"][start:end]
            model.fit_dates(calendar, truth[start:end], **block_args)
            model.cpu()
            start = end
            print(f"Full training block: {end}/{len(truth)} accounts", flush=True)

    @torch.inference_mode(False)
    @torch.no_grad()
    def predict(self, calendar, history, history_calendar=None):
        forecasts = []
        start = 0
        for model in self.models:
            end = start + len(model.center)
            model.to(calendar.device)
            forecasts.append(model.predict(calendar, history[start:end], history_calendar).cpu())
            model.cpu()
            start = end
        return torch.cat(forecasts)
