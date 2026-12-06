"""Per-series GRU, compact TFT and causal numeric Transformer Triplets."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._triplet_calendar import AccountHead, CalendarOnly03, SeriesLinear


def norm(x):
    return F.layer_norm(x, (x.shape[-1],))


class SeriesGRU(nn.Module):
    def __init__(self, series, width):
        super().__init__()
        self.input = SeriesLinear(series, width, 3 * width)
        self.recurrent = SeriesLinear(series, width, 3 * width)

    def forward(self, x, hidden):
        ir, iz, ig = x.chunk(3, dim=-1)
        hr, hz, hg = self.recurrent(hidden).chunk(3, dim=-1)
        update = (iz + hz).sigmoid()
        candidate = (ig + (ir + hr).sigmoid() * hg).tanh()
        return candidate + update * (hidden - candidate)


class SeriesLSTM(nn.Module):
    def __init__(self, series, width):
        super().__init__()
        self.input = SeriesLinear(series, width, 4 * width)
        self.recurrent = SeriesLinear(series, width, 4 * width)

    def forward(self, x, state):
        h, c = state
        i, f, g, o = (x + self.recurrent(h)).chunk(4, dim=-1)
        cell = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * cell.tanh(), cell


class GatedResidual(nn.Module):
    def __init__(self, series, width):
        super().__init__()
        self.transform = SeriesLinear(series, width, width)
        self.gate = SeriesLinear(series, width, 2 * width)

    def forward(self, x, residual):
        return norm(residual + F.glu(self.gate(F.elu(self.transform(x)))))


class NumericAttentionBlock(nn.Module):
    def __init__(self, series, width):
        super().__init__()
        self.qkv = SeriesLinear(series, width, 3 * width)
        self.output = SeriesLinear(series, width, width)
        self.mlp = nn.Sequential(SeriesLinear(series, width, 4 * width), nn.GELU(),
                                 SeriesLinear(series, 4 * width, width))

    def projections(self, x):
        series, batch, length, width = x.shape
        def heads(z):
            return z.reshape(series * batch, length, 2, width // 2).transpose(1, 2).contiguous()

        return tuple(map(heads, self.qkv(norm(x).flatten(1, 2)).chunk(3, dim=-1)))

    def forward(self, x, cache=None):
        series, batch, length, width = x.shape
        q, k, v = self.projections(x)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        decoded = self.output(attention.transpose(1, 2).reshape(series, batch * length, width))
        result = x + decoded.reshape_as(x)
        return result + self.mlp(norm(result).flatten(1, 2)).reshape_as(x), (k, v)


class TemporalTriplet03(CalendarOnly03):
    def __init__(self, series, features, width, backbone, *, sliding=False, layer_norm=False, latent_width=None,
                 architecture=None, account_count=None):
        nn.Module.__init__(self)
        if sliding and backbone != "gpt":
            raise ValueError("Sliding context is supported for GPT")
        self.bidirectional_gru = backbone == "gru_bidirectional"
        if self.bidirectional_gru or backbone == "gru_vae":
            backbone = "gru"
        self.expanded_tft = backbone == "tft_expanded"
        self.bidirectional_tft = backbone == "tft_bidirectional"
        self.backbone = "tft" if backbone in ("tft_expanded", "tft_bidirectional", "tft_vae") else backbone
        self.recurrent_norm = layer_norm and backbone == "gru"
        settings = architecture or {}
        self.hidden_dropout = nn.Dropout(.1 if architecture else 0.)
        self.attention_heads = settings.get("attention_heads", 1)
        self.latent_width = latent_width
        self.vae_loss = None
        self.sliding = sliding
        self.history_window = 20
        self.autoregressive = "triplet"
        self.historical_position = None
        self.anchored_point = False
        self.position_weight = nn.Parameter(torch.zeros(series, 20, width))
        self.history_position = nn.Parameter(torch.zeros(series, 20, width))
        self.triplet_input = SeriesLinear(series, 3, width)
        self.calendar_input = SeriesLinear(series, features, width)
        activation = {"gelu": nn.GELU, "silu": nn.SiLU}[settings.get("activation", "gelu")]
        head_width = settings.get("head_width", width)
        self.heads = nn.ModuleList(
            nn.Sequential(SeriesLinear(series, width, head_width),
                          nn.LayerNorm(head_width, elementwise_affine=account_count is None), activation(),
                          nn.Dropout(.1), SeriesLinear(series, head_width, 1))
            if settings.get("head_depth", 1) == 2 else SeriesLinear(series, width, 1)
            for _ in range(3))
        self.account_heads = account_count is not None
        if self.account_heads:
            self.heads = nn.ModuleList(AccountHead(head, account_count) for head in self.heads)
        self.stacked_recurrent = settings.get("encoder_depth")==2 and settings.get("decoder_depth")==2 and self.account_heads
        self.register_buffer("center", torch.zeros(series, 1, 1, dtype=torch.float64))
        self.register_buffer("scale", torch.ones_like(self.center))
        if backbone == "gpt":
            self.blocks = nn.ModuleList(NumericAttentionBlock(series, width) for _ in range(2))
            return
        if backbone == "gru":
            self.encoder = SeriesGRU(series, width)
            self.decoder = SeriesGRU(series, width)
            self.extra_encoder = SeriesGRU(series, width) if settings.get("recurrent_layers")==2 else None
            if self.stacked_recurrent:
                self.extra_encoder = SeriesGRU(series, width)
                self.extra_decoder = SeriesGRU(series, width)
            if self.bidirectional_gru:
                self.reverse_encoder = SeriesGRU(series, width)
                self.merge_directions = SeriesLinear(series, 2 * width, width)
            if latent_width is not None:
                self.posterior = SeriesLinear(series, width, 2 * latent_width)
                self.latent_state = SeriesLinear(series, latent_width, width)
                self.reconstruction = SeriesLinear(series, latent_width, 20 * 3)
            return
        if self.backbone != "tft":
            raise ValueError(f"Unknown temporal backbone {backbone}")
        self.encoder = SeriesLSTM(series, width)
        self.decoder = SeriesLSTM(series, width)
        if self.stacked_recurrent:
            self.extra_encoder = SeriesLSTM(series, width)
            self.extra_decoder = SeriesLSTM(series, width)
        self.select_history = SeriesLinear(series, 3, 3)
        self.select_future = SeriesLinear(series, 2 * width, 2)
        self.temporal_gate = GatedResidual(series, width)
        self.output_gate = GatedResidual(series, width)
        self.extra_gate = GatedResidual(series, width) if settings.get("gate_blocks")==2 else None
        self.query = SeriesLinear(series, width, width)
        self.key = SeriesLinear(series, width, width)
        self.value = SeriesLinear(series, width, width)
        if self.bidirectional_tft:
            self.reverse_encoder = SeriesLSTM(series, width)
            self.merge_directions = SeriesLinear(series, 2 * width, width)
            self.merge_cells = SeriesLinear(series, 2 * width, width)
        if latent_width is not None:
            self.posterior = SeriesLinear(series, width, 2 * latent_width)
            self.latent_state = SeriesLinear(series, latent_width, 2 * width)
            self.reconstruction = SeriesLinear(series, latent_width, 20 * 3)
        if self.expanded_tft:
            self.calendar_selection = SeriesLinear(series, features, features)
            self.enrichment = GatedResidual(series, width)
            self.positionwise = GatedResidual(series, width)

    def encode_latent(self, hidden, history):
        mean, log_variance = self.posterior(hidden).chunk(2, dim=-1)
        log_variance = log_variance.clamp(-8, 6)
        latent = mean
        if self.training:
            latent = mean + (0.5 * log_variance).exp() * torch.randn_like(mean)
        reconstructed = self.reconstruction(latent).reshape_as(history)
        if self.training:
            kl = .5 * (mean.square() + log_variance.exp() - 1. - log_variance).mean()
            self.vae_loss = .1 * F.mse_loss(reconstructed, history) + .001 * kl
        return latent, reconstructed

    def input_history(self, history):
        series, batch, length, _ = history.shape
        tokens = history.flatten(1, 2)
        if self.backbone == "tft":
            tokens = tokens * self.select_history(tokens).softmax(dim=-1)
        tokens = self.triplet_input(tokens).reshape(series, batch, length, -1)
        return tokens + self.history_position[:, None, :length]

    def sliding_step(self, history, known):
        tokens = self.input_history(history)
        query = (known + self.triplet_input(history[:, :, -1])).unsqueeze(2)
        encoded, _ = self.blocks[0](torch.cat((tokens, query), dim=2))
        last_block = self.blocks[1]
        _, keys, values = last_block.projections(encoded[:, :, :-1])
        query, _ = last_block(encoded[:, :, -1:], (keys, values))
        state = norm(query.squeeze(2))
        return torch.cat([head(state) for head in self.heads], dim=-1)

    def sliding_forecast(self, history, future):
        output = []
        for known in future.unbind(dim=2):
            if torch.is_grad_enabled():
                point = checkpoint(self.sliding_step, history, known, use_reentrant=False)
            else:
                point = self.sliding_step(history, known)
            output.append(point)
            history = torch.cat((history[:, :, 1:], point.unsqueeze(2)), dim=2)
        return torch.stack(output, dim=2).flatten(1, 2)

    def forward(self, calendar, history=None, history_calendar=None, *, head_ids=None):
        if calendar.ndim == 2:
            calendar = calendar.unsqueeze(0)
        series, batch, length, _ = history.shape
        horizon = calendar.shape[-2]
        history = ((history - self.center.unsqueeze(-1)) / self.scale.unsqueeze(-1)).float()
        date_features = calendar.flatten(0, 1).unsqueeze(0).expand(series, -1, -1)
        if self.expanded_tft:
            date_features = date_features * self.calendar_selection(date_features).sigmoid()
        future = self.calendar_input(date_features)
        future = future.reshape(series, batch, horizon, -1) + self.position_weight[:, None, :horizon]
        if self.sliding:
            return self.sliding_forecast(history, future)
        tokens = self.hidden_dropout(self.input_history(history))
        previous = history[:, :, -1]
        if self.backbone == "gpt":
            caches = []
            for block in self.blocks:
                tokens, cache = block(tokens)
                caches.append(cache)
        else:
            zero = tokens.new_zeros(series, batch, tokens.shape[-1])
            state = zero if self.backbone == "gru" else (zero, zero)
            width = self.encoder.input.weight.shape[-1]
            encoded = self.encoder.input(tokens.flatten(1, 2)).reshape(series, batch, length, width)
            memory = []
            extra = zero if self.backbone=="gru" else (zero,zero)
            for index in range(length):
                state = self.encoder(encoded[:, :, index], state)
                if self.recurrent_norm:
                    state = norm(state)
                if self.backbone == "gru" and self.extra_encoder is not None:
                    extra = norm(self.extra_encoder(self.extra_encoder.input(self.hidden_dropout(state)), extra))
                if self.backbone == "tft":
                    if self.stacked_recurrent:
                        extra = self.extra_encoder(self.extra_encoder.input(self.hidden_dropout(norm(state[0]))),extra)
                    memory.append(norm(extra[0]) if self.stacked_recurrent else state[0])
            if self.backbone == "gru" and self.extra_encoder is not None and not self.stacked_recurrent:
                state = extra
            if self.backbone == "gru" and self.latent_width is not None:
                latent, _ = self.encode_latent(state, history)
                state = self.latent_state(latent)
            if self.bidirectional_gru:
                reverse_inputs = self.reverse_encoder.input(tokens.flatten(1, 2)).reshape_as(encoded)
                reverse = zero
                for item in reversed(reverse_inputs.unbind(dim=2)):
                    reverse = self.reverse_encoder(item, reverse)
                    if self.recurrent_norm:
                        reverse = norm(reverse)
                state = self.merge_directions(torch.cat((state, reverse), dim=-1))
            if self.backbone == "tft":
                if self.bidirectional_tft:
                    reverse_inputs = self.reverse_encoder.input(tokens.flatten(1, 2)).reshape_as(encoded)
                    reverse = (zero, zero)
                    reverse_memory = []
                    for item in reversed(reverse_inputs.unbind(dim=2)):
                        reverse = self.reverse_encoder(item, reverse)
                        reverse_memory.append(reverse[0])
                    memory = [self.merge_directions(torch.cat((f, r), dim=-1))
                              for f, r in zip(memory, reversed(reverse_memory))]
                    state = (self.merge_directions(torch.cat((state[0], reverse[0]), dim=-1)),
                             self.merge_cells(torch.cat((state[1], reverse[1]), dim=-1)))
                if self.latent_width is not None:
                    latent, reconstructed = self.encode_latent(state[0], history)
                    state = tuple(self.latent_state(latent).chunk(2, dim=-1))
                    tokens = self.input_history(reconstructed)
                    memory = tokens.unbind(dim=2)
                context = self.temporal_gate(torch.stack(memory, dim=2).flatten(1, 2), tokens.flatten(1, 2))
                keys = self.key(context).reshape_as(tokens)
                vals = self.value(context).reshape_as(tokens)

        output = []
        for step in range(horizon):
            known = self.hidden_dropout(future[:, :, step])
            lag = self.triplet_input(previous)
            if self.backbone == "gpt":
                decoded = (known + lag).unsqueeze(2)
                for layer, block in enumerate(self.blocks):
                    decoded, caches[layer] = block(decoded, caches[layer])
                features = norm(decoded.squeeze(2))
            elif self.backbone == "gru":
                state = self.decoder(self.decoder.input(known + lag), state)
                if self.recurrent_norm:
                    state = norm(state)
                features = state
                if self.stacked_recurrent:
                    extra = norm(self.extra_decoder(self.extra_decoder.input(self.hidden_dropout(state)),extra))
                    features = extra
            else:
                gates = self.select_future(torch.cat((known, lag), dim=-1)).softmax(dim=-1)
                query = known * gates[..., :1] + lag * gates[..., 1:]
                state = self.decoder(self.decoder.input(query), state)
                hidden = state[0]
                if self.stacked_recurrent:
                    extra = self.extra_decoder(self.extra_decoder.input(self.hidden_dropout(norm(hidden))),extra)
                    hidden = norm(extra[0])
                temporal = self.temporal_gate(hidden, query)
                if self.expanded_tft:
                    temporal = self.enrichment(temporal, query)
                keys = torch.cat((keys, self.key(temporal).unsqueeze(2)), dim=2)
                vals = torch.cat((vals, self.value(temporal).unsqueeze(2)), dim=2)
                heads = self.attention_heads
                dim = temporal.shape[-1] // heads
                q = self.query(temporal).reshape(series*batch, heads, 1, dim)
                k = keys.reshape(series*batch, -1, heads, dim).transpose(1, 2)
                v = vals.reshape(series*batch, -1, heads, dim).transpose(1, 2)
                attended = F.scaled_dot_product_attention(q, k, v).reshape_as(temporal)
                features = self.output_gate(attended, temporal)
                if self.extra_gate is not None:
                    features = self.extra_gate(features, temporal)
                if self.expanded_tft:
                    features = self.positionwise(features, temporal)
            features = self.hidden_dropout(features)
            previous = torch.cat([head(features, head_ids) if self.account_heads else head(features)
                                  for head in self.heads], dim=-1)
            output.append(previous)
        return torch.stack(output, dim=2).reshape(series, batch * horizon, 3)
