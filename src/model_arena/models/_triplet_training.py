"""Chronological one-origin minibatches for the 1,000-account Triplete study."""
import math

import torch
from torch.func import functional_call


def movement(values, previous, signal):
    if signal == "saldo":
        return torch.cat((values[:, :1]-previous,values.diff(dim=1)),dim=1)
    return values


def losses(forecast, target, history, local_center, local_scale, train_scale, threshold, signal, enhanced):
    error = forecast - target
    level = (error.square().mean(dim=1)+1e-12).sqrt()
    crossing = (forecast[...,0]-forecast[...,2]).relu().mean()
    prediction = (local_center+local_scale*forecast.double().sinh()) / train_scale
    observed = (local_center+local_scale*target.double().sinh()) / train_scale
    e = prediction-observed
    if not enhanced:
        trajectory = (e.diff(dim=1).square().mean(dim=1)+1e-12).sqrt()
        return (level+trajectory).sum(dim=1).mean()+crossing
    previous = history[:, -1:] / train_scale
    p, y = movement(prediction,previous,signal), movement(observed,previous,signal)
    daily = ((p-y).square().mean(dim=1)+1e-12).sqrt()
    if signal == "variacion":
        h = torch.arange(1,e.shape[1]+1,device=e.device,dtype=e.dtype)
        cumulative = (e.cumsum(dim=1).square().div(h[None,:,None]).mean(dim=1)+1e-12).sqrt()
        trajectory = (daily+cumulative)/2
    else:
        trajectory = daily
    magnitude = (p.abs()-y.abs()).abs().mean(dim=1)
    direction = torch.where(y.abs()>threshold,(threshold-y.sign()*p).relu(),
                            (p.abs()-threshold).relu()).mean(dim=1)
    return (level+.5*trajectory+.25*magnitude+.25*direction).sum(dim=1).mean()+crossing


class BatchLoss(torch.nn.Module):
    def __init__(self, network, head_keys, signal, enhanced):
        super().__init__()
        self.network = network
        self.head_keys = head_keys
        self.signal = signal
        self.enhanced = enhanced

    def forward(self, dates, encoded, target, history, center, local_scale, scale, threshold, *head_weights):
        head_ids = torch.arange(len(encoded),device=encoded.device)
        selected = dict(zip(self.head_keys,head_weights))
        prediction = functional_call(self.network,selected,(dates.expand(len(encoded),-1,-1),encoded[None]),
                                     {"head_ids":head_ids}).reshape_as(target)
        return losses(prediction,target,history,center,local_scale,scale,threshold,self.signal,self.enhanced)


class LocalAdam:
    """AdamW with zero decay, updating only the heads in the current minibatch."""

    def __init__(self, parameters, accounts, device):
        self.params = parameters
        self.first = {key: torch.zeros_like(p) for key,p in parameters.items()}
        self.second = {key: torch.zeros_like(p) for key,p in parameters.items()}
        self.count = torch.zeros(accounts,device=device)

    def batch(self, ids):
        return {key:p[ids].detach().requires_grad_() for key,p in self.params.items()}

    @torch.no_grad()
    def step(self, ids, batch, lr):
        count = self.count[ids]+1
        self.count.index_copy_(0,ids,count)
        for key,current in batch.items():
            gradient = current.grad
            m = self.first[key][ids].lerp_(gradient,.1)
            v = self.second[key][ids].mul_(.999).addcmul_(gradient,gradient,value=.001)
            shape = (len(ids),*([1]*(current.ndim-1)))
            c1 = (1-.9**count).reshape(shape)
            c2 = (1-.999**count).reshape(shape)
            update = (m/c1)/(v.sqrt()/c2.sqrt()+1e-8)
            self.params[key].index_copy_(0,ids,current-lr*update)
            self.first[key].index_copy_(0,ids,m)
            self.second[key].index_copy_(0,ids,v)

    def state_dict(self):
        return dict(first=self.first,second=self.second,count=self.count)

    def load_state_dict(self, state):
        for group in ("first","second"):
            target = getattr(self,group)
            for key,value in state[group].items():
                target[key].copy_(value)
        self.count.copy_(state["count"])


def fit_sliding(model, calendar, truth, scale, *, signal, enhanced, epochs, lr, clip, patience,
                checkpoint, account_ids, batch_size=32, on_epoch=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.train()
    accounts = len(truth)
    point = truth[...,1:2]
    center = point.mean(dim=1,keepdim=True)
    span = point.std(dim=1,keepdim=True,correction=0)
    model.center.copy_(center)
    model.scale.copy_(torch.where(span>0,span,center.abs().clamp_min(1.)))
    pm = dict(model.network.named_parameters())
    heads = {key:value for key,value in pm.items() if key.startswith("heads.")}
    shared = [value for key,value in pm.items() if key not in heads]
    local = LocalAdam(heads,accounts,truth.device)
    cuda = truth.is_cuda
    optimizer = torch.optim.AdamW(shared,lr=lr,weight_decay=0.,fused=cuda)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=patience)
    graph_by_size = {}
    n_origins = len(calendar)-39
    batches = math.ceil(accounts/batch_size)
    total = 0
    completed = 0
    if checkpoint.is_file():
        saved = torch.load(checkpoint,map_location=truth.device,weights_only=True)
        if (saved["signal"],saved["enhanced"],saved["account_ids"],saved["n_origins"],
                saved.get("batch_size",32)) != (signal,enhanced,account_ids,n_origins,batch_size):
            raise ValueError("Resume checkpoint does not match this study")
        completed = saved["epoch"]
        total = saved["updates"]
        model.load_state_dict(saved["model"],strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        local.load_state_dict(saved["local"])
        if cuda:
            torch.cuda.set_rng_state(saved["rng"].cpu(),device=truth.device)
        else:
            torch.set_rng_state(saved["rng"].cpu())
        print(f"Resumed {signal} enhanced={enhanced} at epoch {completed}",flush=True)
    historical = truth.diff(dim=1) if signal=="saldo" else truth
    threshold = historical.abs().median(dim=1,keepdim=True).values / scale
    indices = torch.arange(20,device=truth.device)
    for epoch in range(completed,epochs):
        batch_generator = torch.Generator(device=truth.device).manual_seed(model.seed+epoch)
        groups = torch.randperm(accounts,device=truth.device,generator=batch_generator).split(batch_size)
        loss_total = torch.zeros((),device=truth.device,dtype=torch.float64)
        finite = torch.ones((),device=truth.device,dtype=torch.bool)
        for origin in range(20,len(calendar)-19):
            future = origin + indices
            past = future-20
            dates = calendar[future]
            for ids in groups:
                history = truth[ids[:,None],past]
                center, local_scale = model.network.origin_stats(history,model.scale[ids,0])
                encoded = ((history-center)/local_scale).asinh().float()
                target = ((truth[ids[:,None],future]-center)/local_scale).asinh().float()
                selected = local.batch(ids)
                optimizer.zero_grad(set_to_none=True)
                args = (dates,encoded,target,history,center,local_scale,scale[ids],threshold[ids],*selected.values())
                size = len(ids)
                if size not in graph_by_size:
                    evaluator = BatchLoss(model.network,tuple(heads),signal,enhanced)
                    graph_by_size[size] = evaluator
                if cuda and type(graph_by_size[size]) is BatchLoss:
                    evaluator = graph_by_size[size]
                    try:
                        # Capturing preserves exact per-minibatch BPTT while avoiding Python dispatch
                        # for the 20 unrolled forwards and their backwards on every update.
                        with torch.random.fork_rng(devices=[truth.device]):
                            graph_by_size[size] = torch.cuda.make_graphed_callables(
                                evaluator,args,num_warmup_iters=3,allow_unused_input=True)
                        print(f"CUDA graph ready for batch {size}",flush=True)
                    except RuntimeError as exc:
                        print(f"CUDA graph unavailable for batch {size}: {exc}",flush=True)
                        graph_by_size[size] = evaluator.forward
                loss = graph_by_size[size](*args)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([*shared,*selected.values()],clip)
                finite.logical_and_(norm.isfinite())
                optimizer.step()
                local.step(ids,selected,optimizer.param_groups[0]["lr"])
                loss_total += loss.detach()
                total += 1
            if (origin-19)%15==0:
                print(f"{signal} enhanced={enhanced} epoch {epoch+1}/{epochs} "
                      f"origin {origin-19}/{n_origins} updates {total}",flush=True)
                if not bool(finite):
                    raise FloatingPointError("Nonfinite gradient in sliding-window training")
        if not bool(finite):
            raise FloatingPointError("Nonfinite gradient in sliding-window training")
        mean = float(loss_total / (n_origins*batches))
        scheduler.step(mean)
        temp = checkpoint.with_suffix(".tmp")
        torch.save(dict(epoch=epoch+1,updates=total,signal=signal,enhanced=enhanced,account_ids=account_ids,
                        n_origins=n_origins,batch_size=batch_size,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),local=local.state_dict(),
                        rng=torch.cuda.get_rng_state(device=truth.device) if cuda else torch.get_rng_state()),temp)
        temp.replace(checkpoint)
        print(f"{signal} enhanced={enhanced} epoch {epoch+1}/{epochs} saved; "
              f"loss {mean:.5f}; {total} updates",flush=True)
        if on_epoch is not None:
            on_epoch(epoch+1, mean)
