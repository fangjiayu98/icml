"""Forecast a distribution of curves with a Fisher–Rao clock for uncertainty."""
import argparse
import gzip
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SPEC = {
    "exchange": ("exchange_rate_nips", 30, 8),
    "solar": ("solar_nips", 24, 137),
    "electricity": ("electricity_nips", 24, 370),
    "traffic": ("traffic_nips", 24, 963),
    "wiki": ("wiki-rolling_nips", 30, 9535),
}


def load_data(dataset, context=None, return_origins=False):
    identifier, horizon, channels = SPEC[dataset]
    if dataset == "exchange":
        root = ROOT / "recent/gluonts" / identifier
        rows = [[json.loads(row) for row in gzip.open(next((root / split).glob("*.json.gz")), "rt")]
                for split in ("train", "test")]
    else:
        root = ROOT / "recent/path_geometry_data"
        for path in (root / f"{identifier}.tgz", root / f"{identifier}.api.tgz"):
            try:
                with tarfile.open(path, "r:gz") as bundle:
                    rows = []
                    for split in ("train", "test"):
                        entries = [m for m in bundle.getmembers() if m.isfile() and split in Path(m.name).parts
                                   and not Path(m.name).name.startswith(".")]
                        rows.append([json.loads(line) for m in entries
                                     for line in bundle.extractfile(m) if line.strip()])
                break
            except (OSError, tarfile.TarError, EOFError):
                continue
        else:
            raise FileNotFoundError(f"No readable official archive for {identifier}")
    train_rows, test_rows = rows
    assert len(train_rows) == channels and len(test_rows) % channels == 0
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.multivariate_grouper import MultivariateGrouper

    freq = {"wiki": "D", "exchange": "B"}.get(dataset, "h")
    train_set = ListDataset(train_rows, freq=freq)
    test_set = ListDataset(test_rows, freq=freq)
    windows = len(test_rows) // len(train_rows)
    cap = min(channels, 2000)
    training = next(iter(MultivariateGrouper(max_target_dim=cap)(train_set)))
    train = training["target"]
    grouped = MultivariateGrouper(max_target_dim=cap, num_test_dates=windows)(test_set)
    origins = [row["start"] + row["target"].shape[1] - horizon for row in grouped]
    assert len(origins) == windows
    assert all((b - a).n == horizon for a, b in zip(origins, origins[1:]))
    if not (origins[0] >= training["start"] + train.shape[1]):
        raise ValueError(f"First official test origin overlaps training: {origins[0]} versus {training['start'] + train.shape[1]}")
    print(dataset, "official forecast origins", [str(origin) for origin in origins], flush=True)
    blocks = np.stack([row["target"][:, -(horizon+(context or horizon)):] for row in grouped])
    if not np.isfinite(train).all() or not np.isfinite(blocks).all():
        raise ValueError("Non-finite values after official GluonTS grouping")
    if return_origins:
        return train, blocks, horizon, training["start"], origins
    return train, blocks, horizon


class Curve(nn.Module):
    def __init__(self, horizon, warped):
        super().__init__()
        self.warped = warped
        self.encoder = nn.Sequential(nn.Linear(horizon + 3, 80), nn.SiLU(), nn.Linear(80, 80), nn.SiLU())
        self.head = nn.Linear(80, 2*horizon + 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.horizon = horizon
        self.register_buffer("t", torch.arange(1, horizon + 1)/horizon)
        self.register_buffer("modes", torch.arange(1, 8))
        self.register_buffer("uniform", torch.full((horizon,), horizon**-.5))

    def forward(self, history, noise):
        anchor = history[:, -1:]
        recent = history.diff(dim=1)
        scale = (.2 + recent.square().mean(dim=1, keepdim=True)).sqrt()
        relative = (history - anchor)/scale
        enc = self.encoder(torch.cat((relative, anchor, scale.log(), recent.mean(1, keepdim=True)/scale), dim=1).clamp(-16, 16))
        center_delta, logits, params = self.head(enc).split((self.horizon, self.horizon, 2), dim=-1)
        spread, seasonal = params[:, :1], params[:, 1:]
        center = anchor + scale*center_delta + .5*seasonal.tanh()*(history-anchor)
        scale = scale*torch.exp(spread.clamp(-3, 3))
        if self.warped:
            learned = (.65*logits.tanh()).softmax(dim=-1).sqrt()
            theta = (learned * self.uniform).sum(dim=-1, keepdim=True).clamp(max=1-1e-6).acos()
            alpha = (.7 + .25*noise[..., 0].tanh()).unsqueeze(-1)
            theta = theta[:, None]
            uniform_weight = (1-alpha) * torch.sinc((1-alpha)*theta/math.pi) / torch.sinc(theta/math.pi)
            learned_weight = alpha * torch.sinc(alpha*theta/math.pi) / torch.sinc(theta/math.pi)
            q = uniform_weight*self.uniform + learned_weight*learned[:, None]
            density = q.square()
            clock = density.cumsum(-1) / density.sum(-1, keepdim=True)
        else:
            clock = self.t[None, None]
        bridge = 2**.5*torch.sin(math.pi*clock[..., None]*self.modes) / (math.pi*self.modes)
        path = noise[..., :1]*clock + (noise[..., 1:][:, :, None, :] * bridge).sum(dim=-1)
        return center[:, None] + path*scale[:, None]*(self.horizon**.5*.4)


def crps(samples, target):
    n = samples.shape[1]
    weights = (2*torch.arange(n, device=samples.device)+1-n)/n**2
    return (samples-target[:, None]).abs().mean() - (samples.sort(dim=1).values * weights[None, :, None]).sum(dim=1).mean()


def objective(samples, target):
    paired = samples[:, ::2] - samples[:, 1::2]
    energy = ((samples-target[:,None]).square().mean(-1)+1e-8).sqrt().mean()
    energy = energy - .5*(paired.square().mean(-1)+1e-8).sqrt().mean()
    return crps(samples, target) + .1*energy


def sample_noise(n, size, seed, device):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(n, size, 8, generator=rng).to(device)


def evaluate(model, histories, truth, center, scale):
    device = histories.device
    windows, channels, horizon = histories.shape
    estimates = []
    for window in range(windows):
        innovations = sample_noise(channels, 100, 910+window, device)
        shared = sample_noise(1, 100, 811+window, device)
        innovations = math.sqrt(.8)*innovations+math.sqrt(.2)*shared
        trajectories = torch.cat([model(histories[window, split], innovations[split])
                                  for split in torch.arange(channels, device=device).split(128)])
        estimates.append((trajectories*scale[:,None,None] + center[:,None,None]).clamp_min(0).cpu().numpy())
    p = np.stack(estimates).astype(np.float64)
    y = truth.astype(np.float64)
    stdev = y.std((0,2))
    stdev = np.where(stdev < 1e-8, 1., stdev)
    errors = (p-y[:,:,None])/stdev[None,:,None,None]
    sorted_paths = np.sort(p, axis=2)
    n = p.shape[2]
    coeff = (2*np.arange(n)+1-n)/n**2
    crps_grid = np.abs(errors).mean(2) - ((sorted_paths-y[:,:,None])/stdev[None,:,None,None]*coeff[None,None,:,None]).sum(2)
    quantiles = np.arange(1,20)/20
    agg_y = y.sum(1)
    agg_p = np.sort(p.sum(1),axis=1)[:, np.round(quantiles*(n-1)).astype(int)]
    diff = agg_y[:,None]-agg_p
    score_sum = 2*np.maximum(quantiles[None,:,None]*diff,(quantiles[None,:,None]-1)*diff).sum((0,2)).mean()/np.abs(agg_y).sum()
    return {"weighted_crps": float(crps_grid.mean()), "crps_sum": float(score_sum),
            "distortion": float(np.sqrt(np.square(errors).mean(axis=(1,3))).min(1).mean())}


def run(dataset):
    raw, blocks, horizon = load_data(dataset)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    cutoff = raw.shape[1] - 10*horizon
    assert cutoff >= 2*horizon
    center = torch.as_tensor(raw[:, :cutoff].mean(1), device=device)
    scale = torch.as_tensor(raw[:, :cutoff].std(1), device=device).clamp_min(1e-4)
    data = (torch.as_tensor(raw,device=device)-center[:,None])/scale[:,None]
    test_in = (torch.as_tensor(blocks[:,:,:horizon],device=device)-center[None,:,None])/scale[None,:,None]
    valid_generator = torch.Generator().manual_seed(17)
    vi = torch.randint(len(data),(768,),generator=valid_generator).to(device)
    vt = torch.randint(cutoff-horizon,raw.shape[1]-2*horizon+1,(768,),generator=valid_generator).to(device)
    steps = torch.arange(2*horizon,device=device)
    valid = data[vi[:,None],vt[:,None]+steps]
    noise = sample_noise(len(valid), 24, 717, device)
    output = ROOT / "results/path_geometry" / f"{dataset}.verified.json"
    report = {"training": list(raw.shape), "windows": len(blocks), "horizon": horizon, "runs": []}
    print(dataset, raw.shape, blocks.shape, flush=True)
    for seed in (3141, 3142, 3143):
        for warped in (False, True):
            torch.manual_seed(seed)
            model = Curve(horizon,warped).to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=.002)
            best, stale = float("inf"), 0
            for epoch in range(36):
                model.train()
                for _ in range(28):
                    ch = torch.randint(len(data),(160,),device=device)
                    ix = torch.randint(cutoff-2*horizon+1,(160,),device=device)
                    pair = data[ch[:,None],ix[:,None]+steps]
                    samples = model(pair[:,:horizon],torch.randn(160,16,8,device=device))
                    opt.zero_grad(set_to_none=True)
                    objective(samples,pair[:,horizon:]).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    val = float(torch.stack([objective(model(valid[k,:horizon],noise[k]),valid[k,horizon:])
                                             for k in torch.arange(len(valid),device=device).split(128)]).mean())
                if val < best-1e-5:
                    best, stale = val, 0
                    saved = {key: tensor.detach().clone() for key,tensor in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= 7:
                    break
            model.load_state_dict(saved)
            torch.save({key: value.cpu() for key, value in saved.items()}, output.with_name(f"{dataset}_{seed}_{int(warped)}.pt"))
            with torch.no_grad():
                metrics = evaluate(model,test_in,blocks[:,:,horizon:],center,scale)
            result = {"seed": seed, "warped": warped, "epoch_count": epoch+1, "validation": best, **metrics}
            report["runs"].append(result)
            output.write_text(json.dumps(report,indent=2)+"\n")
            print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=SPEC)
    run(parser.parse_args().dataset)
