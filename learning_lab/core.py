"""Read this file first: path -> velocity network -> ODE sampler."""
import math
import torch
from torch import nn

def sample_target(n, generator, device):
    """Eight Gaussian modes on a circle. No dataset download is needed."""
    if n < 1:
        raise ValueError("n must be positive")
    labels = torch.randint(8, (n,), generator=generator, device=device)
    angles = labels * (2 * math.pi / 8)
    centers = 2 * torch.stack((angles.cos(), angles.sin()), dim=1)
    return centers + .12 * torch.randn(n, 2, generator=generator, device=device)

def linear_path(x0, x1, t):
    """EXERCISE 1: noise at t=0, data at t=1; return x_t and target velocity."""
    return (1 - t) * x0 + t * x1, x1 - x0

class VectorField(nn.Module):
    """EXERCISE 2: the model must see both position x and time t."""
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
    def forward(self, x, t):
        features = [x, t]
        for k in (1, 2):
            features += [torch.sin(2 * math.pi * k * t), torch.cos(2 * math.pi * k * t)]
        return self.net(torch.cat(features, dim=1))

@torch.no_grad()
def integrate(field, x0, nfe, method):
    """EXERCISE 3: Euler costs one call/step; Heun costs two.
    Return final samples and trajectory [time, batch, xy].
    """
    if method not in ("euler", "heun"):
        raise ValueError("method must be euler or heun")
    if not isinstance(nfe, int) or nfe <= 0 or (method == "heun" and nfe % 2):
        raise ValueError("NFE must be positive; Heun requires an even NFE")
    steps = nfe if method == "euler" else nfe // 2
    dt = 1. / steps
    x = x0.clone()
    trajectory = [x.cpu().clone()]
    for i in range(steps):
        t = x.new_full((len(x), 1), i * dt)
        v = field(x, t)
        if method == "euler":
            x = x + dt * v
        else:
            proposal = x + dt * v
            v_next = field(proposal, t + dt)
            x = x + .5 * dt * (v + v_next)
        trajectory.append(x.cpu().clone())
    return x, torch.stack(trajectory)

def sliced_wasserstein(a, b, projections=64, seed=2026):
    """Empirical sliced W2 on held-out samples; lower is better.
    This is an estimate, not FID and not the exact multidimensional W2.
    """
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("equal-sized [samples, dimensions] tensors are required")
    g = torch.Generator().manual_seed(seed)
    directions = torch.randn(a.shape[1], projections, generator=g)
    directions = directions / directions.norm(dim=0, keepdim=True)
    pa = (a @ directions).sort(dim=0).values
    pb = (b @ directions).sort(dim=0).values
    return ((pa - pb).square().mean()).sqrt().item()
