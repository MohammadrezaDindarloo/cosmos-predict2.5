"""A minimal linear probe (logistic regression) and AUROC, in plain PyTorch."""

import torch


def train_probe(x: torch.Tensor, y: torch.Tensor, steps: int = 300, weight_decay: float = 1e-2):
    """Logistic regression on features x (N, D) and bool labels y (N,), both classes weighted equally.
    x is standardised in place (no second copy of a large training set): pass a tensor not needed afterwards.
    Returns a function that scores new features (higher = more likely hallucination)."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    x.sub_(mean).div_(std)
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    pos_weight = (~y).sum() / y.sum()
    opt = torch.optim.Adam([w, b], lr=1e-2, weight_decay=weight_decay)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y.float(), pos_weight=pos_weight)
        opt.zero_grad(), loss.backward(), opt.step()
    w, b = w.detach(), b.detach()
    return lambda z: ((z - mean) / std) @ w + b


def pooled_auroc(parts: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """AUROC over the (score, y) of several videos together: one cut-off for every video."""
    return auroc(torch.cat([s for s, _ in parts]), torch.cat([y for _, y in parts]))


def auroc(score: torch.Tensor, y: torch.Tensor) -> float:
    """Probability that a random positive scores above a random negative (0.5 = chance, 1 = perfect)."""
    rank = score.argsort().argsort().double() + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return ((rank[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()
