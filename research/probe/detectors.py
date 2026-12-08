"""Detectors that read a token's trajectory through the 28 DiT blocks (plain PyTorch, CPU is enough).

Following the three streams of Damirchi et al. 2026 ("Reasoning errors have a region and a direction
in the residual-stream trajectory"), adapted from an answer token of an LLM to a video token:
    direction   h_b / |h_b| at a few middle blocks                 -> logistic regression
    region      which of K codebook cells (k-means) h_b / |h_b| falls in, at the same blocks -> logistic regression
    motion      the steps h_{b+1} - h_b through all blocks         -> bidirectional LSTM

Every detector: fit(x, y) on training tokens, returns score(x) -> higher = more likely hallucinated.
x is a token trajectory (N, blocks, D); y is bool (N,).
"""

import torch
from torch import nn

from research.probe.linear_probe import train_probe


def direction(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def motion(x: torch.Tensor) -> torch.Tensor:
    return x[:, 1:] - x[:, :-1]


def fit_direction(x: torch.Tensor, y: torch.Tensor, blocks: list[int]):
    probe = train_probe(direction(x[:, blocks]).flatten(1), y)
    return lambda z: probe(direction(z[:, blocks]).flatten(1))


def kmeans(x: torch.Tensor, k: int, iters: int = 20, seed: int = 0) -> torch.Tensor:
    """Cosine k-means on unit vectors x (N, D); returns the (k, D) codebook."""
    gen = torch.Generator().manual_seed(seed)
    codebook = x[torch.randperm(len(x), generator=gen)[:k]].clone()
    for _ in range(iters):
        cell = (x @ codebook.T).argmax(1)
        for c in range(k):
            members = x[cell == c]
            if len(members):
                codebook[c] = direction(members.mean(0, keepdim=True))[0]
    return codebook


def fit_region(x: torch.Tensor, y: torch.Tensor, blocks: list[int], k: int = 128):
    """One codebook per block, learned on the training tokens; feature = one-hot cell at every block."""
    codebooks = [kmeans(direction(x[:, b]), k) for b in blocks]

    def cells(z):
        return torch.cat([nn.functional.one_hot((direction(z[:, b]) @ cb.T).argmax(1), k) for b, cb in zip(blocks, codebooks)], 1).float()

    probe = train_probe(cells(x), y)
    return lambda z: probe(cells(z))


class TrajectoryLSTM(nn.Module):
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(4 * hidden, 1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq)  # (N, L, 2 * hidden)
        return self.head(torch.cat([out.mean(1), out.amax(1)], 1)).squeeze(1)


def fit_motion(x: torch.Tensor, y: torch.Tensor, epochs: int = 6, batch: int = 512, seed: int = 0):
    """BiLSTM over the block-to-block steps of the trajectory, both classes weighted equally."""
    torch.manual_seed(seed)
    seq = motion(x)
    mean, std = seq.mean(0), seq.std(0) + 1e-6
    model = TrajectoryLSTM(seq.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_weight = (~y).sum() / y.sum()
    for _ in range(epochs):
        for i in torch.randperm(len(seq)).split(batch):
            loss = nn.functional.binary_cross_entropy_with_logits(model((seq[i] - mean) / std), y[i].float(), pos_weight=pos_weight)
            opt.zero_grad(), loss.backward(), opt.step()
    model.eval()

    @torch.no_grad()
    def score(z):
        s = motion(z)
        return torch.cat([model((s[i] - mean) / std) for i in torch.arange(len(s)).split(4096)])

    return score
