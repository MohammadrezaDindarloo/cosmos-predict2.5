"""Do we lose the hallucination signal if we compress each token from 2048 to k numbers?

Compression = one fixed random projection (2048 -> k), the same matrix for every video and block.
Data: the 4 balls-collide seeds, which have full-size activations at blocks 0,7,14,21,27.
  seed0: yellow ball splits in two   (slot t=6)      seed1, seed2: clean
  seed3: blue ball turns yellow      (slot t=8)

Two checks for every (step, block) and k in [2048 (full), 512, 256]:
  1. distance: per-token relative distance seed0 vs seed1, compressed vs full (correlation, typical error).
  2. probe:    a linear probe trained on one hallucinated video and tested on the other (AUROC).
               Features as in the paper: direction h/|h| and motion h_b - h_prev (previous recorded block).

Run:  python -m research.experiments.phyground.compression_check
"""

from pathlib import Path

import torch

from research.probe.token_grid import pixel_box_to_tokens

RUNS = Path("outputs/research/phyground/0032_perspective-center_trimmed-balls-collide")
BLOCKS, STEPS, KS = [0, 7, 14, 21, 27], [17, 35], [2048, 512, 256]
SLOTS = [6, 8]  # the two time slots where a hallucination happens
# seed -> (slot, pixel box) of its hallucination; clean seeds have none
HALLUCINATION = {0: (6, (590, 240, 780, 330)), 3: (8, (0, 240, 130, 340))}
FOLDS = [([0, 1], [3, 2]), ([3, 2], [0, 1])]  # (train seeds, test seeds): hallucinated + clean each
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(seed):
    return torch.load(RUNS / f"seed{seed}/activations.pt", mmap=True)["activations"]


def labels(seed):
    """(len(SLOTS), H, W) bool: True on the tokens of this seed's hallucination."""
    y = torch.zeros(len(SLOTS), 44, 80, dtype=torch.bool)
    if seed in HALLUCINATION:
        slot, box = HALLUCINATION[seed]
        h, w = pixel_box_to_tokens(*box)
        y[SLOTS.index(slot), h, w] = True
    return y.flatten()


def auroc(score, y):
    """Probability that a random hallucinated token scores above a random clean one."""
    rank = score.argsort().argsort().double() + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return ((rank[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def train_probe(x, y, steps=300, weight_decay=1e-2):
    """Logistic regression, classes weighted equally."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    pos_weight = (~y).sum() / y.sum()
    opt = torch.optim.Adam([w, b], lr=1e-2, weight_decay=weight_decay)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y.float(), pos_weight=pos_weight)
        opt.zero_grad(), loss.backward(), opt.step()
    return lambda z: ((z - mean) / std) @ w.detach()


def features(acts, step, block, proj):
    """Direction and motion features for the tokens of SLOTS, shape (tokens, k) each."""
    def h(b):
        return (acts[(step, b)][SLOTS].to(DEVICE).float().flatten(0, 2)) @ proj
    now = h(block)
    direction = now / now.norm(dim=1, keepdim=True)
    motion = now - h(BLOCKS[BLOCKS.index(block) - 1]) if block != BLOCKS[0] else None
    return {"direction": direction, "motion": motion}


def distance_check(a0, a1, step, block, proj):
    """Correlation and median error of per-token relative distance, compressed vs full."""
    full, comp = [], []
    for t in range(1, 24):  # slot 0 is the shared input image
        x0, x1 = (a[(step, block)][t].to(DEVICE).float().flatten(0, 1) for a in (a0, a1))
        full.append((x0 - x1).norm(dim=1) / x0.norm(dim=1))
        p0, p1 = x0 @ proj, x1 @ proj
        comp.append((p0 - p1).norm(dim=1) / p0.norm(dim=1))
    full, comp = torch.cat(full), torch.cat(comp)
    corr = torch.corrcoef(torch.stack([full, comp]))[0, 1].item()
    return corr, (comp / full - 1).abs().median().item()


def main():
    acts = {s: load(s) for s in range(4)}
    y = {s: labels(s).to(DEVICE) for s in range(4)}
    gen = torch.Generator().manual_seed(0)
    projs = {k: (torch.eye(2048) if k == 2048 else torch.randn(2048, k, generator=gen) / k**0.5).to(DEVICE) for k in KS}

    print(f"{'step':>4} {'block':>5} {'k':>5} | {'dist corr':>9} {'dist err':>8} | {'AUROC dir':>9} {'AUROC motion':>12}")
    for step in STEPS:
        for block in BLOCKS:
            for k in KS:
                corr, err = distance_check(acts[0], acts[1], step, block, projs[k]) if k != 2048 else (1.0, 0.0)
                feats = {s: features(acts[s], step, block, projs[k]) for s in range(4)}
                result = {}
                for name in ["direction", "motion"]:
                    if feats[0][name] is None:
                        result[name] = float("nan")
                        continue
                    scores = []
                    for train, test in FOLDS:
                        probe = train_probe(torch.cat([feats[s][name] for s in train]), torch.cat([y[s] for s in train]))
                        scores.append(auroc(probe(torch.cat([feats[s][name] for s in test])), torch.cat([y[s] for s in test])))
                    result[name] = sum(scores) / len(scores)
                print(f"{step:>4} {block:>5} {k:>5} | {corr:>9.3f} {err:>8.3f} | {result['direction']:>9.3f} {result['motion']:>12.3f}", flush=True)


if __name__ == "__main__":
    main()
