"""Relative detector: compare each token with its past, the input frame and its neighbours.

The shortcut audit showed that, on new scenes, the direction detector (each token's own activations) is no
better than three pixel-motion cues. Here each token is described relative to its context instead, at
denoising step 20, blocks 4-24 (directions h/|h|):
    past      h - h at the same place one token slot (4 frames) earlier
    input     h - h at the same place in slot 0 (the conditioning frame)
    around    h - mean of its 3x3 spatial neighbours
    match     best cosine match within +-RADIUS tokens in the previous slot and in slot 0 (has it a past?)
Held out one scene at a time, the same logistic regression on: motion (3 pixel cues), now (the current
detector), relative (the four above), relative + motion, now + relative + motion. AUROC against normal
moving objects and random background; the gain over motion is what the activations add.

    python -m research.detectors.relative      # features cached per video (CPU); probes on the GPU if there is one
Output: outputs/research/results/relative/per_scene.csv, outputs/research/cache/relative_features/<video>.pt
"""

import numpy as np
import torch
import torch.nn.functional as F

from research.data.paths import CACHE, RESULTS
from research.detectors import first_scenes as four
from research.detectors import scan
from research.detectors.shortcut import surface_features
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import auroc, pooled_auroc, train_probe

OUT = RESULTS / "relative"
FEATURES = CACHE / "relative_features"
BLOCKS = four.STREAM_BLOCKS
RADIUS = 4  # tokens: 64 px
CAP = 3000  # normal moving-object tokens per video for training (all hallucinated tokens are kept)


def directions(run_dir, projection) -> torch.Tensor:
    """(T, H, W, blocks, 256) unit activations at STEP, slot 0 = the input frame."""
    acts = torch.load(run_dir / "activations.pt", mmap=True)["activations"]
    x = [acts[(STEP, b)].float() @ projection if projection is not None else acts[(STEP, b)].float() for b in BLOCKS]
    x = torch.stack(x, 3)
    return x / x.norm(dim=-1, keepdim=True)


def best_match(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """(T, H, W, B): highest cosine between each token and the reference tokens within +-RADIUS (same B)."""
    pad = F.pad(reference.permute(0, 3, 4, 1, 2), (RADIUS,) * 4, value=0).permute(0, 3, 4, 1, 2)  # (T, H+2R, W+2R, B, D)
    H, W = x.shape[1:3]
    best = torch.full(x.shape[:4], -1.0)
    for dy in range(2 * RADIUS + 1):
        for dx in range(2 * RADIUS + 1):
            best = torch.maximum(best, (x * pad[:, dy : dy + H, dx : dx + W]).sum(-1))
    return best


def features(video, run_dir, projection) -> dict[str, torch.Tensor]:
    """Per labelled token of the video's dataset: the feature groups, (N, ...) each."""
    x = directions(run_dir, projection)
    prev = torch.cat([x[:1], x[:-1]])
    first = x[:1].expand_as(x)
    around = F.avg_pool2d(x.permute(0, 3, 4, 1, 2).flatten(0, 2), 3, stride=1, padding=1, count_include_pad=False)
    around = around.unflatten(0, (x.shape[0], x.shape[3], x.shape[4])).permute(0, 3, 4, 1, 2)
    match = torch.stack([best_match(x, prev), best_match(x, first)], -1)
    index = video.data["index"]
    take = lambda t: t[1:].flatten(0, 2)[index]  # noqa: E731  (dataset tokens skip slot 0)
    return {
        "now": take(x).half(),
        "past": take(x - prev).half(),
        "input": take(x - first).half(),
        "around": take(x - around).half(),
        "match": take(match),
        "motion": surface_features(run_dir / "video.mp4").flatten(0, 2)[index][:, :3],
    }


GROUPS = {
    "motion": ["motion"],
    "now": ["now"],
    "relative": ["past", "input", "around", "match"],
    "now + relative": ["now", "past", "input", "around", "match"],  # activations only
    "relative + motion": ["past", "input", "around", "match", "motion"],
    "all": ["now", "past", "input", "around", "match", "motion"],
}


def stack(f: dict, groups: list[str], rows=slice(None)) -> torch.Tensor:
    return torch.cat([f[g][rows].float().flatten(1) for g in groups], 1)


def training_rows(video) -> torch.Tensor:
    """All hallucinated tokens and up to CAP normal moving-object ones (fixed choice per video). Background
    tokens are not used: the question is hallucinated vs normal moving objects."""
    g = torch.Generator().manual_seed(0)
    idx = torch.nonzero(video.data["moving"] & ~video.positive).squeeze(1)
    return torch.cat([torch.nonzero(video.positive).squeeze(1), idx[torch.randperm(len(idx), generator=g)[:CAP]]])


def columns(f: dict) -> dict[str, slice]:
    """Each feature group's columns in stack(f, GROUPS["all"]) (every group is a run of neighbouring columns)."""
    width = {g: f[g][:1].flatten(1).shape[1] for g in GROUPS["all"]}
    start = {g: sum(width[h] for h in GROUPS["all"][: GROUPS["all"].index(g)]) for g in GROUPS["all"]}
    return {name: slice(start[groups[0]], start[groups[-1]] + width[groups[-1]]) for name, groups in GROUPS.items()}


def main():
    torch.set_num_threads(8)  # leave cores for the generation run
    (FEATURES).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scan.build_missing()
    videos = []
    for video, _, run_dir, projection, _ in sources():
        path = FEATURES / f"{video.stem}_seed{video.seed}.pt"
        if not path.exists():
            torch.save(features(video, run_dir, projection), path)
        video.f = torch.load(path, mmap=True)
        video.rows = training_rows(video)
        videos.append(video)
        print(f"[{video.name}] features ready", flush=True)
    # the training tokens of every video, built once; a held-out scene drops its rows, a group takes its columns
    tokens = torch.cat([stack(v.f, GROUPS["all"], v.rows) for v in videos])
    labels = torch.cat([v.positive[v.rows] for v in videos])
    stems = [v.stem for v in videos]
    owner = torch.cat([torch.full((len(v.rows),), i) for i, v in enumerate(videos)])
    cols = columns(videos[0].f)
    rows, pooled = [], {name: [] for name in GROUPS}
    for scene in sorted(set(stems)):
        test = [v for v in videos if v.stem == scene and v.positive.any()]
        if not test:
            continue
        train = torch.tensor([s != scene for s in stems])[owner]
        for name, groups in GROUPS.items():
            probe = train_probe(tokens[:, cols[name]][train].to(device), labels[train].to(device))
            for v in test:
                score = probe(stack(v.f, groups).to(device)).cpu()
                row = {"scene": v.name, "new scene": not v.name.startswith(("balls", "domino")), "features": name}
                for negatives in ["moving", "random"]:
                    keep = v.positive | v.data[negatives]
                    row[f"vs {negatives}"] = auroc(score[keep], v.positive[keep])
                if row["new scene"]:
                    keep = v.positive | v.data["moving"]
                    pooled[name].append((score[keep], v.positive[keep]))
                rows.append(row)
                print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
        four.write_csv(rows, OUT / "per_scene.csv")
    for new in [False, True]:
        for name in GROUPS:
            mine = [r for r in rows if r["features"] == name and (r["new scene"] or not new)]
            print("new scenes" if new else "all", name, {k: round(float(np.mean([r[k] for r in mine])), 3) for k in ["vs moving", "vs random"]}, flush=True)
    for name in GROUPS:
        print("pooled over new scenes, vs moving:", name, round(pooled_auroc(pooled[name]), 3), flush=True)


if __name__ == "__main__":
    main()
