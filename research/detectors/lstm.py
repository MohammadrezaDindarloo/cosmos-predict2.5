"""Time-wise LSTM detector: read each location's activations frame slot by frame slot.

For every location of the 44 x 80 token grid, a causal LSTM reads the 24 token slots in order (slot 0 = the
input frame), and at every slot outputs how likely the token is hallucinated. Input per slot (denoising step
20, blocks 4-24, directions h/|h|): the token, the mean of its 3x3 neighbours (both 6 x 256, mixed down to
WIDTH numbers by one learned layer) and, in the "+ motion" variant, the 3 pixel-motion cues. Trained on all
labelled videos: hallucinated tokens positive, moving and random tokens negative, everything else (ignore
regions, unlabelled tokens) left out of the loss; both classes weigh the same.

Scored like the other detectors (AUROC of hallucinated tokens vs moving / random ones, per held-out video), but
with FOLDS scene groups held out at a time instead of one scene (a network takes longer to train). The motion
and "now" logistic regressions are rerun on the same folds as references.

    python -m research.detectors.lstm --grids     # CPU: cache the full grids (~0.25 GB per video)
    python -m research.detectors.lstm             # GPU: train and score
Output: outputs/research/results/lstm/per_scene.csv, outputs/research/cache/lstm_grids/<video>.pt
"""

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

from research.data.paths import CACHE, RESULTS
from research.detectors import first_scenes as four
from research.detectors import relative, scan
from research.detectors.shortcut import surface_features
from research.detectors.videos import sources
from research.probe.linear_probe import auroc, pooled_auroc, train_probe
from research.probe.token_grid import GRID_H, GRID_W

OUT = RESULTS / "lstm"
GRIDS = CACHE / "lstm_grids"
FOLDS = 5
WIDTH = 64  # numbers per slot after the input layer, and LSTM hidden size
EPOCHS = 40


def grid(video, run_dir, projection) -> dict:
    """The video's full grid: activations (24, H, W, 6, 256), motion cues (23, H, W, 3), token labels (23, H, W)."""
    target = torch.full((23 * GRID_H * GRID_W,), -1, dtype=torch.int8)  # -1 = not in the loss
    kind = torch.zeros(23 * GRID_H * GRID_W, dtype=torch.int8)  # 1 moving, 2 random (for scoring)
    index = video.data["index"]
    target[index[video.data["moving"] | video.data["random"]]] = 0
    target[index[video.positive]] = 1
    kind[index[video.data["moving"]]] = 1
    kind[index[video.data["random"]]] = 2
    return {
        "x": relative.directions(run_dir, projection).half(),
        "motion": surface_features(run_dir / "video.mp4")[..., :3],
        "target": target.view(23, GRID_H, GRID_W),
        "kind": kind.view(23, GRID_H, GRID_W),
    }


class Detector(torch.nn.Module):
    def __init__(self, motion: bool):
        super().__init__()
        self.motion = motion
        inputs = 2 * len(relative.BLOCKS) * 256 + (3 if motion else 0)
        self.mix = torch.nn.Sequential(torch.nn.Linear(inputs, WIDTH), torch.nn.LayerNorm(WIDTH), torch.nn.GELU(), torch.nn.Dropout(0.3))
        self.lstm = torch.nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.head = torch.nn.Linear(WIDTH, 1)

    def forward(self, x: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        """x (24, H, W, B, D), motion (23, H, W, 3) -> scores (23, H, W) for slots 1-23."""
        T, H, W = x.shape[:3]
        x = x.float().flatten(3)
        around = F.avg_pool2d(x.permute(0, 3, 1, 2), 3, stride=1, padding=1, count_include_pad=False).permute(0, 2, 3, 1)
        parts = [x, around]
        if self.motion:
            parts.append(torch.cat([torch.zeros_like(motion[:1]), motion]))  # slot 0 (the input) does not move
        z = self.mix(torch.cat(parts, -1))  # (T, H, W, WIDTH)
        out, _ = self.lstm(z.permute(1, 2, 0, 3).reshape(H * W, T, WIDTH))  # one sequence per location
        return self.head(out[:, 1:]).squeeze(-1).reshape(H, W, T - 1).permute(2, 0, 1)


def train(videos: list, motion: bool, device) -> Detector:
    torch.manual_seed(0)
    random.seed(0)
    model = Detector(motion).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = sum(int(v.positive.sum()) for v in videos)
    neg = sum(int((v.data["moving"] & ~v.positive).sum()) for v in videos)
    weight = torch.tensor(neg / pos, device=device)
    for _ in range(EPOCHS):
        for v in random.sample(videos, len(videos)):  # one video per step
            target = v.g["target"].to(device)
            keep = torch.zeros(target.numel(), dtype=torch.bool)
            keep[v.data["index"][v.positive | v.data["moving"]]] = True  # normal = moving objects only, no background
            keep = keep.view(target.shape).to(device)
            score = model(v.g["x"].to(device), v.g["motion"].to(device))
            loss = F.binary_cross_entropy_with_logits(score[keep], target[keep].float(), pos_weight=weight)
            opt.zero_grad(), loss.backward(), opt.step()
    return model.eval()


def scores(model: Detector, v, device) -> torch.Tensor:
    """(N,) score of each dataset token of the video."""
    with torch.no_grad():
        s = model(v.g["x"].to(device), v.g["motion"].to(device)).cpu()
    return s.flatten()[v.data["index"]]


def folds(videos: list) -> list[list[str]]:
    """Scenes in FOLDS groups, hallucinated scenes spread evenly (fixed shuffle)."""
    scenes = sorted({v.stem for v in videos if v.positive.any()})
    random.Random(0).shuffle(scenes)
    return [scenes[i::FOLDS] for i in range(FOLDS)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grids", action="store_true", help="only cache the grids (CPU)")
    args = parser.parse_args()
    torch.set_num_threads(8)  # leave cores for the generation run
    (GRIDS).mkdir(parents=True, exist_ok=True)
    (relative.FEATURES).mkdir(parents=True, exist_ok=True)
    scan.build_missing()
    videos = []
    for video, _, run_dir, projection, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        if not (GRIDS / name).exists():
            torch.save(grid(video, run_dir, projection), GRIDS / name)
        if not (relative.FEATURES / name).exists():
            torch.save(relative.features(video, run_dir, projection), relative.FEATURES / name)
        video.g = torch.load(GRIDS / name, mmap=True)
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        videos.append(video)
        print(f"[{video.name}] grid ready", flush=True)
    if args.grids:
        return
    device = torch.device("cuda")
    rows, pooled = [], {}
    for k, held_out in enumerate(folds(videos)):
        train_videos = [v for v in videos if v.stem not in held_out]
        test = [v for v in videos if v.stem in held_out and v.positive.any()]
        detectors = {}
        for name, groups in [("motion", ["motion"]), ("now", ["now"]), ("now + motion", ["now", "motion"])]:
            rows_ = [relative.training_rows(v) for v in train_videos]
            probe = train_probe(torch.cat([relative.stack(v.f, groups, r) for v, r in zip(train_videos, rows_)]).to(device),
                                torch.cat([v.positive[r] for v, r in zip(train_videos, rows_)]).to(device))
            detectors[name] = lambda v, probe=probe, groups=groups: probe(relative.stack(v.f, groups).to(device)).cpu()
        for name, motion in [("lstm", False), ("lstm + motion", True)]:
            model = train(train_videos, motion, device)
            detectors[name] = lambda v, model=model: scores(model, v, device)
        for v in test:
            for name, detect in detectors.items():
                score = detect(v)
                row = {"fold": k, "scene": v.name, "new scene": not v.name.startswith(("balls", "domino")), "detector": name}
                for negatives in ["moving", "random"]:
                    keep = v.positive | v.data[negatives]
                    row[f"vs {negatives}"] = auroc(score[keep], v.positive[keep])
                if row["new scene"]:
                    keep = v.positive | v.data["moving"]
                    pooled.setdefault(name, []).append((score[keep], v.positive[keep]))
                moving = score[v.data["moving"]]
                row["false alarms at 80% caught"] = float((moving >= score[v.positive].quantile(0.2)).float().mean())
                rows.append(row)
                print({k_: (round(x, 3) if isinstance(x, float) else x) for k_, x in row.items()}, flush=True)
        four.write_csv(rows, OUT / "per_scene.csv")
    for new in [False, True]:
        for name in ["motion", "now", "now + motion", "lstm", "lstm + motion"]:
            mine = [r for r in rows if r["detector"] == name and (r["new scene"] or not new)]
            keys = ["vs moving", "vs random", "false alarms at 80% caught"]
            print("new scenes" if new else "all", name, {k_: round(float(np.mean([r[k_] for r in mine])), 3) for k_ in keys}, flush=True)
    for name, parts in pooled.items():
        print("pooled over new scenes, vs moving:", name, round(pooled_auroc(parts), 3), flush=True)


if __name__ == "__main__":
    main()
