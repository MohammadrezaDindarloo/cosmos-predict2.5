"""When does Cosmos hallucinate, where in the network is it readable, and can a detector find it?

Data: dataset.py (token trajectories of the 8 labelled videos at denoising steps 1, 15, 20, 35).
Positives are hallucinated tokens; negatives are either random tokens or the harder moving-object tokens.

Evaluation (a detector is trained on some videos and tested on others, never on the same video):
    leave-one-out   test on each hallucinated video in turn, train on the other 7 (mean over the 6)
    cross-scene     train on balls-collide, test on block-domino, and the other way round (mean of both)

Analyses -> outputs/research/four_steps/analysis/*.csv
    grid.csv        linear probe AUROC for every (step, block), direction h/|h| and motion h_b - h_{b-1}
    detectors.csv   the three trajectory streams (direction, region, motion BiLSTM) and their mean, per step
    per_event.csv   the same detector's AUROC for each labelled event
    timeline.csv    detector score at each event's place in every video slot (when in the video?)
    shortcut.csv    trained against background only vs also against moving objects: object detector or not?
    shared.csv      is the hallucination direction the same in both scenes? cosine per (step, block)

    python -m research.experiments.four_steps.analyze      # CPU only
"""

import csv
from pathlib import Path

import torch

from research.experiments.four_steps.dataset import DATASET, LABELS
from research.experiments.four_steps.run import OUT, STEPS
from research.experiments.phyground.labels import events
from research.experiments.step_sweep.run import BLOCKS, INPUTS, SEEDS
from research.probe.detectors import direction, fit_direction, fit_motion, fit_region
from research.probe.linear_probe import auroc, train_probe
from research.probe.token_grid import GRID_H, GRID_W

ANALYSIS = OUT / "analysis"
BALLS, DOMINO = INPUTS
STREAM_BLOCKS = [4, 8, 12, 16, 20, 24]  # direction and region streams read these blocks


class Video:
    """One video's token dataset at one denoising step."""

    def __init__(self, stem: str, seed: int):
        self.stem, self.seed = stem, seed
        self.name = f"{'balls' if stem == BALLS else 'domino'} s{seed}"
        self.data = torch.load(DATASET / f"{stem}_seed{seed}.pt", mmap=True)  # read on demand: ~2 GB each
        self.positive = self.data["hallucinated"]

    def labelled(self, negatives: tuple[str, ...] = ("random", "moving")) -> torch.Tensor:
        """Training tokens: hallucinated + the chosen negatives (track-only tokens are never used)."""
        mask = self.positive.clone()
        for name in negatives:
            mask |= self.data[name]
        return mask

    def traj(self, step: int) -> torch.Tensor:
        return self.data["traj"][:, self.data["steps"].index(step)].float()  # (N, 28, 256)


def load_videos() -> list[Video]:
    return [Video(stem, seed) for stem in INPUTS for seed in SEEDS if (DATASET / f"{stem}_seed{seed}.pt").exists()]


def protocols(videos: list[Video]) -> list[tuple[str, str, list[Video], list[Video]]]:
    """(protocol, fold name, train videos, test videos)."""
    out = [("leave-one-out", v.name, [u for u in videos if u is not v], [v]) for v in videos if v.positive.any()]
    for a, b in [(BALLS, DOMINO), (DOMINO, BALLS)]:
        train, test = [v for v in videos if v.stem == a], [v for v in videos if v.stem == b]
        if train and test and any(v.positive.any() for v in train) and any(v.positive.any() for v in test):
            out.append(("cross-scene", f"{train[0].name.split()[0]} -> {test[0].name.split()[0]}", train, test))
    return out


def evaluate(fit, features, videos: list[Video], step: int, train_negatives=("random", "moving")) -> dict[str, dict[str, float]]:
    """fit(x, y) -> {detector name: score function}; features(traj) -> x.
    Returns {detector name: {"<protocol> vs <negatives>": AUROC averaged over the protocol's folds}}."""
    results = {}
    for protocol, _, train, test in protocols(videos):
        x = torch.cat([features(v.traj(step))[v.labelled(train_negatives)] for v in train])
        y = torch.cat([v.positive[v.labelled(train_negatives)] for v in train])
        for name, score_fn in fit(x, y).items():
            scores = [score_fn(features(v.traj(step))) for v in test]
            for negatives in ["random", "moving"]:
                keep = [v.positive | v.data[negatives] for v in test]
                value = auroc(torch.cat([s[k] for s, k in zip(scores, keep)]), torch.cat([v.positive[k] for v, k in zip(test, keep)]))
                results.setdefault(name, {}).setdefault(f"{protocol} vs {negatives}", []).append(value)
    return {name: {key: sum(v) / len(v) for key, v in metrics.items()} for name, metrics in results.items()}


def write_csv(rows: list[dict], path: Path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grid(videos: list[Video]) -> list[dict]:
    """Linear probe on one block: the map of where (step, block) the hallucination is readable."""
    rows = []
    for step in STEPS:
        for block in BLOCKS:
            feats = {"direction": lambda t, b=block: direction(t[:, b])}
            if block > 0:
                feats["motion"] = lambda t, b=block: t[:, b] - t[:, b - 1]
            for name, features in feats.items():
                (metrics,) = evaluate(lambda x, y: {"probe": train_probe(x, y)}, features, videos, step).values()
                row = {"step": step, "block": block, "feature": name, **metrics}
                rows.append(row)
            print(f"grid step {step} block {block}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)), flush=True)
    return rows


def detectors(videos: list[Video]) -> list[dict]:
    """The paper's three trajectory streams and their average (scores ranked within each video)."""
    streams = {
        "direction": lambda x, y: fit_direction(x, y, STREAM_BLOCKS),
        "region": lambda x, y: fit_region(x, y, STREAM_BLOCKS),
        "motion (BiLSTM)": fit_motion,
    }

    def fit_all(x, y):
        fitted = {name: fit(x, y) for name, fit in streams.items()}

        def combined(z):  # mean rank of the three scores within the video
            ranks = [f(z).argsort().argsort().float() / len(z) for f in fitted.values()]
            return sum(ranks) / len(ranks)

        return {**fitted, "all three": combined}

    rows = []
    for step in STEPS:
        for name, metrics in evaluate(fit_all, lambda t: t, videos, step).items():
            rows.append({"step": step, "detector": name, **metrics})
            print("detectors", rows[-1], flush=True)
    return rows


def shortcut(videos: list[Video]) -> list[dict]:
    """Does the detector find hallucinations, or just objects? Train the direction detector with random
    negatives only (mostly background) or with moving-object negatives too, and test against both."""
    rows = []
    for step in STEPS:
        for train_negatives in [("random",), ("random", "moving")]:
            fit = lambda x, y: {"direction": fit_direction(x, y, STREAM_BLOCKS)}  # noqa: E731
            (metrics,) = evaluate(fit, lambda t: t, videos, step, train_negatives).values()
            rows.append({"step": step, "trained against": " + ".join(train_negatives), **metrics})
            print("shortcut", rows[-1], flush=True)
    return rows


def held_out_detector(videos: list[Video], video: Video, step: int):
    """Direction detector trained on every video except `video`, and a function that turns its scores
    into the share of normal moving-object tokens (of the training videos) they beat:
    0.5 = like an ordinary moving object, 1 = more unusual than all of them."""
    train = [v for v in videos if v is not video]
    x = torch.cat([v.traj(step)[v.labelled()] for v in train])
    score = fit_direction(x, torch.cat([v.positive[v.labelled()] for v in train]), STREAM_BLOCKS)
    reference = torch.cat([score(v.traj(step)[v.data["moving"]]) for v in train]).sort().values
    return score, lambda s: torch.searchsorted(reference, s).float() / len(reference)


def timeline(videos: list[Video]) -> list[dict]:
    """For each event: the held-out detector's score at the event's place in every video slot."""
    rows = []
    for step in STEPS:
        for video in [v for v in videos if v.positive.any()]:
            score, share_beaten = held_out_detector(videos, video, step)
            beaten = share_beaten(score(video.traj(step)))
            slot = video.data["index"] // (GRID_H * GRID_W) + 1  # back to video slots (slot 0 was dropped)
            for i, e in enumerate(events(video.stem, video.seed, LABELS)):
                at_event = video.data["track"] == i
                for t in slot[at_event].unique().tolist():
                    value = beaten[at_event & (slot == t)].mean().item()
                    rows.append({"step": step, "video": video.name, "event": f"{i} {e['type']}", "first_frame": e["frames"][0], "last_frame": e["frames"][1], "slot": t, "score": value})
        print(f"timeline step {step} done", flush=True)
    return rows


def per_event(videos: list[Video]) -> list[dict]:
    """AUROC of the held-out detector for each event: its tokens against all normal moving-object tokens
    (of every video), so that one big event cannot dominate the totals."""
    rows = []
    for step in STEPS:
        for video in [v for v in videos if v.positive.any()]:
            score, _ = held_out_detector(videos, video, step)
            negatives = torch.cat([score(v.traj(step)[v.data["moving"]]) for v in videos])
            scores = score(video.traj(step))
            for i, e in enumerate(events(video.stem, video.seed, LABELS)):
                positives = scores[video.positive & (video.data["track"] == i)]
                y = torch.cat([torch.ones(len(positives), dtype=torch.bool), torch.zeros(len(negatives), dtype=torch.bool)])
                rows.append({"step": step, "video": video.name, "event": f"{e['type']} f{e['frames'][0]}-{e['frames'][1]}", "auroc": auroc(torch.cat([positives, negatives]), y)})
    return rows


def shared(videos: list[Video], permutations: int = 20) -> list[dict]:
    """Hallucination direction = mean unit vector of hallucinated minus moving-object tokens, per scene.
    Cosine between the two scenes' directions; chance = 95th percentile of |cosine| when the labels are
    shuffled among the same hallucinated + moving tokens."""
    cos = torch.nn.functional.cosine_similarity
    rows = []
    for step in STEPS:
        for block in BLOCKS:
            h, y = {}, {}
            for stem in INPUTS:
                keep = [v.positive | v.data["moving"] for v in videos if v.stem == stem]
                h[stem] = torch.cat([direction(v.traj(step)[k, block]) for v, k in zip([v for v in videos if v.stem == stem], keep)])
                y[stem] = torch.cat([v.positive[k] for v, k in zip([v for v in videos if v.stem == stem], keep)])
            diff = lambda stem, lab: h[stem][lab].mean(0) - h[stem][~lab].mean(0)  # noqa: E731
            gen = torch.Generator().manual_seed(0)
            null = [
                cos(*[diff(stem, y[stem][torch.randperm(len(y[stem]), generator=gen)]) for stem in INPUTS], dim=0).abs().item()
                for _ in range(permutations)
            ]
            value = cos(diff(BALLS, y[BALLS]), diff(DOMINO, y[DOMINO]), dim=0).item()
            rows.append({"step": step, "block": block, "cosine": value, "chance": torch.tensor(null).quantile(0.95).item()})
    return rows


def main():
    torch.set_num_threads(8)  # leave cores for the generation run and other jobs
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    videos = load_videos()
    print("videos:", [v.name for v in videos], flush=True)
    write_csv(shortcut(videos), ANALYSIS / "shortcut.csv")
    write_csv(shared(videos), ANALYSIS / "shared.csv")
    write_csv(per_event(videos), ANALYSIS / "per_event.csv")
    write_csv(timeline(videos), ANALYSIS / "timeline.csv")
    write_csv(detectors(videos), ANALYSIS / "detectors.csv")
    write_csv(grid(videos), ANALYSIS / "grid.csv")


if __name__ == "__main__":
    main()
