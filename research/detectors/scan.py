"""PhyGround scan, stage 3: does the hallucination detector work on scenes it has never seen?

Builds token datasets (data/tokens.py) from the stage-2 and cluster recordings, then tests the direction
detector on every new scene with a detector trained on all other videos: the 8 four-step videos (2 scenes)
plus every other scan video. Each scan input is its own scene (one seed each), so this is leave-one-scene-out.

    new_scenes.csv   per (step, scan video): AUROC vs moving objects and vs random tokens,
                     trained on everything else, and trained on the 2 four-step scenes only (transfer)
    per_event.csv    per (step, scan event): its tokens against all moving-object tokens
    video_level.csv  per (step, scan video): the 99th-percentile detector score (hallucinated or clean video?)

    python -m research.detectors.scan     # CPU only; builds missing datasets first
Output: outputs/research/results/scan/
"""

import json

import torch

from research.data.first_scenes import STEPS
from research.data.labels import events
from research.data.paths import CLUSTER, RESULTS, TOKENS
from research.data.paths import LABELS as LABEL_DIR
from research.data.scan_record import LABELS, RECORDED, SEED
from research.data.tokens import build, up_to_date
from research.detectors import first_scenes as four
from research.probe.detectors import fit_direction
from research.probe.linear_probe import auroc

DATASET = TOKENS
ANALYSIS = RESULTS / "scan"


GROUPS = {  # PhyGround videos with one seed each: labels file, recordings folder
    "scan": (LABELS, RECORDED),
    "cluster": (LABEL_DIR / "cluster.json", CLUSTER),
}


class ScanVideo(four.Video):
    def __init__(self, stem: str, group: str = "scan"):
        self.stem, self.seed, self.name, self.group = stem, SEED, stem, group
        self.labels, recordings = GROUPS[group]
        self.run_dir = recordings / stem / f"seed{SEED}"
        self.data = torch.load(DATASET / f"{stem}_seed{SEED}.pt", mmap=True)
        self.positive = self.data["hallucinated"]


def labels_of(group: str) -> dict:
    return {k: v[f"seed{SEED}"] for k, v in json.loads(GROUPS[group][0].read_text()).items() if k != "_note"}


def load_scan() -> list[ScanVideo]:
    """Every PhyGround video (scan and cluster) with a token dataset (data/tokens also holds the first scenes)."""
    return [ScanVideo(stem, group) for group in GROUPS for stem in sorted(labels_of(group))
            if (DATASET / f"{stem}_seed{SEED}.pt").exists()]


def recorded(run_dir) -> bool:
    """activations.pt fully written (a file still being written or copied does not load)."""
    try:
        torch.load(run_dir / "activations.pt", mmap=True)
        return (run_dir / "video.mp4").exists()
    except Exception:
        return False


def build_missing():
    """Datasets for recorded videos labelled as hallucinated (events) or "clean", built again when their labels
    changed; "unsure" and "exclude" ones are skipped (an old dataset of theirs is removed)."""
    DATASET.mkdir(parents=True, exist_ok=True)
    for group, (labels, recordings) in GROUPS.items():
        for stem, label in labels_of(group).items():
            path = DATASET / f"{stem}_seed{SEED}.pt"
            if not (isinstance(label, dict) or label == "clean"):
                path.unlink(missing_ok=True)
            elif recorded(recordings / stem / f"seed{SEED}") and not up_to_date(stem, SEED, recordings, labels, DATASET):
                build(stem, SEED, None, recordings, labels, DATASET)


def detector(train: list[four.Video], step: int):
    x = torch.cat([v.traj(step)[v.labelled()] for v in train])
    return fit_direction(x, torch.cat([v.positive[v.labelled()] for v in train]), four.STREAM_BLOCKS)


def against(scores: torch.Tensor, video: four.Video, negatives: str) -> float:
    keep = video.positive | video.data[negatives]
    return auroc(scores[keep], video.positive[keep])


def main():
    torch.set_num_threads(8)  # leave cores for the generation run and other jobs
    build_missing()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    old = four.load_videos()
    scan = load_scan()
    print("scan videos:", [v.name for v in scan], flush=True)
    new_scenes, per_event, video_level = [], [], []
    for step in STEPS:
        transfer = detector(old, step)
        for video in scan:
            held_out = detector(old + [v for v in scan if v is not video], step)
            scores = held_out(video.traj(step))
            reference = torch.cat([held_out(v.traj(step)[v.data["moving"]]) for v in old]).quantile(0.99)
            labelled = video.positive | video.data["moving"] | video.data["random"]
            video_level.append({"step": step, "video": video.name, "hallucinated": bool(video.positive.any()),
                                "share above 99th pct of training moving objects": (scores[labelled] > reference).float().mean().item()})
            if not video.positive.any():
                continue
            transfer_scores = transfer(video.traj(step))
            new_scenes.append({"step": step, "video": video.name,
                               **{f"{train} vs {neg}": against(s, video, neg) for train, s in [("all others", scores), ("4-step scenes only", transfer_scores)] for neg in ["moving", "random"]}})
            negatives = torch.cat([held_out(v.traj(step)[v.data["moving"]]) for v in old + scan])
            for i, e in enumerate(events(video.stem, SEED, LABELS)):
                positives = scores[video.positive & (video.data["track"] == i)]
                y = torch.cat([torch.ones(len(positives), dtype=torch.bool), torch.zeros(len(negatives), dtype=torch.bool)])
                per_event.append({"step": step, "video": video.name, "event": f"{e['type']} f{e['frames'][0]}-{e['frames'][1]}", "auroc": auroc(torch.cat([positives, negatives]), y)})
        rows = [r for r in new_scenes if r["step"] == step]
        mean = lambda k: torch.tensor([r[k] for r in rows]).nanmean().item()  # noqa: E731  (a video can lack a negative class)
        print(f"step {step}:", {k: round(mean(k), 3) for k in rows[0] if " vs " in k} if rows else "no hallucinated scan video", flush=True)
    four.write_csv(new_scenes, ANALYSIS / "new_scenes.csv")
    four.write_csv(per_event, ANALYSIS / "per_event.csv")
    four.write_csv(video_level, ANALYSIS / "video_level.csv")


if __name__ == "__main__":
    main()
