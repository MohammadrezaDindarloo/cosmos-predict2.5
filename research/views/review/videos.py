"""Review videos: every labelled video with our labels next to the detector's map, frame by frame.

Left:  the generated video with our labels: a green box (and its type) on the frames of each event, and a
       grey region where the video stays wrong afterwards (left out of training and testing).
Right: the same frames, red where the best detector so far (all 28 blocks at denoising step 20 + 3 pixel-motion
       cues, detectors/checks.py) finds a token more unusual than 99% of the normal moving objects it was
       trained with. The detector never saw this video's scene: it is trained on every other scene.
Below: a timeline of the whole video, the share of each frame's tokens that are red, with our labelled
       frames shaded (green: hallucination, grey: left out) and a cursor at the current frame.

    python -m research.views.review.videos      # GPU if free; about 1 min per video
Output: outputs/research/results/review/<name>.mp4 (8 fps, half size), <name>.json (labels, AUROC) and index.html,
a page with the block x time map (detectors/stream_map, stream_curves), the group detectors (detectors/bags)
and every video (template: page.html here). Delete a video's .json to render it again (e.g. after a label change).
"""

import base64
import csv
import json
import subprocess
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from research.data.labels import entry
from research.data.paths import RESULTS, SOURCE
from research.data.record import BLOCKS
from research.detectors import bags, checks, lstm, relative, scan, stream_map
from research.detectors.shortcut import surface_features
from research.detectors.videos import FIRST_LABELS, REVIEWED, STEP, sources
from research.probe.linear_probe import auroc, train_probe
from research.probe.token_grid import GRID_H, GRID_W, PIXELS_PER_TOKEN, frame_to_t

OUT = RESULTS / "review"
LABEL_NOTES = Path(__file__).parents[2] / "data" / "labels" / "notes.json"  # Claude's reasons, videos after REVIEWED
SCALE = 2  # panels at half size: 640 x 352
FONT = ImageFont.load_default(size=15)
GREEN, GREY, RED = (0, 200, 120), (150, 150, 150), (240, 40, 40)
GROUP_NAMES = {"scan": "PhyGround scan", "cluster": "new: cluster, labelled by Claude"}
FLAG = 0.99  # red: more unusual than 99% of the training videos' normal moving-object tokens
STRIP = 80  # timeline height in pixels


class Pending:
    """A recorded video labelled "unsure" or "exclude": shown with the detector map for the user to decide,
    never used for training or scores."""

    def __init__(self, stem: str, group: str, note: str):
        self.stem, self.seed, self.name, self.group, self.note = stem, scan.SEED, stem, group, note
        self.run_dir = scan.GROUPS[group][1] / stem / f"seed{scan.SEED}"
        self.positive = torch.zeros(0, dtype=torch.bool)
        self.g = {"motion": surface_features(self.run_dir / "video.mp4")[..., :3]}


def pending() -> list[tuple[str, str, str]]:
    """(stem, group, note) of recorded PhyGround videos waiting for the user's decision."""
    return [(stem, group, label) for group in scan.GROUPS for stem, label in scan.labels_of(group).items()
            if isinstance(label, str) and label.startswith(("unsure", "exclude")) and "user decision" not in label
            and scan.recorded(scan.GROUPS[group][1] / stem / f"seed{scan.SEED}")]


def ready(video) -> bool:
    """The video's detector data (features and grid) is built."""
    name = f"{video.stem}_seed{video.seed}.pt"
    return (relative.FEATURES / name).exists() and (lstm.GRIDS / name).exists()


def labels_only(shown: set[str]) -> list[tuple[str, str, object]]:
    """(stem, group, label) of labelled videos not otherwise shown: their recording is still on the cluster
    or their detector data is not built yet; the page shows their labels with an empty detector half."""
    return [(stem, group, label) for group in scan.GROUPS for stem, label in scan.labels_of(group).items()
            if stem not in shown and (scan.GROUPS[group][1] / stem / f"seed{scan.SEED}" / "video.mp4").exists()]


def best_features(video, rows) -> torch.Tensor:
    """The best detector's input for token rows of a video's dataset: all 28 block directions + motion."""
    return torch.cat([checks.directions(video, STEP, BLOCKS, rows), checks.motion(video, rows)], 1)


def heat_maps(video, run_dir, projection, train) -> tuple[torch.Tensor, float | None]:
    """(T, H, W) share of the training videos' moving-object tokens each token beats (slot 0 = input: 0),
    and the video's AUROC, hallucinated vs moving-object tokens (None for a clean video).
    `train`: {video: (features, labels, moving)} of the training rows of every other scene."""
    x = torch.cat([t[0] for t in train.values()]).to(checks.DEVICE)
    probe = train_probe(x, torch.cat([t[1] for t in train.values()]).to(checks.DEVICE))
    del x
    score = lambda z: probe(z.to(checks.DEVICE)).cpu()  # noqa: E731
    reference = torch.cat([score(f[m]) for f, _, m in train.values()]).sort().values
    auc = scan.against(score(best_features(video, slice(None))), video, "moving") if video.positive.any() else None
    acts = torch.load(run_dir / "activations.pt", mmap=True)["activations"]
    motion = video.g["motion"].float()  # (23, H, W, 3), slot t -> t - 1
    maps = torch.zeros(acts[(STEP, 0)].shape[0], GRID_H, GRID_W)
    for t in range(1, len(maps)):
        z = torch.stack([acts[(STEP, b)][t].flatten(0, 1).float() for b in BLOCKS], 1)
        z = z @ projection if projection is not None else z
        z = torch.cat([(z / z.norm(dim=-1, keepdim=True)).flatten(1), motion[t - 1].flatten(0, 1)], 1)
        maps[t] = (torch.searchsorted(reference, score(z)).float() / len(reference)).reshape(GRID_H, GRID_W)
    return maps, auc


def scaled(box):
    return [c // SCALE for c in box]


def timeline(maps: torch.Tensor, label: dict, width: int, frames: int) -> Image.Image:
    """Share of red tokens per frame (bars), labelled frames shaded; scaled to this video's peak."""
    share = [(maps[frame_to_t(f)] > FLAG).float().mean().item() if f else 0.0 for f in range(frames)]
    peak, step = max(max(share), 1e-6), width / frames
    strip = Image.new("RGB", (width, STRIP), "white")
    draw = ImageDraw.Draw(strip)
    for regions, colour in [(label["ignore"], (225, 225, 225)), (label["events"], (190, 240, 210))]:
        for r in regions:
            draw.rectangle((r["frames"][0] * step, 20, (r["frames"][1] + 1) * step, STRIP - 1), fill=colour)
    for f, v in enumerate(share):
        draw.rectangle((f * step + 1, STRIP - 1 - v / peak * (STRIP - 24), (f + 1) * step - 1, STRIP - 1), fill=RED)
    draw.text((6, 2), f"share of the frame in red, per frame (peak {peak:.1%}); shaded: our labelled frames", fill="black", font=FONT)
    return strip


def render(frames: np.ndarray, maps: torch.Tensor, label: dict, title: str) -> np.ndarray:
    out = []
    width = 2 * frames.shape[2] // SCALE + 16
    strip = timeline(maps, label, width, len(frames))
    for f, frame in enumerate(frames):
        small = Image.fromarray(frame).resize((frame.shape[1] // SCALE, frame.shape[0] // SCALE))
        left, right = small.copy(), small.copy()
        draw = ImageDraw.Draw(left, "RGBA")
        for region in label["ignore"]:
            if region["frames"][0] <= f <= region["frames"][1]:
                draw.rectangle(scaled(region["box"]), fill=(*GREY, 90), outline=GREY)
        for e in label["events"]:
            if e["frames"][0] <= f <= e["frames"][1]:
                x0, y0, x1, y1 = scaled(e["box"])
                draw.rectangle((x0, y0, x1, y1), outline=GREEN, width=3)
                draw.text((x0 + 4, y0 + 2), e["type"], fill=GREEN, font=FONT, stroke_width=2, stroke_fill="black")
        heat = maps[frame_to_t(f)].numpy()
        heat = np.kron(heat, np.ones((PIXELS_PER_TOKEN // SCALE, PIXELS_PER_TOKEN // SCALE)))
        alpha = ((heat > FLAG) * 190).astype(np.uint8)
        overlay = np.zeros((*heat.shape, 4), np.uint8)
        overlay[..., :3], overlay[..., 3] = RED, alpha
        right = Image.alpha_composite(right.convert("RGBA"), Image.fromarray(overlay)).convert("RGB")
        canvas = Image.new("RGB", (width, small.height + 32 + STRIP), "white")  # both multiples of 16 (H.264)
        canvas.paste(left, (0, 32)), canvas.paste(right, (small.width + 16, 32)), canvas.paste(strip, (0, small.height + 32))
        head = ImageDraw.Draw(canvas)
        x = (f + 0.5) * width / len(frames)
        head.line((x, small.height + 32, x, canvas.height), fill="black", width=2)
        head.text((6, 8), f"{title}   frame {f:2d}/92   left: our labels   right: detector (step {STEP})", fill="black", font=FONT)
        out.append(np.asarray(canvas))
    return np.stack(out)


NUMBERS = scan.LABEL_DIR / "numbers.json"  # video name -> fixed number the user quotes in comments


def numbered(videos: list[dict]) -> list[dict]:
    """Give every video its fixed number; new videos get the next ones, in page order
    (hallucinated, needs a decision, clean; then group and name)."""
    numbers = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else {}
    rank = lambda v: (1 if v.get("decision") else 0 if v["events"] else 2, v["group"], v["name"])  # noqa: E731
    for v in sorted((v for v in videos if v["name"] not in numbers), key=rank):
        numbers[v["name"]] = max(numbers.values(), default=0) + 1
    NUMBERS.write_text(json.dumps(numbers, indent=1) + "\n")
    return sorted([{**v, "n": numbers[v["name"]]} for v in videos], key=lambda v: v["n"])


def stream_table() -> dict | None:
    """The block x time map (detectors/stream_map) and the stream curves (detectors/stream_curves)."""
    if not (stream_map.OUT / "auroc.csv").exists():
        return None
    read = lambda name: list(csv.DictReader((stream_map.OUT / name).open()))  # noqa: E731
    cells = lambda row: [None if row[f"slot {o:+d}"] in ("", "nan") else round(float(row[f"slot {o:+d}"]), 3) for o in stream_map.OFFSETS]  # noqa: E731
    curves = stream_map.OUT / "curves.csv"
    rows = read("curves.csv") if curves.exists() else []
    value = lambda r, m: None if r[m] in ("", "None") else float(r[m])  # noqa: E731
    stats = lambda vals: [round(float(x), 3) for x in (np.mean(vals), *np.percentile(vals, [25, 75]))] if len(vals) else None  # noqa: E731
    out = {"offsets": stream_map.OFFSETS, "blocks": [cells(r) for r in read("auroc.csv")],
           "events": [int(read("counts.csv")[0][f"slot {o:+d}"]) for o in stream_map.OFFSETS], "curves": None}
    if rows:
        reach = [o for o in sorted({int(r["offset"]) for r in rows})
                 if sum(r["kind"] == "hallucination" and int(r["offset"]) == o for r in rows) >= 20]  # offsets most events reach
        aligned = {m: {k: [stats([value(r, m) for r in rows if r["kind"] == k and int(r["offset"]) == o and r["clean"] == "True" and value(r, m) is not None])
                           for o in reach] for k in ["hallucination", "normal moving"]} for m in ["change", "score"]}
        numbers = json.loads(NUMBERS.read_text())
        per_event = []
        for event in sorted({r["event"] for r in rows}, key=lambda e: next(r["name"] for r in rows if r["event"] == e)):
            mine = [r for r in rows if r["event"] == event]
            box = {int(r["slot"]): r for r in mine if r["kind"] == "hallucination"}
            normal = lambda m, slot: [value(r, m) for r in mine if r["kind"] == "normal moving" and int(r["slot"]) == slot and r["clean"] == "True" and value(r, m) is not None]  # noqa: E731
            first = box[1]
            per_event.append({"name": first["name"], "n": numbers.get(first["video"]), "onset": 1 - int(first["offset"]),
                              **{m: {"box": [value(box[s], m) for s in range(1, 24)],
                                     "normal": [[round(float(np.mean(v)), 3), round(min(v), 3), round(max(v), 3)] if (v := normal(m, s)) else None for s in range(1, 24)]}
                                 for m in ["change", "score"]}})
        out["curves"] = {"reach": reach, "aligned": aligned, "per_event": per_event}
    return out


def group_models() -> list[dict]:
    """The group detectors (detectors/bags): AUROC of every finished training run, event boxes vs normal moving boxes."""
    events = int(next(csv.DictReader((stream_map.OUT / "counts.csv").open()))["slot +0"])  # every held-out event
    def runs(pattern, column):
        out = []
        for path in sorted(bags.OUT.glob(pattern)):
            rows = list(csv.DictReader(path.open()))
            if sum(r["label"] == "1" for r in rows) < events:  # still training: not every fold written yet
                continue
            y = torch.tensor([r["label"] == "1" for r in rows])
            out.append(round(auroc(torch.tensor([float(r[column]) for r in rows]), y), 3))
        return out
    rows = [
        {"name": "LSTM, what middle blocks write", "reads": "blocks 6–20 (writes), 8 frames before to 8 after the onset",
         "runs": runs("groups_writes_seed*.csv", "lstm + attention"), "lstm": True},
        {"name": "LSTM, what middle blocks write, live", "reads": "the same, but only up to the onset (no future frames)",
         "runs": runs("groups_writes_after0_seed*.csv", "lstm + attention"), "lstm": True},
        {"name": "LSTM, the stream", "reads": "6 blocks (4–24), 12 frames before up to the onset",
         "runs": runs("groups_seed*.csv", "lstm + attention"), "lstm": True},
        {"name": "No LSTM: each patch alone", "reads": "linear detector per patch; a box = its top 10% patches",
         "runs": runs("groups_seed0.csv", "linear, top 10%"), "lstm": False},
    ]
    best = max((r for r in rows if r["runs"]), key=lambda r: np.mean(r["runs"]), default=None)
    return [{**r, "best": r is best} for r in rows]


def roc(scores, labels, points: int = 60) -> list[list[float]]:
    """[false-alarm rate, hit rate] along the threshold, thinned to about `points` points."""
    order = np.argsort(-np.asarray(scores))
    y = np.asarray(labels, bool)[order]
    hit, alarm = np.cumsum(y) / y.sum(), np.cumsum(~y) / (~y).sum()
    keep = np.unique(np.linspace(0, len(y) - 1, points).round().astype(int))
    return [[0.0, 0.0]] + [[round(float(alarm[i]), 3), round(float(hit[i]), 3)] for i in keep]


def group_details(models: list[dict]) -> dict:
    """For the group detectors: ROC of the score averaged over the finished trainings, and for the best one how
    many of its 8 normal boxes (same size, same moment) each event's box out-scores."""
    files = {"LSTM, what middle blocks write": "groups_writes_seed*.csv", "LSTM, what middle blocks write, live": "groups_writes_after0_seed*.csv",
             "LSTM, the stream": "groups_seed*.csv", "No LSTM: each patch alone": "groups_seed0.csv"}
    out = {"roc": [], "beats": None}
    for m in models:
        if not m["runs"]:
            continue
        column = "lstm + attention" if m["lstm"] else "linear, top 10%"
        runs = [list(csv.DictReader(p.open())) for p in sorted(bags.OUT.glob(files[m["name"]]))][: len(m["runs"])]
        score = np.mean([[float(r[column]) for r in run] for run in runs], 0)
        label = [r["label"] == "1" for r in runs[0]]
        out["roc"].append({"name": m["name"], "auc": round(auroc(torch.tensor(score), torch.tensor(label)), 3), "points": roc(score, label)})
        if m["best"]:
            starts = [i for i, y in enumerate(label) if y] + [len(label)]
            beaten = [int((score[a] > score[a + 1 : b]).sum()) for a, b in zip(starts, starts[1:])]
            out["beats"] = {"name": m["name"], "counts": [beaten.count(k) for k in range(bags.NEGATIVES + 1)]}
    return out


def frame_model() -> dict | None:
    """The full-frame detector (detectors/frames), every finished training: AUROC of hallucination moments vs
    clean moments, pointing, AUROC of videos by their highest moment; and for the best version the score around
    each event's onset (mean over trainings) against every clean video at the same moments (standardised per
    training and fold on the clean videos: 0 = a typical clean moment, 1 = their spread)."""
    from research.detectors import frames

    events = int(next(csv.DictReader((stream_map.OUT / "counts.csv").open()))["slot +0"])
    versions = []
    for name, tag, reads in [("Whole frame", "", "what blocks 6–20 write, every patch of the frame, 8 frames before to 8 after"),
                             ("Whole frame, relative", "_relative", "the same, each patch minus the frame's median (what stands out in the scene)"),
                             ("Box LSTM as a scanner", "_scanner", "the box LSTM (trained on boxes) slid over the frame, 301 boxes of 5 sizes; score = the most suspicious box"),
                             ("Scanner, also trained on random boxes", "_scanner_random", "the same, trained also on 8 boxes per event placed anywhere clean (not only moving objects)")]:
        runs = []
        for path in sorted(frames.OUT.glob(f"windows{tag}_seed*.csv")):
            rows = list(csv.DictReader(path.open()))
            line = frames.OUT / path.name.replace("windows", "timeline")
            if sum(r["label"] == "1" for r in rows) < events or not line.exists():
                continue
            timeline = list(csv.DictReader(line.open()))
            if {r["fold"] for r in timeline} != {r["fold"] for r in rows}:
                continue
            y = torch.tensor([r["label"] == "1" for r in rows])
            hits = [r for r in rows if r["label"] == "1"]
            peak = {}
            for r in timeline:
                peak[r["video"]] = max(peak.get(r["video"], -1e9), float(r["score"]))
            bad = {r["video"]: r["hallucinated"] == "True" for r in timeline}
            runs.append({"moments": round(auroc(torch.tensor([float(r["score"]) for r in rows]), y), 3),
                         "pointing": round(np.mean([r["points into the box"] == "True" for r in hits]), 3),
                         "chance": round(np.mean([float(r["box share of the frame"]) for r in hits]), 3),
                         "videos": round(auroc(torch.tensor(list(peak.values())), torch.tensor([bad[v] for v in peak])), 3),
                         "rows": rows, "timeline": timeline})
        versions.append({"name": name, "reads": reads, "runs": runs})
    done = [v for v in versions if v["runs"]]
    if not done:
        return None
    best = max(done, key=lambda v: np.mean([r["moments"] for r in v["runs"]]))
    offsets = list(range(-8, 9))
    per_event = {}  # (video, slot) -> {"box": [...], "clean": [...]} summed over trainings
    for run in best["runs"]:
        z, clean = {}, {}
        for k in {r["fold"] for r in run["timeline"]}:
            ref = [float(r["score"]) for r in run["timeline"] if r["fold"] == k and r["hallucinated"] == "False"]
            mu, sd = np.mean(ref), np.std(ref) + 1e-6
            for r in run["timeline"]:
                if r["fold"] == k:
                    z[r["video"], int(r["slot"])] = (float(r["score"]) - mu) / sd
                    if r["hallucinated"] == "False":
                        clean.setdefault((k, int(r["slot"])), []).append(z[r["video"], int(r["slot"])])
        for r in run["rows"]:
            if r["label"] != "1":
                continue
            o = int(r["slot"])
            e = per_event.setdefault((r["video"], o), {"box": [[] for _ in offsets], "clean": [[] for _ in offsets]})
            for j, d in enumerate(offsets):
                if (r["video"], o + d) in z:
                    e["box"][j].append(z[r["video"], o + d])
                    e["clean"][j].extend(clean[r["fold"], o + d])  # every clean video at that moment
    stats = lambda xs: [round(float(np.mean(xs)), 2), round(float(np.percentile(xs, 25)), 2), round(float(np.percentile(xs, 75)), 2)] if len(xs) >= 20 else None  # noqa: E731
    aligned = {"box": [stats([np.mean(e["box"][j]) for e in per_event.values() if e["box"][j]]) for j in range(len(offsets))],
               "clean": [stats([x for e in per_event.values() for x in e["clean"][j]]) for j in range(len(offsets))]}
    for v in versions:
        v["runs"] = [{k: r[k] for k in ["moments", "pointing", "chance", "videos"]} for r in v["runs"]]
    return {"versions": versions, "best": best["name"], "offsets": [4 * d for d in offsets], "aligned": aligned, "events": len(per_event)}


def frame_looks(best: str, examples: int = 6) -> dict | None:
    """frame_looks.png: where the best whole-frame detector looks, for `examples` hallucinations picked at random
    (seed 0), on the video frame in the middle of the onset slot, with the labelled box in green. The scanner: every
    patch coloured by the best box over it (scaled from the frame's lowest to highest box) and its most suspicious
    box in white; the full-frame LSTM: its attention (summed over slots, scaled to its peak). From the middle (by
    seed) of the trainings that saved them."""
    import random

    from matplotlib import colormaps

    from research.detectors import frames, scanner

    scan = "scanner" in best.lower()
    pattern = f"looks_scanner{'_random' if 'random' in best else ''}_seed*.pt" if scan else f"attention{'_relative' if best.endswith('relative') else ''}_seed*.pt"
    found = sorted(frames.OUT.glob(pattern))
    if not found:
        return None
    looks = torch.load(found[len(found) // 2])
    masks, where = scanner.boxes()
    run_dirs = {v.name: run_dir for v, _, run_dir, *_ in sources()}
    numbers = json.loads(NUMBERS.read_text())
    picked = random.Random(0).sample(looks, min(examples, len(looks)))
    width, height, columns, caption = 400, 220, 3, 34
    sx, sy = width / GRID_W, height / GRID_H
    sheet = Image.new("RGB", (columns * width + (columns - 1) * 10, ((len(picked) + columns - 1) // columns) * (height + caption + 10)), "white")
    draw, font, heat, out = ImageDraw.Draw(sheet), ImageFont.load_default(14), colormaps["inferno"], []
    rect = lambda x, y, r0, r1, c0, c1, colour: draw.rectangle([x + c0 * sx, y + caption + r0 * sy, x + c1 * sx, y + caption + r1 * sy], outline=colour, width=3)  # noqa: E731
    for i, look in enumerate(picked):
        frame = iio.imread(run_dirs[look["video"]] / "video.mp4", index=4 * look["slot"] - 1)
        grey = np.asarray(Image.fromarray(frame).convert("L").resize((width, height)), float)[..., None] / 255
        if scan:
            s = look["scores"].float()
            s = (s - s.min()) / (s.max() - s.min()).clamp_min(1e-9)
            a = torch.where(masks, s[:, None], torch.tensor(0.0)).max(0).values.view(GRID_H, GRID_W).numpy()
            r, c, h, w = where[int(look["scores"].float().argmax())]
            inside = bool(look["box"][r + h // 2, c + w // 2])
        else:
            a = look["attention"].float().numpy()
            a = a / max(a.max(), 1e-9)
            inside = bool(look["box"].flatten()[int(look["attention"].float().flatten().argmax())])
        a = np.asarray(Image.fromarray(a.astype(np.float32)).resize((width, height), Image.BILINEAR))
        tile = (0.45 * grey + 0.55 * heat(a)[..., :3]) * 255
        x, y = (i % columns) * (width + 10), (i // columns) * (height + caption + 10)
        sheet.paste(Image.fromarray(tile.clip(0, 255).astype(np.uint8)), (x, y + caption))
        rows, cols = look["box"].any(1).nonzero().squeeze(1), look["box"].any(0).nonzero().squeeze(1)
        rect(x, y, int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1, (0, 200, 120))
        if scan:
            rect(x, y, r, r + h, c, c + w, (255, 255, 255))
        n = next((k for name, k in numbers.items() if name == look["video"]), None)
        what = "its most suspicious box centred" if scan else "brightest patch"
        draw.text((x, y + 2), f"{'#' + str(n) + ' ' if n else ''}{look['video']}"[:50], fill=(16, 20, 24), font=font)
        draw.text((x, y + 18), f"frames {4 * look['slot'] - 3}-{4 * look['slot']}: {what} {'inside' if inside else 'outside'} the label",
                  fill=(0, 140, 80) if inside else (200, 40, 40), font=font)
        out.append({"video": look["video"], "n": n, "inside": inside})
    sheet.save(OUT / "frame_looks.png")
    return {"file": "frame_looks.png", "examples": out, "detector": best, "scanner": scan}


def page():
    """index.html from page.html: the block x time map and the stream curves (stream_table), the group detectors
    (group_models) and the per-video results (<name>.json)."""
    data = {
        "step": STEP,
        "videos": numbered([json.loads(p.read_text()) for p in OUT.glob("*.json")]),
        "stream": stream_table(),
        "bags": group_models(),
        "frames": frame_model(),
        "reviewed": REVIEWED,
    }
    notes = json.loads(LABEL_NOTES.read_text()) if LABEL_NOTES.exists() else {}
    for v in data["videos"]:  # Claude's reason for the label, while the user has not checked it yet
        note = notes.get(v["name"], notes.get(v["name"].split(" ")[0]))
        if note and v["n"] > REVIEWED:
            v["note"] = note
    data["bag_details"] = group_details(data["bags"])
    if data["frames"]:
        data["frames"]["looks"] = frame_looks(data["frames"]["best"])
    for v in data["videos"]:  # each video as a script: the artifact frame lets scripts load, not fetch() or range requests
        mp4, js = OUT / v["file"], OUT / "js" / f'{v["file"]}.js'
        if not js.exists() or js.stat().st_mtime < mp4.stat().st_mtime:
            js.parent.mkdir(exist_ok=True)
            small = js.with_suffix(".tmp.mp4")  # smaller copy: the artifact holds at most 256 MiB
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-c:v", "libx264", "-crf", "28", "-preset", "slow",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(small)], check=True)
            js.write_text(f'__video({json.dumps(v["file"])}, "data:video/mp4;base64,{base64.b64encode(small.read_bytes()).decode()}");\n')
            small.unlink()
    template = Path(__file__).with_name("page.html").read_text()
    (OUT / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))


def draw_labels_only(remote, prompts: dict):
    """Page entries with labels and an empty detector half (detector data not built yet)."""
    for stem, group, value in remote:
        if (OUT / f"{stem}.json").exists():
            continue
        label = {"events": value.get("events", []), "ignore": value.get("ignore", [])} if isinstance(value, dict) else {"events": [], "ignore": []}
        decision = value if isinstance(value, str) and value != "clean" else None
        frames = iio.imread(scan.GROUPS[group][1] / stem / f"seed{scan.SEED}" / "video.mp4")
        maps = torch.zeros(frame_to_t(len(frames) - 1) + 1, GRID_H, GRID_W)
        file = f"{stem}.mp4".lstrip("_")  # the artifact server reserves names starting with "_"
        iio.imwrite(OUT / file, render(frames, maps, label, f"{stem} (detector map: not built yet)"), fps=8, codec="libx264")
        (OUT / f"{stem}.json").write_text(json.dumps({"name": stem, "file": file, "group": GROUP_NAMES[group],
                                                      "prompt": prompts.get(stem, ""), "auc": None, "decision": decision,
                                                      "remote": True, **label}))
        print(f"[{stem}] saved (labels only)", flush=True)


def labels_first(redo: list[str]):
    """Quick pass for checking labels: every labelled video without a page entry yet gets one with its labels
    and an empty detector half; entries with a detector map are kept, except those in redo (relabelled by the
    user), which are redrawn with their new labels. Rerun main() for the maps."""
    for p in OUT.glob("*.json"):
        entry = json.loads(p.read_text())
        if entry["name"].split(" ")[0] in redo:
            p.unlink(), (OUT / entry["file"]).unlink(missing_ok=True), (OUT / "js" / f'{entry["file"]}.js').unlink(missing_ok=True)
    shown = {json.loads(p.read_text())["name"].split(" ")[0] for p in OUT.glob("*.json") if not json.loads(p.read_text()).get("remote")}
    for p in OUT.glob("*.json"):  # labels may have changed since: redraw every labels-only entry
        if json.loads(p.read_text()).get("remote"):
            p.unlink(), p.with_suffix(".mp4").unlink(missing_ok=True)
    return labels_only(shown)


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--labels" in sys.argv:  # labels of every video now, detector maps later; stems after --labels are redrawn
        prompts = {p["id_stem"]: p["prompt"] for p in json.loads((SOURCE / "prompts/phyground.json").read_text())}
        draw_labels_only(labels_first(sys.argv[sys.argv.index("--labels") + 1:]), prompts)
        return page()
    scan.build_missing()  # datasets of newly recorded or relabelled scan videos
    prompts = {p["id_stem"]: p["prompt"] for p in json.loads((SOURCE / "prompts/phyground.json").read_text())}
    videos = [s for s in sources() if ready(s[0])]
    rows = {}
    for video, _, _, _, _ in videos:
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        r = relative.training_rows(video)
        rows[video] = (best_features(video, r), video.positive[r], video.data["moving"][r] & ~video.positive[r])
    waiting = pending()
    remote = labels_only({v.stem for v, *_ in videos} | {stem for stem, *_ in waiting})
    keep = {f"{v.name.replace(' ', '_')}.json" for v, *_ in videos} | {f"{stem}.json" for stem, *_ in waiting + remote}
    remote_names = {f"{stem}.json" for stem, *_ in remote}
    for old in OUT.glob("*.json"):  # videos no longer labelled (excluded) leave the page; arrived recordings get their map
        if old.name not in keep or (old.name not in remote_names and json.loads(old.read_text()).get("remote")):
            old.unlink(), old.with_suffix(".mp4").unlink(missing_ok=True)
    for video, labels, run_dir, projection, _ in videos:
        name = video.name.replace(" ", "_")
        if (OUT / f"{name}.json").exists():
            continue
        label = entry(video.stem, video.seed, labels)
        maps, auc = heat_maps(video, run_dir, projection, {v: t for v, t in rows.items() if v.stem != video.stem})
        frames = iio.imread(run_dir / "video.mp4")
        iio.imwrite(OUT / f"{name}.mp4", render(frames, maps, label, video.name), fps=8, codec="libx264")
        group = "first scenes" if labels == FIRST_LABELS else GROUP_NAMES[video.group]
        (OUT / f"{name}.json").write_text(json.dumps({"name": video.name, "file": f"{name}.mp4", "group": group,
                                                      "prompt": prompts.get(video.stem, ""), "auc": auc, **label}))
        print(f"[{video.name}] saved, AUROC {auc}", flush=True)
    for stem, group, note in waiting:  # trained on every labelled video: none shares its scene
        if (OUT / f"{stem}.json").exists():
            continue
        video = Pending(stem, group, note)
        maps, _ = heat_maps(video, video.run_dir, None, rows)
        label = {"events": [], "ignore": []}
        iio.imwrite(OUT / f"{stem}.mp4", render(iio.imread(video.run_dir / "video.mp4"), maps, label, stem), fps=8, codec="libx264")
        (OUT / f"{stem}.json").write_text(json.dumps({"name": stem, "file": f"{stem}.mp4", "group": GROUP_NAMES[group],
                                                      "prompt": prompts.get(stem, ""), "auc": None, "decision": note, **label}))
        print(f"[{stem}] saved (waiting for a decision)", flush=True)
    draw_labels_only(remote, prompts)
    page()


if __name__ == "__main__":
    main()
