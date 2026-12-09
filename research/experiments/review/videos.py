"""Review videos: every labelled video with our labels next to the detector's map, frame by frame.

Left:  the generated video with our labels: a green box (and its type) on the frames of each event, and a
       grey region where the video stays wrong afterwards (left out of training and testing).
Right: the same frames, red where the direction detector (denoising step 20) finds a token more unusual
       than 99% of the normal moving objects it was trained with. The detector never saw this video:
       a four-step video is scored by a detector trained on the other 7; a scan video by one trained on
       every other video, so never on its scene.
Below: a timeline of the whole video, the share of each frame's tokens that are red, with our labelled
       frames shaded (green: hallucination, grey: left out) and a cursor at the current frame.

    python -m research.experiments.review.videos      # CPU only, about 1 min per video
Output: outputs/research/review/<name>.mp4 (8 fps, half size), <name>.json (labels, AUROC) and index.html,
a page that explains the detector and shows all of them (template: page.html here).
"""

import csv
import json
import shutil
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from research.experiments.four_steps import analyze as four
from research.experiments.four_steps.dataset import DIM
from research.experiments.four_steps.dataset import LABELS as FOUR_LABELS
from research.experiments.four_steps.run import OUT as FOUR_OUT
from research.experiments.phyground.labels import entry
from research.experiments.phyground.run import SOURCE
from research.experiments.phyground_scan import analyze as scan
from research.experiments.phyground_scan.record import LABELS as SCAN_LABELS
from research.experiments.phyground_scan.record import RECORDED
from research.experiments.step_sweep.run import BLOCKS
from research.probe.recorder import random_projection
from research.probe.token_grid import GRID_H, GRID_W, PIXELS_PER_TOKEN, frame_to_t

OUT = FOUR_OUT.parent / "review"
STEP = 20
SCALE = 2  # panels at half size: 640 x 352
FONT = ImageFont.load_default(size=15)
GREEN, GREY, RED = (0, 200, 120), (150, 150, 150), (240, 40, 40)
FLAG = 0.99  # red: more unusual than 99% of the training videos' normal moving-object tokens
STRIP = 80  # timeline height in pixels


def sources():
    """(video, labels file, recording folder, projection or None, training videos) for every labelled video."""
    old = four.load_videos()
    new = [scan.ScanVideo(p.name.removesuffix(f"_seed{scan.SEED}.pt")) for p in sorted(scan.DATASET.glob("*.pt"))]
    projection = random_projection(DIM, seed=0)
    for v in old:
        yield v, FOUR_LABELS, FOUR_OUT / v.stem / f"seed{v.seed}", projection, [o for o in old if o is not v]
    for v in new:
        yield v, SCAN_LABELS, RECORDED / v.stem / f"seed{v.seed}", None, old + [o for o in new if o is not v]


def heat_maps(video, run_dir, projection, train) -> tuple[torch.Tensor, float | None]:
    """(T, H, W) share of the training videos' moving-object tokens each token beats (slot 0 = input: 0),
    and the video's AUROC, hallucinated vs moving-object tokens (None for a clean video)."""
    x = torch.cat([v.traj(STEP)[v.labelled()] for v in train])
    score = four.fit_direction(x, torch.cat([v.positive[v.labelled()] for v in train]), four.STREAM_BLOCKS)
    reference = torch.cat([score(v.traj(STEP)[v.data["moving"]]) for v in train]).sort().values
    auc = scan.against(score(video.traj(STEP)), video, "moving") if video.positive.any() else None
    acts = torch.load(run_dir / "activations.pt", mmap=True)["activations"]
    maps = torch.zeros(acts[(STEP, 0)].shape[0], GRID_H, GRID_W)
    for t in range(1, len(maps)):
        z = torch.stack([acts[(STEP, b)][t].flatten(0, 1).float() for b in BLOCKS], 1)
        z = z @ projection if projection is not None else z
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


def page():
    """index.html from page.html: the per-video results (<name>.json), the four-step summary and the map figure."""
    detectors = [r for r in csv.DictReader((four.ANALYSIS / "detectors.csv").open()) if r["detector"] == "direction"]
    data = {
        "step": STEP,
        "videos": [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))],
        "by_step": [{k: (float(v) if k != "detector" else v) for k, v in r.items()} for r in detectors],
    }
    for figure in ["fig5_maps.png"]:
        shutil.copy(four.ANALYSIS / figure, OUT / figure)
    template = Path(__file__).with_name("page.html").read_text()
    (OUT / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))


def main():
    torch.set_num_threads(8)  # leave cores for the generation run
    OUT.mkdir(parents=True, exist_ok=True)
    scan.build_missing()  # datasets of newly recorded or relabelled scan videos
    prompts = {p["id_stem"]: p["prompt"] for p in json.loads((SOURCE / "prompts/phyground.json").read_text())}
    for video, labels, run_dir, projection, train in sources():
        name = video.name.replace(" ", "_")
        if (OUT / f"{name}.json").exists():  # delete it to render the video again (e.g. after a label change)
            continue
        label = entry(video.stem, video.seed, labels)
        maps, auc = heat_maps(video, run_dir, projection, train)
        frames = iio.imread(run_dir / "video.mp4")
        iio.imwrite(OUT / f"{name}.mp4", render(frames, maps, label, video.name), fps=8, codec="libx264")
        scene = "seen" if labels == FOUR_LABELS else "new"  # four-step: the same scene's other seeds were in training
        (OUT / f"{name}.json").write_text(json.dumps({"name": video.name, "file": f"{name}.mp4", "scene": scene,
                                                      "prompt": prompts.get(video.stem, ""), "auc": auc, **label}))
        print(f"[{video.name}] saved, AUROC {auc}", flush=True)
    page()


if __name__ == "__main__":
    main()
