"""Group detector (multiple-instance learning): is a hallucination happening somewhere in this group of tokens?

A box's tokens are not all hallucinated (the object fills part of it), so tokens are not labelled one by one.
A group = every token of an event's box (data/labels.onset), read from HISTORY slots before the onset to its
end; label 1. Normal groups = the same box size and shape at the same slots (so the moment in the video, e.g.
next to the input frame, tells nothing), placed where nothing is wrong (no event, ignore region or their
neighbours there from slot 0 to the window's end), on about as many moving-object tokens as the event's box;
NEGATIVES of them per event, from the videos on the same side of the split; label 0.
Model: per token, the activations at denoising step 20, blocks 4-24 (directions h/|h|, 6 x 256 numbers per slot)
-> one learned layer (WIDTH) -> a causal LSTM through the slots; attention over the group's tokens at the onset
slots (it learns which tokens matter) -> one score. Activations only: no pixels go in (pixels only choose where
the normal groups are placed).
Reference on the same groups: the per-token linear detector (blocks 4-24, normal = moving tokens), the group's
score = the mean of its top 10% tokens.
With --input writes (after the block x time map, detectors/stream_map): per token, what the middle blocks
WRITE_BLOCKS write into the stream (h(n) - h(n-1): direction and size relative to the stream, 257 numbers per
block), from AROUND slots before the onset to AROUND after (the onset's -8..+8 frames; it sees a little of the
future), attention over every token and slot of that window. Normal groups are clean through that window too.
Scenes held out in the 5 folds of detectors/events (clean scenes held out too); AUROC of event groups vs normal
groups from new scenes, pooled over the folds.

    python -m research.detectors.bags [--input writes [--after A]] [--seed N]     # GPU
Output: outputs/research/results/bags/groups_seed<N>.csv, groups_writes[_after<A>]_seed<N>.csv (every test group, its scores)
"""

import argparse
import random

import torch
import torch.nn.functional as F

from research.data.labels import event_mask, events, onset
from research.data.paths import RESULTS
from research.data.tokens import MOVING_FRACTION
from research.detectors import checks, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.boxes import near
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import auroc

OUT = RESULTS / "bags"
HISTORY = 3  # token slots (12 frames) read before the onset
NEGATIVES = 8  # normal groups per event
TRIES = 600  # random placements tried per event
WIDTH = 64
EPOCHS = 30
WRITE_BLOCKS = [6, 8, 10, 12, 14, 16, 18, 20]  # middle blocks (stream_map: the signal peaks in blocks 10-12)
AROUND = 2  # token slots before the onset and, by default, after it (8 frames)
CAP = 384  # tokens per training group (a random fixed subset of large boxes; every token at test)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Detector(torch.nn.Module):
    def __init__(self, inputs: int = len(four.STREAM_BLOCKS) * 256):
        super().__init__()
        self.mix = torch.nn.Sequential(torch.nn.Linear(inputs, WIDTH), torch.nn.LayerNorm(WIDTH), torch.nn.GELU(), torch.nn.Dropout(0.3))
        self.lstm = torch.nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.attention = torch.nn.Sequential(torch.nn.Linear(WIDTH, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        self.head = torch.nn.Linear(WIDTH, 1)

    def forward(self, x: torch.Tensor, onset_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x (tokens, slots, inputs) -> group score, attention weight per token and pooled slot (the last onset_slots)."""
        out, _ = self.lstm(self.mix(x.float()))
        h = out[:, -onset_slots:].reshape(-1, WIDTH)
        weight = torch.softmax(self.attention(h).squeeze(1), 0)
        return self.head((weight[:, None] * h).sum(0)).squeeze(), weight


def window(e: dict) -> tuple[slice, slice, int, int]:
    """Rows, columns, first and last slot (grid slots, 0 = input frame) of an event's group."""
    box = event_mask(onset(e))
    slots = box.any((1, 2)).nonzero().squeeze(1)
    rows, cols = box.any((0, 2)).nonzero().squeeze(1), box.any((0, 1)).nonzero().squeeze(1)
    last = int(slots[-1])
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1), max(int(slots[0]) - HISTORY, 0), last


def moving_share(v, rows, cols, first_onset, last) -> float:
    m = v.g["motion"][first_onset - 1 : last, rows, cols, 0] > MOVING_FRACTION  # motion has no slot 0
    return float(m.float().mean())


def groups(videos: list, positives: list, rng: random.Random, after: int = 0) -> list[dict]:
    """The event groups of `positives` and, for each, NEGATIVES normal groups from `videos` (nothing wrong there
    from slot 0 to `after` slots past the window)."""
    out = []
    for v in positives:
        for i, e in enumerate(events(v.stem, v.seed, v.labels)):
            rows, cols, first, last = window(e)
            onset_slots = int(event_mask(onset(e)).any((1, 2)).sum())
            share = moving_share(v, rows, cols, last - onset_slots + 1, last)
            out.append({"video": v, "event": i, "rows": rows, "cols": cols, "first": first, "last": last, "onset": onset_slots,
                        "label": 1, "moving share": share})
            h, w, length = rows.stop - rows.start, cols.stop - cols.start, last - first
            candidates = []
            for _ in range(TRIES):
                c = rng.choice(videos)
                end = last  # the same moment as the event
                r0, c0 = rng.randrange(0, 44 - h + 1), rng.randrange(0, 80 - w + 1)
                r, k = slice(r0, r0 + h), slice(c0, c0 + w)
                if c.left_out[: end + after + 1, r, k].any():  # anything wrong there from slot 0 to past the window
                    continue
                candidates.append((abs(moving_share(c, r, k, end - onset_slots + 1, end) - share), c, r, k, end))
            candidates.sort(key=lambda x: x[0])
            for _, c, r, k, end in candidates[:NEGATIVES]:
                out.append({"video": c, "event": -1, "rows": r, "cols": k, "first": end - length, "last": end, "onset": onset_slots,
                            "label": 0, "moving share": moving_share(c, r, k, end - onset_slots + 1, end)})
    return out


def tokens(g: dict) -> torch.Tensor:
    """(tokens, slots, 1536) activations of a group."""
    x = g["video"].g["x"][g["first"] : g["last"] + 1, g["rows"], g["cols"]]  # (slots, h, w, 6, 256)
    return x.flatten(3).flatten(1, 2).transpose(0, 1)


def writes(g: dict, after: int = AROUND) -> torch.Tensor:
    """(tokens, AROUND + 1 + after slots at most, blocks * 257): what WRITE_BLOCKS write around the group's onset,
    from AROUND slots before its first onset slot to `after` slots after it."""
    anchor = g["last"] - g["onset"] + 1
    first, last = max(anchor - AROUND, 0), min(anchor + after, 23)
    acts = torch.load(g["video"].run_dir / "activations.pt", mmap=True)["activations"]
    out = []
    for b in WRITE_BLOCKS:
        w = (acts[(STEP, b)][first : last + 1, g["rows"], g["cols"]].float() - acts[(STEP, b - 1)][first : last + 1, g["rows"], g["cols"]].float()).flatten(1, 2)
        h = acts[(STEP, b)][first : last + 1, g["rows"], g["cols"]].float().flatten(1, 2)
        size = w.norm(dim=-1, keepdim=True)
        out.append(torch.cat([w / size.clamp_min(1e-6), size / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)], -1))
    return torch.cat(out, -1).transpose(0, 1).half()  # (tokens, slots, features)


def train(train_groups: list, seed: int = 0, inputs=None, read=None) -> Detector:
    """read(g) -> (tokens, slots, features) and the number of last slots to pool; the default reads the stream."""
    read = read or (lambda g: (tokens(g), g["onset"]))
    torch.manual_seed(seed)
    model = (Detector(inputs) if inputs else Detector()).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = sum(g["label"] for g in train_groups)
    weight = torch.tensor((len(train_groups) - pos) / pos, device=DEVICE)
    order = random.Random(seed)
    for _ in range(EPOCHS):
        for g in order.sample(train_groups, len(train_groups)):
            x, pool = read(g)
            score, _ = model(x.to(DEVICE), pool)
            loss = F.binary_cross_entropy_with_logits(score, torch.tensor(float(g["label"]), device=DEVICE), pos_weight=weight)
            opt.zero_grad(), loss.backward(), opt.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="the model's start and the order of training (the groups stay the same)")
    parser.add_argument("--input", choices=["stream", "writes"], default="stream", help="the stream at 6 blocks up to the onset, or what the middle blocks write around it")
    parser.add_argument("--after", type=int, default=AROUND, help="with --input writes: slots read after the first onset slot (0 = live, no future)")
    args = parser.parse_args()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, labels, run_dir, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.labels, video.run_dir = labels, run_dir
        video.left_out = torch.cat([torch.zeros(1, 44, 80, dtype=torch.bool), near(video)])  # slot 0 never left out
        videos.append(video)
    rows = []
    for k, held_out in enumerate(by_event.folds(videos)):
        rng = random.Random(k)
        train_videos = [v for v in videos if v.stem not in held_out]
        test_videos = [v for v in videos if v.stem in held_out and not v.name.startswith(("balls", "domino"))]
        after = args.after if args.input == "writes" else 0
        train_groups = groups(train_videos, [v for v in train_videos if v.positive.any()], rng, after)
        test_groups = groups(test_videos, [v for v in test_videos if v.positive.any()], rng, after)
        if args.input == "writes":
            cut = random.Random(k)
            cached = {}
            for i, g in enumerate(train_groups):  # read once: every epoch reuses them
                x = writes(g, args.after)
                cached[i] = x[torch.tensor(sorted(cut.sample(range(len(x)), CAP)))] if len(x) > CAP else x
                g["index"] = i
            model = train(train_groups, args.seed, len(WRITE_BLOCKS) * 257, lambda g: (cached[g["index"]], cached[g["index"]].shape[1]))
        else:
            model = train(train_groups, args.seed)
            probe = checks.fit(lambda v, r=slice(None): checks.directions(v, STEP, four.STREAM_BLOCKS, r), train_videos)
        with torch.no_grad():
            for g in test_groups:
                x = writes(g, args.after) if args.input == "writes" else tokens(g)
                score, _ = model(x.to(DEVICE), x.shape[1] if args.input == "writes" else g["onset"])
                row = {"fold": k, "video": g["video"].name, "event": g["event"], "label": g["label"], "tokens": x.shape[0],
                       "moving share": g["moving share"], "lstm + attention": float(score)}
                if args.input == "stream":
                    linear = probe(x[:, -g["onset"] :].reshape(-1, x.shape[-1]).float())
                    row["linear, top 10%"] = float(linear.topk(max(1, len(linear) // 10)).values.mean())
                rows.append(row)
        print(f"fold {k}: {sum(g['label'] for g in train_groups)} event groups for training, {len(train_groups)} in all; "
              f"{sum(g['label'] for g in test_groups)} to test, {len(test_groups)} in all", flush=True)
        name = "" if args.input == "stream" else "_writes" if args.after == AROUND else f"_writes_after{args.after}"
        four.write_csv(rows, OUT / f"groups{name}_seed{args.seed}.csv")
    y = torch.tensor([r["label"] == 1 for r in rows])
    print(f"{int(y.sum())} event groups vs {int((~y).sum())} normal groups (new scenes, held out)", flush=True)
    print("moving share: events", round(float(torch.tensor([r["moving share"] for r in rows])[y].mean()), 3),
          "normal", round(float(torch.tensor([r["moving share"] for r in rows])[~y].mean()), 3), flush=True)
    for name in [n for n in ["lstm + attention", "linear, top 10%"] if n in rows[0]]:
        print(f"AUROC {name}: {auroc(torch.tensor([r[name] for r in rows]), y):.3f}", flush=True)


if __name__ == "__main__":
    main()
