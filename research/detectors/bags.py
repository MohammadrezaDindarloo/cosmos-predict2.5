"""Group detector (multiple-instance learning): is a hallucination happening somewhere in this group of tokens?

A box's tokens are not all hallucinated (the object fills part of it), so tokens are not labelled one by one.
A group = every token of an event's box (data/labels.onset), read from HISTORY slots before the onset to its
end; label 1. Normal groups = the same box size and shape, the same number of slots, placed where nothing is
wrong (no event, ignore region or their neighbours there from slot 0 to the window's end), on about as many
moving-object tokens as the event's box; NEGATIVES of them per event, from the videos on the same side of the
split; label 0.
Model: per token, the activations at denoising step 20, blocks 4-24 (directions h/|h|, 6 x 256 numbers per slot)
-> one learned layer (WIDTH) -> a causal LSTM through the slots; attention over the group's tokens at the onset
slots (it learns which tokens matter) -> one score. Activations only: no pixels go in (pixels only choose where
the normal groups are placed).
Reference on the same groups: the per-token linear detector (blocks 4-24, normal = moving tokens), the group's
score = the mean of its top 10% tokens.
Scenes held out in the 5 folds of detectors/events (clean scenes held out too); AUROC of event groups vs normal
groups from new scenes, pooled over the folds.

    python -m research.detectors.bags [--seed N]     # GPU
Output: outputs/research/results/bags/groups_seed<N>.csv (every test group, its scores)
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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = torch.nn.Sequential(torch.nn.Linear(len(four.STREAM_BLOCKS) * 256, WIDTH), torch.nn.LayerNorm(WIDTH), torch.nn.GELU(), torch.nn.Dropout(0.3))
        self.lstm = torch.nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.attention = torch.nn.Sequential(torch.nn.Linear(WIDTH, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        self.head = torch.nn.Linear(WIDTH, 1)

    def forward(self, x: torch.Tensor, onset_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x (tokens, slots, 1536) -> group score, attention weight per token and onset slot."""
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
                end = rng.randrange(max(length, onset_slots), 24)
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


def train(train_groups: list, seed: int = 0) -> Detector:
    torch.manual_seed(seed)
    model = Detector().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = sum(g["label"] for g in train_groups)
    weight = torch.tensor((len(train_groups) - pos) / pos, device=DEVICE)
    order = random.Random(seed)
    for _ in range(EPOCHS):
        for g in order.sample(train_groups, len(train_groups)):
            score, _ = model(tokens(g).to(DEVICE), g["onset"])
            loss = F.binary_cross_entropy_with_logits(score, torch.tensor(float(g["label"]), device=DEVICE), pos_weight=weight)
            opt.zero_grad(), loss.backward(), opt.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="the model's start and the order of training (the groups stay the same)")
    args = parser.parse_args()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, labels, _, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.labels = labels
        video.left_out = torch.cat([torch.zeros(1, 44, 80, dtype=torch.bool), near(video)])  # slot 0 never left out
        videos.append(video)
    rows = []
    for k, held_out in enumerate(by_event.folds(videos)):
        rng = random.Random(k)
        train_videos = [v for v in videos if v.stem not in held_out]
        test_videos = [v for v in videos if v.stem in held_out and not v.name.startswith(("balls", "domino"))]
        train_groups = groups(train_videos, [v for v in train_videos if v.positive.any()], rng)
        test_groups = groups(test_videos, [v for v in test_videos if v.positive.any()], rng)
        model = train(train_groups, args.seed)
        probe = checks.fit(lambda v, r=slice(None): checks.directions(v, STEP, four.STREAM_BLOCKS, r), train_videos)
        with torch.no_grad():
            for g in test_groups:
                x = tokens(g)
                score, _ = model(x.to(DEVICE), g["onset"])
                linear = probe(x[:, -g["onset"] :].reshape(-1, x.shape[-1]).float())
                rows.append({"fold": k, "video": g["video"].name, "event": g["event"], "label": g["label"], "tokens": x.shape[0],
                             "moving share": g["moving share"], "lstm + attention": float(score),
                             "linear, top 10%": float(linear.topk(max(1, len(linear) // 10)).values.mean())})
        print(f"fold {k}: {sum(g['label'] for g in train_groups)} event groups for training, {len(train_groups)} in all; "
              f"{sum(g['label'] for g in test_groups)} to test, {len(test_groups)} in all", flush=True)
        four.write_csv(rows, OUT / f"groups_seed{args.seed}.csv")
    y = torch.tensor([r["label"] == 1 for r in rows])
    print(f"{int(y.sum())} event groups vs {int((~y).sum())} normal groups (new scenes, held out)", flush=True)
    print("moving share: events", round(float(torch.tensor([r["moving share"] for r in rows])[y].mean()), 3),
          "normal", round(float(torch.tensor([r["moving share"] for r in rows])[~y].mean()), 3), flush=True)
    for name in ["lstm + attention", "linear, top 10%"]:
        print(f"AUROC {name}: {auroc(torch.tensor([r[name] for r in rows]), y):.3f}", flush=True)


if __name__ == "__main__":
    main()
