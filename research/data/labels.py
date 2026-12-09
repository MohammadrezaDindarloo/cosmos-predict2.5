"""Our hallucination labels as token masks.

A labels file maps stem -> "seed<k>" -> one of
    "clean"
    [event, ...]                                   (first-pass format, labels.json here)
    {"events": [event, ...], "ignore": [region, ...]}
event:  type, frames [first, last], pixel box (x0, y0, x1, y1) in the 1280 x 704 video, description
region: frames and box where the video is unreliable (e.g. a duplicated object that persists):
        neither hallucinated nor normal, so those tokens are left out of the analysis.
"""

import json
from pathlib import Path

import torch

from research.probe.token_grid import GRID_H, GRID_T, GRID_W, frame_to_t, pixel_box_to_tokens

LABELS = Path(__file__).with_name("labels") / "early.json"  # first PhyGround run (archive/phyground)


def entry(stem: str, seed: int, path: Path = LABELS) -> dict:
    label = json.loads(path.read_text())[stem][f"seed{seed}"]
    if label == "clean":
        return {"events": [], "ignore": []}
    return {"events": label, "ignore": []} if isinstance(label, list) else label


def events(stem: str, seed: int, path: Path = LABELS) -> list[dict]:
    """Labelled hallucinations of one video that have frames and a box ([] if clean)."""
    return [e for e in entry(stem, seed, path)["events"] if e["frames"] and e["box"]]


def event_mask(event: dict, all_slots: bool = False) -> torch.Tensor:
    """(T, H, W) bool: the event's box at its slots (or at every slot, to follow that place in time)."""
    mask = torch.zeros(GRID_T, GRID_H, GRID_W, dtype=torch.bool)
    h, w = pixel_box_to_tokens(*event["box"])
    t = slice(None) if all_slots else slice(frame_to_t(event["frames"][0]), frame_to_t(event["frames"][1]) + 1)
    mask[t, h, w] = True
    return mask


def token_labels(stem: str, seed: int, path: Path = LABELS) -> torch.Tensor:
    """(T-1, H, W) bool, True on hallucinated tokens. Slot 0 (the input image) is left out everywhere."""
    y = torch.zeros(GRID_T, GRID_H, GRID_W, dtype=torch.bool)
    for e in events(stem, seed, path):
        y |= event_mask(e)
    return y[1:]


def ignore_mask(stem: str, seed: int, path: Path = LABELS) -> torch.Tensor:
    """(T-1, H, W) bool, True where the video is unreliable and tokens should be left out."""
    mask = torch.zeros(GRID_T, GRID_H, GRID_W, dtype=torch.bool)
    for region in entry(stem, seed, path)["ignore"]:
        mask |= event_mask(region)
    return mask[1:]
