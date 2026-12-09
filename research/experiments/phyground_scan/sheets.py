"""Contact sheets for the scan: 8 evenly spaced frames of every finished video, to spot hallucinations.

    python -m research.experiments.phyground_scan.sheets
Writes outputs/research/phyground_scan/sheets/<rank>_<stem>.jpg (rank = order in the scan)
"""

import imageio.v3 as iio
from PIL import Image, ImageDraw

from research.experiments.phyground_scan.run import COUNT, OUT, SEED, lowest_persistence

FRAMES = [0, 12, 24, 36, 48, 60, 76, 92]
TILE_W, TILE_H = 480, 264


def sheet(video_path, title: str) -> Image.Image:
    out = Image.new("RGB", (TILE_W * 4, TILE_H * 2 + 20), "white")
    draw = ImageDraw.Draw(out)
    draw.text((4, 4), title, fill="black")
    for i, f in enumerate(FRAMES):
        tile = Image.fromarray(iio.imread(video_path, index=f)).resize((TILE_W, TILE_H))
        ImageDraw.Draw(tile).text((6, 6), f"frame {f}", fill="yellow")
        out.paste(tile, ((i % 4) * TILE_W, 20 + (i // 4) * TILE_H))
    return out


def main():
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    for rank, stem in enumerate(lowest_persistence(COUNT), 1):
        video = OUT / stem / f"seed{SEED}" / "video.mp4"
        target = OUT / "sheets" / f"{rank:02d}_{stem}.jpg"
        if video.exists() and not target.exists():
            prompt = (OUT / stem / "prompt.txt").read_text().strip()
            sheet(video, f"{rank:02d} {stem}: {prompt[:200]}").save(target, quality=85)


if __name__ == "__main__":
    main()
