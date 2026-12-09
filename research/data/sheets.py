"""Screening sheets: frames of a generated video in one image, for labelling by eye.

    python -m research.data.sheets VIDEO.mp4 OUT.jpg                       # every 4th frame, 6 per row
    python -m research.data.sheets VIDEO.mp4 OUT.jpg --frames 24-40 --step 2 --grid --cols 3
--grid draws pixel coordinates (lines every 100 px of the 1280 x 704 video) to read label boxes off.
"""

import argparse

import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont

FONT = ImageFont.load_default(size=22)


def sheet(video: str, frames: range, cols: int, width: int, grid: bool) -> Image.Image:
    images = iio.imread(video)
    tiles = []
    for f in frames:
        if f >= len(images):
            break
        tile = Image.fromarray(images[f])
        draw = ImageDraw.Draw(tile)
        if grid:
            for x in range(100, tile.width, 100):
                draw.line((x, 0, x, tile.height), fill=(255, 255, 0) if x % 500 else (255, 0, 0), width=1)
                draw.text((x + 3, 3), str(x), fill="yellow", font=FONT, stroke_width=2, stroke_fill="black")
            for y in range(100, tile.height, 100):
                draw.line((0, y, tile.width, y), fill=(255, 255, 0) if y % 500 else (255, 0, 0), width=1)
                draw.text((3, y + 3), str(y), fill="yellow", font=FONT, stroke_width=2, stroke_fill="black")
        tile = tile.resize((width, round(tile.height * width / tile.width)))
        ImageDraw.Draw(tile).text((6, tile.height - 30), f"f{f}", fill="white", font=FONT, stroke_width=3, stroke_fill="black")
        tiles.append(tile)
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols - 1) * 4, rows * h + (rows - 1) * 4), "white")
    for i, tile in enumerate(tiles):
        out.paste(tile, ((i % cols) * (w + 4), (i // cols) * (h + 4)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("out")
    parser.add_argument("--frames", default="0-92", help="first-last")
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    first, last = map(int, args.frames.split("-"))
    width = 1800 // args.cols if args.grid else 1920 // args.cols
    sheet(args.video, range(first, last + 1, args.step), args.cols, width, args.grid).save(args.out, quality=88)


if __name__ == "__main__":
    main()
