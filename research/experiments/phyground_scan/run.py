"""PhyGround scan: generate videos only (no activations) to find which inputs hallucinate.

Stage 1 of 2. Inputs are taken in order of PhyGround's human "persistence" score for their own
Cosmos-2B video (lowest first = objects most often vanish / appear / change), skipping the 5 we
already ran in experiments/phyground. One seed each. Inputs that hallucinate here are labelled and
then generated again with the same seed while recording activations (stage 2): same seed -> same video.

    source cosmos_env.sh
    python -m research.experiments.phyground_scan.run     # 50 videos, ~12 min and ~1 MB each; skips finished ones

Output: outputs/research/phyground_scan/<stem>/seed0/video.mp4 and <stem>/prompt.txt
"""

import json
from pathlib import Path

from cosmos_oss.init import init_environment

from research.experiments.phyground.run import INPUTS as ALREADY_RUN
from research.experiments.phyground.run import SOURCE
from research.probe.pipeline import generate, load_frame, load_pipeline, save_video

OUT = Path("outputs/research/phyground_scan")
COUNT = 50
SEED = 0


def lowest_persistence(count: int) -> list[str]:
    ranked = json.loads((SOURCE / "cosmos2b_persistence_rank.json").read_text())  # sorted, lowest first
    return [r["video"] for r in ranked if r["video"] not in ALREADY_RUN][:count]


def main():
    init_environment()
    prompts = {p["id_stem"]: p["prompt"] for p in json.loads((SOURCE / "prompts/phyground.json").read_text())}
    pipe = load_pipeline()
    for i, stem in enumerate(lowest_persistence(COUNT)):
        run_dir = OUT / stem / f"seed{SEED}"
        if (run_dir / "video.mp4").exists():
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir.parent / "prompt.txt").write_text(prompts[stem] + "\n")
        frame = load_frame(SOURCE / "first_images" / f"{stem}.jpg")
        save_video(generate(pipe, frame, prompts[stem], seed=SEED), run_dir / "video")
        print(f"[{i + 1}/{COUNT} {stem} seed {SEED}] saved", flush=True)


if __name__ == "__main__":
    main()
