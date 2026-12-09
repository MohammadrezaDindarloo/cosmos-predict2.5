"""Where everything lives on disk (git-ignored, under outputs/research/).

    data/        the dataset: keep it safe (labels themselves are in git: research/data/labels/)
        sources/phyground/          PhyGround inputs: first images, prompts, human scores (CC-BY-4.0)
        screening/<stem>/seed0/     generated videos screened by eye (no activations)
        recordings/first_scenes/    balls + domino, 4 seeds, all 28 blocks at full size (2048)
        recordings/scan/            PhyGround inputs labelled hallucinated or clean, 256-dim
        recordings/cluster/         recordings collected from the clusters
        tokens/<stem>_seed<k>.pt    token datasets built from recordings + labels (data/tokens.py)
    results/     detector and analysis outputs (csv, figures, review page)
    cache/       features derived from data/, rebuilt on demand
    archive/     early experiments (pilot, locality test, bridge banana, four pears, step sweep)
"""

from pathlib import Path

ROOT = Path("outputs/research")
DATA = ROOT / "data"
SOURCE = DATA / "sources" / "phyground"
SCREENING = DATA / "screening"
RECORDINGS = DATA / "recordings"
FIRST_SCENES = RECORDINGS / "first_scenes"
SCAN = RECORDINGS / "scan"
CLUSTER = RECORDINGS / "cluster"
TOKENS = DATA / "tokens"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
ARCHIVE = ROOT / "archive"
LABELS = Path(__file__).with_name("labels")  # in git
