# Research: hallucination detection from Cosmos-Predict2.5 activations

Our own code lives here. **No file inside Cosmos (`cosmos_predict2/`, `packages/`) is modified**:
we import the pipeline and attach PyTorch forward hooks to the loaded network.

```
research/
├── probe/                 reusable building blocks
│   ├── pipeline.py        load the 2B model, prepare an input image, generate, save video
│   ├── recorder.py        BlockRecorder: record DiT block outputs (optionally 2048 -> 256 by a fixed random projection)
│   ├── prediction.py      PredictionRecorder: the model's guess of the final video at each step
│   ├── linear_probe.py    logistic-regression probe + AUROC (plain torch)
│   ├── detectors.py       trajectory detectors: direction, region (k-means), motion (BiLSTM)
│   └── token_grid.py      pixel <-> token mapping (1 token = 16x16 px x ~4 frames)
├── data/                  making the dataset: generate, record, label, build token datasets
│   ├── paths.py           where every file lives on disk (read this first)
│   ├── record.py          generate a video and record all 28 blocks at chosen steps (shared by every run)
│   ├── first_scenes.py    balls + domino, seeds 0-3, steps 1, 15, 20, 35 (recorded at 2048, compressed to 256)
│   ├── scan.py            stage 1: 50 PhyGround inputs, video only, for screening by eye
│   ├── scan_sheets.py     8-frame contact sheet per screened video
│   ├── scan_record.py     stage 2: the labelled scan inputs again, same seed, recorded (256-dim)
│   ├── cluster.py         the other 195 PhyGround inputs, sharded over the clusters
│   ├── labels/            OUR LABELS (in git): first_scenes.json, scan.json, early.json (first PhyGround run)
│   ├── labels.py          labels -> token masks (events, ignore regions)
│   └── tokens.py          recording + labels -> token dataset (hallucinated / moving / random tokens)
├── detectors/             detectors and analyses on the token datasets
│   ├── first_scenes.py    first detector tests on the 8 first-scene videos (+ Video, load_videos)
│   ├── scan.py            the direction detector on new scenes (leave-one-scene-out)
│   ├── shortcut.py        audit: do pixel cues (motion, place, time) explain the detector?
│   ├── relative.py        now / past / input frame / neighbours / motion features, leave-one-scene-out
│   ├── lstm.py            causal LSTM over time vs the simple detectors, 5 scene-group folds
│   ├── checks.py          block sets, denoising steps, same-scene seeds, classifier numbers
│   ├── videos.py          every labelled video with a token dataset (the set all analyses below use)
│   ├── events.py          per event and per video; the 5 scene-group folds (events.folds) used everywhere
│   ├── boxes.py           per-token detector judged on boxes: an event's box vs the same box elsewhere
│   ├── stream_map.py      block x time map: what each block writes, one detector per block and moment
│   ├── stream_curves.py   the stream followed through the whole video, event boxes vs normal moving boxes
│   ├── bags.py            group LSTM on a box (all its tokens through time) vs normal boxes, same size and moment
│   └── frames.py          the same group LSTM on whole frames: anywhere in the frame? where? over whole videos
├── views/                 figures and pages for people
│   ├── review/            review page: every labelled video with its label box and detector map
│   ├── stream_figure.py   activation change over blocks x time at a hallucination (3D figure)
│   ├── stream_movie.py    the same as a movie, one frame per video frame
│   └── first_scenes_figures.py
├── archive/               early experiments, kept runnable (see below)
├── cluster/               recording on the Slurm clusters (dmog, mlp), driven by their Claude Code agent
├── report/                one-page IEEE paper: the idea + locality test
└── literature/            survey of hallucination datasets, benchmarks and detection methods
```

## Data on disk (`outputs/research/`, git-ignored; see `data/paths.py`)

```
outputs/research/
├── data/                      THE DATASET: raw recordings are write-protected (chmod a-w)
│   ├── sources/phyground/     PhyGround inputs: first images, prompts, human scores
│   ├── screening/             generated videos screened by eye (video only) + contact sheets
│   ├── recordings/
│   │   ├── first_scenes/      8 videos, all 28 blocks, 256-dim, steps 1/15/20/35 (~39 GB)
│   │   ├── scan/              labelled scan videos, all 28 blocks, 256-dim, steps 1/15/20/35 (~4.6 GB each)
│   │   └── cluster/           recordings collected from the clusters
│   └── tokens/                one token dataset per labelled video (rebuilt after relabelling: delete the file)
├── results/                   csv, figures and the review page of each detector / view
├── cache/                     features derived from data/ (relative_features, lstm_grids): safe to delete
└── archive/                   outputs of the early experiments: videos, logs, figures (raw activations deleted 2026-12-10; rerun to get them back)
```
The labels are the one thing that cannot be regenerated: they are in git (`research/data/labels/`).
Recordings are reproducible (same input + seed -> same video) but take ~13 min of GPU each.

## Setup (every new shell)

```bash
cd ~/repos/cosmos-predict2.5
source cosmos_env.sh   # venv + CUDA library paths (needed: no system CUDA toolkit on this machine)
```

## Model facts used by the code

| | |
|---|---|
| Model | Cosmos-Predict2.5 2B post-trained, image2world, 720p |
| Video | 93 frames, 704 x 1280, 16 fps |
| DiT | 28 blocks, 2048 features per token |
| Token grid | T=24 x H=44 x W=80 = 84,480 tokens, same grid in every block |
| Sampling | 36 denoising steps; each step runs the DiT twice (with prompt, then negative prompt). We record the "with prompt" pass. |
| Size | one block at one step = 84,480 x 2048 bf16 = ~346 MB |

## Pipeline

```bash
python -m research.data.scan               # generate videos to screen (video only)
python -m research.data.scan_sheets        # contact sheets; label by eye in data/labels/scan.json
python -m research.data.scan_record        # record the labelled ones (~13 min each)
python -m research.detectors.scan          # builds missing token datasets, then the detector on new scenes
python -m research.detectors.stream_map    # block x time map (activations only)
python -m research.detectors.stream_curves # the stream through whole videos
python -m research.detectors.bags --input writes [--after 0] [--seed N]   # group LSTM on boxes (GPU)
python -m research.detectors.frames [--relative] [--seed N]               # group LSTM on whole frames (GPU)
python -m research.views.review.videos     # review page: map, LSTM results, every labelled video
```
Every analysis runs on CPU (`CUDA_VISIBLE_DEVICES=`, 8 threads) unless the GPU is free.

## Results so far (activations only, new scenes)

2026-12-11. Only the activation stream is used (no pixel or motion cues). Videos the user checked on the review
page (1-130, `detectors/videos.py` REVIEWED) plus the 8 first scenes; scenes split into 5 folds
(`events.folds`), every number on scenes the detector never saw, pooled over the folds. A hallucination = its
**onset**: the labelled box from 1 frame before its first frame to 3 after (`data/labels.py`); the rest of the
event is left out. Normal = **moving** objects only (no background), at the **same moments** as the
hallucinations (so the place in the video tells nothing). 95 events in new scenes. Page: `views/review`.

**Where and when (`stream_map`).** One detector per block and moment, on what the block writes into the stream
(h(n) - h(n-1)), hallucination box vs normal moving boxes of the same size: best block 12 at the onset, AUROC
0.84 (0.845; block 10: 0.84). The middle blocks (9-13) carry it most; long before the onset the cells sit near 0.61,
so the signal is the rise at the onset; it fades within about 12 frames.

**On a box (`bags`, group LSTM: every token of the box through time, attention over the tokens).** Event box vs
8 normal moving boxes of the same size at the same moment; 4 trainings each:

| Detector | AUROC (each training) |
|---|---|
| LSTM, what blocks 6-20 write, 8 frames before to 8 after the onset | **0.85** (0.84, 0.86, 0.86, 0.85) |
| the same, live: only up to the onset | 0.82 (0.83, 0.79, 0.81, 0.84) |
| LSTM, the stream at 6 blocks (4-24), up to the onset | 0.81 (0.78, 0.82, 0.80, 0.82) |
| no LSTM: per-token linear detector, a box = its top 10% tokens | 0.73 |

74% of the events score above all 8 of their normal boxes; the normal boxes from elsewhere in hallucinated
videos are told apart as well as those from clean videos (0.89 vs 0.86): the detector reads the place, not the
video.

**On the whole frame, no box given (`frames`, `scanner`).** Hallucination moments (the frame around each onset)
vs the same moments in videos where nothing is wrong in the frame; 4 trainings each:

| Detector | moments AUROC | points into the box (chance 19%) | videos AUROC (highest moment) |
|---|---|---|---|
| the LSTM trained on whole frames | 0.69 | 44% | 0.63 |
| the same, each token minus the frame's median (1 training; clearly worse, not repeated) | 0.57 | 17% | 0.55 |
| the box LSTM as a scanner (301 boxes of 5 sizes, the most suspicious box) | **0.74** | **66%** | 0.62 |
| the scanner, trained also on 8 random clean boxes per event (moving or not) | **0.75** | **66%** | 0.65 |

The frame score rises at the onset and falls back (page: score through time). Whole videos stay hard: a clean
video gets 23 moments x 301 boxes of chances to look suspicious; random clean boxes in training help a little. Several of the strongest alarms in "clean"
videos look wrong by eye (#129, #77, #82, #57, #119): to be checked by the user.

Per token (each token alone, pooled AUROC): all 28 blocks 0.78, blocks 4-24 0.77, per-token LSTM 0.76. Older
per-token tables with pixel cues are in git history (before commit aeffc05).

## Early experiments (`archive/`)

#### Pilot (`archive/pilot`)
```bash
python examples/inference.py -i research/archive/pilot/pilot.jsonl -o outputs/hallucination_pilot --offload-text-encoder
```

#### Locality test (`archive/locality_test`)
```bash
python -m research.archive.locality_test.run       # ~40 min, ~16 GB on disk
python -m research.archive.locality_test.analyze
```
Result: same seed is bit-for-bit deterministic; an edit changes mainly the tokens at the edited
region (step 0: ~1.0 inside vs ~0.01-0.03 outside); deeper blocks also link to related content
(the sign's reflection); by the last step the change follows whole objects as the videos diverge.

#### Bridge banana (`archive/bridge_banana`)
Input: frame 0 of `assets/action_conditioned/basic/bridge/videos/test/12/rgb.mp4`.
Only the banana should move; knife, pear, plate, pie and colander must stay.
```bash
python -m research.archive.bridge_banana.run             # 8 seeds, ~1.6 h, ~40 GB
python -m research.archive.bridge_banana.check_objects
```

#### PhyGround (`archive/phyground`)
Data: [PhyGround](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground) (CC-BY-4.0),
downloaded to `outputs/research/data/sources/phyground` (command in `run.py`).
```bash
python -m research.archive.phyground.run                 # 20 videos, ~4 h, ~5 GB each
python -m research.archive.phyground.compression_check   # ~15 s
```
Result: 12 of 20 videos hallucinate (split ball, colour change, blocks appearing, count changes);
balls-collide and block-domino are the cleanest scenes. A 256-number random projection keeps
per-token distances within a few percent and does not hurt a linear probe.

#### Step sweep (`archive/step_sweep`)
Balls-collide and block-domino, seeds 0-3; all 28 blocks at steps 3, 7, ..., 35, compressed to 256.
```bash
python -m research.archive.step_sweep.run       # 8 videos, ~1.8 h, ~10 GB each
python -m research.archive.step_sweep.analyze   # ~2 min -> analysis/auroc.csv, auroc.png, visible/*.jpg
```
Result: hallucinations become visible in the predicted video at steps 11-19. A linear probe on
token direction finds the hallucinated tokens from step 11 (within scene AUROC 0.86, 0.93-0.96 from
step 15); training on balls and testing on dominoes peaks at steps 15-19 (~0.80).

#### First scenes (`data/first_scenes.py`, `detectors/first_scenes.py`)
The recording the detector is analysed on: the 8 step-sweep videos, all 28 blocks (recorded with all 2048 features,
compressed to 256 afterwards with the fixed projection; the detector always read the compressed version),
at steps 1 (nothing visible yet: shortcut check), 15 (earliest readable), 20 (best transfer), 35 (last).
```bash
python -m research.data.first_scenes                # 8 videos, ~1.8 h, ~5 GB each
python -m research.data.tokens                      # ~15 s per video
python -m research.detectors.first_scenes           # ~45 min on CPU -> results/first_scenes/*.csv
python -m research.views.first_scenes_figures       # results/first_scenes/fig*.png
```
Result (`outputs/research/results/first_scenes/REPORT.md`): all 8 hallucinations are absent at step 1 and present
(blurred) at step 15. A detector trained on other videos separates hallucinated from normal moving-object tokens
with AUROC 0.90 (unseen video) / 0.85 (other scene) at step 20, best in blocks 5-20. Both scenes share a
"hallucination direction" at steps 15-20 only.

