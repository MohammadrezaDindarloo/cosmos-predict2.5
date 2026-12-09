# Research: hallucination detection from Cosmos-Predict2.5 activations

Our own code lives here. **No file inside Cosmos (`cosmos_predict2/`, `packages/`) is modified**:
we import the pipeline and attach PyTorch forward hooks to the loaded network.

```
research/
├── probe/                      reusable building blocks
│   ├── pipeline.py             load the 2B model, prepare an input image, generate, save video
│   ├── recorder.py             BlockRecorder: record DiT block outputs at chosen layers / steps
│   │                           (optionally compressed 2048 -> 256 by a fixed random projection)
│   ├── prediction.py           PredictionRecorder: the model's guess of the final video at each step
│   ├── linear_probe.py         logistic-regression probe + AUROC (plain torch)
│   ├── detectors.py            trajectory detectors: direction, region (k-means), motion (BiLSTM)
│   └── token_grid.py           pixel <-> token mapping (1 token = 16x16 px x ~4 frames)
├── report/                     one-page IEEE paper: the idea + locality test (main.tex, make_figure.py)
├── literature/                 survey of hallucination datasets, benchmarks and detection methods
├── cluster/                    recording on a Slurm cluster (dmog), driven by its Claude Code agent
│   ├── CLAUDE.md               setup and job rules for that agent
│   ├── env.sh                  cosmos_env.sh for the cluster (CUDA 13 wheels, weights on scratch)
│   └── record.sbatch           one array task = one shard of phyground_all
└── experiments/
    ├── pilot/pilot.jsonl       first hallucination pilot (juggling + bus terminal, 3 seeds)
    ├── locality_test/          does editing an image region change only its tokens?
    │   ├── run.py              3 runs (original, repeat, sign erased) + recorded activations
    │   └── analyze.py          per-token change maps and summary table
    ├── bridge_banana/          real robot scene: banana moved from colander to table
    │   ├── run.py              8 seeds from frame 0 of a Bridge clip + recorded activations
    │   └── check_objects.py    colour-based object counter -> hallucination flags per seed
    ├── four_pears/             same scene with 4 identical pears pasted in
    │   ├── make_input.py       builds the edited input image
    │   ├── run.py              8 seeds + recorded activations
    │   └── analyze_banana.py   activation change around the vanishing banana (seed 6)
    ├── phyground/              PhyGround first frames on which Cosmos-2B is known to hallucinate
    │   ├── candidates.json     shortlisted inputs and what PhyGround's own video shows
    │   ├── run.py              5 inputs x 4 seeds + recorded activations
    │   ├── labels.json         our first-pass labels: type, frames, pixel box per seed
    │   ├── labels.py           labels -> token masks (events, ignore regions)
    │   └── compression_check.py  does a 2048 -> 256 random projection lose the signal? (no)
    ├── step_sweep/             at which denoising step is the hallucination decided?
    │   ├── run.py              2 scenes x 4 seeds: all 28 blocks at 9 steps (256-dim) + predicted videos
    │   └── analyze.py          probe AUROC per (step, block) + crops of each hallucination per step
    ├── four_steps/             same 8 videos, all 28 blocks at full size, steps 1, 15, 20, 35
    │   ├── run.py              recording
    │   ├── labels.json         tight labels for this run + ignore regions
    │   ├── dataset.py          token trajectories (hallucinated / moving / random tokens), 256-dim
    │   ├── analyze.py          detectors and probes, tested on unseen videos and the other scene
    │   └── figures.py          the result figures
    ├── phyground_scan/         videos only for 50 more PhyGround inputs: which ones hallucinate?
    │   ├── run.py              generation (seed 0, lowest PhyGround persistence first)
    │   ├── sheets.py           8-frame contact sheet per video, for screening by eye
    │   ├── record.py           stage 2: hallucinated (+ a few clean) inputs again, same seed, recorded (256-dim)
    │   ├── analyze.py          stage 3: detector on unseen scenes (leave-one-scene-out, transfer, per event)
    │   └── labels.json         screening result: clean / unsure / events + ignore regions
    └── phyground_all/
        └── run.py              the other 195 PhyGround inputs, recorded like stage 2, sharded for a cluster
```

Outputs go to `outputs/research/...` (git-ignored).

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

## Experiments

### Pilot (`experiments/pilot`)
```bash
python examples/inference.py -i research/experiments/pilot/pilot.jsonl -o outputs/hallucination_pilot --offload-text-encoder
```

### Locality test (`experiments/locality_test`)
```bash
python -m research.experiments.locality_test.run       # ~40 min, ~16 GB on disk
python -m research.experiments.locality_test.analyze
```
Result: same seed is bit-for-bit deterministic; an edit changes mainly the tokens at the edited
region (step 0: ~1.0 inside vs ~0.01-0.03 outside); deeper blocks also link to related content
(the sign's reflection); by the last step the change follows whole objects as the videos diverge.

### Bridge banana (`experiments/bridge_banana`)
Input: frame 0 of `assets/action_conditioned/basic/bridge/videos/test/12/rgb.mp4`.
Only the banana should move; knife, pear, plate, pie and colander must stay.
```bash
python -m research.experiments.bridge_banana.run             # 8 seeds, ~1.6 h, ~40 GB
python -m research.experiments.bridge_banana.check_objects
```

### PhyGround (`experiments/phyground`)
Data: [PhyGround](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground) (CC-BY-4.0),
downloaded to `outputs/research/sources/phyground` (command in `run.py`).
```bash
python -m research.experiments.phyground.run                 # 20 videos, ~4 h, ~5 GB each
python -m research.experiments.phyground.compression_check   # ~15 s
```
Result: 12 of 20 videos hallucinate (split ball, colour change, blocks appearing, count changes);
balls-collide and block-domino are the cleanest scenes. A 256-number random projection keeps
per-token distances within a few percent and does not hurt a linear probe.

### Step sweep (`experiments/step_sweep`)
Balls-collide and block-domino, seeds 0-3; all 28 blocks at steps 3, 7, ..., 35, compressed to 256.
```bash
python -m research.experiments.step_sweep.run       # 8 videos, ~1.8 h, ~10 GB each
python -m research.experiments.step_sweep.analyze   # ~2 min -> analysis/auroc.csv, auroc.png, visible/*.jpg
```
Result: hallucinations become visible in the predicted video at steps 11-19. A linear probe on
token direction finds the hallucinated tokens from step 11 (within scene AUROC 0.86, 0.93-0.96 from
step 15); training on balls and testing on dominoes peaks at steps 15-19 (~0.80).

### Four steps (`experiments/four_steps`)
The recording the detector is analysed on: the 8 step-sweep videos, all 28 blocks, all 2048 features,
at steps 1 (nothing visible yet: shortcut check), 15 (earliest readable), 20 (best transfer), 35 (last).
```bash
python -m research.experiments.four_steps.run       # 8 videos, ~1.8 h, ~39 GB each
python -m research.experiments.four_steps.dataset   # ~15 s per video
python -m research.experiments.four_steps.analyze   # ~45 min on CPU -> analysis/*.csv
python -m research.experiments.four_steps.figures   # analysis/fig*.png
```
Result (`outputs/research/four_steps/analysis/REPORT.md`): all 8 hallucinations are absent at step 1 and present
(blurred) at step 15. A detector trained on other videos separates hallucinated from normal moving-object tokens
with AUROC 0.90 (unseen video) / 0.85 (other scene) at step 20, best in blocks 5-20. Both scenes share a
"hallucination direction" at steps 15-20 only.

### PhyGround scan (`experiments/phyground_scan`)
Stage 1 of collecting more hallucinations: generate (no recording) the 50 PhyGround inputs with the
lowest human "persistence" score, seed 0. Inputs that hallucinate are labelled, then generated again
with the same seed while recording (same seed -> same video).
```bash
python -m research.experiments.phyground_scan.run   # 50 videos, ~10 h
```
