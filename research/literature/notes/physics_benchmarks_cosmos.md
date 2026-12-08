# Physics / world-model benchmarks with reusable inputs that have evaluated NVIDIA Cosmos

Context: Cosmos-Predict2.5 2B, image2world, 93 frames, 1280x704, recording DiT activations. Goal: inputs that we can feed directly (first frames / short clips + prompts) and that are known to produce physically implausible outputs, ideally with per-sample labels.

Legend: **[V]** = verified from a primary source fetched in this session; **[I]** = inferred or from memory/search snippet, not re-verified.

## Q1. Which benchmarks provide reusable conditioning inputs and have Cosmos results?

### Takeaway
The strongest fits are **Physics-IQ** (real first frames + 3 s conditioning clips + real 5 s continuations + GT masks; Cosmos-Predict2.5-2B already benchmarked at our exact resolution), **PhyGround** (250 image+text prompts with per-video human Likert labels for 8 models including Cosmos-Predict2.5-2B and 14B), and **WorldBench** (short input videos with simulated GT incl. segmentation; Cosmos-1/2/2.5 evaluated). PAI-Bench-G is NVIDIA's own I2V benchmark (1,044 image-text pairs) but is scored automatically, with no failure labels.

### Cited Findings

**Physics-IQ (Google DeepMind; plus community "Physics-IQ Verified")**
- [V] Real-world footage at 3840x2160, 30 FPS; each scenario filmed from 3 angles and recorded twice; covers collisions, fluid dynamics, gravity, material properties, light/shadows, magnetism. — [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)
- [V] Protocol: 3 s conditioning segment, 5 s generated output that must be trimmed to exactly 5 s. I2V uses single JPG "switch-frames" (`switch-frames/`); V2V uses `split-videos/conditioning/`; GT masks in `video-masks/real/30FPS/`; text descriptions in a CSV. HF download also includes 24/16/8 FPS variants. — [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)
- [V] The Verified subset has 198 scenarios (files `0001_*` through `0198_*`, e.g. `0001_perspective-left_trimmed-ball-and-block-fall.mp4`). Recommended: 4 runs, mean ± std. Rule: test data must not be used to improve a score (no best-of-N tuning on it). — [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)
- [V] License: software Apache 2.0, other materials CC-BY 4.0 (original). Verified has separate submission terms and is "not endorsed or verified by Google DeepMind". — [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)
- [V] Full benchmark described as 396 scenes covering solid mechanics, fluid dynamics, optics, thermodynamics, magnetism. — [Cosmos 3 paper](https://arxiv.org/pdf/2606.02800) (search snippet)
- [V] Original paper key finding: "physical understanding is severely limited, and unrelated to visual realism"; originally evaluated Sora, Runway, Pika, Lumiere, Stable Video Diffusion, VideoPoet (no Cosmos). — [arXiv 2501.09038](https://arxiv.org/abs/2501.09038)
- [V] **Cosmos-Predict2.5 2B on Physics-IQ Verified** (Physical Registry paper): run at **1280x704, 35 UniPC steps, guidance 7.0, shift 5.0, 92 frames (I2V) or 80 frames (V2V) at 16 fps**; plain score averaged over 10 candidates per input: **I2V 30.65 ± 0.37, V2V 37.40 ± 0.53**. — [arXiv 2610.16365](https://arxiv.org/html/2610.16365v1)
- [V] Same paper: Cosmos v2.5 2B scores 8.12 ± 0.14 total on WorldModelBench. — [arXiv 2610.16365](https://arxiv.org/html/2610.16365v1)
- [I] PhySpark reports Cosmos-Predict2.5 Physics-IQ overall 45.98 → 48.08 after physics post-training, with gains concentrated in solid mechanics (search snippet only; PDF too large to fetch, and which metric or version this uses is unclear). — [arXiv 2612.08573](https://arxiv.org/pdf/2612.08573)
- [V] Leaderboards list Cosmos3 entries only (e.g. Cosmos3-Nano I2V 37.3 ± 0.9, Cosmos3-Super V2V 50.8 ± 2.2 on Verified). No Predict2.5 entry. Top Verified entry is Odyssey-3 Pro best-of-8 at 66.10. — [GitHub](https://github.com/google-deepmind/physics-IQ-benchmark)

**PhyGround (arXiv 2605.10806)**
- [V] Text+image-to-video. **250 prompts**, each with a first-frame image and an "expected physical outcome". Frames come from WorldModelBench (12), Physics-IQ (37), OpenVid (35), VideoPhy-2 (166). No reference video. — [arXiv](https://arxiv.org/html/2605.10806v1)
- [V] 8 models × 250 = 2,000 videos, including **Cosmos-Predict2.5-2B and -14B**, Veo-3.1, Wan2.2-27B-A14B, Wan2.2-TI2V-5B, OmniWeaving, LTX-2.3-22B, LTX-2-19B. — [arXiv](https://arxiv.org/html/2605.10806v1)
- [V] **Per-video human annotations**: ≥2 annotators per video (1,410 with ≥3). Each rated 1–5 on Semantic Alignment, Physical Temporal Validity, Object Persistence, plus 2–4 applicable laws out of 13: gravity, inertia, momentum, impenetrability, collision, material, buoyancy, displacement, flow dynamics, boundary interaction, continuity, reflection, shadow. After QC: 352 annotators, 4,576 annotations, 29.5K labels. — [arXiv](https://arxiv.org/html/2605.10806v1)
- [V] Cosmos scores (1–5). **2B: SA 2.33, PTV 2.56, Persistence 2.77, Solid 2.53, Fluid 2.77, Optical 3.35, Overall 2.58 (rank 7/8)**. 14B: overall 2.91 (rank 4). The 2B is described as uneven across domains ("pulled down by uneven domain performance rather than uniformly weak behavior"). — [arXiv](https://arxiv.org/html/2605.10806v1)
- [V] Release: GitHub https://github.com/NU-World-Model-Embodied-AI/PhyGround, HF dataset https://huggingface.co/datasets/juyil/phygroundwebsitevideo, judge https://huggingface.co/NU-World-Model-Embodied-AI/phyjudge-9B. The paper says prompts, annotations, checkpoints and code are released. Source licenses: VideoPhy-2 MIT; WorldModelBench, Physics-IQ, OpenVid CC BY 4.0. — [project page](https://phyground.github.io/), [arXiv](https://arxiv.org/html/2605.10806v1)

**WorldBench (arXiv 2601.21282)**
- [V] Video-continuation benchmark. **469 intuitive-physics videos (425 simulated with Kubric, 44 real), 132 frames each**, covering motion physics, object permanence, support relations and scale/perspective. Also 279 parameter-estimation videos (gravity, viscosity, friction) and a 181-video text-enhanced QA subset (Cosmos gets a 9-frame input video there). Simulated GT includes segmentation, depth, normals and flow. Scored with SAM2-tracked foreground mIoU and background RMSE. — [arXiv](https://arxiv.org/html/2601.21282v1)
- [V] Cosmos evaluated: Cosmos-1 AR 5B, Cosmos-1 diffusion 7B (33F/121F), Cosmos-2 2B/14B, **Cosmos-2.5 2B (fg mIoU sim 0.3488, real 0.3402)**. — [arXiv](https://arxiv.org/html/2601.21282v1)
- [V] Per-concept findings across Cosmos models: scale/perspective on real videos is worst (~0.04–0.16); object permanence is mid (~0.35–0.37 on real); support is best (~0.62–0.77), but ball-and-block at the bottom of a ramp is harder; short interactions (two-object fall, parabolic motion, dominoes) are hard. Models under-accelerate under gravity (Cosmos-2 is the exception), and viscosity estimation fails broadly. — [arXiv](https://arxiv.org/html/2601.21282v1)
- [V] The fetched text gave no code or data link. The paper is CC BY 4.0. — [arXiv](https://arxiv.org/html/2601.21282v1)

**PAI-Bench / PBench (NVIDIA-associated; arXiv 2512.01989, CVPR 2026 oral)**
- [V] Cosmos-Predict2.5 tech report, Image2World (PAI-Bench): 2B pre-train Domain 0.824 / Quality 0.775 / Overall 0.799; 2B post-train 0.840/0.779/0.810; 14B post-train 0.838/0.781/0.810. Text2World 2B post-train overall 0.768. — [arXiv 2511.00062](https://arxiv.org/html/2511.00062)
- [V] Quality = 8 VBench-derived metrics. Domain = VQA across 7 domains (av, common, human, industry, misc, physics, robotics). — [HF model card](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
- [I] 2,808 total cases. PAI-Bench-G I2V has 1,044 image-text pairs across 6 domains; Cosmos 3 reports Predict2.5-2B 81.2 overall with a Qwen2.5-VL-72B judge. — search snippets for [arXiv 2512.01989](https://arxiv.org/abs/2512.01989v1), [Cosmos 3](https://arxiv.org/pdf/2606.02800), [PBench](https://research.nvidia.com/labs/cosmos-lab/pbench/)

**VideoPhy-2 (arXiv 2503.06800, ICLR 2026)**
- [V] Text-to-video. 3,940 captions, 197 actions, ~6,800 generated videos, ~102K human annotations, including per-rule labels (followed / violated / cannot determine). The project page says the release includes videos and annotations. — [arXiv](https://arxiv.org/html/2503.06800v1), [project](https://videophy2.github.io/)
- [V] **Cosmos-Diffusion-7B evaluated: joint human score 24.1% (all), 10.9% (hard)**, 2nd on the hard split after Wan2.1-14B (21.9). — [arXiv](https://arxiv.org/html/2503.06800v1)
- [V] Most violated laws: mass and momentum conservation (~40% violation). Example failures: a rock rolling uphill, a balloon shrinking, a golf ball not moving when struck, a sledgehammer deforming. — [arXiv](https://arxiv.org/html/2503.06800v1)

**WorldModelBench (NeurIPS 2025 D&B)**
- [V] 350 image+text condition pairs (T2V and I2V), 7 domains / 56 subdomains. Physics violation categories: Newton's first law, solid mechanics (deformation/mass), fluid, impenetrability, gravitation. 67K human labels over 14 models. **Cosmos was not evaluated in the paper.** I2V models scored lower than their T2V counterparts. — [arXiv 2502.20694](https://arxiv.org/html/2502.20694v1)
- [V] Third-party result: Cosmos v2.5 2B scores 8.12 ± 0.14. — [arXiv 2610.16365](https://arxiv.org/html/2610.16365v1)

**PhyWorldBench (NVIDIA Cosmos Lab, ICLR 2026)**
- [V] Text-only. 1,050 prompts × 3 variants across 10 categories, including "Anti-Physics" (defying gravity, object phasing, infinite duplication, ...). 12 main models; **Cosmos only in Appendix G: 14B Both 0.184, 7B Both 0.178**. Assets are MIT licensed. HF: huggingface.co/datasets/phyworldbench/phyworldbench, code: github.com/ashwin-333/phy-world-bench. — [arXiv 2507.13428v2](https://arxiv.org/html/2507.13428v2)

### Inferences
- Physics-IQ is the most direct drop-in. Switch-frames resize to 1280x704 (from 16:9), so only a slight crop is needed. 93 frames at 16 fps ≈ 5.8 s, which covers the 5 s eval window. A published reference run at our exact settings exists (I2V 30.65), so low-scoring scenarios are expected failures. Real continuations and masks give an automatic, objective per-sample "deviation from reality" signal (Spatial IoU / MSE on masks) rather than human labels.
- PhyGround is the best source of **per-sample human failure labels on Cosmos-Predict2.5-2B itself**. Its first frames can be re-run and its per-video scores used as prior labels. Our outputs differ from theirs by seed and settings, so labels are priors, not ground truth for our generations.
- WorldBench's object-permanence and support subsets with segmentation GT suit targeted failure types (vanishing, falling-through). The data release needs checking.

### Gaps
- Whether PhyGround's released annotations are per-video, per-law and model-identified in the HF/GitHub release. Not verified, since the project page did not detail contents.
- Exact frame count, resolution and license of the original Physics-IQ conditioning clips (inferred: 8 s total per take, 3 s conditioning). The 396-scene count comes only from a Cosmos 3 snippet.
- PhySpark's per-category Physics-IQ numbers for Cosmos-Predict2.5 (PDF too large to fetch).
- Not researched this session (no verified data): Morpheus, EWMBench (Physical Registry used it only for Cosmos 3), T2VPhysBench, IntPhys 2, Physion, WorldScore, VBench-2.0 physics, PhyGenBench (T2V, Cosmos status unknown), Kang et al. "How far is video generation from world model", PhysQ2QBench (2611.40807, seen in search only).

## Q2. Do any provide per-sample human annotations of which sample failed and how?

### Takeaway
Yes. PhyGround (Cosmos-Predict2.5-2B/14B included, per-law 1–5 Likert labels) and VideoPhy-2 (Cosmos-Diffusion-7B, per-rule violated/followed labels, but T2V) provide them. WorldModelBench has 67K labels across five violation types but no Cosmos. Physics-IQ and WorldBench give objective GT (real/simulated continuation + masks) instead of human labels.

### Cited Findings
- PhyGround: ≥2 annotators per video, Persistence / Physical Temporal Validity / 2–4 law ratings. — [arXiv](https://arxiv.org/html/2605.10806v1)
- VideoPhy-2: rule-level labels, release of videos + annotations claimed. — [arXiv](https://arxiv.org/html/2503.06800v1)
- WorldModelBench: 8,336 votes from 65 voters, 67K labels. The authors "will open-source fine-grained labels" (release not confirmed in text). — [arXiv](https://arxiv.org/html/2502.20694v1)

### Inferences
- A practical pipeline: take PhyGround's 250 first frames, focusing on prompts where Cosmos-2B scored low on Persistence or solid-body laws. Add Physics-IQ switch-frames, where real GT allows automatic labelling of our own generations.

### Gaps
- None of these benchmarks give spatial or temporal localization of the failure (which frame, which region) as human labels. Physics-IQ masks only give motion regions of the real video.

## Q3. What does NVIDIA itself document about Cosmos-Predict2/2.5 failures?

### Takeaway
The model card lists generic limitations: disappearing or morphing objects, unrealistic interactions, implausible motions, temporal inconsistency, and difficulty with fast camera motion and overlapping human-object interactions. The tech report mentions frame-transition artifacts and long-video error accumulation. No per-sample failure analysis is published.

### Cited Findings
- [V] Model card, verbatim: "may inaccurately represent 3D space, 4D space-time, or physical laws in the generated videos, leading to artifacts such as disappearing or morphing objects, unrealistic interactions, and implausible motions." Also: "Common issues include temporal inconsistency, camera and object motion instability, and imprecise interactions." Challenging scenes: "fast camera movements, overlapping human-object interactions". — [HF model card](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
- [V] Model card input spec: image 1280x704 for 720P; video conditioning of 5 frames at 1280x704. — [HF model card](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
- [V] Tech report: "we observed artifacts in the generated videos, specifically abrupt and unnatural transitions between frames" during pretraining, reduced but not eliminated by high-noise sampling changes. Long-video hallucination and error accumulation are measured with RNDS (for Transfer2.5). Occasional imprecise grasps appear in robot-policy experiments. — [arXiv 2511.00062](https://arxiv.org/html/2511.00062)

### Inferences
- The documented failure types (vanishing/morphing objects, implausible interactions, abrupt transitions) match PhyGround's "Object Persistence" axis and WorldBench's object-permanence concept. Scenes with human-object interaction or fast camera motion are NVIDIA's own stated weak spots.

### Gaps
- No Limitations section was found in the readable first ~57% of the tech report. The rest was not read.
- GitHub issues on nvidia-cosmos/cosmos-predict2.5 were not searched.
