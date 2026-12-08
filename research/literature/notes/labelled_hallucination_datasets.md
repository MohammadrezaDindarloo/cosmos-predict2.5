# Labelled hallucination / artifact datasets for AI-generated video (2024-2026)

Context: we want to validate a detector built on Cosmos-Predict2.5 DiT activations. The most useful datasets have (a) spatial labels (bbox or mask), (b) temporal labels (frame or time range), (c) prompts and/or conditioning first frames, so we can regenerate with Cosmos image2world, and (d) a public download.

Verification legend. **[V]**: checked this session on the paper, project page or dataset card. **[S]**: taken from a search-engine summary of the primary source and not opened directly. **[U]**: from prior knowledge and not verified this session (listed under Gaps).

---

## Q1. Which datasets exist, with per-dataset details?

### Takeaway
At least 9 labelled datasets were verified. Four have spatiotemporal labels (bbox+time or mask+frame): GeneVA, BrokenVideos, ViF-CoT-4K/ViF-Bench (Skyra) and DeeptraceReward. Physion-Eval has temporal-only labels. The remaining datasets (ViBe, VideoPhy-2, WorldModelBench, PhyWorldBench, WorldPhy, the Cosmos-Reason1 "Visual Critics" set) carry video-level labels: a category, binary rule-violation flags or Likert scores.

### Cited Findings

**A. Spatiotemporal (most valuable)**

- **GeneVA (WACV 2026), arXiv 2509.08818** [S]
  - Data: 5,452 prompts sampled from real user text prompts; 16,356 videos from Sora, Pika and VideoCrafter2 — [arXiv HTML](https://arxiv.org/html/2509.08818v1); [project page](https://kenchen10.github.io/projects/geneva/index.html).
  - Labels: Prolific crowd-workers pick one of 5 categories (Shape/Form/Geometry, Motion, Physics, Visual Artifacts, Other), write a free-text description and draw bounding boxes. Boxes are interpolated between the start and end keyframes the annotator marks, so each label is a spatiotemporal bbox track. Max 5 artifacts per video — [arXiv](https://arxiv.org/html/2509.08818v1); [WACV poster](https://wacv.thecvf.com/virtual/2026/poster/434); [supplement](https://openaccess.thecvf.com/content/WACV2026/supplemental/Kang_GeneVA_A_Dataset_WACV_2026_supplemental.pdf).
  - Count discrepancy: 16,451 annotations in one summary vs 16,356 videos with one annotator each on the project page — [chatpaper summary](https://chatpaper.com/paper/187529).
  - Access: the preprint said the data would be released on acceptance. As of the search, the project page's dataset link was a placeholder ("dummylink.com"), so availability is unconfirmed — [project page](https://kenchen10.github.io/projects/geneva/index.html).
  - Prompts are part of the dataset design. These are T2V outputs, so there are no conditioning frames.

- **BrokenVideos, arXiv 2506.20103 (Jun 2025)** [V]
  - Data: 3,254 AI-generated videos with pixel-level masks of visually corrupted regions — [arXiv](https://arxiv.org/html/2506.20103v1).
  - Labels: masks made with SAM2-GUI, stored as per-frame PNGs (≈336K region annotations), each validated by human inspection. This gives mask and frame localization — [arXiv](https://arxiv.org/html/2506.20103v1).
  - Categories: Technical, Semantic, Cognitive, Consistency, Instructional, with subcategories such as visual breakdown, motion anomalies and logical disjunction — [arXiv](https://arxiv.org/html/2506.20103v1).
  - Generators: Luma, CogVideoX, Kling, Vidu, MiniMax, OpenSora, Gen-3, among others. The project page gives 3,141 videos and resolutions from 416×624 to 1760×1152 — [project page](https://broken-video-detection-datetsets.github.io/Broken-Video-Detection-Datasets.github.io/). The arXiv text names no generators; it says the videos come from many methods, an in-house subset and an existing benchmark (Zeng et al. 2024) — [arXiv](https://arxiv.org/html/2506.20103v1).
  - Access: no HF, GitHub or Drive link in the paper; download is via the project page. License not stated. Prompt release not stated.
  - Follow-up use: ArtiFix (arXiv 2611.40165) uses 103 BrokenVideos test clips from 12 generators as its main benchmark — [search summary of ArtiFix PDF](https://arxiv.org/pdf/2611.40165) [S]. The ArtiFix abstract page itself lists no datasets — [abs](https://arxiv.org/abs/2611.40165) [V].

- **ViF-CoT-4K (train) and ViF-Bench (eval), from Skyra, arXiv 2512.15693 (Dec 2025)** [V]
  - Labels: professional annotators mark each artifact with a taxonomy type, a text explanation, timestamps and bounding boxes. Real counterpart videos were annotated alongside to confirm each artifact came from generation. Gemini-2.5-Pro then converted the annotations into chain-of-thought text — [arXiv HTML](https://arxiv.org/html/2512.15693v1).
  - Taxonomy, layer 1: Low-level Forgery and Violation of Laws.
  - Taxonomy, layer 2: Color/Light Anomaly, Texture Anomaly, Motion Forgery, Object Inconsistency, Interaction Inconsistency, Violation of Causality, Violation of Commonsense, Unnatural Movement.
  - Taxonomy, layer 3 examples relevant to us: **Abnormal Object Disappearance, Abnormal Object Appearance, Person Identity Inconsistency, Structure Anomaly**, Texture Jittering, Camera Motion Inconsistency — [arXiv](https://arxiv.org/html/2512.15693v1).
  - Generators, train: Wan2.2-TI2V-5B, Wan2.1-T/I2V-1.3B, CogVideoX-1.5-5B, HunyuanVideo.
  - Generators, eval: Wan2.2-A14B, LTX-Video-13B, MiniMax-Hailuo, Sora-2; Table 1 also lists VACE, SkyReels-V2, Gen4-Turbo, Pika, PixVerse, Kling — [arXiv](https://arxiv.org/html/2512.15693v1).
  - Conditioning: **I2V videos were conditioned on the first frame of a real video** (Panda-70M ≈3.5K, Kinetics-400 ≈1.5K). Prompts came from MLLM captions that were checked by hand. That makes this design the closest to "regenerate with Cosmos image2world" — [arXiv](https://arxiv.org/html/2512.15693v1).
  - Size: ViF-Bench is "3K" samples. The ViF-CoT-4K count was not confirmed beyond its name.
  - Access: the paper says code, models and datasets are public at [github.com/JoeLeelyf/Skyra](https://github.com/JoeLeelyf/Skyra) (project: joeleelyf.github.io/Skyra). Dataset license not seen.

- **DeeptraceReward, arXiv 2509.22646 ("Learning Human-Perceived Fakeness in AI-Generated Videos via MLLMs")** [V]
  - Counts: 4.3K expert annotations on 3.3K generated videos — [arXiv abs](https://arxiv.org/abs/2509.22646). The project page instead gives 4,334 fake videos from 6 T2V models plus 3,318 real videos (LLaVA-Video-178K), so the counts are inconsistent — [project](https://deeptracereward.github.io).
  - Labels: per annotation, a natural-language explanation, a **bounding box** and **onset/offset timestamps**. Labels are consolidated into 9 categories, which were not listed on the pages fetched — [project](https://deeptracereward.github.io).
  - Generators: not named on the pages fetched. A search summary said 7 generators.
  - Access: HF at [DeepTraceReward/RewardData](https://huggingface.co/datasets/DeepTraceReward/RewardData). The paper is CC BY-NC-SA 4.0; the dataset license is not stated.

**B. Temporal-only**

- **Physion-Eval, arXiv 2603.19607 (2026)** [V]
  - Labels: expert annotations of physical glitches in videos from 5 unnamed state-of-the-art generators. Glitches are "temporally localized", with 22 fine-grained physical categories and a natural-language explanation each; 10,990 expert reasoning traces in total. No bounding boxes are mentioned.
  - Findings: humans beat MLLM critics at spotting glitches.
  - Access: HF [PhysionLabs/Physion-Eval](https://huggingface.co/datasets/PhysionLabs/Physion-Eval). License not stated — [arXiv abs](https://arxiv.org/abs/2603.19607).

**C. Video-level labels (category, binary or score)**

- **ViBe, arXiv 2411.10867 (TrustNLP 2025)** [S]
  - Data: 3,782 videos from 10 open T2V models on 837 MS-COCO captions, each manually given **one** hallucination category.
  - Categories: Vanishing Subject, Numeric Variability, Temporal Dysmorphia (renamed Subject Dysmorphia in TrustNLP), Omission Error, Physical (renamed Visual) Incongruity. These line up almost exactly with our targets (vanishing, count change, morphing).
  - Access: HF [ViBe-T2V-Bench/ViBe](https://huggingface.co/datasets/ViBe-T2V-Bench/ViBe) — [arXiv](https://arxiv.org/abs/2411.10867); [ACL Anthology](https://aclanthology.org/2025.trustnlp-main.15).

- **VideoPhy-2, arXiv 2503.06800 (ICLR 2026)** [V]
  - Data: 3,940 captions, 6,800 videos.
  - Generators: Wan2.1-14B, CogVideoX-5B, **Cosmos-Diffusion-7B**, Hunyuan-13B, VideoCrafter2, Ray2, Sora.
  - Labels: semantic adherence and physical commonsense on a 1-5 Likert scale. Per-rule physical-rule labels are violated / followed / cannot determine, by majority of 3 annotators, and annotators may add violated rules. No spatial or temporal localization is mentioned — [arXiv HTML](https://arxiv.org/html/2503.06800v1).
  - Access: HF [videophysics/videophy2_train](https://huggingface.co/datasets/videophysics/videophy2_train), [videophysics/videophy2_test](https://huggingface.co/datasets/videophysics/videophy2_test) (about 3.4k rows, human SA/PC scores), plus videophy2_test_videos and an auto-rater — [HF org](https://huggingface.co/videophysics); [GitHub](https://github.com/Hritikbansal/videophy/tree/main/VIDEOPHY2) [S]. A third party reports the card says MIT — [potato showcase](https://www.potatoannotator.com/showcase/videophy2-rollout-evaluation) [S].

- **WorldModelBench, arXiv 2502.20694 (NeurIPS 2025 D&B)** [V]
  - Data: 350 image+text conditions over 7 domains and 56 subdomains; 14 models, **Cosmos not included**: KLING, Minimax, Mochi, Runway, Luma, OpenSoraPlan T2V/I2V, CogVideoX T2V/I2V, Pandora, T2VTurbo, OpenSora T2V/I2V.
  - Labels: 67K human labels. Per video: instruction-following 0-3, frame-wise quality 0/1, temporal quality 0/1, and 5 physics-law binaries (Newton's first law, mass conservation/deformation, fluid, impenetrability, gravitation). All labels are video-level.
  - Conditioning: **I2V uses the first frame of the reference video as the condition**, so conditions could be reused for Cosmos.
  - Access: [worldmodelbench-team.github.io](https://worldmodelbench-team.github.io). The paper says labels "will open-source"; a search summary says the data is on HF [S] — [arXiv](https://arxiv.org/html/2502.20694v1).

- **PhyWorldBench (NVIDIA Cosmos lab)** [V]
  - Data: 1,050 prompts (10 categories × 5 subcategories × 7 scenarios × 3 variants), including an "Anti-Physics" category; 10 T2V models, Cosmos not mentioned.
  - Labels: human binary judgments on Basic Standards (correct object count, action happens) and Key Standards (physics phenomenon present). No dataset link on the page — [project](https://research.nvidia.com/labs/cosmos-lab/phyworldbench/).

- **WorldPhy, arXiv 2611.34130 (robotics)** [V for abstract]
  - Data: 300 tasks, each an **initial-frame image + instruction**; 13 world models.
  - Labels: over 12K human annotations on 6 fine-grained physical dimensions plus instruction following. Code at [github.com/chuziyuan139/WorldPhy](https://github.com/chuziyuan139/WorldPhy) — [arXiv abs](https://arxiv.org/abs/2611.34130).
  - A search summary said about 2,000 robot videos were scored from **Cosmos 3 Nano**, MiniMax H3 and Seedance 2.0, with a binary per dimension [S, not confirmed on the abs page].

- **Cosmos-Reason1 "Visual Critics" dataset**: per the model card, AI-generated videos from **Cosmos-Predict2** and Wan2.1, with human annotations of physical correctness [S] — [Cosmos-Reason1 card (mirror)](https://huggingface.co/unsloth/Cosmos-Reason1-7B-GGUF). The Cosmos 3 tech report describes human-curated Yes/No/Unclear plausibility annotations on dimensions such as motion plausibility and physical commonsense [S] — [Cosmos 3 report](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf).

### Inferences
- If we want to regenerate with Cosmos image2world, the best designs are those that ship real first frames: ViF-CoT-4K/ViF-Bench, WorldModelBench and WorldPhy. VideoPhy-2, ViBe and GeneVA are T2V and give text prompts only; we would need Cosmos Text2World or a first frame made by a T2I model.
- ViBe's taxonomy matches our hallucination types best (vanishing, numeric/count, dysmorphia). Its labels are single-category and video-level, so it suits clip-level detector AUROC but not localization.

### Gaps
- These were not verified this session; they are listed from prior knowledge as candidates to check [U]:
  - VideoFeedback/VideoScore (≈37.6K videos, 5 multi-aspect scores, TIGER-Lab/VideoFeedback on HF)
  - T2VQA-DB (10K videos, MOS)
  - EvalCrafter human ratings
  - VBench / VBench-2.0 human preference annotations
  - GenAI-Bench video (GenAI-Arena votes)
  - VideoPhy-1 (arXiv 2406.03520; binary SA/PC)
  - PhyGenBench (160 prompts, 27 laws)
  - Physics-IQ (real videos; scored by metric, not human hallucination labels)
  - DEVIL (dynamics)
  - LOKI (synthetic-data detection with fine-grained anomaly explanations across modalities, including video)
  - GenVidBench / GenVideo / GenBuster (real-vs-fake, video-level)
  - VidProM (prompts only, no labels)
  - VideoHallu (QA on Sora/Veo/Kling videos for MLLMs)
  - VidHal (hallucination of video-LLMs on real videos, so not relevant)
  - VideoGen-RewardBench / VideoAlign
  - MJ-Bench-Video, MagicBench, Video-Bench, GAIA (action-quality MOS)
  - IPV-Bench (impossible videos)
  - Not checked: none of these is known to have spatial labels, but LOKI should be checked for region-level video anomaly annotations.
- Generator lists for DeeptraceReward and Physion-Eval were not named on the pages fetched.
- The exact ViF-CoT-4K count and dataset license were in the unread appendix.

---

## Q2. Which have spatial (bbox/mask) and temporal (frame range) labels?

### Takeaway
Spatial and temporal labels together: **BrokenVideos** (per-frame masks), **GeneVA** (keyframe-interpolated bbox tracks), **ViF-CoT-4K/ViF-Bench** (timestamps + bboxes) and **DeeptraceReward** (bbox + onset/offset). Temporal only: **Physion-Eval**. Of these, DeeptraceReward and Physion-Eval have confirmed live HF repos, Skyra claims a public GitHub release, BrokenVideos is distributed via its project page, and GeneVA's release was still a placeholder.

### Cited Findings
- BrokenVideos: SAM2 masks per frame, ~336K regions — [arXiv](https://arxiv.org/html/2506.20103v1)
- GeneVA: bbox with start/end keyframes, interpolated — [arXiv](https://arxiv.org/html/2509.08818v1)
- ViF-CoT-4K: "temporal-spatial localization using timestamps and bounding boxes" — [arXiv](https://arxiv.org/html/2512.15693v1)
- DeeptraceReward: bbox + onset/offset timestamps + explanation — [project](https://deeptracereward.github.io); [HF](https://huggingface.co/datasets/DeepTraceReward/RewardData)
- Physion-Eval: temporally localized glitches, 22 categories, no bbox mentioned — [arXiv](https://arxiv.org/abs/2603.19607); [HF](https://huggingface.co/datasets/PhysionLabs/Physion-Eval)

### Inferences
- For a test of where the hallucination is (mapping activations to tokens), BrokenVideos masks and ViF-Bench/DeeptraceReward boxes can be mapped to DiT latent patches. That only works if we can re-run the same content through Cosmos, because Cosmos activations on other models' videos would need inversion or encoding (for example Video2World conditioning on the generated clip). A practical route is to borrow these taxonomies and annotation protocols (keyframe bbox interpolation, as in GeneVA) to label Cosmos's own outputs.
- ViF-Bench/ViF-CoT-4K's first-frame I2V design is the easiest to replicate with Cosmos-Predict2.5 image2world.

### Gaps
- Not checked: whether BrokenVideos and ViF releases include prompts and conditioning frames.
- GeneVA's actual public release status as of Dec 2026 is unknown.

---

## Q3. Which contain Cosmos-generated videos?

### Takeaway
Only **VideoPhy-2** is verified to contain human-labelled Cosmos videos, and those are Cosmos-1 Diffusion-7B, not Predict2.5; labels are video-level. Unconfirmed candidates are NVIDIA's Cosmos-Reason1 Visual Critics set (Cosmos-Predict2 + Wan2.1, physical-correctness labels) and WorldPhy (reportedly Cosmos 3 Nano). None of the spatiotemporal datasets lists Cosmos.

### Cited Findings
- VideoPhy-2 includes Cosmos-Diff-7B, with about 590 test-prompt videos per model — [arXiv](https://arxiv.org/html/2503.06800v1)
- WorldModelBench's 14 models do not include Cosmos — [arXiv](https://arxiv.org/html/2502.20694v1)
- PhyWorldBench (NVIDIA) does not mention Cosmos among its 10 models — [project](https://research.nvidia.com/labs/cosmos-lab/phyworldbench/)
- Visual Critics: Cosmos-Predict2 + Wan2.1 videos with human physical-correctness annotations [S] — [model card mirror](https://huggingface.co/unsloth/Cosmos-Reason1-7B-GGUF)
- WorldPhy reportedly includes Cosmos 3 Nano [S] — [arXiv](https://arxiv.org/abs/2611.34130)

### Inferences
- With no Cosmos-Predict2.5 dataset that has localized labels, we will probably need to label Cosmos outputs ourselves. Prompts or first frames from ViBe, VideoPhy-2, WorldModelBench or ViF-Bench can serve as generation seeds, with the GeneVA/ViF taxonomies as the labelling protocol.

### Gaps
- Not confirmed: whether the Visual Critics dataset is public on HF, and its label granularity.
- Not confirmed: the WorldPhy model list and whether its human labels are released.
