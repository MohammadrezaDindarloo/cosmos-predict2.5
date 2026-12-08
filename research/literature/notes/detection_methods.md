# Detecting and localizing hallucinations in generated images and video: internal-signal methods, auto-labelers, and OOD scoring

Legend: **[V-fetched]** means the paper page was opened and read. **[V-snippet]** means the claim comes from search-result abstracts or excerpts only. **[Inferred]** means it comes from prior knowledge or my reasoning and was not checked in this session.

## Q1. Internal-signal methods for diffusion models (activations, attention, trajectories, uncertainty, probes, SAEs)

### Takeaway
No paper found here does what we plan to do: per-token OOD scoring of DiT activations to localize hallucinations in space and time in a video world model. The closest work falls into three groups:
- **Trajectory and geometry signals for whole samples in toy or image models.** Aithal et al. 2024 (trajectory variance) and Sobieski et al. 2026 (local intrinsic dimension).
- **Early-failure detection for image and video diffusion.** HEaD+ for images (cross-attention plus decoded preview). Kwon et al. 2026 for video (decoded previews scored by ViCLIP, which is an external scorer).
- **Linear probes showing that physical plausibility can be read from video DiT activations.** "The Invisible Hand of Physics" (2026) and "Does Physics Live in the Activations?" (2026).

Our project sits where these three meet. Its new parts are per-token spatiotemporal localization and unsupervised OOD scoring.

### Cited Findings

**Trajectory and uncertainty signals**
- **Aithal, Maini, Lipton, Kolter, "Understanding Hallucinations in Diffusion Models through Mode Interpolation" (NeurIPS 2024).**
  - Diffusion models interpolate between nearby data modes and produce samples outside the support of the training data.
  - Hallucinated samples show high variance in the predicted x0 late in the reverse process.
  - A variance metric detects them with sensitivity and specificity above 0.92. It removes more than 95% of hallucinations while keeping 96% of samples.
  - Experiments are on toy 1D/2D Gaussians, synthetic shapes, and hands, not video. **[V-snippet]**
  - Links: [arXiv 2406.09358](https://arxiv.org/abs/2406.09358), [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/f29369d192b13184b65c6d2515474d78-Paper-Conference.pdf).
  - Code is probably github.com/locuslab/diffusion-model-hallucination. **[Inferred, URL not checked]**
- **Sobieski et al., "Local Intrinsic Dimension Unveils Hallucinations in Diffusion Models" (NeurIPS 2026).**
  - Treats hallucinations as unstable states on the manifold the model induces.
  - A spatial filter based on inflated local intrinsic dimension (LID) matches or beats the temporal (trajectory-variance) filter.
  - Proposes "Intrinsic Quenching" (IQ) to reduce hallucinations.
  - The LMI variant is limited by cost, because it runs the reverse process several times.
  - Links: [arXiv 2605.05026](https://arxiv.org/abs/2605.05026), [NeurIPS poster](https://neurips.cc/virtual/2026/poster/149038). **[V-snippet]**
- **"When to Lock Attention: Training-Free KV Control in Video Diffusion" (2026).** Defines diffusion hallucination as samples outside the data support. Uses the variance of predicted x0 across timesteps as a detection metric in the video diffusion setting. [arXiv 2603.09657](https://arxiv.org/pdf/2603.09657) **[V-snippet]**
- **Kou et al., "BayesDiff: Estimating Pixel-wise Uncertainty in Diffusion via Bayesian Inference" (ICLR 2024).**
  - Uses a last-layer Laplace approximation on the noise-prediction network and propagates uncertainty through reverse steps. This gives a per-pixel uncertainty map.
  - The summed map works as an image-level score for filtering bad generations.
  - Links: [arXiv 2310.11142](https://arxiv.org/abs/2310.11142), code [github.com/karrykkk/BayesDiff](https://github.com/karrykkk/BayesDiff). **[V-snippet]**
  - Criticized by "Generative Uncertainty in Diffusion Models" (2025): BayesDiff uncertainty correlates poorly with visual quality and is too sensitive to background pixels. That paper also says there is no principled way to evaluate pixel-wise uncertainty. [arXiv 2502.20946](https://arxiv.org/pdf/2502.20946) **[V-snippet]**
- **"Diffusion Model Guided Sampling with Pixel-Wise Aleatoric Uncertainty Estimation" (2024).** Notes that BayesDiff only scores finished images and cannot guide sampling. It proposes pixel-wise uncertainty during sampling. [arXiv 2412.00205](https://arxiv.org/pdf/2412.00205) **[V-snippet]**

**Early detection during sampling (attention and decoded previews)**
- **Betti, Baraldi, Cucchiara, Sebe, "HEaD+ / Hallucination Early Detection in Diffusion Models" (HEaD at ECCV 2024; HEaD+ arXiv 2026).** **[V-fetched]**
  - Inputs: per-object cross-attention maps, a "Predicted Final Image" (the latent projected to x0 and decoded), and CLIP text embeddings. A Transformer predicts whether each prompted object will be missing.
  - Trained on SD2 and applied to SD1.4, TokenCompose, and PixArt-α.
  - **Labels are automatic.** GPT-3.5 extracts objects from the prompt, and the OWLv2 open-vocabulary detector checks the final image.
  - InsideGen dataset: about 45k images from about 4.1k HRS-Bench prompts with 11 seeds each. Intermediate attention maps and PFIs are stored.
  - At timestep 25: TN-rate 76.95% and recall 93.40%. Generation time drops by up to about 32% (Table 1 reports 37.73% at timestep 5).
  - Links: [arXiv 2604.20354](https://arxiv.org/html/2604.20354), project and dataset [aimagelab.github.io/HEaD](https://aimagelab.github.io/HEaD). No code link appeared in the paper text.
- **Kwon, Lim, Hyeon-Woo, Ye-Bin, Oh, "Early Failure Detection and Intervention in Video Diffusion Models" (2026).** **[V-fetched]**
  - A 0.059M-parameter latent-to-RGB converter decodes intermediate latents. ViCLIP or OpenCLIP scores alignment (39.2 ms per check).
  - A dynamic detector predicts the final score and flags failures below τ (0.22 for ViCLIP).
  - Final quality is "largely predictable within the first ~10 of 50 denoising steps." It decides at step 11/50 on CogVideoX-5B and step 10/50 on Wan2.1-1.3B. Wan2.1-14B is also tested.
  - VBench rises from 0.778 to 0.800 on CogVideoX-5B, with about 2.5× less overhead than regenerating the full video.
  - The signal comes from previews scored by an external model, not from activations.
  - Related work it cites:
    - Diffusion Probe (Huang et al., CVPR 2026): CNN probes on cross-attention.
    - Guo, Wei, Jing (CVPR 2026): "Toward early quality assessment of text-to-image diffusion models", using denoiser activations.
    - Papalampidi et al. (ICLR 2026): latent-space evaluators for dynamic CFG.
  - Links: [arXiv 2603.14320](https://arxiv.org/html/2603.14320), project [byungki-k.github.io/EarlyFailure](https://byungki-k.github.io/EarlyFailure/). No code link found.

**Probing video DiT activations for physics**
- **Esmati, Nath, Hofmann, Nowrouzezahrai, Kahou, Mirmehdi, "The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show" (NeurIPS 2026).** **[V-fetched abstract]**
  - Inverts real videos by integrating the rectified-flow velocity field backward. This exposes the DiT's intermediate states and attention.
  - Linear probes decode physical plausibility at **81.27% average accuracy on IntPhys and InfLevel**, beating V-JEPA and VideoMAE.
  - The signal is **absent from the VAE latent and appears inside the denoising transformer**.
  - No code link found. The abstract does not name which models were probed.
  - Links: [arXiv 2606.05328](https://arxiv.org/abs/2606.05328), [NeurIPS poster](https://neurips.cc/virtual/2026/poster/149891).
- **"Does Physics Live in the Activations? Localizing Physical Quantities in Video Diffusion Models" (2026).** Speed, momentum, and gravity derived from a simulator can be linearly decoded from video DiT residual streams early in denoising. The probe directions can steer generation. [arXiv 2610.03154](https://arxiv.org/pdf/2610.03154) **[V-snippet]**
- **"How Do Video Foundation Models Encode Intuitive Physics? Probing Across Pretraining Paradigms" (2026).** Layer-wise and denoising-step-wise probes of V-JEPA, VideoMAE, and LTX-Video (a diffusion model) on IntPhys2 and Minimal Video Pairs. [arXiv 2606.09646](https://arxiv.org/html/2606.09646v1) **[V-snippet]**
- **arXiv 2602.07050 (2026).** Reports a "Physics Emergence Zone" at intermediate depth in encoder-based video transformers. [arXiv 2602.07050](https://arxiv.org/pdf/2602.07050) **[V-snippet]**
- **Caveat from "Probing Physics in Motion Diffusion Models Against Their Own Estimate".** Linear probes measure what can be decoded, not what the model actually uses. [arXiv 2611.24423](https://arxiv.org/pdf/2611.24423) **[V-snippet]**

**Surprise and violation-of-expectation (V-JEPA)**
- **Garrido et al. (FAIR), "Intuitive physics understanding emerges from self-supervised pretraining on natural videos" (2025).**
  - Surprise is the gap between V-JEPA's predicted future representation and the actual one. It is used to pick the implausible video in each pair.
  - About 98% zero-shot on IntPhys.
  - Link: [arXiv 2502.11831](https://arxiv.org/html/2502.11831v1). **[V-snippet]**
- **IntPhys 2 (FAIR, 2025).** Tests permanence, immutability, spatio-temporal continuity, and solidity in more complex scenes. V-JEPA 2 and other models score close to chance. [arXiv 2506.09849](https://arxiv.org/pdf/2506.09849), coverage in [Quanta](https://www.quantamagazine.org/how-one-ai-model-creates-a-physical-intuition-of-its-environment-20251003/). **[V-snippet]**
- **Opinion paper (Dec 2025).** Finds cases where models rate the impossible video as *less* surprising. [arXiv 2512.06232](https://arxiv.org/pdf/2512.06232) **[V-snippet]**

**SAEs and feature interpretability on DiTs**
- **TIDE (arXiv 2503.07050).** SAEs on DiT activations during denoising find hierarchical features at the 3D, semantic, and class levels. Image only. [arXiv 2503.07050](https://arxiv.org/abs/2503.07050) **[V-snippet]**
- **EraseSAE (2026).** SAEs inside text-to-video diffusion models, used for concept erasure. Argues that flattening hidden states with MLP SAEs loses spatiotemporal structure. [arXiv 2609.03629](https://arxiv.org/pdf/2609.03629) **[V-snippet]**
- **Spatio-temporal SAEs on video encoders (2026).** Standard TopK SAEs assign features unstably across frames. [arXiv 2604.03919](https://arxiv.org/abs/2604.03919) **[V-snippet]**

**Representation alignment**
- **VideoREPA (NeurIPS 2025).** A Token Relation Distillation loss aligns spatial and temporal token relations in CogVideoX with VideoMAEv2 features and improves physics commonsense. It is a training method, not a detector. It is still relevant because it implies that DiT token relations that drift from a video SSL encoder's relations signal physics errors (my inference). Links: [arXiv 2505.23656](https://arxiv.org/abs/2505.23656), code via [videorepa.github.io](https://videorepa.github.io/) (no GitHub URL confirmed). **[V-snippet]**

**The LLM analogue for our localization design**
- **Quiros, Haji, Najafirad, "Localizing Hallucinations: Weakly Supervised Spatio-Temporal Uncertainty Quantification in LLM Activations" (2026).** **[V-fetched]**
  - All-layer activations are windowed, encoded with a ViT, and passed to a Mamba-2 temporal head. The output is a per-token hallucination probability.
  - Trained in two stages: multi-instance learning on claim-level labels (top-k token pooling), then per-token BCE.
  - AUROC 0.921 on RAGTruth with Mistral-7B.
  - Text LLMs only, not video. No code link.
  - Link: [arXiv 2612.09359](https://arxiv.org/html/2612.09359).
- **"Representation-based Broad Hallucination Detectors Fail to Generalize Out of Distribution."** A warning for probe-based detectors. [arXiv 2509.19372](https://arxiv.org/pdf/2509.19372) **[V-snippet]**

### Inferences
- The two probing papers show that physical plausibility is encoded in video DiT activations and not in VAE latents. This directly supports choosing Cosmos DiT block activations as the signal, rather than latents.
- The early-failure results point the same way. Quality is predictable by about step 10/50 (Kwon), physics quantities are decodable early (2610.03154), and HEaD+ works at middle timesteps. Recording activations at a few early-to-mid steps is probably enough, which fits our storage limits.
- Aithal's trajectory variance and Sobieski's LID are unsupervised hallucination scores that need no labels. They are natural baselines to compare against activation-OOD scores. Either can be computed per token: variance of x0-hat per latent token across steps or seeds.
- ST2 shows a weak-supervision recipe that carries over to video. Train with multi-instance learning on clip-level or event-level labels (for example from a VLM judge), then refine to per-token predictions. This avoids needing dense spatiotemporal labels.
- HEaD+ is the clearest precedent for cheap automatic labels. It uses a prompt parser plus an open-vocabulary detector for missing objects. In video, the analogue is a detector plus a tracker for vanishing or duplicated objects.

### Gaps
- No paper found that applies Mahalanobis, kNN, or energy OOD scoring to per-token activations of a video diffusion model for hallucination localization. This looks like open territory, though the search was not exhaustive.
- Not found: which models "Invisible Hand" probed, and whether either probing paper releases code.
- Not checked: the Aithal code URL, and Diffusion Probe (Huang et al., CVPR 2026) and Guo et al. (CVPR 2026), which were seen only as citations.
- No study found on attention heads or layers that carry object identity through occlusion in video DiTs.

## Q2. External models for detecting or localizing hallucinations in generated video (auto-labeling)

### Takeaway
To auto-label Cosmos videos with spatiotemporal boxes, the most practical pipeline combines three parts:
- **Event-level labels** from a VLM judge (VideoPhy-2-AutoEval, VideoScore2, or Cosmos-Reason1 / PhyCritic-style critics).
- **Object permanence and duplication checks** from an open-vocabulary detector plus a SAM2 tracker (Grounded-SAM2).
- **A localizer trained on human-annotated artifact datasets** (BrokenVideos masks; GeneVA and Skyra boxes and timestamps) for appearance artifacts.

No single off-the-shelf tool outputs spatiotemporal hallucination boxes for physics or world-model failures.

### Cited Findings

**Artifact localization datasets usable for training or evaluating a localizer**
- **BrokenVideos (Lin et al., 2025).** 3,254 AI-generated videos with **pixel-level masks** of corrupted regions, checked by humans. Training artifact detectors and MLLMs on it improves localization. Links: [arXiv 2506.20103](https://arxiv.org/abs/2506.20103), dataset [page](https://broken-video-detection-datetsets.github.io/Broken-Video-Detection-Datasets.github.io/). **[V-fetched abstract]**
- **GeneVA.** Human-annotated spatiotemporal artifacts in text-to-video output. Annotators draw bounding boxes, which are interpolated across frames. [arXiv 2509.08818](https://arxiv.org/html/2509.08818) **[V-snippet]**
- **Skyra / ViF-CoT-4K.** AI-generated video artifacts annotated with timestamps and bounding boxes, plus grounded artifact reasoning. [arXiv 2512.15693](https://arxiv.org/html/2512.15693v2) **[V-snippet]**
- **Spotlight.** 600 videos from Veo3, Seedance, and LTX-2 with more than 1,600 fine-grained error localizations and explanations covering physics, semantics, and anatomy. Built to test whether VLMs can localize errors. [Springer](https://link.springer.com/chapter/10.1007/978-3-032-37321-2_1) **[V-snippet]**
- **Full215 (2026 preprint, seen in snippets only).** 215 clips with 275 annotated error events for temporal error localization. **[V-snippet, no URL captured]**

**VLM judges and critics**
- **VideoPhy-2 and VideoPhy-2-AutoEval (ICLR 2026).**
  - The judge scores semantic adherence, physical commonsense, and rule grounding.
  - Joint accuracy 79.1% and F1 51.1 on unseen prompts. VideoCon-Physics gets F1 2.6.
  - The best generator reaches only 22% joint score on the hard subset.
  - Links: [arXiv 2503.06800](https://arxiv.org/abs/2503.06800). **[V-snippet]**
  - NVIDIA's PhyProbe page says VideoPhy2-AutoEval degrades sharply out of domain (on VideoFeedback2). [NVIDIA PhyProbe](https://research.nvidia.com/labs/cosmos-lab/phyprobe/) **[V-snippet]**
- **VideoScore2.** Multi-dimensional evaluator (visual quality, text alignment, physical and commonsense consistency) that writes reasoning before scoring. Trained on VideoFeedback2. [arXiv 2509.22799](https://arxiv.org/html/2509.22799v1) **[V-snippet]**
- **PhyCritic (NVIDIA and UMD, CVPR 2026).**
  - A multimodal critic trained with two-stage RLVR (format, self-prediction, and critic rewards).
  - Outperforms Qwen2.5-VL-7B, Cosmos-Reason1, and RoboBrain-2.0 on PhyCritic-Bench, which is derived from Cosmos-Reason1 questions.
  - The sources found do not mention scoring generated video.
  - Links: [arXiv 2602.11124](https://arxiv.org/abs/2602.11124), [project](https://research.nvidia.com/labs/lpr/phycritic). **[V-snippet]**
- **NVIDIA PhyProbe.** Positions itself as a physical-consistency evaluator and compares against VideoPhy2-AutoEval and VideoScore2. [page](https://research.nvidia.com/labs/cosmos-lab/phyprobe/) **[V-snippet; details not read]**
- **Kwon et al. 2026** (video early failure) used VideoScore2 as an external check and ViCLIP for alignment, so these work as cheap per-clip scorers. [arXiv 2603.14320](https://arxiv.org/html/2603.14320) **[V-fetched]**

**Tracking-based object permanence**
- **World Consistency Score (2025).** Defines an Object Permanence score as the fraction of frames in which each object stays present after its first appearance, averaged over objects. Computed with a detector and a multi-object tracker. [arXiv 2508.00144](https://arxiv.org/abs/2508.00144) **[V-snippet]**
- **WorldModelBench.** Tests object permanence with SAM-based segment matching. Five video models struggled. [summary](https://www.aimodels.fyi/papers/arxiv/worldmodelbench-judging-video-generation-models-as-world) **[V-snippet, aggregator]**
- **WorldBench (2026).** Validation shows SAM2 keeps tracking an object occluded for more than 20 frames. [arXiv 2601.21282](https://arxiv.org/pdf/2601.21282) **[V-snippet]**
- **WBench (2026)** uses SAM2 centroid stability. **WoW-World-Eval (2026)** uses SAM2 point-prompted tracking of robot arms and objects. A **geometric world-model evaluation (2026)** combines SAM 2, point tracking, and 3D reconstruction, and reports objects vanishing and reappearing. Links: [WBench 2605.25874](https://arxiv.org/html/2605.25874), [WoW 2601.04137](https://arxiv.org/html/2601.04137v1), [2605.15185](https://arxiv.org/pdf/2605.15185). **[V-snippet]**

### Inferences
- Suggested cheap auto-label pipeline for Cosmos clips (assembled from the tools above; not validated by any single paper):
  1. Grounding DINO or OWLv2 finds prompted or first-frame objects.
  2. SAM2 propagates masks through the clip.
  3. A track is flagged as a vanishing event when it disappears without an occluder or frame exit, and as a duplication event when an identical new track spawns.
  4. Each event yields mask, box, and frame range, which can be downsampled to the latent token grid (Cosmos uses 8× spatial and 4× temporal VAE compression plus 2×2 patching; worth checking in the repo).
  5. A VLM judge (VideoPhy-2-AutoEval or VideoScore2) adds clip-level physics and hallucination labels for MIL training.
  6. A localizer trained on BrokenVideos adds pixel masks for appearance artifacts.
- Optical-flow consistency checks (RAFT or similar forward-backward warping error) are a standard extra heuristic for flicker and morphing. **[Inferred; no paper on generated-video hallucinations was fetched for this]**
- A Spotlight-style result implies that VLMs alone localize poorly. Treat VLM output as clip or event-level weak labels, not as boxes.
- VideoPhy-2-AutoEval performs poorly out of domain, which matters for Cosmos driving and robotics footage. Validate on a small hand-labeled set.

### Gaps
- PhyCritic's use on generated video, and its code release, are unconfirmed.
- Cosmos-Reason1 as a video critic: not found in this session's sources. Its use as a critic or reward for Cosmos generation is **[Inferred]** and should be checked in the Cosmos-Reason1 paper or repo.
- Code and licenses for GeneVA, Skyra, Spotlight, and Full215 were not checked.
- Not found: any benchmark of how accurately SAM2-based permanence checks flag real hallucinations (precision and recall).

## Q3. Hallucination in world models specifically (object permanence, counterfactuals, mechanistic analyses)

### Takeaway
Many benchmarks measure world-model failures such as permanence, solidity, and geometric consistency, and several papers add memory or attention mechanisms to fix them. No mechanistic study was found that locates where, in which layers, heads, or tokens, a video world model's hallucination arises. The probing papers in Q1 come closest.

### Cited Findings
- **"Training Object Permanence in World Models" (WROP, 2026).** A Blender benchmark of 150 tasks for permanence and solidity. Documented failure: the model loses "what is where" during occlusion and generates an exit event that does not match the trajectories. [arXiv 2609.28654](https://arxiv.org/html/2609.28654v1) **[V-snippet]**
- **WorldDirector (2026).** Fixes persistence by amplifying self-attention between current tokens and context tokens of the same dynamic object identity. This implicitly identifies weak cross-frame attention to object tokens as a failure mode. [arXiv 2607.02517](https://arxiv.org/pdf/2607.02517) **[V-snippet]**
- **"When to Lock Attention: Training-Free KV Control in Video Diffusion" (2026).** Links video diffusion hallucination to mode interpolation and controls the KV cache without training. [arXiv 2603.09657](https://arxiv.org/pdf/2603.09657) **[V-snippet]**
- **"The Invisible Hand of Physics".** Video DiTs encode plausibility internally ("know more than they show"), which is a mechanistic hint that hallucinations can be detected from inside the model. [arXiv 2606.05328](https://arxiv.org/abs/2606.05328) **[V-fetched]**
- **Benchmarks of world-model physical consistency:** WorldModelBench, WorldBench ([2601.21282](https://arxiv.org/pdf/2601.21282)), WoW-World-Eval ([2601.04137](https://arxiv.org/html/2601.04137v1)), and IntPhys 2 ([2506.09849](https://arxiv.org/pdf/2506.09849)). **[V-snippet]**

### Inferences
- The WorldDirector fix (boosting same-identity cross-frame attention) suggests a concrete internal feature for Cosmos. Low attention mass from an object's tokens to that object's earlier tokens may precede vanishing or identity swaps. This is testable alongside activation OOD.
- The framing "knows more than it shows" fits the self-detection hypothesis: OOD or probe signals in middle DiT blocks may flag hallucinations that never surface as visible quality drops.

### Gaps
- No "counterfactual hallucination" work for world models was found.
- No attention-head or circuit analysis of occlusion or permanence in video DiTs was found.
- No analyses specific to Cosmos were found.

## Q4. OOD detection methods for high-dimensional token features

### Takeaway
Mahalanobis (global or class-conditional) and deep kNN on frozen features are the standard strong baselines, and they get better as backbones scale. Diffusion-based alternatives exist, such as feature reconstruction and posterior-covariance spectra. None of these has been applied to per-token features of a video DiT for hallucination localization.

### Cited Findings
- **Sun et al., "Out-of-Distribution Detection with Deep Nearest Neighbors" (ICML 2022).**
  - Scores by distance to the k-th nearest neighbor of normalized embeddings.
  - Avoids inverting a covariance matrix, which Mahalanobis needs and which can be numerically unstable.
  - Does not assume Gaussian-mixture features.
  - Link: [arXiv 2204.06507](https://arxiv.org/pdf/2204.06507). **[V-snippet]**
- **2026 study across 59 backbone and task pairs.** Label-free global Mahalanobis on scaled frozen backbones is a strong OOD detector. The gap to local score-curvature detectors (ReSCOPED, a diffusion-based typicality estimator) narrows with scale. [arXiv 2605.05638](https://arxiv.org/html/2605.05638) **[V-snippet]**
- **EigenScore (2025).** Uses the eigenvalue spectrum of a diffusion model's posterior covariance. OOD inputs inflate posterior covariance. [arXiv 2510.07206](https://arxiv.org/html/2510.07206v1) **[V-snippet]**
- **LFDN: Diffusion-based Layer-wise Semantic Reconstruction (2024).** Adds noise to multi-layer features, reconstructs them with a diffusion model, and scores by reconstruction error in feature space. [arXiv 2411.10701](https://arxiv.org/html/2411.10701v1) **[V-snippet]**
- **Sobieski et al. 2026.** LID inflation is a geometric OOD-style signal for diffusion hallucinations. [arXiv 2605.05026](https://arxiv.org/abs/2605.05026) **[V-snippet]**

### Inferences
- For Cosmos per-token features (a large hidden dimension times many tokens), practical options are:
  - Mahalanobis after PCA to a few hundred dimensions, conditioned per block, per timestep, and possibly on spatial position or token type.
  - kNN with FAISS on L2-normalized, PCA-reduced tokens, using a subsampled reference bank to meet storage limits.
  - A small normalizing flow or Gaussian-mixture density per block as a learned density.
  - **[Inferred]** Energy scores need a classifier head, so they apply only if probes are trained.
- Token features vary systematically with position, timestep, and conditioning (for example the context frames). The reference statistics must be conditioned on these. Otherwise OOD scores will track position or timestep rather than hallucination. **[Inferred]**
- The "detectors fail to generalize OOD" result ([2509.19372](https://arxiv.org/pdf/2509.19372)) argues for unsupervised OOD scoring as the main method and supervised probes as secondary, which fits the project's framing.

### Gaps
- No published comparison of Mahalanobis, kNN, and flow scores on diffusion-transformer token features for hallucination was found.
- No guidance was found on reference-set size or dimensionality reduction for token-level OOD at video scale.
