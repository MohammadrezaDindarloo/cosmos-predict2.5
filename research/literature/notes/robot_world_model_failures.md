# Robot / Embodied Video World Model Failures: Benchmarks, Labelled Failures, Reusable Inputs

Notes date: 2026-12-08. "Verified" means I read the primary page or API response. "Search-summary" means the claim came only from a search-engine digest of the primary page, not from my own read. The pass was capped at about 15 tool calls, so many named benchmarks are not covered (see Gaps).

## 1. Which world-model evaluations on robot data release failure labels or taxonomies, and what failures do they report (and how often)?

### Takeaway
By late 2026 several papers have a fine-grained failure taxonomy that matches our phenomena: object disappearance, emergence or duplication, interpenetration, teleportation and identity swap. These are RoboGaze, RobotAPO, RBench/ReVidgen and RoboTrustBench. Only RobotAPO reports per-category frequencies (on AgiBot, Wan2.2-based). RoboGaze is the most directly relevant because its clips were generated with Cosmos-Predict2.5. I found no labelled failure-video dataset that is verified as released, with per-clip hallucination labels, for Cosmos-Predict2.5.

### Cited Findings
- **RoboGaze (arXiv 2606.28385)** (verified). Two-level taxonomy with 6 dimensions and 30 types. **Object-Scene Consistency:** object_hallucination, object_disappearance, object_identity_swap, object_distortion, object_color_or_shape_drift. **Robot-Body:** hallucinated_robot_part, missing_robot_part, duplicated_arm_or_gripper, robot_body_deformation, left_right_robot_identity_confusion. **Physical Plausibility:** object_teleportation, object_floating, object_penetration, impossible_motion, grasp_without_visible_support. The remaining dimensions are Task Progress, Instruction Consistency and Visual Quality. — [RoboGaze](https://arxiv.org/html/2606.28385v1)
  - Data: 382 clips. **Cosmos-Predict2.5 generated the GR1-Sim (154) and GR1-Real (100) clips.** The DROID-MV clips (128) came from the GR00T-Dreams-DROID checkpoint. Inputs were the first frames of held-out trajectories from [nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim), [GR00T-GR1](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-GR1) and [GR00T-Eval](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Eval), plus DROID instructions. The GR1-Real first frames were edited with Gemini. — [RoboGaze](https://arxiv.org/html/2606.28385v1)
  - Frequencies: no per-type counts are given. 21 of 382 clips (5.5%) have a cascading multi-dimension failure. The project page is https://robogaze-eval.github.io/. The paper does not explicitly state that annotated videos are released, and gives no license. — [RoboGaze](https://arxiv.org/html/2606.28385v1)
- **RobotAPO / AgiBot-PhysPref (arXiv 2610.09454)** (verified). Five-way taxonomy with primary-label frequencies over 10,000 samples: contact causality 29.36%, invalid interaction/other 20.74%, **interpenetration 20.72%**, **entity consistency (appear/vanish/identity) 16.32%**, **unsupported floating after release 12.86%**. The samples come from 40,000 Wan2.2-TI2V-5B SFT rollouts over 200 AgiBot task IDs, each conditioned on a first frame and a task instruction. The paper does not evaluate Cosmos. **No release link**: it says only that any future release will document licenses. — [RobotAPO](https://arxiv.org/html/2610.09454)
- **RBench / ReVidgen, "Rethinking Video Generation Model for the Embodied World" (arXiv 2601.15282)** (verified). 650 image-text pairs across 5 task categories and 4 embodiment types. It evaluates 25 models; **Cosmos 2.5 ranks 9th of 25 (avg 0.464)**. Failure modes are floating/penetration, **emergence/disappearance/duplication of entities** (examples: a robot arm vanishing, noodle packs duplicating), non-contact attachment or incorrect grasp, missing actions, and morphology or attribute drift. These are qualitative only, with no frequencies. Links: [project](https://dagroup-pku.github.io/ReVidgen.github.io/), [GitHub](https://github.com/DAGroup-PKU/ReVidgen/), [RoVid-X HF](https://huggingface.co/datasets/DAGroup-PKU/RoVid-X/). I did not confirm whether the RBench first frames, prompts and generated videos are released. — [arXiv 2601.15282](https://arxiv.org/html/2601.15282v1)
- **RoboTrustBench (arXiv 2606.01600)** (verified). 1,207 expert-validated instruction-image pairs from real DROID episodes. There are 4 scenarios: Normal, Constraint-sensitive, **Counterfactual** (instruction conflicts with the scene) and Adversarial (unsafe). It scores 13 criteria across 6 dimensions. The project page lists Kling-v2.6 and Veo-3.1-Fast; the abstract says 7 models were tested. Failure examples include a hallucinated cup, a warped gripper, a floating lid and a warped cabinet. In counterfactual cases, videos that appear to complete the task score lower on entity consistency. — [abstract](https://arxiv.org/abs/2606.01600), [project](https://huiqiongli.github.io/RoboTrustBench/)
- **WorldEval (arXiv 2505.19017)** (search-summary). The project page has a "Failure Cases" section that pairs real and generated rollouts, for example "Clean the table" and "Pick up the hammer, then strike the red block". It also reports that the world model cannot produce meaningful videos for unsafe actions. — [project](https://worldeval.github.io/), [paper](https://arxiv.org/pdf/2505.19017)
- **dWorldEval (arXiv 2604.22152)** (search-summary) reports that WorldEval sometimes hallucinates objects that aren't present. — [dWorldEval](https://arxiv.org/html/2604.22152v1)
- **"Scalable Policy Evaluation with Video World Models" (arXiv 2511.11520)** (search-summary) lists the failure modes as hallucination, multi-view inconsistency that leaves the scene static, and compounding autoregressive error. A companion page shows labelled success and failure rollouts. — [paper](https://arxiv.org/html/2511.11520), [page](https://miscsubmission.github.io/world_model_policy_eval/)
- **CureWM, "World Models Dream of Success" (arXiv 2610.09134)** (verified abstract). It studies four released action-conditioned robot world-model checkpoints from two architecture families. These checkpoints predict success-like outcomes for verified failures about 80% of the time on 484 held-out LIBERO failure counterfactuals, and 90% on a physical arm. Fine-tuning on counterfactual failures lowers this to 30–43% and 33%. Code: https://github.com/jiuyixu25/CureWM. I did not confirm which checkpoints were tested. — [abs](https://arxiv.org/abs/2610.09134)
- **WoVR (arXiv 2602.13977)** (search-summary) defines hallucination as a systematic mismatch between imagined and real states in closed-loop rollouts, illustrated by an imagined successful grasp that fails in reality. — [WoVR](https://www.arxiv.org/pdf/2602.13977)
- **DreamGen Bench (NVIDIA GR00T-Dreams)** (search-summary). It scores Instruction Following and Physics Alignment with a VLM judge (Qwen2.5-VL) and human checks, on about 50 videos per setup (RoboCasa, GR1 Object, GR1 Behavior, GR1 Environment), for Cosmos, WAN2.1, Hunyuan and CogVideoX. The README warns that it may not judge physics in a detailed manner. It gives binary or score labels, not a hallucination taxonomy. — [GR00T-Dreams README](https://raw.githubusercontent.com/NVIDIA/GR00T-Dreams/main/README.md), [DreamGen](https://arxiv.org/html/2505.12705v2)
- **EWMBench (AgiBot, arXiv 2505.09694)** (verified via HF API). The HF dataset `agibot-world/EWMBench` contains `gt_dataset.tar` and **`generated_samples.tar`** under license **cc-by-nc-sa-4.0**. It scores scene consistency, motion correctness and semantic alignment with continuous metrics, not hallucination labels. — [HF dataset](https://huggingface.co/datasets/agibot-world/EWMBench), [paper](https://arxiv.org/abs/2505.09694), [GitHub](https://github.com/AgibotTech/EWMBench)
- **Cosmos model card** (search-summary). It acknowledges "disappearing or morphing objects" as a known limitation of Cosmos-Transfer2.5. — [build.nvidia.com model card](https://build.nvidia.com/nvidia/cosmos-transfer2_5-2b/modelcard)

### Inferences
- The categories in RoboGaze and RobotAPO (disappearance, duplication, identity swap, penetration, teleportation, floating) map almost exactly onto the Bridge banana case: one object disappears while a duplicate appears in the gripper. **RoboGaze's taxonomy is the best label schema to adopt** for our dataset, and it was built on Cosmos-Predict2.5 outputs.
- The RobotAPO base rates are for Wan2.2 on AgiBot. As a rough prior, appear/vanish/identity failures are about 16% and penetration about 21% of *flagged physically-invalid* samples. They are not rates across all generations.

### Gaps
- I could not confirm that RoboGaze's 382 labelled Cosmos clips are downloadable. Check https://robogaze-eval.github.io/.
- RobotAPO's AgiBot-PhysPref (10k labelled preference pairs) is not released.
- I did not cover these benchmarks within the call budget: EWMBench failure stats, WorldSimBench, 1X World Model Challenge, Ctrl-World failure galleries, IRASim, UniSim, Genie Envisioner, Vidar, RoboScape, VPP, AgiBot World Challenge, WorldGym details, and Cosmos-Predict2 robot post-training evals.
- I did not check whether RBench releases generated videos with labels.

## 2. Which provide inputs (first frame + text) that are easy to reuse for image-to-video?

### Takeaway
**RoboTrustBench is the most plug-and-play option.** It has 1,207 DROID first frames as PNGs, each with a JSON `language_instruction`, and includes counterfactual and adversarial instructions built to induce hallucination. RoboGaze's NVIDIA GR00T HF datasets and RBench's 650 image-text pairs are the next best options.

### Cited Findings
- **RoboTrustBench HF dataset** (verified via HF API). File counts in `data/` are A_Normal 1,066, B_Constraint-sensitive 690, C_Counterfactual 456 and D_Adversarial 202. These are PNG/JSON pairs, giving 533/345/228/101 = 1,207 pairs. Each PNG is a DROID `varied_camera_1_left_image`. Example meta: `{"language_instruction": "Use the robotic arm to put the marker in the mug.", "uuid": "REAL+4dbb5646+2023-04-14-16h-25m-24s", "traj_id": "Fri_Apr_14_16:25:24_2023"}`. Parquet configs `preview` and `full` are also provided. **No license field** in the card metadata. — [HF](https://huggingface.co/datasets/Huiqiong0124/RoboTrustBench_Dataset)
- **RoboGaze input pipeline** (verified). It uses the initial frame of held-out trajectories from NVIDIA HF datasets plus a generated instruction, and Cosmos-Predict2.5 as the generator. The same recipe can be reproduced from [GR00T-Teleop-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim), [GR00T-GR1](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-GR1) and [GR00T-Eval](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Eval). — [RoboGaze](https://arxiv.org/html/2606.28385v1)
- **RBench**: 650 image-text pairs whose keyframes come from public datasets and online sources, with newly written prompts. — [arXiv 2601.15282](https://arxiv.org/html/2601.15282v1)
- **EWMBench** `gt_dataset.tar` holds the ground-truth AgiBot episodes. One later paper reports that the public set is small (21 samples across 7 tasks); this is search-summary only. — [HF](https://huggingface.co/datasets/agibot-world/EWMBench)
- **DreamGen Bench**: the GR00T-Dreams repo includes instructions for reproducing DreamGenBench numbers with cosmos-predict2 (search-summary). — [README](https://raw.githubusercontent.com/NVIDIA/GR00T-Dreams/main/README.md)

### Inferences
- RoboTrustBench frames are DROID 1280x720-class stereo-left images (inferred from the DROID camera naming), close to Cosmos's 1280x704 aspect ratio. Its counterfactual split is a ready-made "prompt conflicts with image" stress set.
- Running Cosmos-Predict2.5 2B on the RoboTrustBench and RBench inputs, then labelling with the RoboGaze taxonomy, would give a dataset that can be compared with published work.

### Gaps
- RoboTrustBench license is unstated. Ask the authors before redistributing. DROID itself is CC-BY 4.0.
- I did not verify RBench's input release format.

## 3. Real robot frame datasets (Bridge V2, DROID, OXE, AgiBot, LIBERO): ease of getting first frames + task text, and licenses

### Takeaway
DROID (CC-BY 4.0) is the easiest to access in pre-extracted form, via RoboTrustBench's PNG+instruction pairs. The Bridge V2 license and the AgiBot, OXE and LIBERO details were not verified in this pass.

### Cited Findings
- DROID: "We open-source the full DROID dataset under CC-BY 4.0 license". — [DROID paper](https://arxiv.org/html/2403.12945v2)
- BridgeData V2 has 60,096 trajectories across 24 environments and is conditioned on goal images or natural-language instructions. — [BridgeData V2 paper](https://arxiv.org/abs/2308.12952v3)
- EWMBench (AgiBot-derived) data is cc-by-nc-sa-4.0 (verified via HF API). — [HF](https://huggingface.co/datasets/agibot-world/EWMBench)

### Inferences
- From memory, not verified this session: BridgeData V2 is CC-BY 4.0 per its project site, and the AgiBot World dataset uses a CC BY-NC-SA 4.0 style license. Verify both at https://rail-berkeley.github.io/bridgedata/ and https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta.

### Gaps
- I did not verify these: Bridge V2 license text, OXE per-subset licenses, LIBERO license, or AgiBot World terms (gated HF access).

## 4. Community resources (GitHub issues, forums, Reddit, HF galleries) documenting Cosmos and world-model failures

### Takeaway
Community reports of Cosmos hallucinations are sparse. The nvidia-cosmos GitHub org has **no issue that explicitly reports object vanishing or duplication** in Predict2.5. The closest items are a Transfer2.5 report of a dropped object reappearing at 480p and an object-editing background-loss bug.

### Cited Findings
- GitHub search API over the org (`disappear`, `hallucination`, `artifact`, `vanish`, `duplicate`) found no Predict2.5 issue about object permanence. The relevant hits:
  - [cosmos-transfer2.5#144](https://github.com/nvidia-cosmos/cosmos-transfer2.5/issues/144), "Output Quality When Reducing Resolution from 720 to 480". It is mirrored on the [NVIDIA forum](https://forums.developer.nvidia.com/t/question-output-quality-when-reducing-resolution-from-720-to-480-with-cosmos-transfer2-5/360254). The search summary says that in a robotics example a tomato is dropped and picked up again around 8 s at 480p, and that this does not happen at 720p.
  - [cosmos-predict2.5#139](https://github.com/nvidia-cosmos/cosmos-predict2.5/issues/139) and [cosmos-transfer2.5#209](https://github.com/nvidia-cosmos/cosmos-transfer2.5/issues/209), "Background lost during object editing when vace_has_mask is enabled".
  - [cosmos-transfer2.5#205](https://github.com/nvidia-cosmos/cosmos-transfer2.5/issues/205), video distortion with cfg_parallel and context parallelism.
  - [cosmos-predict2.5#151](https://github.com/nvidia-cosmos/cosmos-predict2.5/pull/151), "Fix: drop reconstructed conditioning frame in action-conditioned autoregressive concat". This is a bug fix relevant to action-conditioned rollouts.
- The cosmos-cookbook has a "physical plausibility check" recipe (PR #56), which uses Cosmos-Reason as a judge. — [PR #56](https://github.com/nvidia-cosmos/cosmos-cookbook/pull/56)

### Inferences
- The 480p vs 720p report suggests resolution affects how often permanence fails. Our runs at 1280x704 may give lower hallucination rates than 480p runs, which could be a useful control variable.

### Gaps
- I did not search Reddit, X, HF Spaces galleries or "AI video fails" datasets within the budget.

## 5. Work that intentionally induces hallucinations (counterfactual or adversarial prompts, occlusion, object-permanence tests)

### Takeaway
RoboTrustBench (counterfactual and adversarial DROID prompts, plus target-object occlusion under constraint-sensitive) and WROP (object-permanence exams in Blender) are the main deliberate stress tests. CureWM builds counterfactual *failure* actions for action-conditioned models.

### Cited Findings
- RoboTrustBench Counterfactual split: instructions that conflict with the observed world (228 pairs). Its Constraint-sensitive split includes target-object occlusion and trajectory constraints, where models do worse. Failure examples include a hallucinated cup. — [project](https://huiqiongli.github.io/RoboTrustBench/), [HF](https://huggingface.co/datasets/Huiqiong0124/RoboTrustBench_Dataset)
- WROP, "Training Object Permanence in World Models" (arXiv 2609.28654): 150 cognitive-science-inspired tasks generated in Blender with 10k+ samples per task. It releases a 1.5M-sample training corpus, a 300-question exam, and model answers and scores. It tests 14 video models; Cosmos is not mentioned. The search summary names its failure modes "representation dropout" (earlier objects get lost) and "causal decoupling". — [abs](https://arxiv.org/abs/2609.28654), [project](https://object-permanence.world)
- CureWM builds execution-verified counterfactual failures from successful LIBERO demos to probe action-conditioned models. — [abs](https://arxiv.org/abs/2610.09134), [code](https://github.com/jiuyixu25/CureWM)
- WorldEval: unsafe-action inputs give meaningless videos (search-summary). — [project](https://worldeval.github.io/)

### Inferences
- WROP's exam is synthetic (Blender), not tabletop robotics. It is useful as an out-of-distribution permanence probe, but the Cosmos image2world prompts would need adapting.

### Gaps
- I found no study that applies occlusion or object-permanence stress tests to Cosmos-Predict2.5 specifically.
- I did not verify WROP's exact license or data format.
