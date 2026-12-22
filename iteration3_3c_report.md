# Iteration 3.3C Report: Serving Speed and SceneSplat Compatibility

**Date:** 2026-12-22
**Status:** Speed benchmark complete. SceneSplat integration skipped because its weights are gated.
**Predecessor:** [iteration3_3b_report.md](iteration3_3b_report.md)

## 1. Verdict

- **The 300 ms target is met by a smaller model.** A Qwen3-0.6B student in vLLM answers in **166 ms** on average (p95 196 ms), about 23 times faster than the current setup.
- **The 4B model just misses it.** Compressed to 4 bits in vLLM, it averages **322 ms** (p95 392 ms), about 12 times faster than now.
- **Accuracy differences are mostly within noise.** The student's one measurable change against the 4B model is a lower held-out distance error. Its ScanNet grounding is lower (37.50% vs. 50.00%), which is not significant on 32 questions.
- **The student is the first of our recent models that reads the position token, though weakly.** Its direction answers still collapse to "directly in front".
- **SceneSplat installs and runs in its own environment,** but its trained weights need a Hugging Face login and accepted terms. It was not integrated.

## 2. Speed

Each setup answered the same 240 locked questions one at a time on an `NVIDIA L4`, with greedy decoding and full-sentence answers of about 24 tokens.

![Speed and accuracy](results/v3_3c_speed.jpg)

| Setup | Mean ms | Median ms | p95 ms | Same answers as 4B NF4 |
| :--- | ---: | ---: | ---: | ---: |
| Current: 4B NF4 + LoRA (HF) | 3748 | 4073 | 4581 | 100.0% |
| 4B merged bf16 (HF) | 1523 | 1652 | 1871 | 22.9% |
| 4B merged bf16 (vLLM) | 832 | 900 | 1008 | 24.6% |
| 4B 8-bit FP8 (vLLM) | 522 | 563 | 636 | 20.4% |
| 4B 4-bit W4 (vLLM) | 322 | 345 | 392 | 15.8% |
| 0.6B student bf16 (HF) | 1148 | 1242 | 1412 | 4.6% |
| 0.6B student bf16 (vLLM) | 166 | 178 | 196 | 4.2% |

- The merged and student rows start the clock at the finished prompt. Building the prompt, including the projector, adds 1.9 ms. The "Current" row comes from the normal evaluator.
- Object features (Uni3D and SigLIP2) are computed once per scene in advance and are not included in any row.
- vLLM startup took 186 s the first time and 47 to 77 s afterwards.
- Weights take 7.56 GiB for 4B `bf16`, 4.35 GiB for FP8, 2.49 GiB for W4 and 1.12 GiB for the student. vLLM reserves more memory than this for its cache.

**Why the answers change.** The adapter was trained on 4-bit NF4 weights. Merging it into the unquantized weights gives a slightly different model, so only 23% of answers stay word-for-word the same. Of the 185 changed answers, 119 differ only in their decimal numbers. The same merged weights give identical answers in Hugging Face and vLLM on 69% of questions.

## 3. Accuracy of each setup

**Held-out real 3DGS**

| Setup | Grounding | Dist. MAE, norm | Nearest | Octant exact | Color |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Current: 4B NF4 + LoRA (HF) | 22.22% | 0.3974 | 50.00% | 5.56% | 12.50% |
| 4B merged bf16 (HF) | 22.22% | 0.4011 | 35.71% | 5.56% | 12.50% |
| 4B merged bf16 (vLLM) | 22.22% | 0.4192 | 42.86% | 5.56% | 12.50% |
| 4B 8-bit FP8 (vLLM) | 22.22% | 0.4224 | 50.00% | 5.56% | 12.50% |
| 4B 4-bit W4 (vLLM) | 22.22% | 0.3682 | 50.00% | 5.56% | 12.50% |
| 0.6B student bf16 (HF) | 33.33% | 0.3192 | 35.71% | 5.56% | 25.00% |
| 0.6B student bf16 (vLLM) | 22.22% | 0.3183 | 35.71% | 5.56% | 25.00% |

**Unseen ScanNet val**

| Setup | Grounding | Dist. MAE, norm | Nearest | Octant exact | Color |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Current: 4B NF4 + LoRA (HF) | 50.00% | 0.2897 | 40.62% | 25.00% | 31.25% |
| 4B merged bf16 (HF) | 40.62% | 0.2841 | 37.50% | 25.00% | 31.25% |
| 4B merged bf16 (vLLM) | 40.62% | 0.2869 | 34.38% | 25.00% | 34.38% |
| 4B 8-bit FP8 (vLLM) | 43.75% | 0.2790 | 37.50% | 25.00% | 28.12% |
| 4B 4-bit W4 (vLLM) | 46.88% | 0.2838 | 46.88% | 25.00% | 40.62% |
| 0.6B student bf16 (HF) | 40.62% | 0.2918 | 46.88% | 25.00% | 28.12% |
| 0.6B student bf16 (vLLM) | 37.50% | 0.2640 | 43.75% | 25.00% | 28.12% |

Tested against the current setup, two changes stand out:

- **Student, held-out distance error:** 0.3974 to 0.3183 (95% CI of the change -0.144 to -0.014).
- **4B W4, held-out distance within 0.25:** 36.36% to 68.18% (p = 0.016). Its average error did not change measurably, so this is probably a small shift in the typical guess.

These are 2 results out of 84 comparisons without correction, so a few would be expected by chance. Changing only the engine also moves scores: the same student weights give a ScanNet distance error of 0.2918 in Hugging Face and 0.2640 in vLLM.

## 4. The 0.6B student

The student uses the v3.3A recipe with a smaller language model: same training questions, crop features, learning rates and step counts. Stage 1 took 544 s and Stage 2 took 2,616 s, with a 3.98 GB peak.

It learned from the same geometry-derived labels as the 4B model. It did not copy answers from the 4B model or any other model, so "student" here means a smaller model and not a distilled one. It has not had GRPO, so v3.3A is the like-for-like comparison:

| Metric | Held-out 4B v3.3A | Held-out 0.6B | ScanNet 4B v3.3A | ScanNet 0.6B |
| :--- | ---: | ---: | ---: | ---: |
| Grounding | 22.22% | 22.22% | 50.00% | 37.50% |
| Distance MAE, norm | 0.5918 | 0.3183 | 0.3391 | 0.2640 |
| Nearest | 50.00% | 35.71% | 40.62% | 43.75% |
| 8-octant exact | 22.22% | 5.56% | 9.38% | 25.00% |
| Color | 12.50% | 25.00% | 37.50% | 28.12% |

### It partly reads positions

Swapping position tokens between objects raises the student's answer loss on every split. It never did for the 4B models.

| Answer loss | Tokens intact | Position swapped | Change |
| :--- | ---: | ---: | ---: |
| ScanNet val, 4B v3.3A | 0.4805 | 0.4805 | 0.0000 |
| ScanNet val, 0.6B student | 0.4446 | 0.4881 | +0.0435 |
| Held-out 3DGS, 4B v3.3A | 1.1678 | 1.1635 | -0.0043 |
| Held-out 3DGS, 0.6B student | 1.0092 | 1.1278 | +0.1186 |

Shuffling the student's ScanNet distance answers between questions raises the error from 0.264 to 0.338, so those answers do depend on the question. On held-out rooms the rise is small (0.318 to 0.333).

The position tokens explain part of this. The table shows how much they differ between objects, as a share of token size, on ScanNet val:

| Model | After Stage 1 | After Stage 2 |
| :--- | ---: | ---: |
| 4B v3.3A | 0.111 | 0.113 |
| 0.6B student | 0.136 | 0.241 |

Both models lose the distinction in Stage 1. The student recovers part of it in Stage 2 and the 4B model does not, even though both keep projector weights in `bf16`. Rounding alone therefore does not explain the problem, and the planned fix needs the extra coordinate loss as well as `fp32` weights.

This is one run with one seed. The student still answers "directly in front" to all 50 direction questions, so it is not doing reliable spatial reasoning.

## 5. SceneSplat compatibility

| Check | Result |
| :--- | :--- |
| Install in a separate environment | Works: Python 3.10, PyTorch 2.4.1, CUDA 12.4, 5.6 GB. The upstream `env.yaml` pins 2.4.1, although its README says 2.5.1. |
| Main `gsplat` environment | Unchanged (PyTorch 2.14.1, gsplat 1.5.3) |
| `presello_room` (10,413 Gaussians after downsampling) | Runs: 768 numbers per Gaussian, 2.6 s, 1.9 GB |
| `room` (555,630 Gaussians after downsampling) | Out of memory: one step asked for 17 GiB |
| Trained weights | **Blocked.** The download returns 401 without a Hugging Face login and accepted terms. |

The forward passes used random weights, so they show that the code runs and say nothing about feature quality. Flash attention was left out because it needs a matching CUDA compiler. That is the likely reason the large room ran out of memory, but it was not tested.

**To unblock it,** the Splat-Sense owner must accept the terms on the [checkpoint page](https://huggingface.co/GaussianWorld/SceneSplat_checkpoint) and add a Hugging Face token to Colab Secrets. Large scenes would also need flash attention or splitting into chunks.

## 6. Skipped or failed

- **NF4 in vLLM:** vLLM 0.35.0 no longer accepts `bitsandbytes`. FP8 and a 4-bit `compressed-tensors` checkpoint were used instead.
- **Qwen3-1.7B student:** not trained, because the 0.6B model already met the target.
- **4-bit student and shorter answers:** not tested. Shorter answers would probably bring the 4B model under 300 ms.

## 7. Limits

- Accuracy counts are small: 8 to 32 questions per task and split.
- Speeds are for one question at a time. Throughput with many users was not measured.
- Runs use the opt-in crop fusion (`renders_2d_count = 4491`, offline). `openrouter_api_calls = 0` and `gemini_api_calls = 0`.

## 8. Recommended next step

Fix the position token on the 0.6B student first. It trains in under an hour and already shows a weak position signal. Use `fp32` projector weights and a loss that recovers each object's coordinates. If swapping positions then clearly raises the loss and direction answers stop collapsing, repeat on the 4B model and rerun GRPO.

## 9. Files

| File | Role |
| :--- | :--- |
| [speed_v3_3c.py](speed_v3_3c.py) | Merging, timing and scoring |
| [quantize_w4_v3_3c.py](quantize_w4_v3_3c.py) | 4-bit compression for vLLM |
| [plot_speed_v3_3c.py](plot_speed_v3_3c.py) | Tables and chart |
| [scenesplat_install_v3_3c.sh](scenesplat_install_v3_3c.sh), [scenesplat_check_v3_3c.py](scenesplat_check_v3_3c.py) | Isolated SceneSplat install and check |
| [v3_3c_speed_results.json](results/v3_3c_speed_results.json) | All timings, metrics, paired tests and answers |

Student checkpoint: `/content/checkpoints_v3_3c_student/stage2_final/`, backed up to `/content/drive/MyDrive/spatial_3dgs_v3_3c_checkpoints/student_06b/stage2_final/`.
