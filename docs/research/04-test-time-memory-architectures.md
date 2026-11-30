# Test-time learning / fast-weight memory architectures 2023–Nov 2026 — condensed survey (verified via arXiv API / GitHub API)

## One idea behind all of it
A layer keeps a state W (matrix, MLP, sparse slots) and takes optimizer steps on an inner loss (usually key→value regression) per token/chunk; output = W(q). Outer loop (slow, pre-training) learns projections, learning rates, gates, init. Two consequences: (1) **the memory resets at every sequence/document boundary** in every LM paper, even when called "long-term"/"persistent"; (2) "TTT" vs "linear attention" is largely naming — NVIDIA (2602.21204, ICML 2026) shows TTT with KV binding reduces to learned linear attention when the inner model's last layer is linear.

## TTT line
- TTT layers (2407.04620): hidden state = linear map or 2-layer MLP, one GD step on self-supervised reconstruction per mini-batch of ~16 tokens; 125M–1.3B; keeps lowering perplexity with context where Mamba plateaus.
- LaCT "TTT done right" (2505.23884): huge chunks (2K–1M tokens), SwiGLU fast weight, Muon inner optimizer, GPU utilisation <5% → up to 70%; pure PyTorch minimal version.
- TTT-E2E (2512.23675): meta-learned init, inner loop = next-token prediction updating MLPs of last quarter of blocks; scales like full attention at 3B; but S-NIAH at 128K ≈ 0.05 (exact recall collapses).
- **In-Place TTT** (ByteDance, 2604.06169, ICLR 2026 Oral): the MLP down-projection W_down of an existing LLM becomes the fast weight; chunk-wise rank-one update ΔW_down = η Σ V_t Z_tᵀ aligned with next-token prediction; reset at document boundaries; retrofitted to Qwen3-4B (35B tokens of continued training): RULER 64k 74.3 → 78.7. Code (Apache-2.0).
- Follow-ups: TTT-NTP (2606.21803), TTCD (2608.01672: long-window teacher supervises short-window student's fast weights → writes target future usefulness), **Select-TTT (2610.36794): In-Place TTT gains largely disappear on realistic web QA; fix = scale write strength by relevance to the query**, Self-Guided TTT (2607.09415: TTT on random spans hurts, on model-picked evidence spans helps), uTTT (2610.05484: one fast memory shared across layers), Delayed Supervision (2609.32312: questions asked long after the fact; retention vs revision), Double-Take (2610.13073: interference from single-step writes).
- Elastic TTT (2604.07350, vision): EWC-style Fisher prior pulling fast weights toward an EMA anchor of past fast weights — clearest anti-forgetting mechanism inside fast weights.

## Google line
- **Titans** (2501.00663): deep MLP memory, ℓ = ‖M(k)−v‖², surprise with momentum, weight-decay forgetting; MAC/MAG/MAL variants; 760M wiki ppl: Transformer++ 25.21, Gated DeltaNet 21.18, Titans MAG 18.61. "Persistent memory" = fixed learned tokens, NOT memory across sessions. No official code; lucidrains/titans-pytorch (MIT) **runs on Apple MPS (tested)**.
- MIRAS (2504.13173): memory = (architecture, attentional-bias loss, retention gate, inner optimizer); Moneta/Yaad (Huber loss, robustness to outlier tokens)/Memora. Robust losses never tested on adversarial streams.
- Lattice (2504.05646): write only the component of the error orthogonal to the slot's state, renormalise on the sphere (anti-interference).
- Atlas (2505.23735): Omega rule (optimise memory over a sliding window), polynomial features, Muon inner optimizer.
- Nested Learning / Hope (2512.24695): Continuum Memory System = chain of MLPs updated at different frequencies, initialised from pretrained MLPs; Hope = self-modifying Titans + CMS. Hope trails Transformer on 16K NIAH.
- Memory Caching (2602.24281), Proteus (2608.16844).
- **Titan-Llama** (2610.19210): 3-layer neural memory modules beside a **frozen** Llama-3.2-1B-Instruct, ~1% trainable params; QuALITY 23.87 → 40.51 vs segmented windows; fork of lucidrains code.
- Titans Revisited (2510.09551): Titans does not always beat baselines due to chunking; **with a frozen backbone, memory-only updates were insufficient** for meaningful test-time learning.

## Delta-rule family (fla-org/flash-linear-attention, Triton — does NOT run on MPS)
DeltaNet (2406.06484), Gated DeltaNet (2412.06464), Kimi Delta Attention/Kimi Linear (2510.26692, 48B hybrid), Gated DeltaNet-2 (2605.22791: separate erase and write gates), **Stable GDN-2 (2611.34051, 25 Nov 2026): asymmetric erase is non-normal → exponential state growth; symmetric erase + decay-regulated residual write bounds growth at O(√T)**, RWKV-7 (2503.14456), Longhorn, DeltaProduct, Comba, MesaNet (2506.05233: solve the in-context regression optimally with conjugate gradient), PaTH, log-linear attention.

## Memory layers / memory-augmented LMs
- Memorizing Transformers (kNN cache). Memory Layers at Scale (Meta 2412.09764, product keys).
- Sparse Memory Finetuning (2510.15103): NQ F1 drop −11% vs −71% LoRA vs −89% full FT; Improving SMF (2604.05248) retrofits memory layers into Qwen-2.5-0.5B on consumer hardware.
- **FwPKM — Fast-weight Product Key Memory (Sakana, 2601.00671)**: PKM value rows updated AT INFERENCE by chunk-level GD on a gated lookahead-reconstruction loss; only rows actually read are updated (top-8 of 262,144); 112M-active/519M-total on a Gated DeltaNet backbone; NIAH 4K → 128K; not reset between adjacent segments; **domain gains often did not survive later continual stages**. Code (PyTorch).
- Memory Decoder (2508.09874). MemoryLLM (2402.04624: ~1B-param latent pool on Llama-2-7B self-updated at inference, no degradation after ~1M updates), M+ (2502.00592), LM2 (2502.06049), Larimar (2403.11901: Kanerva episodic memory, one-shot closed-form writes, selective forgetting).

## Persistence and consolidation — what exists
1. Persistent latent/episodic stores written at inference: MemoryLLM, M+, Larimar (not fast weights of the sequence layer).
2. Persistent slow-weight writes between sessions: Sparse Memory Finetuning, SEAL (gradient steps between interactions).
3. Fast→slow consolidation: only "Language Models Need Sleep" (2606.03979): within Hope/CMS, a faster block's pre-update state teaches a new low-rank expert added to the slower block (on-policy distillation + RL imitation), old experts pruned, then "Dreaming" (SEAL-based). Proof of concept, step-scheduled, no code, forgetting not quantified.
4. Long streams: streaming video TTT keeps memory over hours (vision).

## Open problems (as reported, Nov 2026)
1. **Cross-session persistence of fast-weight sequence layers: not shown.** No paper carries a TTT/Titans/GDN state across separate sessions and measures recall after days, cross-topic interference, or drift.
2. Consolidating fast into slow weights: one unreplicated proof of concept; nobody has shown periodically merging an In-Place TTT ΔW_down or Titans memory into base weights.
3. Adversarial/noisy streams essentially untested for fast-weight architectures (surprise hijacking, persistence of injected facts). TTT-with-LoRA breaks safety guardrails (2605.22984, ASR@10 ≈ 95%).
4. **Calibration of what is stored: no metric exists** — nobody measures whether the model knows what is in its memory, abstains when a fact was not written, or detects that a fact was overwritten.
5. Below 1B: plenty of architecture evidence, none for continual/persistent learning.
6. Retrofitting onto a frozen base: mixed (Titan-Llama positive vs Titans Revisited negative; skycmd K3 negative at 1.5M).
7. Reproducibility: Titans, MIRAS, Atlas, Hope, Sleep have no official code.
8. On Apple: titans-pytorch runs on MPS (tested); fla does not (needs Triton).
