# Continual learning of slow weights, sleep and consolidation — condensed survey (verified sources, 2026-11-30)

## "Sleep" papers — careful, two different ones
- **Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference** (Lee, McLeish, Goldstein, Fanti; arXiv 2605.26099, May 2026): before clearing the KV cache, the model writes recent context into fast weights inside its SSM blocks with a learned local rule over N offline recurrent passes. Slow weights unchanged. Gains on cellular automata, multi-hop graph retrieval, math. (skycmd's s6-sleep used this write rule.)
- **Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories** (Behrouz, Hashemi, Javanmard et al., Google; arXiv 2606.03979, Jun 2026): NREM-like "Knowledge Seeding" (on-policy distillation + RL imitation from a fast/small self into *expanded* slow parameters) and REM-like "Dreaming" (RL-generated synthetic curricula, tested on LoRA copies). SQuAD single-passage 48.9 vs SEAL 46.7; ARC 80% vs 72.5%; Qwen3-8B AIME-24 79.2 vs GRPO 76.4. Expensive proof of concept, no code seen.
- Nested Learning / HOPE (2512.24695): nested optimisers at different frequencies, "continuum memory system".
- TTT-E2E (2512.23675): meta-learned test-time training of MLP weights; transient (context compression, not durable learning).
- Sleep-time compute (Letta, 2504.13171): offline thinking in token space; "dreaming" rewrites a memory filesystem.
- Sleep Replay Consolidation (Tadros et al., Nat Commun 2022): offline Hebbian phase on a spiking conversion; class-incremental MNIST 19.5% → 48.5% (rehearsal + SRC 86.5%); small nets only.
- Discovery by Dreaming (2607.16256): LoRA consolidation; replay alone −21.4%, replay + edge cases + counterfactuals +7.2%.

## Self-editing
- **SEAL** (MIT 2506.10943): model writes a "self-edit" (restatements, implications, hyperparameters), LoRA SFT on it, RL reward = post-update accuracy. Qwen2.5-7B SQuAD no-context single passage 47.0 (base 32.7; GPT-4.1 synthetic 46.3); forgetting grows with sequential edits; 30–45 s per reward evaluation.
- STABLE (2510.16089): gate each self-edit by a stability budget (EM drop / KL), reject over-budget edits.
- SCoL (2605.07076): model emits which of its own layers to update; learned choices align with high-Fisher layers.
- TMEM (2606.04536): agents distil experience into fast LoRA weights within an episode, RL-trained extraction.
- EntiGraph (2409.07431), Active Reading (Meta 2508.09494: self-generated study strategies; SimpleQA-wiki 66%), Cartridges (2506.06266: trained KV cache via self-study + context distillation, 38.6× less memory).

## Parameter-efficient / sparse continual fine-tuning
- **Sparse Memory Finetuning** (Meta FAIR 2510.15103): 1.3B model, memory layer with 1M slots; update only top-t slots ranked TF-IDF-style vs background usage. At equal new-knowledge acquisition, NaturalQuestions F1 drop: full FT −89%, LoRA −71%, sparse memory FT −11%.
- LoRA learns less & forgets less (2405.09673); LoRA "intruder dimensions" accumulate under sequential LoRA and drive forgetting (2410.21228) — matters for repeated nightly consolidation.
- O-LoRA (orthogonal subspaces), InfLoRA; orthogonality shrinks later plasticity (ProCL 2605.13162).
- TRACE (2310.06762): sequential training drops llama2-13B GSM8K 28.8 → 2.
- Spurious forgetting (2501.13453): much forgetting is lost alignment, not lost knowledge.
- **On-policy as anti-forgetting**: RL's Razor (2509.04259: forgetting ∝ forward KL to base on the new task); **SDFT** (2601.19897: the model conditioned on a demonstration is its own on-policy teacher; Qwen2.5-7B prior-skill change −12.1 (SFT) vs −1.0; knowledge injection 89/98 vs SFT 80/80; fails at 3B because in-context learning too weak to teach); counterpoint Denser ≠ Better (2607.01763: self-distillation loops can collapse); iSDFT (2609.24646); On-Policy Replay (2605.29495: TRACE BWT −13.9 → −0.65 with 10% replay of own reward-filtered outputs).

## Knowledge editing
- ROME, MEMIT, MEND (hypernetwork editor), AlphaEdit (null-space projection), GRACE (codebook adaptor), WISE (side memory + router, the "impossible triangle" reliability/generalisation/locality), MEMOIR, UltraEdit (up to 2M edits claimed), Larimar (CLS-inspired episodic memory).
- Failure: sequential editing → gradual then abrupt collapse (2401.07453); one edit can collapse a model (2402.09656); cause = norm growth of edited matrices (ENCORE 2502.01636; Norm Anchors 2602.02543: rescaling value vectors extends horizon >4×).
- Edits generalise poorly to multi-hop and reversed questions.

## Neuroscience borrowed
- CLS (McClelland, McNaughton, O'Reilly 1995): fast hippocampus, slow neocortex learning by *interleaved* replay. Updated CLS (Kumaran, Hassabis, McClelland 2016): schema-consistent info integrates fast.
- Hippocampal indexing theory (Teyler & DiScenna 1986): hippocampus stores *pointers* to neocortical patterns, not content.
- Synaptic tagging & capture (Frey & Morris 1997). Systems consolidation transforms/semanticises memories (Frankland & Bontempi 2005). Sleep: slow-wave replay drives hippocampus→neocortex transfer (Diekelmann & Born 2010). Synaptic homeostasis hypothesis (Tononi & Cirelli): sleep downscales synapses.

## Regularisation, merging, plasticity
- EWC, SI, MAS, Progress & Compress; KL/self-distillation anchors. Kaplan, Gekhman et al. (2604.15574): self-distillation during SFT reduces hallucinations from new facts; forgetting grows with semantic overlap between new and stored facts.
- Merging: soups, task arithmetic, TIES, MagMax; SFA (2501.05559: periodic in-training interpolation beats replay).
- Continual pretraining: LR re-warm + re-decay + replay matches retraining at 10B (2403.08763); TiC-LM (2504.02107).
- Plasticity loss: Dohare Nature 2024; overtraining (2503.19206); plasticity scaling law in small GPTs (2606.24752).

## Agent memory baseline (to beat)
MemGPT, A-MEM, Mem0, Zep. LIFESTATE-BENCH (2503.23514): non-parametric memory significantly beats parametric. CL-Bench (2606.05661): agents barely improve with experience. A weight-based method must beat retrieval + memory store at equal cost.

## What is solved / not
- Forgetting of *skills* largely mitigated by on-policy methods (0–1 point loss over 3–8 tasks at 7–14B).
- **Iterated fact writing unsolved**: O'Neill et al. (2607.11020, Qwen3): after 20 sequential write+merge cycles, 1% of earlier facts answerable with bare repeated statements vs 46% with 24 varied restatements; forgetting depends mainly on later writes' data; "forgotten" facts still visible in log-probs.
- Fact injection needs augmentation: without paraphrase/shuffle, knowledge stored but 0% extractable (Allen-Zhu & Li 2309.14316); RAG beats unsupervised FT (2312.05934); reversal curse (2309.12288), partial fixes reverse training (2403.13799), demasking SFT (2510.09885).
- Plasticity over many cycles: shown, untreated for LLM self-update loops.
- Evaluation: no standard protocol jointly measuring acquisition, multi-hop/reversal use, retention vs age (ForgetBench 2607.26455 indexes memory age by later edits), plasticity at cycle k vs 1, and compute-matched RAG baselines.
- Safety: no defence tested on a model updating its own slow weights; self-evolution attacks (OEP 2605.18930, BadEvolve 2611.10542) exploit over-trusting consolidation; model collapse on recursive self-data (Shumailov Nature 2024).

## Gaps an independent researcher (~$100 GPU + one Mac) could attack
1. Long-horizon consolidation curves (100–1,000 cycles) at small scale: retention vs age.
2. A CLS "night" with tagging: consolidate only tagged items (surprise, reuse, reward) with self-paraphrase + interleaved replay; ablate tagging, interleaving, spacing.
3. Plasticity loss inside self-update loops (learning speed at cycle k vs 1, dead units, LoRA intruder dimensions, norms) + remedies.
4. Usable knowledge vs rote (reversal, multi-hop) that stays usable after later writes.
5. Poisoning a sleeping model and cheap defences (gates, provenance-weighted tags, nightly canaries).
6. Compute-matched harness vs retrieval memory.
7. Spurious vs true forgetting diagnostics.
