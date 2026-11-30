# What skycmd (github.com/maxgfr/skycmd) learned about fast-weight memory and sleep

Source: a read of the repo on 2026-11-30 (docs/s6-sleep*-prereg.md, *-diagnosis.md, docs/research-fast-weight-memory.md, BENCH.md, hf/cards/s6-sleep3-nano.md).

## The s6-sleep line (v1 → v4), on a 1.49M-param ternary recurrent decision model (s6-nano)
Design: one memory layer after each state block, a 72×72 state S per head; read r = S·q added through a zero-initialised Wo; write once per frame with a gated delta rule `S ← α·S + (1/n)Σ β_i (v_i − α·S·k_i) k_iᵀ`, β = σ(wβ·x), α = σ(mean(wα·x)+6). "Sleep" = replay the last ≤8 frames N−1 more times while no decision is asked. Probe `recall`: a colour shown on one frame, asked 1–32 frames later, chance 0.25, 52% of asks on re-shown doors (needs overwrite).

- **v1 (pico pilot)**: memory unused (0.246–0.2565 vs control 0.265). Zero Wo + random independent Wq/Wk → first gradients carry no information; α frozen (gradient ~5e-12).
- **v2**: closed at CPU checks; memory gradient died (2.8e-2 → 1e-11 by step 52). The write gate β collapsed 0.96 → 3e-7 in 28 steps because it read an unnormalised state (norm ~96) at ×10 learning rate; a closed sigmoid gate never reopens; α saturated at 1.0.
- Key diagnosis: gates held at β=0.5 keep the gradient alive but the loss stays at chance — "a live gradient is necessary, not sufficient". Adding an **auxiliary read-back loss** (decode the asked colour from the memory read) made it work: 600 steps → all 2,880 asks right; memory off → 0.226. "What was missing was a reason, not a path."
- **v3 (nano, 3 seeds, pre-registered)**: H0 memory used **holds** (0.4892 vs 0.2440, +0.245 [0.237, 0.253]). H1 sleep helps **not shown** (+0.003 [−0.001, +0.007]). H2 games intact **fails** (Flappy 15.87 vs 71.05 control, −78%; Dodge −26%) — closed-loop behaviour collapsed although training loss looked identical (0.384 vs 0.380). H3 language intact holds. Pico pilot had reached 1.000; nano only 0.49 under the same recipe (size transfer failed).
- **v4 diagnosis**: nano bought 0.44× the pilot's steps in its minute budget (Mac-bound); runs stopped mid learning curve; retention per frame 0.93–0.95 → later writes erase earlier ones (interference, not decay); keys nearly collinear (mean squared cosine 0.73); extra replay writes hurt long delays (0.33 → 0.29): "sleep as replaying writes into an interfering memory is not consolidation".
- **v4 checks**: K3 base frozen, only memory trained → at chance (0.258): the frozen small base route is closed. K1 all trained 1,310 steps: seed 1 reached 1.000, seed 0 0.844 still rising — plateau ~0.56–0.61 then a jump; seed lottery. Closed with no model. The literature it found: a delta-rule memory reaching 1.000 under a **distance curriculum**, locking in "close to a coin flip" across seeds.

## Lessons a new project must not repeat
1. Never let a learned sigmoid gate read an unnormalised state at a boosted rate; start gates at fixed working values; normalise keys (L2), queries and the read.
2. A memory needs its own local loss (Titans' ‖M(k)−v‖² is one) — the outer task loss alone never discovered the memory.
3. Zero read-out + random q/k = noise gradient. Share/align q,k or start read-out small non-zero.
4. Key collinearity → overwriting. Use delta rule with unit keys; measure key overlap at init.
5. Validate at the target size before spending budget; budget in steps, not minutes; ≥3 seeds; curriculum on delay.
6. A frozen *small* base with only a memory trained did not work (frozen-base successes in the literature sit on large pretrained models).
7. Measure preservation of old abilities in **closed loop / behaviour**, not training loss; pre-register a preservation term (KL to base was designed, never run).
8. Check gates against trivial baselines (a constant answer once matched the model).
9. Probes can be biased (a raw projection decoder was wrong 41% of the time).
10. Keep the code in step with the pre-registration.

## Assets that may serve
- Calibrated per-option probabilities (ECE 0.048) — natural confidence/surprise signal; but calibration drifted under distribution shift (ECE 0.037 → 0.082) and online escalation accepted only 3% after drift. A memory model with memory off answers wrongly *with confidence*.
- Early exits (1–4 looped block passes) — exit depth as a difficulty/surprise signal (never tested); conflict: memory writes from full depth.
- Pre-registered gates, CPU checks before GPU hours, memory-off reading of the same weights, no-memory control arm.
- GLM-5.3-flash distillation pipeline (747k soft labels) and HF datasets (`maxgfr/skycmd-text` etc.).
- Ideas never run: "slot" write form (one key per frame, normalised gate input, full-step delta rule), bypass dropout, read normalisation, delay curriculum, KL preservation term, **"flexible weights with sleep and dreaming"** (consolidate a session into a new low-rank expert during sleep, dream by self-play — after arXiv 2606.03979), an online rank-4 logit adapter with rollback guardrail, in-place test-time training on LFM3 (arXiv 2604.06169), measuring plasticity loss.
- A previous LFM3 fine-tune plan closed because the owner declined to rent compute; now the owner accepts HF Jobs.
- Code is Rust/mlx-rs, Apple-only: reference spec, not reusable on CUDA.
