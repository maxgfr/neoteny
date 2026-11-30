# Surprise, neuromodulated plasticity, active forgetting, poisoning — condensed survey (verified sources, 2026-11-30)

## Surprise: which signal should gate learning?
- Shannon surprise (−log p, token NLL) cannot tell ignorance from noise → noisy-TV failure: prediction-error curiosity breaks in stochastic settings (Burda et al. 1808.04355). RND (1810.12894) predicts a deterministic target, so no aleatoric part.
- Bayesian surprise = KL(posterior‖prior) (Itti & Baldi NeurIPS 2005); VIME (1605.09674); EM-LLM uses Bayesian surprise to segment episodic memory in LLMs (2407.09450).
- Taxonomy of 18 surprise measures (Modirshanechi, Brea, Gerstner 2209.01034). **Bayes-Factor Surprise** (Liakoni et al., Neural Comp 2021, 1907.02936): exact inference yields a surprise-modulated trade-off between forgetting and integrating, γ = m·S_BF/(1+m·S_BF) with S_BF = p(x|prior)/p(x|current belief) — one quantity sets both learning rate and forgetting rate. SMiLe (1606.05642).
- Learning progress / compression progress (Schmidhuber 0812.4360; Oudeyer IAC 2007; Gottlieb & Oudeyer Nat Rev Neurosci 2018); **MAGELLAN** (2502.07709): an LLM learns to predict its own learning progress online.
- Epistemic = total − aleatoric: DEUP (2102.08501); **RHO-LOSS** (Mindermann et al. 2206.07137): train on points with high *reducible* loss = training loss − irreducible loss from a reference model ("learnable, worth learning, not yet learnt"; high-loss points are often noise). Kendall & Gal heteroscedastic heads (1703.04977).
- Signed vs unsigned errors: dopamine = signed TD error (Schultz 1997); Pearce-Hall: unsigned |error| sets associability = learning rate; ACC encodes unsigned errors.
- Yu & Dayan (Neuron 2005): acetylcholine = expected uncertainty (should LOWER learning), noradrenaline = unexpected uncertainty / context switch (should RAISE learning and trigger forgetting).
- Three-factor rules (Gerstner et al. 1801.05219): Hebbian eligibility trace now, global third factor later commits it → "decouple proposing from committing". e-prop (Nat Commun 2020).
- Baseline: **Titans** (2501.00663): M_t = (1−α_t)M_{t−1} + S_t; S_t = η_t S_{t−1} − θ_t ∇ℓ(M_{t−1}; x_t), ℓ = ‖M(k_t)−v_t‖² (momentum = past surprise). ATLAS (2505.23735) windowed surprise; Miras (2504.13173) forget gates as retention regularisers. TLM (2505.20633) picks high-perplexity samples for test-time updates — the naive rule.

## Neuromodulated / meta-learned plasticity
- Differentiable plasticity (1804.02464), **Backpropamine** (2002.10585): learned neuromodulatory scalar gates Hebbian updates. ANML (2002.09571): a neuromodulatory net gates which parts are plastic. NeuMoSync (2608.04358), AutoHebb (2610.40757, Oct 2026: internal global neuromodulatory signal for autonomous continual learning).
- Metaplasticity: cascade model (Fusi, Drew, Abbott 2005), **Benna & Fusi 2016** (coupled fast/slow "beakers", near-linear capacity), Synaptic Intelligence (1703.04200) as metaplasticity, EWC (1612.00796). Effective rate θ/(1+Ω_i) with accumulated importance Ω_i.
- BCM sliding threshold (1982): adaptive surprise threshold = running mean of recent surprise.
- **Synaptic tagging & capture** (Frey & Morris Nature 1997; Clopath 2008): weak change sets a tag; stabilised only if a strong (possibly different) event supplies plasticity proteins within a window.
- Dual timescales: fast weights (1610.06258), TTT (2407.04620), LaCT (2505.23884), TTT-E2E (2512.23675), MesaNet (2506.05233), Nested Learning (2512.24695).
- Learned continual learners: Automated Continual Learning (Irie, Csordás, Schmidhuber 2312.00276); SEAL (2506.10943).

## Uncertainty-gated learning rates
- Kalman view: natural gradient = EKF (Ollivier 1703.00209); Adam as Bayesian filtering (Aitchison 1807.07540); LoFi (2305.19535); BONG (2405.19681); VCL (1710.10628). Kalman gain K = P/(P+R): P epistemic (grows with drift Q), R aleatoric → noisy TV has high R → low gain.
- IDBD (Sutton 1992), Autostep, step-size optimisation for continual learning (Degris et al. 2401.17401).
- Nassar et al. 2010: humans raise learning rate at change points (reduced Bayesian delta rule).

## Active forgetting
- Biology: intrinsic forgetting via dopaminergic "forgetting cells" → Rac1/cofilin (Davis & Zhong, Neuron 2017; Shuai et al. Cell 2010): **the same neuromodulator drives learning and forgetting**. Richards & Frankland (Neuron 2017): transience improves generalisation; "the goal of memory is to optimise decision-making".
- ANN: Gated DeltaNet S_t = S_{t−1}α_t(I−β_t k_t k_tᵀ) + β_t v_t k_tᵀ (2412.06464); Forgetting Transformer (2503.02130).
- Plasticity loss: Dohare et al. Nature 2024 (continual backprop); primacy bias; shrink-and-perturb; in GPTs 5M–314M plasticity loss onset scales sublinearly, T ≈ 1.3e-5·P^0.83, and occurs even under stationary training (2606.24752).
- Replay priority = Gain × Need (Mattar & Daw, Nat Neurosci 2018). CLS (Kumaran, Hassabis, McClelland TICS 2016).
- Metrics: forgetting & intransigence (1801.10112), BWT/FWT (GEM 1706.08840).

## Calibration as a gate
- Ensembles, MC dropout, **epinet** (2107.08924, cheap add-on to pretrained nets); evidential heads unreliable for epistemic uncertainty (Bengs 2203.06102); conformal prediction (2107.07511).
- LLM self-knowledge: P(IK) (Kadavath 2207.05221); semantic entropy (Nature 2024); epistemic vs aleatoric via iterative prompting (2406.02543).
- **Gekhman et al. (2405.05904)**: new-knowledge fine-tuning examples are learned slower and, once learned, *linearly increase hallucination*; Kang et al. (2403.05612): hallucinations mirror unfamiliar fine-tuning examples → unknown facts should go to episodic memory rather than slow weights, or the model learns "assert what you don't know".
- Active test-time learning: SIFT (2410.08020, information-gain data selection), UG-TTT (2605.11328, LoRA ensemble, per-token mutual information isolates epistemic).

## Poisoning a continually learning model
- ~**250 poisoned documents** backdoor 600M–13B models regardless of clean-data size (Souly et al. 2510.07192). Sleeper agents persist (2401.05566). Memory/RAG poisoning: PoisonedRAG, AgentPoison, MINJA (query-only injection), MPBench (2606.04329: aggressive memory writers are more exploitable; defend at the write path).
- **Anti-Backdoor Learning (2110.11571): backdoored data is learned FASTER than clean data** → high learning progress can signal poison.
- Defences: DPA partition-and-vote, RobustRAG isolate-then-aggregate, SMSR (2606.12703: HMAC provenance at write + randomised ablation vote), origin-bound authority (2606.24322: trust can be laundered through the agent's own summaries), delayed consolidation as quarantine.

## Candidate gate designs proposed by the survey
- D1 epistemic-only surprise s = ℓ − â (head predicting irreducible loss), sliding BCM threshold.
- D2 learning progress on a held-out paraphrase after a tentative write, minus interference on an anchor set; commit or roll back.
- D3 Bayes-factor surprise sets both write gain and local forget gain; Kalman form g = P/(P+R).
- D4 ensemble/epinet mutual-information gate; route high-uncertainty unknown facts to episodic tier.
- D5 tag-and-capture consolidation priority C = Gain × Need × Trust (trust as multiplicative veto), metaplastic protection after consolidation.
