# Novelty check (ultrasearch, research mode, 80 sources, `check` passed) — 2026-11-30

Four candidate ideas were checked adversarially for prior art.

- **A. Reducible-surprise gating of fast-memory writes** (child loss − frozen parent loss, bits per byte; plus learning progress after a tentative write): PARTIALLY DONE. Reference-model excess loss exists only for training-time data selection (RHO-LOSS 2206.07137, Rho-1 2404.07965, Replay on Demand 2609.40089). Gated TTT write strength exists with other signals: Select-TTT (2610.36794, query relevance from the frozen LM head), GDWM (2601.12906, "contextual utility" write controller), PonderTTT (2601.00894, the layer's own reconstruction loss). Learning-progress vs noisy TV exists in RL (2509.25438). Bits-per-byte across tokenizers is contested ("Tokenizer Myths", 2611.04215). DESIGN RISK: a frozen general parent has never seen the user's private facts either, so child−parent reducible surprise is ≈0 exactly on the facts a personal memory should store; learning progress does not have this problem.
- **B. Sleep consolidation by distilling fast memory into slow weights**: DONE — Behrouz, Hashemi, Javanmard, Mirrokni, "Language Models Need Sleep" (2606.03979): teacher = pre-update model with fast state; student = a new low-rank expert in the slower block; fast low-rank params then reset ("synaptic pruning"); then "Dreaming". Close neighbours: Mouchon "Surprise as a Signal for Plasticity and Metacognition" (2606.31495: surprise-gated fast store + sleep emptying into slow readout, 99.2% recall of 50 facts, vision, non-parametric; also "ask for an explanation when novel" — asks the user); a Sompolinsky-lab bioRxiv 2026 CLS paper (gated LoRA hippocampus consolidated by replay); TTCD (2608.01672); Deep Context Distillation (2503.08727); hobby repos hypnos, sleepmem (nightly LoRA consolidation). Must be cited, not claimed.
- **C. Parent scaffolding with weaning**: PARTIALLY DONE. Cache & Distil / neural caching (Ramírez et al., ACL Findings 2024: student gradually handles more requests, active-learning deferral, classification, weight fine-tuning); Online Cascade Learning (2402.04513, ICML 2024); Inter-Cascade (2509.22984: strong model writes reusable strategies into a repository retrieved into the weak model's context, −48% strong calls; retrieval not fast weights, no abstain); ADAPT (2611.27443), Learning to Ask (2610.01236), DA-GRPO (2602.00166: continual learning with a cloud-assistance budget); AutoScaffold (2611.14515: frozen teacher fades support as student improves, at RL training time). NOT FOUND: a calibrated three-way {answer, ask parent, abstain} head; parent lessons written into the child's fast-weight memory; an explicit decaying parent-call budget.
- **D. Tiny LM continual learning in the browser with test-time memory**: PARTIALLY DONE. In-browser training exists (tiny-lm 108k params, gpt-in-a-tab WebGPU, posttrainllm, 2601.21631, ExecuTorch WebGPU Nov 2026 with on-device LoRA). On-device continual learning exists (Online-SDFT on Android with LFM2.5-230M, rank-4 LoRA + replay, Aug 2026). NOT FOUND: browser + lifelong + test-time fast-weight memory in a <100M model.

## Very relevant finds
- **"Surprise Alone Learns Lies"** (2610.39840): a surprise-driven learner absorbs nearly every planted falsehood; the original model's prior separates lies from true new facts (AUC 0.78–0.83) but NOT lies from legitimate updates (AUC 0.53).
- **"Can Language Models Learn While They Think?"** (Saka, 2610.33025): writing facts with plain next-token loss stores the prompt format, not the fact (30% recall vs 80% in context); hybrid Gated-DeltaNet gains <1% from extra gradient writes; distilling conclusion-conditioned judgments into a LoRA reaches the in-context ceiling.
- **"Beyond Perplexity"** (2607.00368): one-step LoRA updates lower loss while free-form recall stays at zero → evaluate behaviour, not perplexity.

## Verdict
The defensible novelty is a combination: a parent-relative gate *with* a learning-progress check; a calibrated ask/abstain/weaning loop whose lessons go into fast-weight memory; persistence of that memory across sessions; possibly the in-browser setting. Fast→slow sleep distillation must be cited as Behrouz et al.

---
# Full ultrasearch report
# Prior-art check: four candidate ideas for a continually learning small LM (as of 2026-11-30)

## Abstract / TL;DR

| Idea | Verdict | Nearest prior work |
|---|---|---|
| A. Reducible-surprise (child minus parent, bits per byte) gating of test-time memory writes, plus learning-progress check | **Partially done**: the parts exist, the combination was not found | RHO-LOSS / Rho-1 for reference-model excess loss in training-time data selection [S8][S17]; Select-TTT, GDWM and PonderTTT for gated TTT write strength [S80][S11][S29]; LPM for learning progress against noisy TVs [S26] |
| B. Sleep: distil the model with full fast memory into slow weights or LoRA, then reset the fast memory | **Done**, with small differences | Behrouz, Hashemi, Javanmard, Mirrokni, "Language Models Need Sleep" (arXiv 2606.03979, June 2026) [S22] |
| C. Parent-scaffolded child that can answer, ask or abstain, with parent lessons written to memory and a decaying ask budget | **Partially done**: the whole loop exists, the mechanism differs | Ramírez et al., "Cache & Distil" (neural caching, ACL Findings 2024) [S66]; Inter-Cascade (arXiv 2509.22984) [S57]; Online Cascade Learning (ICML 2024) [S54] |
| D. A tiny (<100M) LM that learns continually in the browser with test-time memory (size limit is the idea's own spec) [M] | **Partially done**: in-browser training and on-device continual learning exist separately | Online-SDFT on Android, LFM2.5-230M plus LoRA [S52]; in-browser training demos [S69][S62][S46]; ExecuTorch WebGPU on-device LoRA [S49] |

## Background & motivation

RHO-LOSS selects training points that are "learnable, worth learning, and not yet learnt" by comparing the training loss with the loss of a model trained on holdout data [S8]. Rho-1 applies the same idea per token during LM pretraining: it scores tokens with a reference model and trains on the high-scoring ones [S17]. Titans adds a neural long-term memory that learns to memorize context at test time [S28]. The Titans reimplementation study raises doubts about how well its test-time memory works [S16]. Hope and the Continuum Memory System frame memory as a spectrum of blocks that update at different frequencies [S65].

## Key papers (chronological)

- 2022: RHO-LOSS (Mindermann et al.) selects by reducible holdout loss [S8]. MemUP addresses long-term memory by predicting uncertain outcomes [S36].
- 2023: CaMeLS meta-learns per-token loss weights for online fine-tuning of LMs [S34]. OCaTS trains a local student on cached LLM responses to cut LLM calls [S50].
- 2024: Rho-1 [S17]. Online Cascade Learning [S54]. Cache & Distil / neural caching [S66]. Generative Adapter [S10]. SIFT [S31].
- 2025: Titans [S28]. Deep Context Distillation / Knowledge Modules [S53]. Inter-Cascade [S57]. Learning Progress Monitoring [S26]. SuRe [S81]. Nested Learning / Hope [S65].
- 2026: GDWM [S11]. PonderTTT [S29]. SleepGate [S67]. DA-GRPO [S39]. "Do Language Models Need Sleep?" [S14]. "Language Models Need Sleep" [S22]. "Surprise as a Signal for Plasticity and Metacognition" [S6]. TTCD [S32]. Select-TTT [S80]. "Surprise Alone Learns Lies" [S82]. ADAPT [S43]. Online-SDFT [S52]. ExecuTorch WebGPU [S49].

## Methods & approaches compared

### Idea A: reducible-surprise gating of memory writes

**Verdict: partially done.** I found no source that sets the inner-loop learning rate of a fast-weight memory from child loss minus a frozen larger model's loss, in bits per byte, at inference [M]. Each part of the idea does have prior art, as listed below [S8][S80][S26].

- **Reference-model excess loss, at training time only.** RHO-LOSS uses a separate holdout-trained model to discount irreducible loss when choosing batch points [S8]. Rho-1 scores tokens with a reference model and keeps the high-scoring ones in pretraining [S17]. Replay on Demand ranks adaptation samples by their "remaining learning potential" during continued pretraining [S35]. All three select data for slow-weight training. None gates writes to a fast memory at inference.
- **Gated write strength in TTT, with other signals.** Select-TTT scales each chunk's In-Place-TTT write strength with a temperature-softmax learning-rate multiplier [S80]. Its signal is query relevance read from the frozen output head, not reducible loss [S80]. GDWM's write controller allocates gradient steps by "Contextual Utility", an information-theoretic measure of long-range dependence [S11]. PonderTTT triggers TTT updates when the layer's own reconstruction loss crosses a threshold [S29]. Titans uses its own surprise and nothing else [S28]. CaMeLS reweights per-token loss during online fine-tuning with a small meta-learned model, not a larger reference [S34].
- **Learning progress against noisy TVs, in RL only.** Learning Progress Monitoring rewards the drop in model error rather than the error itself, so the agent favours learnable transitions over a noisy TV [S26]. That is the "learning progress" half of the idea, applied to exploration rather than to LM memory writes [S26]. MemUP also addresses memory under uncertain outcomes [S36].
- **Evidence that raw surprise is a bad gate.** "Surprise Alone Learns Lies" shows that a surprise-driven learner absorbs nearly every planted falsehood [S82]. In the same paper, the original model's prior separates lies from true new facts with AUC 0.78-0.83 but cannot separate them from legitimate updates (AUC 0.53) [S82]. The Consolidation Sieve post makes the same point: planted falsehoods score high on surprise [S9]. SuRe uses raw NLL surprise to pick what to replay [S81]. Autolearn trains on passages with anomalously high per-token loss [S24].
- **Measuring in bits per byte.** Cross-tokenizer distillation already compares teacher and student in byte space [S70][S71]. "Tokenizer Myths" argues that BPB is not tokenizer-agnostic, because tokens-per-byte and bits-per-token do not cancel [S84]. That weakens the assumption that a child-minus-parent BPB difference is a clean reducibility signal across tokenizers [S84].

> [model-hint] Design risk, not from a source: RHO-LOSS works because its irreducible-loss model is trained on holdout data from the same distribution. A frozen general-purpose parent has never seen the user's private facts, so its loss on them is high too, and child-minus-parent surprise would be near zero for exactly the new facts a personal memory should store. The gate may therefore suppress the writes it is meant to prioritise. The learning-progress test after a tentative write does not have this failure.

### Idea B: sleep consolidation from fast memory into slow weights

**Verdict: done.** Behrouz, Hashemi, Javanmard and Mirrokni, "Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories" (arXiv 2606.03979, June 2026), proposes a sleep stage in which the model distils its short-term memories into stable long-term knowledge [S22]. In its "Knowledge Seeding" stage, the memories of a "smaller-self" are distilled into a larger network [S22]. A later "Dreaming" stage uses RL to generate synthetic rehearsal data [S22]. A student-scale reproduction describes the cycle the same way: wake with temporary memory, then consolidation by distillation, then dreaming with replay of old knowledge to avoid forgetting [S61].

> [model-hint] From the full text of 2606.03979v2, read outside the dossier with a separate fetch: the teacher is the pre-update model with its fast-block state intact. The student gets a new low-rank expert in the slower block, and only that expert is trained, on teacher-sampled data plus on-policy samples. Afterwards the low-rank parameters previously added to the faster block are reset, which the paper calls a form of synaptic pruning. Global synaptic-homeostasis downscaling appears only in the paper's neuroscience background.

The remaining differences from Idea B are small. Behrouz et al. work inside the Hope/CMS architecture [S65][S22], add capacity rather than training a fixed LoRA [M], and use a reset rather than downscaling [M].

Closely related work:

- **Mouchon (arXiv 2606.31495)** writes to a fast episodic store only when surprise is high [S6]. An offline replay phase consolidates that store into a slow readout [S6]. After a sleep that empties the fast store, the system recalls 99.2% of fifty taught facts [S6]. The fast store is non-parametric and the backbone is a vision model, so the setting differs from an LM's fast weights [S6].
- **A bioRxiv CLS model (2026)** uses gated LoRA adapters as a hippocampus-like fast store [S25]. It consolidates them into the base weights by batch replay, so the model can answer without the adapters [S25].
- **TTCD** distils a long-window teacher into the fast weights of a short-window student of the same model [S32]. This happens online, into fast weights rather than slow ones [S32].
- **Deep Context Distillation** trains LoRA knowledge modules to match the hidden states and logits of a teacher that has the document in context [S53]. Generative Adapter maps a context to an adapter in one forward pass [S10]. Doc-to-LoRA maps documents to LoRA adapters with a hypernetwork [S45]. "Context Distillation as Latent Memory Management" distils each context into its own LoRA [S74].
- **Other "sleep" papers.** Lee et al. run offline recurrence that writes context into SSM fast weights [S14]. That is the context-to-fast step, not fast-to-slow [S14]. SleepGate applies synaptic downscaling, selective replay and forgetting to the KV cache [S67]. SuRe merges fast and slow LoRA adapters with an EMA [S81].
- **The Consolidation Sieve** blog says no published map transfers a recurrent fast-weight state into Transformer weights [S9]. The route it calls supported is to distil fast weights into slow adapters during sleep [S9].
- **Hobby repositories** run nightly LoRA consolidation: hypnos (dreams, replay, KL distillation) [S18], Hypnos/LoCoMo [S42], sleepmem [S77] and dreaming-lora [S78].

### Idea C: parent scaffolding with weaning

**Verdict: partially done.** A cheap local student that learns from a big model's answers, so that it needs the big model less over time, has been published several times [S66][S54][S57].

- **Cache & Distil** continuously trains a local student on LLM responses [S66]. The student "gradually gains proficiency in independently handling an increasing number of user requests" [S66]. An active-learning policy decides when to defer to the LLM [S66]. This is the ask-rate-falls loop, but for classification and with weight fine-tuning [S66].
- **Online Cascade Learning** updates small models online by imitating LLM demonstrations and learns the deferral policy at the same time [S54]. It reports up to 90% lower inference cost [S54]. OCaTS does the same with k-NN and MLP students [S50].
- **Inter-Cascade** is the closest match to "parent writes a lesson into the child's memory" [S57]. When the strong model resolves a deferred query, it writes a reusable strategy into a repository that is retrieved into the weak model's context [S57]. That cuts strong-model calls by up to 48.05% [S57]. The memory is retrieval-in-context, not fast weights, and there is no abstain option [S57].
- **Learned ask policies.** ADAPT post-trains an SLM to ask an advisor sparingly, about 1.0-2.1 calls per task [S43]. "Learning to Ask" learns with RLVR whether to call the advisor under an API budget [S59]. A local-first paper finds that stronger SLMs become more self-reliant [S58]. DA-GRPO jointly learns task competence and cloud-offloading under an assistance budget during continual learning [S39].
- **Ask and learn in one system.** Mouchon's VLM refuses and asks for an explanation when a concept is novel, then learns it from a single user utterance [S6]. It asks a user, not a parent model [S6].
- **Fading support.** AutoScaffold has a frozen teacher adjust "the content and amount of support as the student learns" during RL training, and removes the scaffolds at evaluation [S56].
- **Calibrated deferral.** One-vs-all learning-to-defer gives calibrated estimates of expert correctness [S51]. Abstention-policy learning for LLMs has been studied separately [S55].
- **Parent as editor.** MEND and MALMEN are small trained hypernetwork editors, not frozen large LMs [S64][S20].

What I did not find: a child with a three-way calibrated head {answer, ask, abstain}, whose parent lessons go into test-time fast-weight memory, with an explicit decaying parent-call budget [M].

### Idea D: a tiny LM that learns continually in the browser

**Verdict: partially done.**

- **Training in the browser.** tiny-lm trains a GPT of about 108k parameters live in a browser Web Worker, with its own autograd [S69]. gpt-in-a-tab trains a small GPT on WebGPU [S62]. posttrainllm trains in the browser through WASM and a WebGPU backend [S46]. A classroom tool trains a small transformer on the student's own device [S40]. ExecuTorch WebGPU lists LoRA and DiReFT fine-tuning for Llama 3.2 1B, Qwen2.5 0.5B and Qwen3 0.6B [S49]. A secondary blog reports an unconfirmed in-browser fine-tuning demo [S37].
- **On-device continual learning.** Online-SDFT continually fine-tunes LiquidAI LFM2.5-230M with a rank-4 LoRA, ONNX Runtime Training and an on-device replay buffer [S52]. It runs on Android, not in a browser [S52].
- **Direction.** Chandra and Krishnamoorthi name test-time training as a route to on-device personalization [S15].

What I did not find: anything that combines in-browser execution, lifelong learning and a test-time fast-weight memory in a model under 100M parameters [M].

## Findings & consensus

- B already exists in a strong form [S22]. Several groups converge on consolidating context into weights by distillation from a teacher that holds the context [S53][S32][S12].
- Writing facts with plain next-token loss is unreliable. One study finds it stores the prompt format rather than the fact: 30% recall under chat prompting against 80% in context [S12]. Distilling conclusion-conditioned judgments into a LoRA reaches the in-context ceiling [S12]. A one-step LoRA update can lower loss while free-form recall stays at zero [S75].
- Write gating for TTT is an active area in 2026 [S80][S11][S29]. The gating signals are query relevance, contextual utility and self-reconstruction loss, never a larger reference model [S80][S11][S29].

## Gaps & open problems

- No source tested a parent-relative (reducible) surprise gate on fast-weight writes [M].
- No source combined an abstain option, fast-weight lesson writes and a scheduled weaning budget [M].
- No source showed an in-browser model under 100M parameters with test-time memory that keeps learning across sessions [M].

## Future directions

> [model-hint] The most defensible novelty is the combination: A's gate, C's ask/abstain/weaning loop and D's in-browser deployment, with B cited as prior work (Behrouz et al.) rather than claimed. A should be evaluated against Select-TTT/PonderTTT-style gates and against a raw-surprise baseline under planted lies, following "Surprise Alone Learns Lies".

## Open questions / contradictions

> [model-hint] The Sleep paper's abstract says consolidation happens "with replay", but its method section says consolidation should not simply replay raw data and uses teacher-sampled data instead. I read this detail outside the dossier.

> [model-hint] Many 2026 arXiv entries in this dossier are abstract-only extracts. Method-level differences beyond the abstracts were checked only for 2606.03979.

> [model-hint] Searches that found no exact prior art for A: "RHO-LOSS reducible loss test-time training memory write gating"; "surprise-gated memory reference model reducible surprise fast weights"; "Titans surprise gating noisy TV irreducible noise learning progress"; "reducible loss online learning reference model test-time training"; "learnability gated memory update large reference model excess loss"; "excess loss OR reducible loss gate test-time fast weights"; "bits per byte reducible surprise gating fast weight write strength"; "learning progress gated memory write language model noisy TV"; "test-time training update only when larger model predicts better"; "irreducible noise TTT write gate aleatoric epistemic".

> [model-hint] Searches for C and D that found only partial matches: "small LM learns when to ask larger model, ask rate decreases"; "online cascade learning deferral distill"; "learning to defer abstain three-way"; "weaning / scaffolding fading teacher model"; "teacher LLM writes into student memory, MEND MALMEN"; "parent child LM frozen larger teaches smaller"; "in-browser training WebGPU continual"; "TTT in the browser WebGPU WASM"; "tiny LM continual in browser Titans DeltaNet".

## References (see refs.bib)

The BibTeX file `refs.bib` in this run folder lists every source; the in-text `[S#]` ids map to `sources.json`.

## Sources
