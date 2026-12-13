# FuzzBall model spec (v0.2, refined)

**This is a spec for an experiment, not a recipe.** Every number below is a starting choice meant to be fixed for a baseline and then measured. None is claimed optimal. Items marked **[TUNABLE]** are expected to change; **[DEFERRED]** items are out of scope for v0.

Changes from the rough spec (v0.1):

- Added a synthetic dataset so every metric is automatic.
- Made the planner **stochastic** by default, with a deterministic version as an ablation. The rough spec's L1-regression planner would average over multimodal futures.
- The generator conditions on the previous chunk's **actual last latent frames**, not only a summary, to avoid chunk-boundary seams.
- Defined a four-arm comparison with an oracle ceiling.
- Cut text-alignment and temporal-consistency *losses* for v0 and moved them into evaluation.
- Reduced the size: 64×64, 16-frame chunks.

## 1. Hypotheses

- **H1.** A stochastic JEPA-style latent planner improves continuity and/or rollout stability over a direct chunk-AR baseline at comparable compute.
- **H2.** A deterministic (L1-regression) planner underperforms the stochastic one when the prompt leaves attributes unspecified, because it averages over valid futures.
- **H3.** An oracle planner (given the true next-chunk representation) upper-bounds the benefit of any planner. If it does not beat the baseline, H1 is false for this setup.

## 2. Target

| Item | v0 value |
|---|---|
| Output | 64×64 RGB, 8 fps, silent **[TUNABLE]** |
| Chunk | 16 frames (2 s) **[TUNABLE]** |
| Train length | 1–3 chunks |
| Eval length | up to 6 chunks (extrapolates beyond training) |
| Conditioning | one text prompt per clip, describing events in order |
| Generation | autoregressive by chunk |

## 3. Data: FuzzShapes (procedural)

Rendered on the fly from a seed. No downloads.

- **Objects:** 1–2 shapes from {circle, square, triangle}, colors from a fixed palette of ~6 saturated colors, on a plain background.
- **Events per chunk:** move {left, right, up, down} at a speed, stay still, or change color. At most one or two events per chunk.
- **Prompt:** one sentence for the whole clip, templated, e.g. *"A red circle moves right, then turns blue and moves down."* Vocabulary is roughly 40 words.
- **Underspecified prompts (important):** some prompts omit attributes (start position, color, speed), e.g. *"A circle moves right."* These are the multimodal cases that test H2 and sample diversity.
- **Ground truth:** per-frame object positions, colors and shapes are stored with each clip.
- **Splits:** train, val, and a held-out *compositional* test split (attribute combinations never seen in training, e.g. blue triangles).

## 4. Components

### A. Text encoder
Word-level tokenizer and a tiny transformer, trained from scratch with the rest of the model (the vocabulary is tiny, so a pretrained encoder buys little). **[DEFERRED]** a frozen pretrained text encoder behind the same interface.

### B. Video autoencoder (render latent)
3D-conv temporal VAE. Compression ×4 spatial, ×4 temporal, 8 channels. A 16×64×64 chunk becomes a latent of 4×16×16×8 **[TUNABLE]**. Trained alone first and then frozen.

### C. Predictive representation (JEPA)
A small ViT over **the frozen VAE latents** (a v0 simplification; see risks) with an EMA target encoder, stop-gradient, and a masked-latent L1 loss with spatio-temporal block masking, following the V-JEPA 2 recipe at toy scale. The **plan state** of a chunk is the target encoder's output pooled to K=32 tokens of dim 128 **[TUNABLE]**.

Collapse monitoring is required: log per-dimension std and effective rank of the embeddings throughout training.

### D. Chunk planner
Block-causal transformer over [text tokens | plan states of chunks 0..k−1 | query tokens for chunk k]. Predicts the plan state of chunk k. Chunk-position embeddings are learned. Chunk k never sees chunk k or later.

Two heads:

- **Stochastic (default):** a small flow-matching head that samples the plan state given the planner's hidden state.
- **Deterministic (ablation):** L1 regression, as in V-JEPA 2-AC.

### E. Local latent generator
A small DiT trained with rectified flow / flow matching on the render latent of one chunk. Conditioning:

- Text tokens and plan-state tokens via cross-attention (plan tokens only in the planner arms).
- **Prefix context:** the last 1 latent frame (4 pixel frames) of the previous chunk, concatenated as clean tokens. During training the context gets noise augmentation so the model tolerates its own imperfect outputs at inference.

Sampling: Euler, ~20 steps **[TUNABLE]**.

### F. Decoder
The frozen VAE decoder.

## 5. Experimental arms

All arms share the VAE, text encoder, generator architecture, data, and training budget.

| Arm | Planner input to generator | Purpose |
|---|---|---|
| **A: baseline** | none | Direct chunk-AR. The control. |
| **B: det-plan** | deterministic planned state | Tests H2 |
| **C: stoch-plan** | sampled planned state | Tests H1 |
| **D: oracle** | encoder state of the *true* next chunk | Ceiling (H3). Not a real model. |

Run each arm with at least 3 seeds. Seed variance sets the minimum meaningful difference.

## 6. Training stages

1. **VAE.** Reconstruction (L1 + MSE, small KL). Frozen after.
2. **JEPA encoder + predictor** on VAE latents. Masked-latent L1 with EMA target. Frozen after (the encoder), as V-JEPA 2-AC keeps its encoder frozen.
3. **One-chunk generator** (arm A, chunk 0): flow matching on text → chunk latent.
4. **Chunk-AR generator** (arm A): add prefix context with noise augmentation; train on 2–3 chunk clips.
5. **Planner** (arms B/C): teacher-forced next-plan-state prediction plus a two-step rollout loss (feeding its own predicted state for chunk k+1), as in V-JEPA 2-AC.
6. **Generator with plan conditioning** (arms B/C/D): retrain from the arm-A checkpoint with plan tokens.
7. **[DEFERRED]** Own-output rollout training (scheduled sampling on generated chunks) and joint fine-tuning. Add only if rollout degradation shows it is needed.

## 7. Losses (v0)

Logged separately. No term is added without an ablation.

- **VAE:** L1 + MSE + small KL.
- **JEPA:** masked-latent L1 against EMA targets.
- **Planner:** teacher-forced L1 or flow-matching loss, plus the two-step rollout term.
- **Generator:** flow-matching loss.
- **[DEFERRED]** Learned text-alignment loss and temporal-consistency loss. Prompt adherence and continuity are *evaluated* with trackers instead (section 8).

## 8. Evaluation

Trackers are plain code: color thresholding for objects, centroid tracking for motion, bounding-box fill ratio for shape (circle ≈ 0.79, square ≈ 1, triangle ≈ 0.5). Validate the trackers on ground-truth clips before trusting them.

| Gate | Measure | Provisional bar (initial guess) |
|---|---|---|
| Decoder | held-out PSNR/SSIM; trackers run on reconstructions | PSNR ≥ 30 dB; tracker accuracy on recon ≥ 95% of accuracy on originals |
| One-chunk | per-attribute prompt adherence (color, shape, direction) | ≥ 90% on val, and measured on the compositional split |
| Continuity | identity (color/shape) unchanged across a boundary unless prompted; position jump at boundary versus typical per-frame displacement | reported per arm |
| Rollout | adherence and continuity versus chunk index, including chunks beyond training length | smooth decay, not collapse |
| Diversity | on underspecified prompts, spread of sampled attributes; fraction of clips with a valid palette color (an averaged plan produces muddy colors) | stochastic arm ≈ the true distribution |
| Resource | peak VRAM, seconds per chunk, training throughput on the target GPU | reported |

Report each metric separately. Do not combine into one score.

**Success criteria for H1.** Arm C beats arm A on continuity and/or the rollout curve by more than seed variance, at no more than ~1.3× inference cost per chunk **[TUNABLE]**, and arm D beats arm A (otherwise the comparison is uninformative). **Negative-result criteria:** arm D ≈ arm A means planning info is useless here; arm C ≈ arm A means the planner adds complexity for nothing. Both are publishable findings for this repo.

## 9. Inference loop

1. Encode the prompt.
2. (Planner arms) Sample the chunk's plan state.
3. Sample the chunk's latent with the generator, conditioned on text, plan tokens and the previous chunk's last latent frame.
4. Decode to 16 frames.
5. Repeat until the requested length. Fixed-seed option supported.

## 10. Known risks

1. **Averaging in a deterministic planner** (H2). Mitigated by the stochastic head and the diversity metric.
2. **JEPA collapse at small scale.** V-JEPA 2 was trained on about 22M videos; a toy run has none of that scale. Monitor embedding std and rank. Fall back to a frozen random or autoencoder-derived state if it collapses (the comparison is then about the planner idea, not about JEPA).
3. **Plan state derived from render latents (v0).** It cannot be *more* abstract than the VAE latent. A pixel-input JEPA is a later variant.
4. **Planner redundancy.** The generator may ignore the plan tokens. Check with the oracle arm and attention or ablation probes.
5. **Synthetic-to-real gap.** Positive results on FuzzShapes say little about real video. That is accepted for v0.
6. **Tracker bugs** masquerading as model failures. Test trackers first.

## 11. Open questions

- Is the pooled K=32 plan state the right size and form?
- Is one prefix latent frame enough context for motion continuity, or are two needed?
- Does noise augmentation alone prevent rollout drift, or is own-output training needed?
- Does the plan state need to be explicitly decodable to be useful?

## References

- V-JEPA 2: <https://arxiv.org/html/2506.09985v1>
- V-JEPA announcement: <https://ai.meta.com/blog/v-jepa-yann-lecun-ai-model-video-joint-embedding-predictive-architecture/>
