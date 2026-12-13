# FuzzBall implementation plan

Companion to [`SPEC.md`](SPEC.md). **This repo tests an idea**, so the plan is ordered to get to a trustworthy baseline first, and to learn as early as possible whether the planner is worth building at all.

## Principles

1. **Baseline before novelty.** The JEPA planner is added only after the plain chunk-AR baseline works and is measured.
2. **Every stage has a gate.** If a gate fails, fix that stage before moving on.
3. **Cheap to run.** Everything runs on a single Colab T4 (16 GB), with small models and short training stages. Measure actual times in M0/M1 and update this document.
4. **Automatic metrics.** No learned judges. Trackers are tested against ground truth.
5. **Log everything separately.** Each loss term and each metric, never one aggregate.
6. **Negative results are fine.** Record them.

## Repo layout (target)

```
fuzzball/
  README.md
  docs/
    SPEC.md
    IMPLEMENTATION_PLAN.md
    RESULTS.md              # filled in as gates are passed
  fuzzball/                 # python package
    config.py               # dataclass configs, one per component
    data/
      grammar.py            # caption grammar: structured prompt <-> text (render + parse)
      fuzzshapes.py         # procedural renderer + sampling + ground truth + Dataset
      vocab.py
    models/
      text.py               # tiny text transformer
      vae.py                # 3D conv temporal VAE
      jepa.py               # ViT encoder, EMA target, predictor, masking
      planner.py            # block-causal planner + det/flow heads
      generator.py          # DiT + flow matching + sampler (M2); prefix context added in M3
      latent_norm.py        # per-channel latent normalisation
    train/
      train_vae.py
      train_jepa.py
      train_gen.py          # one-chunk generator (M2)
      train_planner.py
    eval/
      trackers.py           # color/centroid/shape trackers
      adherence.py          # per-attribute prompt adherence from tracks
      gate_m0.py            # M0 gate CLI
      recon_metrics.py      # PSNR, foreground PSNR, SSIM, chunk-seam ratio
      gate_m1.py            # M1 decoder gate CLI
      gate_m2.py            # M2 one-chunk gate CLI
      metrics.py            # continuity, rollout, diversity (M2+)
      resources.py          # VRAM/time
    sample.py               # inference loop
    utils.py                # seeding, ckpt, logging
  notebooks/
    fuzzball_colab.ipynb    # thin driver: install, mount Drive, run stages
  tests/
    test_*.py               # CPU, tiny shapes
  scripts/
    preview_fuzzshapes.py   # contact sheet of sample clips
  pyproject.toml            # `pip install -e .`
  requirements.txt
```

## Colab practicalities

- **Dependencies:** `torch`, `numpy`, `einops`, `matplotlib`, `pytest`. No heavy or gated downloads.
- **Notebook is a thin driver.** Logic lives in the package, so it is testable and versioned. The notebook clones the repo, installs it, and calls stage scripts.
- **Checkpoints and logs to Google Drive** after each stage, because Colab sessions end. Every stage script is resumable.
- **Precision:** fp16 autocast with a grad scaler (T4 has no bf16). Keep the VAE and EMA targets in fp32 if instabilities appear.
- **Determinism:** one `seed_everything()`; seeds recorded in every checkpoint and result.
- **Memory budget:** log peak VRAM in every stage from M0.
- **Target sizes (intent, to be revised after profiling):** VAE ≈ 3–6M params, JEPA ViT-tiny plus predictor ≈ 5–10M, planner ≈ 5–15M, generator DiT ≈ 15–30M.

## Milestones

### M0. Scaffolding and data  ✅ done (see `RESULTS.md`)
- Package skeleton, config dataclasses, seeding, checkpoint and logging helpers.
- FuzzShapes: renderer, captions, ground truth, train/val/compositional-test splits, underspecified prompts.
- Trackers with tests against ground truth.
- **Gate:** trackers recover ground-truth color/shape/direction on clean clips at ≥ 99%. Dataset is deterministic per seed. `pytest` passes on CPU.

### M1. Video autoencoder  (code written; gate result pending a Colab run, see `RESULTS.md`)
- Implement and train the 3D-conv VAE. Save reconstructions grids.
- **Gate (Decoder):** PSNR/SSIM on held-out clips, and tracker accuracy on reconstructions close to originals (see SPEC §8). If it fails, adjust compression or capacity before anything else.
- Profile VRAM and time.

### M2. One-chunk text-to-video (arm A, chunk 0)  (code written and tested; not trained; waiting on the M1 gate)
- Text encoder, DiT, flow-matching loss and sampler on frozen VAE latents.
- **Gate (One-chunk):** per-attribute adherence on val, and on the compositional split. Sample grids saved for visual inspection.
- First look at diversity on underspecified prompts.

### M3. Chunk-autoregressive baseline (arm A)
- Prefix context (last latent frame), noise augmentation, multi-chunk training, the inference loop.
- Eval: continuity, rollout curve out to 6 chunks, resource gate.
- **Gate:** the baseline's numbers are recorded in `RESULTS.md`. These become the bar the planner must beat.
- **Decision point:** if the baseline already has near-perfect continuity and rollout, there is nothing for a planner to improve. Make the task harder (longer clips, more events) before proceeding.

### M4. Predictive representation (JEPA) at toy scale
- ViT encoder over VAE latents, EMA target, block masking, masked-latent L1, predictor.
- Collapse monitoring (embedding std, effective rank) logged throughout.
- **Gate:** no collapse; a linear probe or small head recovers object color/shape/position from the plan state well above chance. If it collapses, apply the fallback from SPEC §10.2 and note it.

### M5. Oracle arm (arm D)
- Condition the generator on the encoder state of the *true* next chunk.
- **Gate (H3):** does D beat A on continuity/rollout? If not, stop and write up the negative result. This is the cheapest test of whether any planner can help.

### M6. Planner arms (B and C)
- Block-causal planner with deterministic and flow-matching heads; teacher forcing plus two-step rollout loss.
- Plan-conditioned generator for each arm.
- Full evaluation across arms with ≥ 3 seeds: adherence, continuity, rollout, diversity, resource.
- **Gate:** the result tables and the H1/H2/H3 verdicts in `RESULTS.md`.

### M7 (optional). Follow-ups, only if M6 is informative
- Own-output rollout training (scheduled sampling).
- Pixel-input JEPA encoder instead of VAE-latent input.
- Frozen pretrained text encoder; harder dataset (more objects, occlusion).
- Real captioned video (a separate, much larger project).

## Test strategy

- `pytest`, CPU, tiny shapes, seconds to run:
  - data determinism and ground-truth consistency
  - tracker correctness
  - VAE encode/decode shape round-trip
  - block-causal mask: chunk k's outputs must not depend on later chunks (perturbation test)
  - EMA update correctness
  - flow-matching sampler on a toy distribution
  - checkpoint save/load resumes identically
- Overfit-one-batch smoke test per model before real training.
- Each result in `RESULTS.md` records commit hash, config, seed, and wall-clock/VRAM.

## Experiment protocol

- Fix configs per arm before running; no tuning on the test split.
- Same training budget (steps or wall clock) across arms. Report which.
- At least 3 seeds per arm; report mean and spread. A difference smaller than the seed spread is "no difference".
- Keep failed runs and note why.

## Risks to watch while building

See SPEC §10. The most likely early failures are: JEPA collapse (M4), tracker bugs (M0), and a baseline that is already good enough (M3). Each has a decision point above.

## Definition of done for the experiment

`RESULTS.md` states, with numbers and seeds, whether H1, H2 and H3 held, and what was learned either way.
