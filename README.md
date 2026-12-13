# FuzzBall

> **Status: experiment. This repo tests an idea. It is not a working video generator, a recipe, or a library.**
> The core hypothesis may turn out to be false, and a clean negative result is an acceptable outcome.

FuzzBall is a small, Colab-sized research prototype of a **chunk-autoregressive latent video model**. It generates short, text-conditioned, silent videos one chunk at a time. A JEPA-style latent *planner* decides what happens in the next chunk, and a separate generator renders it.

The prototype is deliberately naff. It trains on synthetic shape videos at 64×64, because the point is to learn whether the idea works, not to make pretty videos.

## The idea being tested

JEPA-style models (e.g. V-JEPA 2) learn by predicting *representations* of masked or future video, not pixels. They are not generative: they don't produce video, and they don't take text prompts as generation targets. FuzzBall asks:

> **H1.** Does putting a *stochastic latent planner* (a JEPA-style predictor of the next chunk's abstract state) in front of a chunk-wise latent video generator improve continuity or rollout stability, compared with a generator that simply conditions on the previous chunk, at comparable compute?

Subsidiary questions:

- **H2.** Does a *deterministic* JEPA-style predictor (L1 regression, as in V-JEPA 2) average over multimodal futures and hurt? Text-to-video continuations are multimodal, and an L1 regressor outputs one answer.
- **H3.** How much planning information could help at all? An oracle arm gives the ceiling.

If the oracle arm doesn't beat the baseline, planning information is not useful in this setup and the project stops there.

## How we find out

- A **procedurally generated, captioned dataset** ("FuzzShapes") so prompt adherence, object identity and continuity are measured by hand-written trackers, not learned judges.
- A **baseline-first** pipeline: autoencoder → one-chunk text-to-video → chunk-autoregressive baseline → add the planner.
- **Four arms** (baseline, deterministic planner, stochastic planner, oracle planner), several seeds, and the same eval suite for each.
- **Gates** at every stage, so failures are located instead of hidden in an aggregate score.

## Documents

| Doc | What it is |
|---|---|
| [`docs/SPEC.md`](docs/SPEC.md) | Refined model spec: scope, data, components, losses, evaluation, success criteria |
| [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) | Milestones, repo layout, Colab constraints, test strategy |

## Non-goals

- Realistic video, real-world datasets, audio, high resolution, or long videos
- Beating any published video model
- Interactive or mid-clip prompt control (maybe later)
- Production-quality code. Clarity beats speed.

## What the sources do and don't support

The design leans on two sources. Neither shows text-conditioned video generation from JEPA latents; that part is the experiment.

- [V-JEPA 2 (arXiv 2506.09985)](https://arxiv.org/html/2506.09985v1): masked latent prediction with an EMA target encoder and L1 loss; an action-conditioned predictor with block-causal attention, trained with teacher forcing plus a short rollout loss; the authors report error accumulation over long horizons.
- [V-JEPA announcement (Meta AI)](https://ai.meta.com/blog/v-jepa-yann-lecun-ai-model-video-joint-embedding-predictive-architecture/): describes V-JEPA as non-generative and strongest on short clips.

## Status

- [x] Spec and plan drafted
- [x] **M0: data + trackers.** FuzzShapes generator, caption grammar, hand-written trackers; gate passed (see [`docs/RESULTS.md`](docs/RESULTS.md))
- [~] M1: video autoencoder: code, tests and Colab notebook done; **gate not yet passed**, needs a GPU run (see [`notebooks/fuzzball_colab.ipynb`](notebooks/fuzzball_colab.ipynb))

- [~] M2: one-chunk text-to-video: code and tests done, **not trained** (waits on the M1 gate)
## Quick start (M0)

```bash
pip install -e .
pytest -q
python -m fuzzball.eval.gate_m0 --n 300
python scripts/preview_fuzzshapes.py --split train --n-chunks 3 --rows 6   # writes _preview/sheet.png
```

## License

Not yet chosen.
