# Results log

Append one section per milestone gate. Record what was run, the numbers, and anything that surprised us. Negative results belong here too.

---

## M0: data + trackers (PASS)

**Gate (from the plan):** trackers recover ground-truth colour/shape/direction on clean clips at ≥ 99%; dataset deterministic per seed; `pytest` passes on CPU.

**How to reproduce**

```bash
pip install -e .            # numpy, scipy
pytest -q                   # 35 passed with torch installed (34 + 1 skipped without it)
python -m fuzzball.eval.gate_m0 --n 300
python scripts/preview_fuzzshapes.py --split train --n-chunks 3 --rows 6
```

**Gate output** (`--n 300`: 300 clips for each split × clip length in {1, 2, 3, 6} chunks; ~75 s on CPU)

| Attribute | Checks | Ground-truth video vs its own caption |
|---|---|---|
| shape | 6,751 | 100.00% |
| colour (stated, recoloured, persistence) | 18,209 | 100.00% |
| motion (direction / still, per chunk) | 19,886 | 100.00% |
| speed (stated only) | 3,138 | 100.00% |
| **overall** | **47,984** | **100.000%** |

- Same checks on videos with Gaussian noise σ = 0.05: 100.00% (9,705 checks).
- Held-out colour/shape combos: never present in train/val/test; present in 50/50 sampled `test_comp` clips (also enforced in tests over 300 clips).
- Determinism digest of 100 clips (50 train + 50 test_comp, 3 chunks): `ce8da48810aee155`. It should match on any machine with the same numpy; a mismatch means the generator changed.

**Why 100% is believable, not vacuous.** A video scored against *another* clip's caption passes fewer than 35% of the time (`test_adherence_discriminates_wrong_prompts`). A blank video fails the shape check outright. The thresholds were chosen from measured shape statistics, not tuned to the test: bbox fill ratio is 0.54 for triangles, 0.76–0.85 for circles and 1.00 for squares, against thresholds of 0.62 and 0.90.

**Dataset statistics** (train split, 1,500 clips per length)

| chunks | two objects | object-chunks moving | colour stated | speed stated (of movers) | recolour per object-chunk | tokens mean / max |
|---|---|---|---|---|---|---|
| 1 | 39% | 80% | 73% | 50% | 0% | 10.5 / 16 |
| 2 | 37% | 79% | 74% | 52% | 16% | 17.3 / 30 |
| 3 | 36% | 77% | 76% | 50% | 19% | 23.7 / 44 |
| 6 | 32% | 74% | 73% | 50% | 25% | 42.4 / 78 |

Roughly a quarter of objects leave their initial colour unstated, and half of the movers leave speed unstated. Those are the multimodal cases that H2 and the diversity metric depend on.

**Things to know**

1. **Long-clip bias (mild).** Objects must stay on the 64×64 canvas for the whole clip, so rejection sampling slightly favours slow speeds and fewer two-object clips as clips get longer (6-chunk clips: slow 49% vs 42% of movers; two objects 32% vs 39%). Clips do not collapse to standing still (see `test_long_clips_sample_and_all_objects_move_sometimes`). Remember this when reading rollout curves beyond training length: part of any difference is distribution shift in the data itself, not just the model.
2. **Quantisation.** The renderer is binary (no anti-aliasing), so tracked centroids differ from true centres by under 1 px. This is harmless for the metrics (velocity error under 0.07 px/frame against a 0.375 px/frame gap between speed classes) and is asserted as such in the tests.
3. **Trackers are tuned for clean frames.** The thresholds in `TrackerConfig` (foreground level, shape fill cut-offs, "still" speed) are the knobs to retune for blurry VAE reconstructions in M1. Re-run `gate_m0` after any change.
4. **Torch-dependent code.** The checkpoint round-trip test was skipped at first (no torch in the sandbox). Torch was installed from PyPI during M1 and the test passes.
5. **Same-shape objects must state both colours** (otherwise the caption cannot tell them apart), so the "colour stated" rate is a little higher than the nominal 70%.

---

## M1: video autoencoder (CODE COMPLETE; GATE NOT YET PASSED)

**Status: the decoder gate has not been passed.** The only training run so far was a 700-step smoke run on a 2-core CPU, which is far too short to judge the architecture. A real run needs a GPU (Colab T4): use `notebooks/fuzzball_colab.ipynb`.

**What was built**

- `fuzzball/models/vae.py`: 3D-conv VAE, 2.92M params. A 16×64×64 chunk becomes a 4×16×16×8 latent (×4 time, ×4 space). Chunks are encoded independently (tested). Replicate padding at the temporal edges.
- `fuzzball/train/train_vae.py`: resumable, fp16 autocast on GPU, each loss term logged separately. Loss = foreground-weighted L1 + MSE + small KL. Also stores per-channel latent mean/std for M2.
- `fuzzball/eval/gate_m1.py` and `recon_metrics.py`: PSNR, foreground PSNR, SSIM, chunk-seam ratio, and the tracker-retention check on reconstructions.
- 11 new tests (shapes, chunk independence, overfit-a-batch, loss weighting, metric known values, seam detection).

**Deviation from the spec:** the L1 term up-weights foreground pixels (`fg_weight = 4`, i.e. 5× weight on object pixels), because objects are about 3% of the image and a plain L1 would happily reconstruct a mostly-black frame. It is a config field, so it can be ablated.

**CPU smoke run** (700 steps, 8 chunks/step, 2.3 s/step; `python -m fuzzball.train.train_vae --steps 700 --batch-size 4 --num-workers 1`), gate on 48 test clips × 3 chunks:

| Metric | Result | Bar |
|---|---|---|
| PSNR | 22.48 dB (worst clip 18.06) | ≥ 30 |
| foreground PSNR | 11.88 dB | n/a |
| SSIM | 0.878 | n/a |
| chunk-seam ratio | 2.67 | ≈ 1 |
| tracker score, originals → reconstructions | 1.00 → 0.66 (retention 0.66) | ≥ 0.95 |
| by attribute (reconstructions) | shape 0.35, colour 0.66, motion 0.76, speed 0.69 | n/a |

Val PSNR was still rising when the schedule ended (18.6 dB at step 100, 19.9 at 300, 22.3 at 700). Looking at the reconstructions: colours and positions are right, but shapes are blobs and some objects are missing entirely. That is what an undertrained model looks like, so **this says the pipeline works and nothing about whether the architecture can reach 30 dB.**

**Open questions for the Colab run**

1. Does PSNR reach 30 dB and tracker retention 95% within the default 6,000 steps? If it plateaus early with blobby shapes, the first lever is less compression (×2 spatial, or more latent channels) before touching losses.
2. **Chunk seams.** The seam ratio is 2.67 here, i.e. frame-to-frame change at chunk boundaries is reconstructed worse than inside chunks. Independent per-chunk decoding may leave visible jumps. Watch whether it falls toward 1 with training; if not, the generator will need to cope with it (or the decoder needs boundary context).
3. Tracker thresholds may need retuning for blur (`--fg-thresh`, `--tri-max-fill`, `--circle-max-fill`): tune on `val`, report on `test`.
4. Record real `sec_per_step`, peak VRAM and decode speed on the T4 here and in the plan.

**Reproduce**

```bash
python -m fuzzball.train.train_vae --out runs/vae                         # GPU: defaults
python -m fuzzball.eval.gate_m1 --ckpt runs/vae/vae_final.pt --split val  --n 200   # tune trackers here
python -m fuzzball.eval.gate_m1 --ckpt runs/vae/vae_final.pt --split test --n 200   # report this
```

---

## M2: one-chunk text-to-video (CODE COMPLETE; NOT TRAINED; BLOCKED ON THE M1 GATE)

**Status: no generator has been trained, so there are no quality numbers.** M2 trains on the frozen VAE's latents, and the VAE has not yet passed its decoder gate (see M1), so training now would be building on an unverified base. The code was written ahead of time so that the next GPU session can run M1 and then M2 back to back. If M1 forces a change to the latent shape, the generator picks it up automatically (its latent shape is read from the VAE checkpoint).

**What was built** (all unit-tested on CPU; 57 tests pass in total)

- `models/generator.py`: text-conditioned DiT (adaLN-Zero, cross-attention to caption tokens), 13.5M params at the defaults (dim 256, depth 8, 256 tokens of 1×2×2 latent patches). Flow matching (rectified flow), logit-normal time sampling, Euler sampler, classifier-free guidance with the empty caption as the unconditional input.
- `models/text.py`: from-scratch 2-layer text transformer over the ~30-word vocabulary.
- `train/train_gen.py`: resumable; fp16 on GPU; EMA weights (used for all sampling); caption dropout 10%; logs the flow-matching loss separately and, every 1,000 steps, prompt adherence of EMA samples at guidance 1 and 2.
- `eval/gate_m2.py`: per-attribute adherence on held-out prompts vs the VAE-reconstruction ceiling, for several guidance scales; first look at diversity on prompts with an unstated colour; sample grid and JSON output.
- `sample.py`: seeded `generate_chunks` (captions → decoded frames).

**What the tests establish (and don't).** The model uses its caption: a tiny version overfits two caption→latent pairs and each sample lands nearer its own target. Padding does not change outputs. The flow-matching loss is zero for an oracle velocity field, and the sampler lands on the data. Guidance extrapolates as intended. The train → resume → gate scripts run end to end on CPU with tiny models, and an untrained model correctly *fails* the gate. None of this says the full-size model will reach 90% adherence: that is what the GPU run is for.

**Gate to apply** (SPEC §8, provisional): every attribute ≥ 0.90 on `val` at the best guidance scale; then report the same scale on `test` and `test_comp`.

**Things to watch in the first run**

1. **Ceiling.** If the VAE's own reconstruction scores, say, 0.93 on a tracker attribute, a 0.90 bar leaves the generator almost no room. Judge the generator against the ceiling, and treat a low ceiling as an M1 problem.
2. **Compositional split.** A large gap between `test` and `test_comp` means the generator memorised colour/shape pairs instead of composing words.
3. **Diversity.** On prompts with an unstated colour, uniform sampling over the 6 palette colours would show about 4.9 distinct colours in 8 samples. Near 1 means the generator collapsed to one colour, which would undermine the later H2 test before it starts.
4. **Speed and memory.** Record sec/step, peak VRAM and sampling time per chunk on the T4 here.
