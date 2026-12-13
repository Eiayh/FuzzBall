# Results log

Append one section per milestone gate. Record what was run, the numbers, and anything that surprised us. Negative results belong here too.

---

## M0: data + trackers (PASS)

**Gate (from the plan):** trackers recover ground-truth colour/shape/direction on clean clips at ≥ 99%; dataset deterministic per seed; `pytest` passes on CPU.

**How to reproduce**

```bash
pip install -e .            # numpy, scipy
pytest -q                   # 34 passed, 1 skipped (checkpoint test needs torch; runs on Colab)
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
4. **Torch-dependent code is untested here.** The sandbox could not install torch, so `test_checkpoint_roundtrip` was skipped. It should run on Colab, where torch is preinstalled.
5. **Same-shape objects must state both colours** (otherwise the caption cannot tell them apart), so the "colour stated" rate is a little higher than the nominal 70%.
