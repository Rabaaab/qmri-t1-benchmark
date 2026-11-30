# qmri-t1-benchmark

Do neural networks estimate T1 more accurately than voxel-wise fitting —
or do they just smooth away the lesions we are looking for?

**Result.** Spatial context costs **13.8 points of lesion contrast** on lesions
2-4 px across, and nothing beyond 8 px, measured against a voxel-wise *learned
control* that separates the cost of context from the cost of learning. The
effect reproduces on real BrainWeb anatomy **without retraining**, where it is
larger: **19.8 points**, with 16 of 16 lesions in that size class losing
contrast. Whole-image error is blind to all of it -- the model with the best
overall RMSE is the worst on lesions, scoring R2 **+99.8%** over the brain and
**-58%** on lesion voxels alone.

## The question

Quantitative MRI aims to measure a physical tissue property (here T1, the
spin-lattice relaxation time) rather than produce a picture whose brightness
is arbitrary. The standard estimator fits a physical signal model to a handful
of images **one voxel at a time, independently**. A network can use spatial
context instead, which should help — but a model trained on normal anatomy
has every incentive to smooth a 3-voxel lesion out of existence, and it will
still report a lower overall error when it does.

This repository measures that trade-off on simulated data, where the true T1
is known exactly.

## What the data looks like

![Five measured images and the T1 map computed from them](figures/inputs_and_output.png)

The five grey pictures are the measurement — ordinary MR images, each taken
with a different flip angle. The colour map is not measured at all. It is
solved for, pixel by pixel, from the way brightness changes across those
five. That map is the thing this project is about, and the thing a method
can get quietly wrong.

These particular images are simulated, which is the point: on a real scanner
nobody knows the true T1, so there is nothing to score an estimate against.

Anatomy can still be real. The same pipeline runs on the
[BrainWeb](https://brainweb.bic.mni.mcgill.ca/) MS phantom from the Montreal
Neurological Institute, which supplies real brain structure and real multiple
sclerosis lesion shapes:

![BrainWeb MS phantom slice](figures/brainweb_slice.png)

BrainWeb gives tissue *fractions* rather than labels, so a voxel on a
boundary is genuinely part white matter and part CSF. Signals from each
tissue are mixed by volume fraction — T1 values cannot simply be averaged,
because signal is not linear in T1. A mixed voxel has no single true T1, so
only the 66% of voxels that are at least 95% one tissue are scored, and the
rest are excluded and reported as excluded.

## The answer, in two figures

![Lesion contrast recovered, against lesion size](figures/retention_vs_size.png)

Every method that works **one voxel at a time** returns a flat line: a tiny
lesion survives as well as a large one, because a method with no neighbours
has nothing to blur it with. Both spatial models bend downward on the
smallest lesions — the U-Net loses about 7% of their contrast, the Swin
Transformer about 10%.

The MLP is the control that makes this attributable. It learns from the same
data, with the same loss, and is also flat — so the difference is **spatial
context**, not learning.

**The two networks fail in opposite directions.** The U-Net reads lesions
**+27 ms too high**; the Swin reads them **−21 ms too low**. Opposite signs,
so these are not the same failure. The Swin pulls lesion values *down toward
the surrounding white matter*, which is what blending with neighbours looks
like. The U-Net pushes them *up* by the same +27 the MLP shows — and the MLP
sees one pixel and cannot blend at all, so that part is inherited training
prior, not smoothing.

An earlier version of this file claimed the Swin, with 2.4× the receptive
field, erased *less* than the U-Net. That was an artefact of the U-Net not
having finished training. Converged, the Swin's retention is lower at every
size, while its lesion error is better. The two metrics disagree, and both
are reported.

![Overall error against lesion-only error](figures/overall_vs_lesion_error.png)

And this is why it matters. Judged on the whole image, the U-Net *improves*
on the proper classical baseline, 56 ms against 71. Judged on lesions alone
it is far worse, 50 ms against 31. Lesions are about 2% of the voxels, so the
number almost everyone reports is dominated by the tissue where the method
does well.

### Caveats, stated plainly

**Convergence: resolved.** Every model here stopped by early stopping, not
at its epoch cap — MLP best epoch 63 of 400, U-Net 326 of 800, Swin 211 of
600. This mattered: three successive U-Net runs gave small-lesion retention
of 0.62 → 0.87 → **0.93** as training went from 40 epochs to converged. An
undertrained network and a smoothing network produce the same-shaped curve,
so most of the apparent effect was undertraining.

**The two networks disagree depending on the metric.** The Swin has *worse*
retention (0.904 vs 0.928) but *better* lesion error (39.3 vs 50.2 ms).
Both are reported; neither is picked for being flattering.

**One seed each.** Nothing here is repeated, so the differences between
models are not yet shown to exceed run-to-run variation.

**The two spatial models are not matched on parameters** (483k against
759k), only on how far they downsample.

![T1 maps from each method](figures/t1_maps.png)

Regenerate all of these with `python scripts/make_figures.py`.

## Does it survive real anatomy?

The phantoms above are ellipses, so the obvious objection is that the effect is
an artefact of synthetic geometry. It is not.

The three trained models are applied **without retraining** to 14 slices of the
BrainWeb MS phantom: one real brain, 259,538 brain voxels, 75 connected lesion
components of which 66 are scorable. Every acquisition setting is identical to
the benchmark, so **anatomy is the only variable that changes**.

| retention | 1-2 px | 2-4 px | 4-6 px | 6-8 px | 8+ px |
|---|---|---|---|---|---|
| Classical fit (+B1) | 1.036 | 1.003 | 0.998 | 0.997 | 1.000 |
| MLP (no context) | 0.918 | **1.003** | 1.057 | 1.055 | 1.090 |
| U-Net (92 px) | 0.832 | **0.805** | 0.955 | 1.018 | 1.089 |
| Swin (224 px) | 0.944 | 0.884 | 0.926 | 0.926 | 0.958 |
| *n lesions* | *20* | *16* | *20* | *7* | *3* |

The 2-4 px column carries it. The control loses nothing (1.003); the U-Net falls
to 0.805. Same training data, same noise, same B1, same lesions -- the only
difference between those two numbers is how much image may influence one voxel.
On the procedural phantoms the U-Net scored 0.928 there, so **the effect is
stronger on real anatomy, not weaker**: 19.8 points against 13.8.

Three checks, because a convenient result deserves suspicion. All 16 of 16
U-Net lesions in that class score below 1.00 (under a null effect, that
one-sided agreement has probability about 1.5e-5). Pushing the reference ring
out by 1, 2, 3 and 4 px gives 0.825, 0.805, 0.834, 0.825, so the ring geometry
does not carry it. And the corrected fit stays flat at 0.997-1.003 across every
size, so the measurement chain is not manufacturing a size trend of its own.

**Scoring on BrainWeb needs a different ground truth.** 86% of its lesion tissue
sits in partial-volume voxels (3,792 above fraction 0.5, only 513 above 0.95),
and a mixed voxel has no single true T1 -- signals mix linearly, T1 values do
not. Applying a purity cut would delete almost every small lesion and keep only
the interiors of the large ones, erasing the result by construction. So the
reference here is the **best single-T1 fit of the noiseless signal at the true
B1**: the best answer any perfect voxel-wise estimator could give. It exists in
every voxel, and the only things that can move a method away from it are noise,
the assumed B1, and context. Note that a corrected classical fit therefore
scores 1.00 against it *by construction* -- that is a check on the measurement
chain, not a result.

A second finding falls out of it. Splitting RMSE by voxel purity:

| RMSE (ms) | pure voxels (163,861) | mixed voxels (95,677) |
|---|---|---|
| Classical fit (+B1) | 53.7 | **54.7** |
| MLP | **31.2** | 123.3 |
| U-Net | 37.9 | 125.9 |
| Swin | 43.8 | 104.8 |

On pure voxels all three networks beat the classical fit. On mixed voxels they
are three to four times worse, while the fit does not notice the difference at
all. The procedural phantoms contain no mixed voxels, so partial volume is
outside the networks' training distribution, while fitting a mixed voxel's
signal is the same computation as any other. **A learned estimator inherits the
limits of its training distribution; a physics fit does not.**

Reproduce with `python scripts/evaluate_brainweb.py` (about 40 minutes: three
full classical fits, then cached).

## The design

Five estimators, chosen so that each one changes a single thing from the
one before it and a win can therefore be attributed:

| Estimator | Sees | Isolates |
|---|---|---|
| NLLS, no B1 correction | 1 pixel | naive baseline |
| NLLS, with B1 correction | 1 pixel | the baseline to beat |
| MLP | 1 pixel | learning, **without** spatial context |
| U-Net | 92 pixels | learning **plus** local context, fixed mixing weights |
| Swin Transformer | 224 pixels | wider context, **content-adaptive** mixing |

The MLP is the control. Without it, a U-Net win cannot be separated into
"learning helped" versus "smoothing helped".

Three measurements: bias and variance per tissue; lesion retention as a
function of lesion size; and robustness when tested on B1 errors more severe
than those seen in training.

## Status

- [x] Forward model (SPGR / variable flip angle, with B1 and Rician noise)
- [x] Voxel-wise NLLS fit, with and without B1 correction
- [x] Verification: noiseless round-trip recovers T1 to machine precision
- [x] 2D digital phantom, and the first end-to-end result (below)
- [x] Dataset generator with leak-proof splits
- [x] MLP (per-voxel control) — see the result below
- [x] U-Net (trained, `outputs/unet_d3.pt`; results below)
- [x] Swin Transformer (trained, `outputs/swin_d2.pt`; results below)
- [x] Lesion retention experiment (`src/qmri/retention.py`; figure and table below)
- [x] Generalisation to real anatomy (BrainWeb, no retraining --
      `scripts/evaluate_brainweb.py`)
- [ ] Out-of-distribution B1 test (not started — `b1_amplitude` is a dataset
      parameter, but no script trains on mild fields and tests on severe ones)

### Next steps

1. **Repeat with several seeds.** One run per model; the differences between
   them are not yet shown to exceed run-to-run variation.
2. **Match the two spatial models on parameter count** (483k against 759k) —
   they are currently matched only on how far they downsample.
3. **Run the out-of-distribution B1 test**: train on mild transmit-field
   errors, test on severe ones.

## What ignoring B1 costs

128x128 phantom, 5 flip angles, TR 15 ms, SNR 100, B1 spanning 0.85 to 1.08.
The same five images fitted twice, scored against the known truth (ms):

| tissue | true T1 | bias, B1 ignored | SD | bias, B1 corrected | SD |
|---|---|---|---|---|---|
| white matter | 831 | **+96.0** | 30.4 | +0.1 | 20.2 |
| grey matter | 1332 | **+68.4** | 48.3 | +0.2 | 33.8 |
| CSF | 4003 | **+162.2** | 289.7 | +4.0 | 142.5 |

Ignoring B1 inflates white-matter T1 by 11.5%, which is larger than the
difference between the Wansapura and Stanisz literature values for the same
tissue. Correcting it removes the bias essentially completely, leaving only
noise-driven scatter -- so the error is missing information, not a limit of
the estimator.

The residual SD is the interesting part, and the reason the networks might
win: it is what spatial context could in principle suppress. CSF is the
hardest case by far, because a long T1 is poorly constrained by these flip
angles.

## Install

```
python -m pip install -r requirements.txt
```

## Verify the simulator before trusting anything built on it

```
python -m pytest -q
```

The test that matters is `test_nlls_recovers_t1_at_infinite_snr`. With no
noise and a known B1, the fit must return the T1 that generated the signal to
~1e-9 relative error. If it does not, the forward model and the fit disagree
about the physics and every downstream result is meaningless.

## Plot the signal curves

```
python scripts/verify_signal_model.py
```

Writes `outputs/signal_curves.png`: signal against flip angle for several
T1 values, which is the curve the whole method rests on.

## The per-voxel MLP: better everywhere except where it matters

Per-voxel MLP, trained on lesion-free anatomy, tested on lesioned anatomy.
Bias and SD in ms over the 40-phantom test split:

| tissue | true T1 | fit, no B1 | SD | fit, with B1 | SD | MLP | SD |
|---|---|---|---|---|---|---|---|
| white matter | 832 | +66.5 | 34.3 | +0.3 | 20.2 | **−1.1** | **16.8** |
| grey matter | 1331 | +47.7 | 65.1 | +0.5 | 33.5 | **−1.4** | **29.5** |
| CSF | 4000 | +113.1 | 275.9 | +1.8 | 139.6 | **+0.1** | **102.1** |
| lesion | 1201 | +102.5 | 46.1 | +0.1 | 30.8 | **+25.5** | 27.2 |

On every tissue it trained on, the MLP beats the corrected classical fit:
same bias, 12–27% less scatter. On the lesion — the one tissue it never saw
— it carries a **+25.5 ms bias** where the classical fit has +0.1.

Collapsing bias and scatter into one number makes the point sharp:

| region | fit, with B1 | MLP |
|---|---|---|
| whole image RMSE | 70.7 | **53.0** |
| lesions only RMSE | **30.8** | 38.1 |

The MLP is 25% better overall and 21% worse on the thing a radiologist
needed to see. Lesions are 2.15% of tissue voxels, so the whole-image
number is dominated by the regions where it wins and hides the failure
completely.

Two things worth noting. First, this is the project's central claim
demonstrated with **no spatial context whatsoever** — a per-voxel network
cannot smooth. So this is the *training-prior* mechanism (the "sink" effect
of Gyori et al. 2022), cleanly separated from the *spatial smoothing* the
spatial models add on top. Those are two distinct failure modes and this
design tells them apart: the U-Net carries the same +27 ms lesion bias as
the MLP, while the Swin's is **−21 ms** — the opposite sign, and what
blending with neighbouring tissue actually looks like.

Second, caveats: one seed, one training run, no repetitions. The direction
of the bias (upward, toward the grey-matter mode at 1331 ms) is *consistent*
with a training-prior sink but that mechanism has not been tested. Lesion
retention is now measured properly by `src/qmri/retention.py`, which scores
contrast across the lesion edge against a gapped reference ring rather than
error inside the lesion mask — so a uniform global bias no longer counts as
erasure.

## The results database

```
python scripts/record_results.py
```

Scores every available method and writes `data/results.sqlite`. SQLite is
part of Python, so there is no server and no dependency: the database is one
file.

Three tables, in the shape the questions come in:

| table | one row per | holds |
|---|---|---|
| `runs` | method + dataset | settings, git commit, headline scores |
| `tissue_stats` | run + tissue | bias and scatter, in ms |
| `lesion_scores` | run + **individual lesion** | size, contrast, retention |

Two design points worth defending:

**Lesions are stored one by one, never pre-averaged.** The whole question is
how retention varies with lesion *size*; a mean over all sizes is exactly
the number that hides the effect. A test fails if anyone changes this.

**Every run records its git commit.** A number that looks wrong in six weeks
can be traced to the exact version of the code that produced it.

The headline table is then one query — no model is reloaded, no lesion is
rescored:

```sql
SELECT r.method,
       CASE WHEN l.diameter_px < 4 THEN '2 to 4'
            WHEN l.diameter_px < 6 THEN '4 to 6'
            WHEN l.diameter_px < 8 THEN '6 to 8'
            ELSE '8 to 12' END       AS size_bin,
       COUNT(*)                      AS n,
       ROUND(AVG(l.retention), 3)    AS mean_retention
FROM lesion_scores l JOIN runs r ON r.id = l.run_id
WHERE r.dataset = 'test'
GROUP BY r.method, size_bin;
```

```
method                          2 to 4      4 to 6      6 to 8     8 to 12
Classical fit (+B1)              0.990       1.002       1.002       0.998
Classical fit (no B1)            1.072       1.093       1.087       1.090
MLP (no context)                 1.066       1.076       1.074       1.072
Swin (global context)            0.904       0.939       0.956       0.961
U-Net (local context)            0.928       1.017       1.060       1.084
lesions per bin                     21          34          42          63
```

The file lives under `data/` and is gitignored, because it is regenerated
from the cached results by the command above. Inspect it with any SQLite
viewer, or `sqlite3 data/results.sqlite 'SELECT * FROM runs'`.

## Build the dataset

```
python scripts/build_dataset.py
```

120 training, 20 validation and 40 test phantoms at 128x128, in about four
seconds, written to `data/` (gitignored) and reproducible from `--seed`
alone. Pass `--n-train 8 --n-val 4 --n-test 4` for a quick look.

Two rules are enforced in code rather than left to memory, because breaking
either one is silent -- the code runs, the figures look good, the study is
worthless:

**One phantom is one subject.** Splits are by phantom, never by slice or by
voxel. Adjacent slices of the same head are nearly identical, so a
slice-level split leaks the test set into training and every reported error
comes out flatteringly low. The three splits draw from independent child
streams of one root seed, and `test_splits_share_no_phantom` checks that no
anatomy crosses the line.

**Lesions appear in the test set only.** This is the experiment, not a
default. A network shown lesions during training learns to preserve them,
which answers a far easier question than the one being asked: what happens
to a small structure the model was never given a reason to keep?

Inputs are scale-normalised per voxel (`normalise_per_voxel`). T1 lives in
the *shape* of the signal-versus-flip-angle curve, not its height -- S0
absorbs proton density and coil sensitivity. Feeding raw magnitudes would
let a network shortcut by recognising a tissue from its brightness and
recalling that tissue's T1, which is memorising anatomy rather than
estimating a parameter, and it would collapse on a lesion whose brightness
it had never seen.

## Fit a single phantom end to end

```
python scripts/fit_one_phantom.py
```

Writes `outputs/phantom_fit.png` and prints the table above. Takes about
two minutes: a 128x128 slice is 8,848 voxels and each is fitted twice, as
17,696 completely independent optimisations that never look at a neighbour.
That cost is itself a result worth reporting, since a trained network
evaluates in milliseconds.

If the fitted map resembles the ground truth, the simulation loop is sound
end to end.

## Layout

```
src/qmri/forward.py    signal model, B1 field, Rician noise
src/qmri/fit.py        DESPOT1 closed form + nonlinear least squares
src/qmri/tissues.py    literature T1 values, with sources
src/qmri/phantom.py    procedural brain, lesion insertion
src/qmri/brainweb.py   BrainWeb reader, partial-volume signal mixing
src/qmri/brainweb_eval.py  model-consistent truth, scoring on BrainWeb
src/qmri/dataset.py    splits, caching, voxel tables and image tensors
src/qmri/models.py     VoxelMLP, U-Net, measured receptive field
src/qmri/swin.py       Swin Transformer: window attention, shifted windows
src/qmri/training.py   shared training loop, masked loss, early stopping
src/qmri/retention.py  lesion contrast recovery -- the headline metric
src/qmri/evaluate.py   per-tissue bias and scatter, RMSE, retention
src/qmri/methods.py    loads every trained method for scoring
src/qmri/database.py   SQLite schema for runs, tissues and lesions

scripts/verify_signal_model.py  signal curves + noiseless round-trip check
scripts/fit_one_phantom.py      end-to-end demo on a single phantom
scripts/build_dataset.py        generate and cache train/val/test
scripts/fit_baseline.py         classical fits over a split (slow, cached)
scripts/train_mlp.py            train the per-voxel MLP
scripts/train_spatial.py        train the U-Net or the Swin Transformer
scripts/record_results.py       score every method into the database
scripts/evaluate_brainweb.py    generalisation test on BrainWeb slices
scripts/make_figures.py         regenerate every figure in figures/
scripts/plot_predicted_vs_true.py  predicted-vs-true scatter per method

notebooks/colab_train.ipynb  training on a free GPU
figures/               report figures (tracked, so results are visible here)
tests/                 correctness of everything in src/
data/                  datasets and cached fits (gitignored)
outputs/               trained models (gitignored)
```

## Notes on values

T1 values used in the phantom are approximate literature figures for 3 T and
are cited at the point of use in `src/qmri/tissues.py`. Primary sources to
cite in the report: Wansapura et al., *JMRI* 1999; Stanisz et al., *MRM* 2005.
