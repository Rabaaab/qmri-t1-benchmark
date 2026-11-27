"""Scoring the trained methods on BrainWeb, which needs a different ground truth.

The benchmark proper runs on procedural phantoms, for a reason that is not
convenience: every voxel there is exactly one tissue, so "the true T1 of
this voxel" is a well-posed question. BrainWeb is the opposite. Its tissue
volumes are *fuzzy memberships*, and 86% of its lesion tissue sits in
voxels that are a mixture. Asking what the true T1 of a 60/40 voxel is has
no answer: the signal is a sum of two exponentials and no single T1
reproduces it.

That is a real obstacle, and the two obvious ways round it are both bad.

**Excluding mixed voxels** (the 0.95 alpha-cut used for the report's
illustration) keeps only 513 of 3,792 lesion voxels. It does not just
shrink the sample, it biases it: the surviving voxels are the interiors of
the largest lesions, which is precisely the population where no effect is
expected. The small lesions this project exists to study would be deleted
wholesale.

**Averaging the T1 values** of a mixed voxel and calling that the truth is
worse, because it is wrong rather than merely incomplete. Signals mix
linearly; T1 does not. A voxel half white matter and half CSF does not
behave like one at 2,400 ms.

So this module uses a third definition, and it is the one that actually
matches the question being asked.

**Model-consistent truth.** Simulate the mixed signal with no noise and the
true transmit field, then fit the single-compartment model to it voxel by
voxel. The result is the best answer a perfect voxel-wise estimator could
possibly give. It exists everywhere, including in mixed voxels; it is
defined by the forward model rather than by a fiction about tissue content;
and scoring against it has a clean interpretation, because the only things
that can push a method away from it are the three things under study: noise,
an assumed transmit field, and spatial context. Partial volume is not one
of them. It has been subtracted out instead of ignored or wished away.

Two consequences are worth stating before any number is read.

A noiseless classical fit with the true B1 scores exactly 1.0 on this truth
*by construction*, since it is the same computation. That is not a result
and must never be reported as one. What is a result is how far each method
falls below it once noise, an assumed B1, or a receptive field is
introduced.

And this truth is generous to every method in the same way. It asks "did
you recover the best single-T1 description of this voxel", not "did you
recover the tissue". A method that smooths a lesion away still fails, which
is the measurement that matters here.

One brain. BrainWeb is a single anatomy, so these slices can never be a
training set -- any split of them leaks. They are used strictly as a test
set for models trained on the procedural phantoms, which makes this a
generalisation check and not a second benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from qmri.brainweb import (
    BRAINWEB_SHAPE,
    DEFAULT_PATTERN,
    BRAINWEB_TISSUES,
    FuzzyPhantom,
    load_raw_volume,
    mixed_signal,
)
from qmri.dataset import (
    DEFAULT_ANGLES,
    DEFAULT_B1_AMPLITUDE,
    DEFAULT_SNR,
    DEFAULT_TR,
    Dataset,
    _LESION_DTYPE,
)
from qmri.fit import fit_image
from qmri.forward import rician_noise, sigma_for_snr, smooth_b1_field
from qmri.retention import mask_retention
from qmri.tissues import LESION_3T

__all__ = [
    "BrainWebSlices",
    "CROP_SHAPE",
    "select_lesion_slices",
    "build_brainweb_slices",
    "model_consistent_truth",
    "lesion_cores",
    "score_lesions",
]

# 192 x 192 holds the brain on every lesion-bearing slice (it needs 184 x
# 144) and is a multiple of 64, which both networks divide cleanly. The crop
# therefore removes background only -- no anatomy is clipped.
CROP_SHAPE = (192, 192)

# Lesion membership above this counts as lesion. 0.5 is "more lesion than
# anything else", the same rule FuzzyPhantom.labels uses.
LESION_FRACTION = 0.5
# A ring voxel must be essentially lesion-free, or a lesion contaminates its
# own reference.
RING_LESION_LIMIT = 0.05

WHITE_MATTER_LABEL = 1


@dataclass(frozen=True)
class BrainWebSlices:
    """Simulated acquisitions over BrainWeb slices, plus what they are made of.

    ``dataset`` is a plain :class:`~qmri.dataset.Dataset` so the existing
    loaders work unchanged. The extra arrays are what BrainWeb has and the
    procedural phantoms do not: the fuzzy fractions behind every voxel.
    """

    dataset: Dataset
    fractions: np.ndarray  # (N, n_tissues, H, W)
    slice_indices: tuple[int, ...]
    tissues: tuple

    @property
    def lesion_row(self) -> int:
        """Row of ``fractions`` holding lesion membership."""
        return [t.label for t in self.tissues].index(LESION_3T.label)

    @property
    def brain(self) -> np.ndarray:
        """(N, H, W) -- voxels with more brain tissue than not."""
        return self.fractions.sum(axis=1) > 0.5

    def purity(self, threshold: float = 0.95) -> np.ndarray:
        """(N, H, W) -- voxels that are almost entirely one tissue."""
        return self.fractions.max(axis=1) >= threshold


def _crop(plane: np.ndarray) -> np.ndarray:
    """Centre the brain in :data:`CROP_SHAPE`, cropping background only.

    Rows are cropped (the 217-row axis has background to spare at both
    ends); columns are padded, since 181 is narrower than 192. Padding adds
    background, which every mask excludes.
    """
    height, width = CROP_SHAPE
    rows = plane[..., 14 : 14 + height, :]
    pad = width - rows.shape[-1]
    if pad < 0:
        raise ValueError(f"slice is {rows.shape[-1]} wide, cannot fit {width}")
    left = pad // 2
    widths = [(0, 0)] * (rows.ndim - 1) + [(left, pad - left)]
    return np.pad(rows, widths)


def _load_volumes(
    directory: str | Path,
    pattern: str = DEFAULT_PATTERN,
    shape: tuple[int, int, int] = BRAINWEB_SHAPE,
):
    directory = Path(directory)
    volumes, tissues = [], []
    for key, tissue in BRAINWEB_TISSUES.items():
        path = directory / pattern.format(key=key)
        if path.exists():
            volumes.append(load_raw_volume(path, shape=shape))
            tissues.append(tissue)
    if not volumes:
        raise FileNotFoundError(
            f"no BrainWeb tissue files matching {pattern!r} in {directory}"
        )
    return np.stack(volumes), tuple(tissues)


def select_lesion_slices(
    directory: str | Path,
    min_lesion_px: int = 25,
    stride: int = 3,
    pattern: str = DEFAULT_PATTERN,
) -> tuple[int, ...]:
    """Lesion-bearing slices, thinned so neighbours are not near-duplicates.

    Adjacent slices of one brain share most of their anatomy and most of
    their lesions, so scoring all 83 of them would inflate the sample
    without adding information and would make any error bar a lie. Taking
    every ``stride``-th slice keeps the lesions roughly independent.

    ``min_lesion_px`` drops slices that clip a lesion's last voxel or two,
    where the shape is an artefact of where the slice fell.
    """
    volumes, tissues = _load_volumes(directory, pattern)
    row = [t.label for t in tissues].index(LESION_3T.label)
    lesion = volumes[row]
    good = [
        z
        for z in range(lesion.shape[0])
        if int((lesion[z] > LESION_FRACTION).sum()) >= min_lesion_px
    ]
    return tuple(good[::stride])


def build_brainweb_slices(
    directory: str | Path,
    slice_indices,
    *,
    snr: float = DEFAULT_SNR,
    b1_amplitude: float = DEFAULT_B1_AMPLITUDE,
    angles=DEFAULT_ANGLES,
    tr: float = DEFAULT_TR,
    seed: int = 0,
    pattern: str = DEFAULT_PATTERN,
) -> BrainWebSlices:
    """Simulate an acquisition over the given BrainWeb slices.

    Every acquisition setting matches the procedural benchmark exactly --
    same five flip angles, same TR, same SNR, same transmit-field
    amplitude, same Rician noise, same per-phantom SNR reference. Only the
    anatomy differs. That is the whole point: if the ranking changes, it
    changed because of anatomy and nothing else.
    """
    volumes, tissues = _load_volumes(directory, pattern)
    angles = np.asarray(angles, dtype=float)
    slice_indices = tuple(int(z) for z in slice_indices)
    lesion_row = [t.label for t in tissues].index(LESION_3T.label)
    white_row = [t.label for t in tissues].index(WHITE_MATTER_LABEL)

    n = len(slice_indices)
    height, width = CROP_SHAPE
    images = np.empty((n, angles.size, height, width), dtype=np.float32)
    b1_all = np.empty((n, height, width), dtype=np.float32)
    t1_all = np.empty((n, height, width), dtype=np.float32)
    labels_all = np.empty((n, height, width), dtype=np.int8)
    fractions_all = np.empty((n, len(tissues), height, width), dtype=np.float32)

    root = np.random.SeedSequence(seed)
    for i, (z, child) in enumerate(zip(slice_indices, root.spawn(n))):
        rng = np.random.default_rng(child)
        fractions = _crop(volumes[:, z])
        phantom = FuzzyPhantom(fractions, tissues)

        b1 = smooth_b1_field(CROP_SHAPE, amplitude=b1_amplitude, rng=rng)
        clean = mixed_signal(phantom, angles, tr, b1=b1)

        # Same SNR convention as the procedural split: quote it against the
        # median white-matter signal near the Ernst angle, so the noise
        # level does not drift with how much CSF a slice happens to contain.
        white = fractions[white_row] > 0.95
        if not white.any():
            white = phantom.labels == WHITE_MATTER_LABEL
        reference = float(np.median(clean[2][white]))
        images[i] = rician_noise(clean, sigma_for_snr(reference, snr), rng)

        b1_all[i] = b1
        t1_all[i] = _nominal_t1(phantom)
        labels_all[i] = phantom.labels
        fractions_all[i] = fractions

    dataset = Dataset(
        images=images,
        b1=b1_all,
        t1=t1_all,
        labels=labels_all,
        lesions=np.array([], dtype=_LESION_DTYPE),
        angles=angles,
        tr=float(tr),
        snr=float(snr),
    )
    return BrainWebSlices(
        dataset=dataset,
        fractions=fractions_all,
        slice_indices=slice_indices,
        tissues=tissues,
    )


def _nominal_t1(phantom: FuzzyPhantom) -> np.ndarray:
    """T1 of the dominant tissue -- kept only for per-tissue bookkeeping.

    This is the map the module docstring calls a fiction in mixed voxels.
    It is stored because ``Dataset`` wants a target array and because
    per-tissue statistics on *pure* voxels are meaningful, but nothing in
    the scoring below uses it. :func:`model_consistent_truth` is the truth.
    """
    out = np.zeros(phantom.fractions.shape[1:], dtype=np.float32)
    winner = np.argmax(phantom.fractions, axis=0)
    present = phantom.total > 0.5
    values = np.array([t.t1_ms for t in phantom.tissues], dtype=np.float32)
    out[present] = values[winner[present]]
    return out


def model_consistent_truth(
    slices: BrainWebSlices, *, pattern: str = DEFAULT_PATTERN, directory=None
) -> np.ndarray:
    """The best single-T1 description of every voxel, noise-free.

    Re-simulates each slice with no noise at the true transmit field and
    fits the single-compartment model to it. See the module docstring for
    why this, and not the dominant tissue's T1, is the reference.

    Slow -- it is one more full classical fit over every slice, around a
    minute each. Cache it.
    """
    if directory is None:
        raise ValueError("directory holding the .rawb volumes is required")
    volumes, tissues = _load_volumes(directory, pattern)
    dataset = slices.dataset
    out = np.full(dataset.t1.shape, np.nan, dtype=np.float32)

    for i, z in enumerate(slices.slice_indices):
        phantom = FuzzyPhantom(_crop(volumes[:, z]), tissues)
        clean = mixed_signal(phantom, dataset.angles, dataset.tr, b1=dataset.b1[i])
        brain = phantom.total > 0.5
        fitted, _s0 = fit_image(
            clean,
            dataset.angles,
            dataset.tr,
            b1=dataset.b1[i].astype(float),
            mask=brain,
        )
        out[i] = fitted
    return out


def lesion_cores(slices: BrainWebSlices, index: int) -> list[np.ndarray]:
    """Connected lesion components on one slice, as boolean masks.

    BrainWeb's lesions branch and merge along white-matter tracts, so there
    is no inserted-disc record to read sizes from the way the procedural
    phantoms have. Connected components are the closest honest equivalent:
    each one is a thing a radiologist would point at and call a lesion.
    """
    lesion = slices.fractions[index, slices.lesion_row]
    labelled, count = ndi.label(lesion > LESION_FRACTION)
    return [labelled == k for k in range(1, count + 1)]


def score_lesions(
    estimate: np.ndarray,
    truth: np.ndarray,
    slices: BrainWebSlices,
    **kwargs,
) -> list:
    """Retention for every lesion component on every slice.

    The reference ring is white matter that is essentially lesion-free, so
    no lesion is ever scored against another lesion -- the same rule the
    procedural version gets for free from its label map.
    """
    scored = []
    for i in range(len(slices.dataset)):
        lesion = slices.fractions[i, slices.lesion_row]
        host = (slices.dataset.labels[i] == WHITE_MATTER_LABEL) & (
            lesion < RING_LESION_LIMIT
        )
        for core in lesion_cores(slices, i):
            result = mask_retention(
                estimate[i], truth[i], core, host, t1_ms=LESION_3T.t1_ms, **kwargs
            )
            if result is not None:
                scored.append(result)
    return scored
