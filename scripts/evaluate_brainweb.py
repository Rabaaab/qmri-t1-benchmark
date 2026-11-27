"""Score the trained methods on BrainWeb slices they have never seen.

This is a generalisation check, not a second benchmark. The models are
trained on procedural phantoms and are not retrained here -- BrainWeb is a
single brain, so any train/test split of it leaks anatomy and the resulting
number would mean nothing. The question is narrower and answerable: does
the context effect measured on synthetic ellipses survive real anatomy and
real MS lesion geometry?

Ground truth is the model-consistent truth described in
``qmri.brainweb_eval``: the best single-T1 fit of the noiseless mixed
signal. Scoring against the dominant tissue's T1 instead would punish every
method for partial volume, which is not what is under study.

Three full classical fits are needed (the truth, and the two baselines), at
roughly three milliseconds a voxel, so expect around forty minutes. Results
are cached; rerunning after the cache exists takes seconds.

    python scripts/evaluate_brainweb.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qmri.brainweb_eval import (  # noqa: E402
    build_brainweb_slices,
    model_consistent_truth,
    score_lesions,
    select_lesion_slices,
)
from qmri.evaluate import retention_by_size, rmse  # noqa: E402
from qmri.fit import fit_image  # noqa: E402
from qmri.methods import METHOD_ORDER, network_methods  # noqa: E402

# BrainWeb's lesions run smaller than the inserted discs, so the bins start
# one step lower. The 1-2 px bin is single voxels and pairs: the hardest
# case there is, and the one most likely to be smoothed away.
SIZE_BINS = ((1, 2), (2, 4), (4, 6), (6, 8), (8, 40))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/brainweb")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--cache", default="data/brainweb_eval.npz")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--min-lesion-px", type=int, default=25)
    parser.add_argument("--snr", type=float, default=None)
    args = parser.parse_args()

    cache = Path(args.cache)
    indices = select_lesion_slices(
        args.data, min_lesion_px=args.min_lesion_px, stride=args.stride
    )
    kwargs = {} if args.snr is None else {"snr": args.snr}
    slices = build_brainweb_slices(args.data, indices, **kwargs)
    dataset = slices.dataset
    brain = slices.brain
    pure = slices.purity(0.95) & brain
    lesion_voxels = slices.fractions[:, slices.lesion_row] > 0.5

    print(f"{len(indices)} slices: {', '.join(str(z) for z in indices)}")
    print(
        f"{int(brain.sum()):,} brain voxels, {int(pure.sum()):,} pure "
        f"({100 * pure.sum() / brain.sum():.1f}%), "
        f"{int(lesion_voxels.sum()):,} lesion voxels"
    )
    print(f"SNR {dataset.snr:g}, TR {dataset.tr:g} ms, angles {dataset.angles}")

    if cache.exists():
        print(f"\nloading cached fits from {cache}")
        with np.load(cache) as f:
            truth = f["truth"]
            naive = f["naive"]
            corrected = f["corrected"]
    else:
        print("\nfitting the model-consistent truth (noiseless, true B1)")
        clock = time.time()
        truth = model_consistent_truth(slices, directory=args.data)
        print(f"  {time.time() - clock:.0f} s")

        print("fitting the classical baseline without B1 correction")
        clock = time.time()
        naive = np.stack(
            [
                fit_image(
                    dataset.images[i], dataset.angles, dataset.tr, mask=brain[i]
                )[0]
                for i in range(len(dataset))
            ]
        )
        print(f"  {time.time() - clock:.0f} s")

        print("fitting the classical baseline with the true B1")
        clock = time.time()
        corrected = np.stack(
            [
                fit_image(
                    dataset.images[i],
                    dataset.angles,
                    dataset.tr,
                    b1=dataset.b1[i].astype(float),
                    mask=brain[i],
                )[0]
                for i in range(len(dataset))
            ]
        )
        print(f"  {time.time() - clock:.0f} s")

        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache, truth=truth, naive=naive, corrected=corrected,
            slice_indices=np.array(indices),
        )
        print(f"cached to {cache}")

    print("\nrunning the networks")
    estimates = {
        "Classical fit (no B1)": naive,
        "Classical fit (+B1)": corrected,
    }
    estimates.update(network_methods(dataset, args.outputs))
    order = [m for m in METHOD_ORDER if m in estimates]

    header = (
        f"{'method':<24}{'RMSE brain':>11}{'RMSE pure':>10}"
        f"{'RMSE les':>9}{'bias les':>10}{'ret mean':>9}{'n':>5}"
    )
    print("\n" + header)
    print("-" * len(header))
    rows = {}
    for name in order:
        est = estimates[name]
        scored = score_lesions(est, truth, slices)
        ratios = [r.ratio for r in scored if np.isfinite(r.ratio)]
        bias = float(np.nanmean((est - truth)[lesion_voxels]))
        rows[name] = (scored, retention_by_size(scored, bins=SIZE_BINS))
        print(
            f"{name:<24}{rmse(est, truth, brain):>11.1f}"
            f"{rmse(est, truth, pure):>10.1f}"
            f"{rmse(est, truth, lesion_voxels):>9.1f}"
            f"{bias:>+10.1f}"
            f"{np.mean(ratios):>9.3f}{len(ratios):>5d}"
        )

    labels = [f"{lo:g}-{hi:g}" for lo, hi in SIZE_BINS]
    header = f"{'retention by size (px)':<24}" + "".join(f"{x:>12}" for x in labels)
    print("\n" + header)
    print("-" * len(header))
    for name in order:
        cells = "".join(
            f"{mean:>8.3f} ({n:>2d})" if n else f"{'--':>12}"
            for _label, n, mean, _sd in rows[name][1]
        )
        print(f"{name:<24}{cells}")

    print(
        "\nTruth is the best single-T1 fit of the noiseless signal, so the "
        "+B1 classical\nfit scores near 1.0 by construction. Read the "
        "networks against it, not against 1."
    )


if __name__ == "__main__":
    main()
