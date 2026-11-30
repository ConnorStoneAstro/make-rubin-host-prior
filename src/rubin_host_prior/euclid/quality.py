"""Artefact rejection for Euclid VIS stamps.  Pure numpy and scipy.

**The flag dictionary.**  ``VIS_FLAGS`` is ESA's own, from the "VIS Flags
Documentation" (2024-04-10) linked on the DR1 data-product pages; the MER
mosaic page says its flags are the input exposures' flags, propagated.  That
document warns that it may lag the code, so the dictionary was checked against
tile 102024491: every bit set in the samples read is one it names, and a bit
it does not name ends a run (``unknown_bits``) rather than being ignored.

**What the planes mean on a mosaic is not what they mean on an exposure.**
The flags are combined with OR (``COMBINET = 'OR'`` in the flag file's
header): a mosaic pixel carries a flag if *any* input exposure had it, whether
or not that exposure's pixel survived into the stack.  So a plane that marks
something transient counts exposures, not defects, and its fraction grows with
depth.  Measured on 512 px stamps of wide tile 102024491 (four exposures) and
deep tiles 101286244 and 101834041 (about forty):

                 wide           deep
    COSMIC       14-30%         76-98%    a hit in one exposure, which the
                                          median then rejected.
    SAT          0.02-0.15%     0.3-2%    **cosmic rays again**: one to five
                                          blobs of 40-150 px per wide stamp,
                                          15-37 per deep one, each a hit that
                                          saturated in one exposure.  A star's
                                          core is in here too and cannot be
                                          told from them by fraction.
    OVRCOL       0-0.04%        0.06-0.3% follows SAT, blob for blob.
    GHOST        mostly 0       0-27%     the optical ghost of a bright star.
                                          Over four dithers it stays put and
                                          survives the stack; over forty it is
                                          the OR of forty positions and nothing
                                          is visible under it.
    HOT          0.5%           6.5%      detector properties, likewise seen
    QUADEDGE,    2-5%, 6-10%              through the OR.
    STITCHBLOCK
    STARSIGNAL   0.01% of a clean field, 16% around a 14 mag star, 48% around
                 a 12 mag one.  The halo and spikes of every Gaia star, from
                 a model PSF; a measure of how much of the stamp a star owns.
    OBJECTS      12-95%.  Detected sources: the targets.
    INVALID      never set, although the exposure-level documentation makes it
                 the union of the bad planes.  Do not rely on it.

The first version of this gate put tolerances on ``SAT`` and ``OVRCOL``, taken
from three blocks around stars, and so rejected a third of clean wide stamps
at random and every deep one.

**No-data is exact, and it is how a saturated star is found.**  Where no
exposure contributed, the RMS map holds 1e16 and the image holds 0.0 -- pixel
for pixel, on every sample read.  The holes are of two kinds and the flags
tell them apart without exception (30 holes, wide and deep):

    saturated core   every pixel carries ``SAT``; ``COSMIC`` on none.  The
                     rim is at 800-1200 sky sigma.  11-345 px, one per star,
                     and present at every depth: 95-208 px for 12-15 mag stars
                     in a deep tile.  The star saturated in *every* exposure,
                     which is the statement a fraction of the OR cannot make.
    cosmic-ray hole  ``COSMIC`` on every pixel, ``SAT`` on none; the rim is
                     sky.  3-31 px, and they come in clusters of five to
                     fourteen where the dithers leave one exposure deep.  None
                     in the deep tiles.

So a hole with ``SAT`` in it is never filled and is gated at zero
(``saturated_core``); the others are filled from their neighbours up to a size
(``fill_small_holes``), and what is left after that is ``no_data``.

**Crosstalk ghosts** (``SATXTALKGHOST``) are the one flagged defect that shows
in the stack as itself.  A saturated star and its bleed trail print a
*negative* copy in another quadrant of the same detector: a thin dark line
along the detector's columns, far from anything bright.  The plane outlines it
exactly -- every dark pixel carries the bit -- but the line it draws is the
whole trail, 3-10 px wide and often crossing the stamp, and only a part of it
is dark: 1,900 px of 6,800 on the one measured, at -3 sky sigma in the median
and -9 at worst.  About one stamp in five has a line and one in fifty a
visible streak.  ``crosstalk_streak`` picks out the dark part and the gate
fills it from its neighbours; the same detector found nothing on 46 other
stamps, 38 of them with flagged pixels.  It cannot see a ghost that lies over
a source, because there the sum is still positive.

**The RMS map overstates the pixel scatter**, by 1.5, and neighbouring pixels
correlate.  Both are the bilinear resampling onto the 0.1 arcsec grid: a pixel
is a weighted mean of two input pixels along each axis, with weights ``1 - d``
and ``d`` for a sub-pixel offset ``d`` that is different in every exposure.
Averaged over ``d`` that leaves 2/3 of the map's standard deviation and a
correlation of 1/4 between neighbours along an axis (1/16 diagonally, none
beyond).  Measured with pixel differences, which sources do not disturb, on 32
stamps wide and deep: 0.64-0.71 and 0.24-0.29.  ``sky_noise`` is the map's
median regardless, as it is for Rubin, and the loader's measured
``pooled_noise_ratio`` absorbs the difference.

**A replaced pixel gets that noise back** (``replaced_noise``).  The fill is a
mean, so without it a mended streak is a band with no noise in it, and a prior
trained on the stamps is shown sky that does not exist.  The draw has the
scatter and the correlation above, scaled by the RMS map beside the pixel --
not at it, where the map says 1e16 in a hole and is 1.6 times its
surroundings along a ghost.  On the measured streak the band comes back at
0.70 of the map's median against 0.65 for the sky around it; the excess is
the fill's own scatter.
"""

from __future__ import annotations

import numpy as np

from ..rubin.quality import (centre_brightness, count_peaks, plane_fraction,
                             variance_step)

#: VIS flag name -> bit number.
VIS_FLAGS: dict[str, int] = {
    "INVALID": 0,
    "HOT": 1,
    "COLD": 2,
    "SAT": 3,
    "COSMIC": 4,
    "GHOST": 5,
    "QUADEDGE": 6,
    "BAD_COLUMN": 7,
    "BAD_CLUSTER": 8,
    "CR_REGION": 9,
    "OVRCOL": 12,
    "CHARINJ": 15,
    "SATXTALKGHOST": 17,
    "STARSIGNAL": 18,
    "ADCMAX": 21,
    "NO_DATA": 22,
    "STITCHBLOCK": 23,
    "OBJECTS": 24,
}

#: Every bit the dictionary names.
KNOWN_BITS: int = sum(1 << b for b in VIS_FLAGS.values())

#: Marks the targets; a tolerance on it rejects every stamp with a galaxy in it.
NEVER_GATE: tuple[str, ...] = ("OBJECTS",)

#: The RMS map's value where no exposure contributed is 1e16.
NO_DATA_RMS: float = 1e15


def unknown_bits(flags: np.ndarray) -> int:
    """OR of every bit set in ``flags`` that ``VIS_FLAGS`` does not name."""
    return int(np.bitwise_or.reduce(np.asarray(flags).ravel()
                                    .astype(np.int64))) & ~KNOWN_BITS


def no_data_mask(image: np.ndarray, rms: np.ndarray) -> np.ndarray:
    """Pixels no exposure contributed to."""
    with np.errstate(invalid="ignore"):
        return (~np.isfinite(rms) | (rms <= 0) | (rms >= NO_DATA_RMS)
                | ~np.isfinite(image))


def fill_from_neighbours(image: np.ndarray, mask: np.ndarray, width: float,
                         valid: np.ndarray | None = None) -> np.ndarray:
    """A copy of ``image`` with the ``mask`` pixels replaced.

    Each becomes the Gaussian-weighted mean of the valid pixels around it,
    ``width`` pixels being the Gaussian's standard deviation.  ``valid`` says
    which pixels may be used (default: every pixel outside the mask); a
    replaced pixel is never one of them, so noise is not carried inwards.  A
    pixel further from anything valid than the kernel reaches is given a
    kernel twice as wide, and so on.

    The first version took the mean of the 8 neighbours ring by ring, which
    is the same thing for a hole of a few pixels and across a band ten pixels
    wide left a ripple: each ring inherits the noise of the one before.
    """
    from scipy import ndimage

    out = np.array(image, dtype=np.float32, copy=True)
    todo = np.array(mask, dtype=bool, copy=True)
    valid = ~todo if valid is None else (np.asarray(valid, dtype=bool) & ~todo)
    if not valid.any():
        return out
    source = np.where(valid, out, 0.0).astype(np.float32)
    while todo.any():
        weight = ndimage.gaussian_filter(valid.astype(np.float32), width,
                                         mode="constant")
        ready = todo & (weight > 1e-3)
        if ready.any():
            total = ndimage.gaussian_filter(source, width, mode="constant")
            out[ready] = total[ready] / weight[ready]
            todo &= ~ready
        width *= 2.0
    return out


def saturated_cores(no_data: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """The no-data holes that are saturated cores: those with ``SAT`` in them.

    Holes are 8-connected.  The whole hole is returned, not only its flagged
    pixels, though on every hole measured it was all of them or none.
    """
    from scipy import ndimage

    if not no_data.any():
        return np.zeros(no_data.shape, dtype=bool)
    labels, n = ndimage.label(no_data, structure=np.ones((3, 3)))
    sat = (np.asarray(flags) >> VIS_FLAGS["SAT"] & 1).astype(bool)
    is_core = np.zeros(n + 1, dtype=bool)
    is_core[np.unique(labels[no_data & sat])] = True
    is_core[0] = False
    return is_core[labels]


def fill_small_holes(image: np.ndarray, no_data: np.ndarray, max_pixels: int,
                     keep: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Fill no-data holes of at most ``max_pixels`` connected pixels.

    Returns ``(filled image, mask of the pixels that were filled)``.  Holes
    are 8-connected: two pixels touching at a corner are one hole.  Larger
    holes, and any hole with a pixel in ``keep``, are returned as they came --
    zeros -- for the gate to count.  See ``fill_from_neighbours`` for what a
    filled pixel is.
    """
    from scipy import ndimage

    filled = np.zeros(no_data.shape, dtype=bool)
    if max_pixels <= 0 or not no_data.any():
        return image, filled
    labels, n = ndimage.label(no_data, structure=np.ones((3, 3)))
    small = np.bincount(labels.ravel(), minlength=n + 1) <= max_pixels
    small[0] = False
    if keep is not None:
        small[np.unique(labels[no_data & keep])] = False
    todo = small[labels]
    if not todo.any():
        return image, filled
    return fill_from_neighbours(image, todo, HOLE_FILL_WIDTH, valid=~no_data), todo


#: Width in pixels of the Gaussian a filled pixel is averaged over: for a
#: hole, its nearest neighbours; for a streak ten pixels across, enough of
#: both banks that the middle is not the noise of the few pixels nearest it.
HOLE_FILL_WIDTH: float = 1.0
STREAK_FILL_WIDTH: float = 2.0

#: Bilinear resampling at a random sub-pixel offset, as one kernel per axis:
#: taps ``p`` and ``1 - p`` with ``p (1 - p) = 1/6``, so that white noise
#: filtered with it has 2/3 of the variance per axis and a neighbour
#: correlation of 1/4, which is what the average over offsets gives.
RESAMPLING_KERNEL: tuple[float, float] = (0.5 + 0.5 / 3 ** 0.5,
                                          0.5 - 0.5 / 3 ** 0.5)


def replaced_noise(rms: np.ndarray, replaced: np.ndarray, valid: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Sky noise for the ``replaced`` pixels, one value each.

    Gaussian, with the scatter and neighbour correlation the resampled mosaic
    has (the module docstring has both).  Its level at a pixel is the RMS
    map's over the ``valid`` pixels around it.  Sky noise only: a hole that
    fell on a source is given no shot noise, and is still less smooth than
    the mean it would otherwise be.  With no valid pixel there is no level to
    draw at and the noise is zero.
    """
    from scipy import ndimage

    valid = np.asarray(valid, dtype=bool) & ~replaced
    if not valid.any():
        return np.zeros(int(replaced.sum()), dtype=np.float32)
    level = fill_from_neighbours(rms, replaced, STREAK_FILL_WIDTH, valid=valid)
    noise = rng.standard_normal(rms.shape).astype(np.float32)
    for axis in (0, 1):
        noise = ndimage.correlate1d(noise, RESAMPLING_KERNEL, axis=axis,
                                    mode="wrap")
    return (level * noise)[replaced]


#: The streak is grown from its seeds through flagged pixels whose local mean
#: is below this fraction of the seed threshold.
STREAK_GROW: float = 1.0 / 3.0


def crosstalk_streak(image: np.ndarray, flags: np.ndarray, sky_noise: float,
                     below: float) -> np.ndarray:
    """The dark part of a ``SATXTALKGHOST`` line.

    Seeds are flagged pixels whose 3x3 mean is under ``-below * sky_noise``;
    the streak is every flagged pixel connected to a seed through pixels whose
    3x3 mean is under a third of that, and one pixel around them, still inside
    the flag.  Two thresholds because the streak fades along its length and
    the faint end is only distinguishable from sky by being attached to the
    rest.  At ``below = 1.5`` a seed is four standard deviations of the 3x3
    mean, so sky under a harmless flagged line does not start one.
    """
    from scipy import ndimage

    flagged = (np.asarray(flags) >> VIS_FLAGS["SATXTALKGHOST"] & 1).astype(bool)
    none = np.zeros(flagged.shape, dtype=bool)
    if not flagged.any() or not np.isfinite(sky_noise) or not sky_noise > 0:
        return none
    local = ndimage.uniform_filter(np.asarray(image, dtype=np.float32), 3,
                                   mode="nearest")
    seeds = flagged & (local < -below * sky_noise)
    if not seeds.any():
        return none
    eight = np.ones((3, 3))
    labels, n = ndimage.label(
        flagged & (local < -below * STREAK_GROW * sky_noise), structure=eight)
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(labels[seeds])] = True
    keep[0] = False
    return ndimage.binary_dilation(keep[labels], eight) & flagged


def gate(
    image: np.ndarray,
    rms: np.ndarray,
    flags: np.ndarray,
    *,
    frac_tol: dict[str, float],
    inner_frac_tol: dict[str, float],
    inner_fraction: float,
    max_saturated_core: float,
    fill_holes_up_to: int,
    max_no_data: float,
    max_inner_no_data: float,
    ghost_fill_sigma: float | None,
    max_ghost_fill: float,
    max_variance_step: float | None,
    min_centre_sigma: float | None,
    max_peaks: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """Return ``(image, rejection_reasons, diagnostics)``.

    ``image`` and ``rms`` are in nJy.  The image comes back with two kinds of
    pixel replaced by the mean of their neighbours plus a draw of sky noise
    from ``rng`` -- small cosmic-ray holes, and the dark part of a crosstalk
    ghost -- and those are the only things this does to a pixel.  Empty
    reasons means accept.  None of the tolerances
    have defaults: they come from ``EuclidPatchCuts.gate_kwargs``, the only
    place that says what a cut is.

    Diagnostics are returned whether or not the stamp passes, and cover every
    plane in ``VIS_FLAGS``, gated or not.  Two of them are named for the
    loader, whose manifest cuts read ``diag_frac_SATURATED`` and
    ``diag_frac_INTERPOLATED``: the first is the fraction of the stamp inside
    a saturated core (**not** the ``SAT`` plane, which counts cosmic rays; that
    is ``frac_SAT``) and the second the fraction of pixels replaced here, both
    kinds together.
    """
    wanted = set(frac_tol) | set(inner_frac_tol)
    missing = sorted(wanted - set(VIS_FLAGS))
    if missing:
        raise ValueError(
            f"{missing} are not VIS flag names; choose from {sorted(VIS_FLAGS)}")
    never = sorted(wanted & set(NEVER_GATE))
    if never:
        raise ValueError(f"refusing to gate on {never}: these mark real sources")
    stray = unknown_bits(flags)
    if stray:
        raise ValueError(
            f"the flag map sets bit(s) {[b for b in range(63) if stray >> b & 1]} "
            f"that VIS_FLAGS does not name. The dictionary is from ESA's VIS "
            f"flag document of 2024-04-10 and the pipeline has moved on; find "
            f"the current definitions and update euclid/quality.py before "
            f"trusting any plane.")

    reasons: list[str] = []
    diag: dict[str, float] = {}

    no_data = no_data_mask(image, rms)
    cores = saturated_cores(no_data, flags)
    diag["frac_SATURATED"] = float(cores.mean())
    if diag["frac_SATURATED"] > max_saturated_core:
        reasons.append(
            f"saturated_core:{diag['frac_SATURATED']:.5f}>{max_saturated_core}")

    # A saturated core is never filled, whatever its size: it would come back
    # as a flat-topped star.  It stays in ``no_data`` and counts there too.
    image, filled = fill_small_holes(image, no_data, fill_holes_up_to,
                                     keep=cores)
    no_data = no_data & ~filled
    diag["n_filled"] = float(filled.sum())

    valid = rms[~no_data & ~filled]
    sky_noise = float(np.median(valid)) if valid.size else float("nan")
    diag["sky_noise"] = sky_noise

    streak = np.zeros(no_data.shape, dtype=bool)
    if ghost_fill_sigma is not None:
        streak = crosstalk_streak(image, flags, sky_noise, ghost_fill_sigma)
        streak &= ~no_data & ~filled
    diag["n_ghost_filled"] = float(streak.sum())
    diag["frac_ghost_filled"] = float(streak.mean())
    if diag["frac_ghost_filled"] > max_ghost_fill:
        reasons.append(
            f"crosstalk_ghost:{diag['frac_ghost_filled']:.5f}>{max_ghost_fill}")
    elif streak.any():
        image = fill_from_neighbours(image, streak, STREAK_FILL_WIDTH,
                                     valid=~no_data)
        filled = filled | streak
    diag["frac_INTERPOLATED"] = float(filled.mean())
    if filled.any():
        # After both fills, so neither is made from the other's noise.  The
        # whole flagged line is kept out of the level, not only its dark part.
        ghost = (flags >> VIS_FLAGS["SATXTALKGHOST"] & 1).astype(bool)
        image[filled] += replaced_noise(rms, filled, ~no_data & ~ghost, rng)

    frac_no_data = float(no_data.mean())
    diag["frac_no_data"] = frac_no_data
    if frac_no_data > max_no_data:
        reasons.append(f"no_data:{frac_no_data:.5f}>{max_no_data}")

    h, w = flags.shape
    ih, iw = max(int(h * inner_fraction), 1), max(int(w * inner_fraction), 1)
    y0, x0 = (h - ih) // 2, (w - iw) // 2
    inner = (slice(y0, y0 + ih), slice(x0, x0 + iw))
    inner_no_data = float(no_data[inner].mean())
    diag["inner_frac_no_data"] = inner_no_data
    if inner_no_data > max_inner_no_data:
        reasons.append(f"inner_no_data:{inner_no_data:.5f}>{max_inner_no_data}")

    # The dither pattern leaves strips covered by fewer exposures, and the RMS
    # map is where that shows.  inf where there is no data, which is what
    # ``variance_step`` expects of a pixel to leave out.
    variance = np.where(no_data | filled, np.inf, rms.astype(np.float64) ** 2)
    step = variance_step(variance, image)
    diag["variance_step"] = step
    if (max_variance_step is not None and np.isfinite(step)
            and step > max_variance_step):
        reasons.append(f"variance_step:{step:.2f}>{max_variance_step}")

    diag["centre_sigma"] = centre_brightness(image, sky_noise)
    if (min_centre_sigma is not None and np.isfinite(diag["centre_sigma"])
            and diag["centre_sigma"] < min_centre_sigma):
        reasons.append(f"empty_centre:{diag['centre_sigma']:.2f}<{min_centre_sigma}")

    diag["n_peaks"] = float(count_peaks(image, sky_noise))
    if (max_peaks is not None and diag["n_peaks"] >= 0
            and diag["n_peaks"] > max_peaks):
        reasons.append(f"crowded:{int(diag['n_peaks'])}>{max_peaks}")

    for plane in VIS_FLAGS:
        diag[f"frac_{plane}"] = plane_fraction(flags, VIS_FLAGS, plane)
    for plane, tol in sorted(frac_tol.items()):
        if diag[f"frac_{plane}"] > tol:
            reasons.append(f"{plane}:{diag[f'frac_{plane}']:.5f}>{tol}")
    for plane, tol in sorted(inner_frac_tol.items()):
        f = plane_fraction(flags[inner], VIS_FLAGS, plane)
        diag[f"inner_frac_{plane}"] = f
        if f > tol:
            reasons.append(f"inner_{plane}:{f:.5f}>{tol}")

    return image, reasons, diag
