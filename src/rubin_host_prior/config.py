"""Configuration dataclasses.

Everything that changes the meaning of a trained model lives here so it can be
serialised next to the weights.  The rule: if you cannot reproduce the training
data transform from the checkpoint, the prior is unusable in a forward model.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import geometry

#: The six Rubin filters, which is what DP2 extraction and the synthetic
#: shards draw from.
RUBIN_BANDS = ("u", "g", "r", "i", "z", "y")

#: Every band a shard's ``band_idx`` may point at.  **Append only**: the index
#: is stored in every shard, so reordering this relabels data already on disk.
#: ``vis`` is Euclid's I_E, written by ``euclid.extract``.
BANDS = RUBIN_BANDS + ("vis",)


#: Ten layers at 32 channels, dilations up a doubling series to 32 and back
#: down, reach ``sum = 78``.  The ascent reaches, the descent de-grids: a layer
#: at dilation ``d`` samples a lattice of spacing ``d``, and the smaller
#: dilations after it mix the lattices back together.
#:
#: **R is no longer bounded by the stamp**, because the convolutions are
#: same-mode.  Under valid convolutions a loss pixel needed ``2R`` of real sky
#: on every side, which capped R at 34 for a 512 px stamp; R = 78 was measured
#: to leave a usable window of 16x16 on a 256 grid, i.e. nothing.  The cap is
#: gone and the cost moved: at 128 px, 52% of the mean receptive field is now
#: zero padding, and past ``2R = 128`` further reach buys only more of it.
#:
#: This is a demonstrator width.  32 channels is 191k parameters, half of the
#: 64-channel run before it and a ninth of the 128-channel one; raise it for a
#: production run, remembering that arithmetic goes as the square of the width.
#:
#: The sequence of failures behind this: a two-branch model (the long branch
#: carried 25-60% of the score, so it was not being ignored), then a single
#: 128-wide stack at R=36, both fed a majority-reflected border and both
#: producing nothing above ~16 px.  Removing the reflection, at R=30 on all-real
#: sky, finally gave faint elongated structure past 16 px -- the first positive
#: signal -- which is what this trades resolution of the border for reach.
DEFAULT_CHANNELS: tuple[int, ...] = (64,) * 11
DEFAULT_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1)

#: Said whenever `channels` and `dilations` disagree, because by far the most
#: likely reason is that only one of them was given.
_NOT_INFERRED = (
    "If you set channels and left dilations alone, state them too -- they are "
    "never inferred, because a branch's reach is r * sum(dilations) and the "
    "loss crop, the patch size and the loader's context all follow from it."
)


@dataclass(frozen=True)  # hashable: stored as a static field on the module
class EnergyConfig:
    """Fully convolutional energy, summed over one or more parallel branches.

    ``channels`` and ``dilations`` hold **one tuple per branch**.  Each branch is
    an independent stack of valid convolutions ending in a 1x1 head, and their
    energy maps are centre-cropped to a common size and added.  A sum of energies
    is an energy, so the score stays an exact gradient however many there are.

    **The default is one branch**, ``DEFAULT_*``: ten layers at 32 channels
    with a rise-and-fall dilation series, R = 78.  Several branches still work and are
    tested -- the sum of any number of energies is an energy -- but the default
    is one, because a sum lets the branches compete to explain the same residual
    and nothing in the objective decides which should win.

    ``prepare_config.py`` starts from these defaults, so whatever they say is
    what a freshly written config describes.  That is why the architecture lives
    here rather than in the script.

    **Why dilation and not pooling.**  Pooling reaches the same distance more
    cheaply, but it downsamples, and a stack with total stride ``j`` is invariant
    only to shifts that are multiples of ``j``.  The resulting score carries a
    bias locked to the pixel lattice rather than to the image, which the other
    branch cannot cancel -- it is translation-equivariant, so it can only
    produce content-locked structure -- and which accumulates coherently over the
    hundred-odd score evaluations of a sampling run.  Dilation never
    downsamples, so full pixel-level equivariance survives.

    A doubling series leaves no holes: after ``n`` layers the reach is
    ``2^n - 1``, and the next dilation ``2^n`` is within ``2R + 1`` of what is
    already covered.  Gridding comes from *repeating* a large dilation with no
    small ones beneath it, not from doubling.
    """

    in_channels: int = 1
    #: One tuple per branch.  ``((32, 64, ...),)`` would be one branch of eight.
    channels: tuple[tuple[int, ...], ...] = (DEFAULT_CHANNELS,)
    #: Per-layer dilation, same shape as ``channels``, and always stated: a
    #: branch's reach is ``r * sum(dilations)``, so leaving it to be inferred
    #: would mean the single most consequential number in the geometry -- the
    #: loss crop follows from it -- was one nobody wrote down.
    #: ``(1, 2, 4, 8, 16, 32, 8, 4, 2, 1)`` reaches R = 78 in ten layers, the
    #: descending tail mixing the coarse lattices back together.
    dilations: tuple[tuple[int, ...], ...] = (DEFAULT_DILATIONS,)
    kernel_size: int = 3
    activation: str = "silu"  # must be C^1; see nn.layers.ACTIVATIONS
    embed_dim: int = 128  # width of the log-sigma embedding MLP
    n_fourier: int = 64  # random Fourier features of log(sigma)
    #: Standard deviation of the frozen random frequencies, applied to
    #: **unnormalised** ``log sigma``.  At 1.0 the embedding travels ~37 radians
    #: -- six revolutions -- across a 6-e-fold schedule, so ``sigma_min`` and
    #: ``sigma_max`` end up nearly orthogonal in it and adjacent noise levels
    #: are unrelated: the network can express any function of sigma and has no
    #: pressure to express a smooth one.  ``NCSNppConfig.fourier_scale`` is 0.02
    #: on ``t in [0, 1]``, which travels 0.14 radians in total; the same
    #: smoothness here is ``0.02 / log(sigma_max / sigma_min)``, about 0.003.
    #: Lu & Song (arXiv:2410.11081) argue the smooth end is the right one.
    #: Untested on this data -- it is a one-field experiment, and changing it
    #: starts a fresh run because ``_resume`` compares the whole section.
    fourier_scale: float = 1.0
    fourier_seed: int = 0  # fixes the frozen basis; see nn.layers
    head_init_scale: float = 0.01  # small, not zero -- see nn.energy
    film_init_scale: float = 0.01  # small, not zero -- see nn.layers.FiLM
    #: Centre-cropped skip around every layer after the first.  Requires uniform
    #: widths within a branch, and says so rather than quietly dropping the
    #: skips it cannot make.  The first layer is the one structural exception:
    #: it changes the channel count from ``in_channels``, so there is nothing to
    #: add to its output.
    residual: bool = True
    sigma_scaling: str = "inverse_sigma"  # "inverse_sigma" | "none"
    #: Pixels discarded from every side before the loss.  **Configured, not
    #: derived.**  Under valid convolutions this was forced to ``2R``, because
    #: outside that window a pixel's score was a different linear functional of
    #: the weights and no amount of training could fix it.  Same-mode padding
    #: gives every pixel a score, so the margin became a choice -- and the right
    #: choice is 0: the model is size-locked, training and inference use the
    #: same grid and the same zero padding, so the border is a fixed part of the
    #: operator rather than an artefact. Cropping it would leave those pixels
    #: untrained and their samples undefined.  Raise it only to test whether the
    #: border is hurting the interior.
    loss_margin: int = 0

    def __post_init__(self) -> None:
        flat = [c for c in self.channels if isinstance(c, int)]
        if flat:
            raise ValueError(
                "channels is now one tuple per branch, e.g. ((32, 64, 96),) for "
                "a single branch; this one is a flat list of widths. The config "
                "predates branches -- re-run scripts/prepare_config.py."
            )
        if not self.channels:
            raise ValueError("an energy needs at least one branch")
        if len(self.channels) != len(self.dilations):
            raise ValueError(
                f"{len(self.channels)} channel tuples but "
                f"{len(self.dilations)} dilation tuples; there must be one of "
                f"each per branch. {_NOT_INFERRED}"
            )
        for i, (c, d) in enumerate(zip(self.channels, self.dilations)):
            if not c:
                raise ValueError(f"branch {i} has no layers")
            if len(c) != len(d):
                raise ValueError(
                    f"branch {i} has {len(c)} layers but {len(d)} dilations; "
                    f"every layer needs one. {_NOT_INFERRED}"
                )
            if any(x < 1 for x in d):
                raise ValueError(f"branch {i} has a dilation below 1: {tuple(d)}")
            if self.residual and len(set(c)) > 1:
                raise ValueError(
                    f"residual=True needs uniform widths within a branch so "
                    f"there is something to add the skip to, but branch {i} is "
                    f"{tuple(c)}. Use one width, or set residual=False -- the "
                    f"skips are not quietly dropped where they do not fit."
                )

    @property
    def n_branches(self) -> int:
        return len(self.channels)

    @property
    def n_layers(self) -> int:
        """Total across every branch -- for parameter counts and log lines, not
        for geometry, which depends on the dilations rather than the depth."""
        return sum(len(c) for c in self.channels)

    @property
    def receptive_radius(self) -> int:
        """``R``: the largest reach among the summed branches."""
        from . import geometry

        return geometry.receptive_radius(self.dilations, self.kernel_size)


@dataclass(frozen=True)  # hashable: stored as a static field on the module
class NCSNppConfig:
    """The NCSN++ U-Net: the second architecture, and not an energy model.

    It predicts ``sigma * score`` instead of differentiating a scalar, so it
    gives up the exactly-conservative score in exchange for an output that is
    O(1) at every noise level and a training step that is one backward pass
    rather than a gradient of a gradient.  ``nn.ncsnpp`` documents what was
    ported and what was simplified away; ``nn.score`` documents the trade.

    Defaults are the reference's except for the two that set the size, which
    are chosen for **inference cost**: this prior is evaluated inside an HMC
    inner loop, where one ``score`` call is a gradient of the network and
    therefore 2.03x its forward pass.

    ``nf = 32`` with ``ch_mult = (1, 1, 2, 4, 4)`` rather than the reference's
    ``128`` and ``(2, 2, 2, 2)`` (four levels of 256 channels, ~100M
    parameters), and rather than this file's previous ``64`` / ``(1, 2, 2, 2)``
    (10.5M parameters, 112.9 GFLOP per score on a 128 px grid).  It is
    **5.8x cheaper at 7.1M parameters**.

    The shape follows from where the work is.  On a 128 px grid the FLOPs sit
    almost entirely at the two finest levels -- 50.5% at 128 px and 35.4% at
    64 px, against 11.0% and 3.1% at 32 and 16 px, measured at the four-level
    ``(1, 2, 4, 4)`` this replaced (an analytic walk over the convolutions
    lands within 0.2% of XLA's measured total, so that attribution is the whole
    cost).  Capacity at the coarse levels is therefore nearly free and capacity
    at the fine ones is not: halving ``nf`` cuts the expensive levels, and
    raising the multiplier to 4 buys most of the parameters back where they
    cost little.

    **A fifth level is not a fifth level's worth of cost, which is the
    measurement worth carrying away.**  Per score on a 128 px grid, encoder
    (the bare pyramid, before ``context_blocks`` adds its share), off XLA's
    cost analysis:

        ch_mult           widths                     params   GFLOP
        (1, 2, 4, 4)      32, 64, 128, 128        2,795,907   10.23
        (1, 2, 4, 4, 4)   32, 64, 128, 128, 128   3,931,274    9.89
        (1, 2, 2, 4, 4)   32, 64, 64, 128, 128    3,093,258    7.88

    Appending a level *saves* 3% while adding 1.1M parameters: the bottleneck
    moves from 16 px to 8 px and takes its attention and mid blocks down with
    it, so the level pays for itself before it costs anything.  Narrowing the
    32 px level from 128 channels to 64 is the other 20%.  Together the current
    shape is 23% cheaper per step than the four-level one and 11% larger --
    both directions at once, which is why it was the default.

    **The 64 px level is 32 channels too, since.**  It was the next largest
    share after the 128 px level and for the same reason, and the U-Net
    energy is where it was measured, per score and per training step on a
    128 px grid::

        ch_mult           upsampling blocks      params   score   step
        (1, 2, 2, 4, 4)   reference's width   8,003,685   32.09   95.84
        (1, 2, 2, 4, 4)   narrowed            7,698,789   27.29   81.47
        (1, 1, 2, 4, 4)   narrowed            7,108,517   19.30   57.60

    40% off the step for 11% of the parameters, taken together; the
    upsampling blocks are ``nn.ncsnpp.NCSNpp``'s own change and the last row
    is this default.  The encoder at this shape is 3,673,674 parameters and
    8.07 / 24.02.  **Costs only.**  The top row is the one with a training
    record -- it converges in about 20,000 steps -- and neither narrowed row
    had been trained when this was written.

    What that trades away is fine-scale *capacity* -- the finest level is 32
    channels, not 64 -- which is the half of the model doing texture.  That was
    the deliberate choice: in posterior sampling the likelihood fixes the
    large-scale structure and the prior mostly supplies texture, so this keeps
    total capacity high while paying for the speedup at the fine levels.  Check
    it the way everything else here is checked: train it, run
    ``reverse_trajectory.py``, and compare the band table's 1-4 px rows against
    the wider model's.

    Things that look cuttable and are not, all measured: dropping the coarsest
    level is **1.00x** (the bottleneck moves up and the work there grows to
    match), attention is 1.00x, and either progressive pyramid is 1.04x.

    ``nf`` is constrained: GroupNorm uses ``max(min(C // 4, 32), 1)`` groups and
    they must divide every channel count in the network, including the skip
    concatenations on the way up.  48 fails on a 144-channel concatenation
    against 32 groups; 8, 16, 32, 64, 96, 128 and 160 all build.
    """

    in_channels: int = 1
    #: Base width.  Every level is ``nf * ch_mult[level]`` channels and the
    #: noise-level embedding is ``4 * nf``.  See the class docstring for which
    #: values build at all.
    nf: int = 32
    #: One entry per resolution; the grid halves between them, so the training
    #: size must be divisible by ``2 ** (len(ch_mult) - 1)`` -- 16 at five
    #: levels, which is the constraint ``_ncsnpp_size_warnings`` enforces.
    #: Rising, because 86% of the arithmetic is at the two finest levels and
    #: almost none of it at the coarse ones.
    ch_mult: tuple[int, ...] = (1, 1, 2, 4, 4)
    num_blocks: int = 2  # residual blocks per resolution on the way down
    activation: str = "silu"
    #: ``1e-2``, so every block's last convolution and every pyramid output
    #: start near zero and the network starts near its skip path.
    init_scale: float = 1e-2
    #: **Small on purpose.**  The embedding is of ``t in [0, 1]``, so
    #: ``2*pi*w*t`` stays well under a radian and the features are nearly linear
    #: in ``t``: neighbouring noise levels get neighbouring embeddings and the
    #: score is smooth in sigma.  Lu & Song (arXiv:2410.11081) is the reference
    #: for why that matters.  The energy model's ``fourier_scale`` is 1.0 on
    #: *unnormalised* ``log sigma``, which is ~8 to 24 oscillations across the
    #: schedule -- a very different conditioning, and one worth comparing.
    fourier_scale: float = 0.02
    fourier_seed: int = 0  # fixes the frozen basis; see nn.layers
    fir: bool = True  # anti-aliased resampling
    fir_kernel: tuple[int, ...] = (1, 3, 3, 1)
    skip_rescale: bool = True  # (x + h) / sqrt(2)
    #: ``"output_skip"`` builds the output as a pyramid: the coarsest level
    #: emits a map, each finer level upsamples it and adds a correction.  This
    #: is the direct path from coarse features to the output.  ``"none"`` uses a
    #: single head at full resolution, i.e. an ordinary U-Net.
    #: ``"ncsnpp_encoder"`` reads it the same way: a tap on every level, or
    #: the energy summed once from the full-resolution map.
    progressive: str = "output_skip"
    #: ``"input_skip"`` feeds an FIR-downsampled copy of the scene in at every
    #: resolution.  ``"none"`` feeds it only at full resolution.
    progressive_input: str = "input_skip"
    combine_method: str = "cat"  # how the input pyramid joins the trunk
    attention: bool = True  # one self-attention block, at the coarsest level
    #: How the output map becomes a scalar energy.  **Read only when
    #: ``Config.architecture`` is ``"ncsnpp_energy"``**; the plain ``"ncsnpp"``
    #: uses the map as the score and ignores this.  ``"sum"`` is
    #: ``sum(h)/sigma``, the direct reading, the more expressive one, and --
    #: measured -- the faster of the two **from a random init**.  ``"dae"`` is
    #: ``(sigma_d^2+sigma^2)/(2 sigma^2) * ||h||^2``, Salimans & Ho's
    #: denoising-autoencoder energy, for which a trained ``"ncsnpp"`` checkpoint
    #: is already the exact solution on Gaussian data; it is the **warm-start**
    #: form and starts slowly without one.  ``nn.ncsnpp.NCSNppEnergy`` has the
    #: derivation, the loss curves, and what each gives up.
    energy_form: str = "sum"
    #: Bands in each pyramid level's ``k(sigma)`` offset, for
    #: ``"ncsnpp_encoder"`` only.  Two is measured to land within 0.03% of the
    #: exact Gaussian curve over a dynamic range of 95,000; one is 0.5%.  They
    #: are not trained by the loss -- see ``nn.ncsnpp.SigmaOffset``.
    n_offset_bands: int = 2
    #: Residual blocks per level on the way back *up*, for
    #: ``"ncsnpp_encoder"`` only.  The context stream itself is not optional
    #: -- a 1x1, an upsample and an add carry everything coarser into every
    #: tap -- and this is how much is computed on the result before the tap
    #: reads it.  ``0`` is the add alone: context reaches the energy through
    #: the tap's one nonlinearity.  ``1`` is a thin decoder.  See
    #: ``nn.ncsnpp.NCSNppEncoderEnergy`` for what each costs.
    context_blocks: int = 1

    def __post_init__(self) -> None:
        if self.progressive not in ("output_skip", "none"):
            raise ValueError(
                f"progressive must be 'output_skip' or 'none', got "
                f"{self.progressive!r}. The reference's 'residual' variant is "
                f"not ported -- see nn.ncsnpp."
            )
        if self.progressive_input not in ("input_skip", "none"):
            raise ValueError(
                f"progressive_input must be 'input_skip' or 'none', got "
                f"{self.progressive_input!r}. The reference's 'residual' "
                f"variant is not ported -- see nn.ncsnpp."
            )
        if self.combine_method not in ("cat", "sum"):
            raise ValueError(
                f"combine_method must be 'cat' or 'sum', got " f"{self.combine_method!r}"
            )
        if self.n_offset_bands < 1:
            raise ValueError(f"n_offset_bands must be >= 1, got {self.n_offset_bands}")
        if self.energy_form not in ("sum", "dae"):
            raise ValueError(f"energy_form must be 'sum' or 'dae', got " f"{self.energy_form!r}")
        if not self.ch_mult:
            raise ValueError("ch_mult needs at least one resolution")
        if self.nf % 2:
            raise ValueError(
                f"nf must be even: the noise-level embedding uses nf // 2 "
                f"frequencies for nf sine and cosine features, got {self.nf}"
            )
        if self.num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")
        if self.context_blocks < 0:
            raise ValueError(
                f"need context_blocks >= 0, got {self.context_blocks}; 0 "
                f"feeds context into the taps with nothing computed on it"
            )

    def check(self) -> None:
        """Re-run validation on an instance built by other means."""
        self.__post_init__()

    @property
    def n_levels(self) -> int:
        return len(self.ch_mult)

    @property
    def size_divisor(self) -> int:
        """The training grid must be a multiple of this."""
        return 2 ** (self.n_levels - 1)

    @property
    def loss_margin(self) -> int:
        """Zero: every pixel is scored, so there is no border to crop."""
        return 0


@dataclass
class SDEConfig:
    """Variance-exploding SDE, geometric sigma schedule, no preconditioning.

    **All three are measured, not chosen**, which is why all three are None
    rather than carrying plausible-looking numbers.  They follow from the data's
    noise level and dynamic range, and ``prepare_config.py`` fills them in from
    the shards -- exactly as it does ``TransformConfig.softening``.

    None also makes "not yet measured" distinguishable from "measured and it
    came out at 10.0", which is what lets the script measure only what is
    missing and leave a value you set yourself alone.  While these carried
    defaults there was no such distinction: a number written here was silently
    overwritten on the next run, so the defaults could never take effect and the
    file claimed a say it did not have.
    """

    #: Below the sky scatter in x, where the score is dominated by noise the
    #: data already contains.
    sigma_min: float | None = None
    #: The largest distance between two training images, measured by
    #: ``PatchDataset.pair_distances`` -- Song & Ermon (2020) Technique 1, and
    #: what ``prepare_config.py`` writes here.  Not "a few times the per-pixel
    #: spread": that comparison is short by ``sqrt(D_eff)``, and the symptom of
    #: setting it that way is a model that renders texture and small sources
    #: faithfully while **omitting structure above some size** -- see
    #: ``data.dataset.suggest_sigma_range`` and the floor column in
    #: ``plots.schedule_headroom``.
    sigma_max: float | None = None
    #: Mean of ``x`` over the training set.  VE does not move the mean, so the
    #: ``t = 1`` marginal is centred here and ``prior_sample`` has to start from
    #: the same place.  This was implicitly zero while the transform put every
    #: band's sky at ``log(log 2) = -0.37``; under absolute log flux the sky sits
    #: near +3, and a prior sample centred on zero starts half a ``sigma_max``
    #: away from the distribution it is meant to be drawn from.
    data_mean: float | None = None
    #: Per-pixel standard deviation of ``x`` over the training set --
    #: ``sigma_data`` in EDM's sense.  Measured like the rest, and used only by
    #: the ``"dae"`` energy, whose prefactor is ``(data_std^2 + sigma^2)/sigma^2``
    #: (see ``nn.ncsnpp.NCSNppEnergy``).  Nothing else reads it, so a config
    #: that predates it loads fine and only the ``"dae"`` path complains.
    data_std: float | None = None


@dataclass
class TransformConfig:
    """Flux -> log-space transform.

        x = log(s_band * softplus(f / s_band))        f = exp(x)

    ``x`` is log flux in nJy, absolutely: ``softplus(u) -> u``, so the forward
    map converges to plain ``log(f)`` and the model map is ``exp(x)`` with no
    band in it.  A forward model composing this prior with a likelihood in nJy
    has no per-band offset to undo.

    The model map is a plain exponential, so the prior's reachable domain in
    flux space is strictly positive -- a source cannot emit negative flux.  The
    data transform is therefore deliberately not its exact inverse: measured
    flux goes negative wherever noise takes it below the subtracted sky, and
    those pixels are smoothly carried towards zero instead.

    **Two parameters in the map, and one scene-level step before it.**

        f'  = lam * f + (1 - lam) * smooth(f)        lam = sigmoid of smooth(f)
        x   = log(c + s * softplus((f' - c) / s))    f = exp(x)

    ``c = floor_sigma * that cutout's pooled sky noise`` is the **sky floor**:
    where the map bends over and what it bends over to.  Below it ``x ->
    log(c)``, above it ``x -> log(f)``, and the two meet, so there is no step
    between sky and object.  ``s = softening_sigma * pooled sky noise`` is how
    sharp the bend is.  At ``c = 0`` this is the one-parameter softening.

    The first line is what makes a low knee enough.  ``lam`` is zero in empty
    sky and one on anything detected, so the flux reaching the map has had its
    sky averaged down to a few tenths of a sigma, and a floor at one sigma is
    then three or four sigma of what is left (``sky_smooth_pixels``,
    ``sky_blend_sigma``, ``sky_blend_width``; ``data.smooth`` has the
    measurements).

    **The sky is flat, and it is not faint.**  It sits at about ``c`` -- a
    measurable flux, in every sky pixel of every sample -- and it differs
    from stamp to stamp as the noise does.  Sending it somewhere fainter was
    tried twice, as a 0.1 nJy pedestal under a pointwise knee and again mixed
    in by ``lam``, and both put a step of ``log(c / p)`` around every object;
    ``data.transform`` has the account.  Measured on synthetic scenes at the
    default blend (model flux read at 0, 1, 2, 3 and 5 sky sigma, in sigma;
    std of ``x`` over empty sky; std of ``x``; largest distance between two
    scenes):

        floor_sigma  softening_sigma    0     1     2     3     5    sky    std   pair
        0.5          1/3              0.57  1.07  2.00  3.00  5.00  0.112  0.63   180
        0.5          1                0.97  1.47  2.20  3.08  5.01  0.112  0.52   147
        1            1/3              1.02  1.23  2.02  3.00  5.00  0.024  0.49   146
        1            1                1.31  1.69  2.31  3.13  5.02  0.061  0.45   131
        1.5          1/3              1.50  1.57  2.07  3.00  5.00  0.005  0.42   128
        2            1                2.13  2.31  2.69  3.31  5.05  0.017  0.36   110
        no floor     1                0.69  1.31  2.13  3.05  5.01  0.208  0.61   170

    So ``floor_sigma`` sets where the sky sits and how flat it is, and
    ``softening_sigma`` sets how far above the knee a pixel has to be before
    it reads its true flux.

    **One scale, for every band.**  It used to be a dict per band, which bought
    the transform nothing once ``forward`` became ``log(f_s)`` -- see
    ``data.transform``.  With one scale the sky lands at ``log(s * log 2)``
    everywhere, and the bands differ only in how wide the sky is about it.
    """

    #: nJy.  Measured by ``prepare_config.py``; None until then.
    softening: float | None = None
    #: ``s`` in units of the pooled sky noise: how sharp the bend at the floor
    #: is.  A wide one flattens the sky a little more and reads faint flux
    #: high for longer -- at ``floor_sigma = 1``, three sigma reads 4% high at
    #: 1 and true at 1/3; the class docstring has the series.  With no floor
    #: it is the only thing there is, the sky scatters ``0.721 /
    #: softening_sigma`` in x, and ``exp(x)`` is within 1% above 3.4 ``s``.
    #:
    #: **Read once, by ``prepare_config.py``, to measure ``softening``.**
    #: Nothing else looks at it, so editing it in a config whose ``softening``
    #: is already set changes nothing the loader does -- which is how a
    #: softer knee was once tried and appeared to make no difference.  Clear
    #: ``softening`` as well and re-run the script; it refuses a pair that
    #: disagree rather than keeping the stale one.
    softening_sigma: float = 1.0
    #: The sky floor in units of each cutout's own pooled sky noise.  One
    #: number for the whole set; the floor itself still varies per stamp,
    #: because the noise it multiplies does.  Zero disables it and leaves the
    #: one-parameter softening.
    #:
    #: It is where the sky sits -- zero flux reads a little over this many
    #: sigma -- and the prior cannot represent a pixel fainter than it.  That
    #: is the price of a sky with no step around the objects in it.
    floor_sigma: float = 1.0
    #: Pooled sky noise over ``sky_noise / pool_factor``.  **Measured**, because
    #: it is not 1: coaddition warps exposures onto the skymap grid, so
    #: neighbouring pixels share flux and averaging ``P**2`` of them reduces the
    #: noise by less than ``P``.  The per-stamp ``sky_noise`` in the shards is a
    #: native-resolution number, so this is what turns it into the pooled one
    #: ``sky_blend_sigma`` is in units of -- keeping each cutout's own
    #: variation, fixing the shared scale from a measurement.
    pooled_noise_ratio: float | None = None
    #: Inpaint no-data pixels instead of rejecting the stamp; see
    #: ``data.repair``.
    #:
    #: **Off, because on DP2 it finds nothing.**  It detects a hole as exactly
    #: ``0.0`` or non-finite, and measured over 512 random stamps -- of which
    #: ~17 carry no-data by the manifest -- that rule matched a single pixel.
    #: DP2 writes no sentinel: the values there are ordinary negatives between
    #: -5 and -18 sigma, overlapping the real sky's own tail, so no threshold
    #: on the pixels can separate them.  ``patch.max_no_data`` rejects those
    #: stamps from the metadata instead, which is exact.
    #:
    #: Kept rather than deleted: the machinery is right if a future release
    #: does write a sentinel, and ``data.repair``'s diagnostics are what
    #: established that this one does not.  Leaving it *on* cost 13-24% of the
    #: pooling time to find nothing, and read as reassurance that holes were
    #: being handled.
    fill_no_data: bool = False

    #: Width, in pixels of the training grid, of the Gaussian the sky is
    #: blended into before the map is applied.  **Pixels, not sky sigma** --
    #: the only field here that is.  Zero disables the blend.
    #:
    #: Wider is quieter and leaks bright cores further into their
    #: surroundings; correlated noise wants more than white noise does, and
    #: coadd noise is correlated.  It also dilutes compact sources further
    #: before the weight sees them.  ``data.smooth`` has the measurements and
    #: the alternatives that were tried or set aside -- Rubin's ``DETECTED``
    #: footprints among them.
    sky_smooth_pixels: float = 1.5
    #: Where the weight is one half: the smoothed flux, in units of the
    #: cutout's own pooled sky noise, at which a pixel is an even mix of
    #: itself and its neighbourhood.  Lower keeps fainter compact sources and
    #: lets more of the sky's noise through as itself.
    sky_blend_sigma: float = 1.5
    #: The sigmoid's scale, in the same units.  The weight is within 1% of
    #: its ends five of these either side of ``sky_blend_sigma`` -- at zero
    #: and at three sigma for the defaults -- so the pair decides where "sky"
    #: stops and "the original image" starts.  Narrower is a harder edge.
    sky_blend_width: float = 0.3

    #: Blobs of at most this many connected pixels above ``despeckle_sigma``
    #: are pushed back down to the sky level.  Zero disables it.
    #:
    #: **Off, because the blend does its job.**  It was written for a floor
    #: that judged each pixel on its own, which let the sky's positive tail
    #: through as isolated bright pixels; the weight now comes off the
    #: smoothed image, which a lone pixel does not move.  It still does what
    #: it says if switched on -- it writes each stamp's own sky level -- and
    #: it removes marginal point sources along with the noise, because at
    #: four pixels the two are the same object.  See ``data.despeckle``.
    despeckle_max_pixels: int = 0
    #: How bright a pixel has to be before the size question is asked, in
    #: units of the cutout's own pooled sky noise.
    despeckle_sigma: float = 2.0

    def __post_init__(self) -> None:
        if self.sky_smooth_pixels < 0:
            raise ValueError(
                f"need sky_smooth_pixels >= 0, got {self.sky_smooth_pixels}; "
                f"it is a Gaussian width in pixels and 0 switches it off"
            )
        if not self.sky_blend_width > 0:
            raise ValueError(
                f"need sky_blend_width > 0, got {self.sky_blend_width}; it is "
                f"the sigmoid's scale in sky sigma. Set sky_smooth_pixels to 0 "
                f"to switch the blend off"
            )
        if self.floor_sigma < 0:
            raise ValueError(f"need floor_sigma >= 0, got {self.floor_sigma}")
        if self.despeckle_max_pixels < 0:
            raise ValueError(
                f"need despeckle_max_pixels >= 0, got "
                f"{self.despeckle_max_pixels}; 0 switches it off"
            )

    @property
    def smooths_sky(self) -> bool:
        return self.sky_smooth_pixels > 0

    @property
    def floors_enabled(self) -> bool:
        return self.floor_sigma > 0

    @property
    def predicted_sky_scatter(self) -> float:
        """The raw, unfloored sky's spread in x, ``0.721 / softening_sigma``.

        An upper bound on ``PatchDataset.stats()["sky_scatter"]``, and equal
        to it only with ``sky_smooth_pixels = 0`` and ``floor_sigma = 0`` --
        see ``data.transform.expected_sky_scatter``.
        """
        from .data.transform import expected_sky_scatter

        return expected_sky_scatter(self.softening_sigma)


@dataclass
class PatchConfig:
    """Native cutout geometry and the pooling that produces a training image.

    Three numbers, not four: ``nominal_crop`` is ``out_size * pool_factor`` and
    is a property rather than a field.  It used to be stored and checked against
    that product, which made it a second statement of something the other two
    already fix, and one that had to be edited in step with them by hand.

    ``native_size`` is deliberately larger than the crop.  The slack is what the
    loader translates within -- integer native-pixel shifts are exact, no
    interpolation, so they give sub-pooled-pixel positional augmentation for
    free.  At the defaults it is 512 - 256 = 256 native px, +/-25.6 arcsec, and
    it now matters more than it used to: same-mode padding lets the network read
    its distance from the border, every stamp is centred on its host, and
    without translation the two together let a model score well by learning
    "bright blob in the middle" instead of anything about galaxies.  Moving the
    host around the frame is the defence.

    The context border is gone.  It existed because valid convolutions needed
    ``2R`` of real sky on every side of the loss region; same-mode convolutions
    give every pixel a score, so the loader feeds exactly ``out_size``.
    """

    #: Reject a stamp whose ``frac_no_data`` exceeds this.  **A loader cut, not
    #: an extraction one**: the shards already carry the fraction per stamp, so
    #: a set collected under a looser gate can be tightened without
    #: re-extracting.  ``SelectionConfig.max_no_data`` is the matching gate for
    #: future runs; this is the one that applies to shards you already have.
    #:
    #: Zero because there is nothing to detect these pixels by.  DP2 writes no
    #: sentinel at a no-data pixel -- measured over 1093 flagged stamps, not one
    #: is exactly zero or non-finite, and the values are ordinary negatives
    #: between -5 and -18 sigma, overlapping the real sky's own tail.  Nothing
    #: in the image distinguishes them, so the metadata is the only honest
    #: handle and the cut is all-or-nothing.  It costs 3.3% of the set.
    max_no_data: float = 0.0

    #: Reject a stamp whose whole-frame ``SATURATED`` / ``INTERPOLATED``
    #: fraction exceeds this.  ``None`` disables both.
    #:
    #: **Loader cuts like ``max_no_data``, but read from
    #: ``manifest.parquet``**, joined on ``(host_id, band)`` -- the shards
    #: carry only ``frac_no_data``, ``frac_inexact_psf`` and ``frac_rejected``.
    #: So these are tunable against stamps you already have, and the manifest
    #: has to sit beside the shards for them to work at all.
    #: ``SelectionConfig.max_plane_fraction`` is the matching gate for future
    #: extractions.
    #:
    #: **Sizes, because the numbers are not intuitive.**  On a 512 px stamp a
    #: saturated star core 5 px across is 20 px, or 0.008% of the frame; 20 px
    #: across is 314 px, or 0.12%.  The extraction gate is 0.5% for SATURATED
    #: and 2% for INTERPOLATED -- a disc 41 px across and one 82 px across --
    #: so a star of the size that actually shows interpolation stripes is one
    #: to two orders of magnitude below either.  A cut aimed at those is
    #: therefore close to zero tolerance, and ``SATURATED`` is the more
    #: targeted plane of the two: it marks the star, where ``INTERPOLATED``
    #: also covers benign repairs elsewhere in the frame.
    #:
    #: ``max_frac_saturated`` is set at the 5 px disc itself --
    #: ``pi * 2.5**2 / 512**2 = 7.5e-5``, rounded up so that disc passes and
    #: anything larger does not.  It is a yield trade and the yield is the
    #: thing to watch: the startup line reports how many stamps the cut held
    #: back before the first step runs.
    #:
    #: ``max_frac_interpolated`` was the same number and is now 1%, which
    #: leaves the star to the saturation cut.  In a Euclid set the column is
    #: the fraction of pixels the extraction replaced (cosmic-ray holes and
    #: crosstalk streaks, ``euclid.quality``): a mended streak is 0.7% of a
    #: stamp and a cluster of filled holes 0.02%, so 8e-5 dropped exactly the
    #: stamps the mending was for.  The Euclid extraction rejects a streak
    #: over 1% itself (``max_ghost_fill``).
    max_frac_saturated: float | None = 8e-5
    max_frac_interpolated: float | None = 0.01
    #: The largest ``sky_noise`` a cutout may have and still be shown, in nJy
    #: per native pixel; None is no cut.  None here because the number is a
    #: survey's and this file is every survey's: 2.5 nJy keeps most of a
    #: Euclid deep set and no Rubin stamp at all.
    #:
    #: It exists because a set is not one depth, and the sky sits at ``c =
    #: floor_sigma * sky_noise`` per cutout -- so a shallow cutout's sky is
    #: higher in ``x`` by about the log of the noise ratio, everywhere in the
    #: frame.  Euclid's "deep" tiles are three fields: EDF-N and EDF-S at
    #: 0.7 nJy in their cores, EDF-F (Fornax) at 1.7 throughout, and the edges
    #: of all three ramping up to 5 where a handful of exposures reach
    #: (RMS map at nine points in each of 90 tiles).  At 2.5 the cut takes the
    #: edges and leaves Fornax, whose sky sits 0.6-0.9 above the others'.
    max_sky_noise: float | None = None
    #: The least fraction of a training crop's pixels that must be above
    #: ``BRIGHT_SIGMA`` (3) of that cutout's pooled sky noise, for a crop that
    #: does not contain the stamp centre; None is no test.  A crop that
    #: contains the centre always passes, because that is where the host is.
    #:
    #: A stamp is cut large so that a large galaxy keeps its outskirts, and
    #: most hosts are much smaller than it: of the positions a 128 px crop can
    #: take in a 512 px stamp, one in nine holds the host, and the rest are
    #: whatever is around it.  This is what stops the prior being taught that
    #: a scene is mostly sky.  ``pooling.pool_to_training_grid`` has how the
    #: draw is made; it is a property of the *crop*, so no stamp is lost to
    #: it and ``n_rejected`` does not count it.
    #:
    #: None here for the reason ``max_sky_noise`` is: the fraction that
    #: separates "something there" from "nothing there" depends on the depth,
    #: the pixel scale and the crop.
    min_bright_fraction: float | None = None
    native_size: int = 512  # pixels cut from the coadd
    out_size: int = 128  # the training grid, in pooled pixels
    pool_factor: int = 2
    #: Extra training sizes.  Each batch is drawn at one size (a batch must be
    #: shape-homogeneous), cycling over ``training_sizes``.  Larger patches
    #: spend proportionally less of themselves on the cropped border, so mixing
    #: sizes both augments the data and recovers loss signal.  Every size shares
    #: the same weights and estimates the same size-independent bulk potential,
    #: so this costs nothing in accuracy -- which is only true because the loss
    #: is cropped; a full-field loss makes different sizes fight each other.
    out_sizes: tuple[int, ...] = ()
    #: How far the crop may sit from the stamp centre, in **native** pixels of
    #: displacement, as ``(min_shift_native, max_shift_native)``.
    #:
    #: Every stamp is cut centred on its host, so this is the knob that says
    #: where the host lands in the training image.  ``max_shift_native = None``
    #: means all the room the stamp has, which is the historical behaviour and
    #: the right answer for a prior over host scenes: the host wanders, and the
    #: network cannot score well by learning "bright blob in the middle".
    #:
    #: ``min_shift_native`` is the other end, and it is why these are settable
    #: at all.  A transient does not go off in the nucleus and it does not go
    #: off in empty sky; it goes off some way out on its host.  Setting a
    #: minimum builds a training set framed that way -- the host displaced by
    #: between the two bounds -- which is a different prior from the one over
    #: host scenes and wants its own run.  Set the minimum to zero and this
    #: file describes exactly the dataset it always did.
    #:
    #: The minimum is a radius and the maximum is per axis; see
    #: ``pooling.pool_to_training_grid`` for why each takes the shape it does.
    min_shift_native: int = 0
    max_shift_native: int | None = None

    def __post_init__(self) -> None:
        # Size first: the shift bounds are derived from nominal_crop, so a
        # patch that does not fit its stamp would report a nonsense budget and
        # complain about the wrong field.
        if self.native_size < self.nominal_crop:
            raise ValueError(
                f"native_size ({self.native_size}) must be >= nominal_crop "
                f"({self.out_size} * {self.pool_factor} = {self.nominal_crop})"
            )
        if (self.min_bright_fraction is not None
                and not 0 < self.min_bright_fraction <= 1):
            raise ValueError(
                f"min_bright_fraction must be in (0, 1], or None for no test; "
                f"got {self.min_bright_fraction}")
        if self.max_sky_noise is not None and not self.max_sky_noise > 0:
            raise ValueError(
                f"max_sky_noise must be > 0 nJy, or None for no cut; got "
                f"{self.max_sky_noise}")
        lo, hi = self.shift_bounds_native
        if self.min_shift_native < 0:
            raise ValueError(f"min_shift_native must be >= 0, got {self.min_shift_native}")
        if lo > hi:
            raise ValueError(
                f"min_shift_native ({self.min_shift_native}) exceeds the "
                f"{hi} native px of shift available: native_size "
                f"({self.native_size}) - nominal_crop ({self.nominal_crop}) "
                f"gives +/-{(self.native_size - self.nominal_crop) // 2}"
                + (
                    f", capped to {self.max_shift_native} by max_shift_native"
                    if self.max_shift_native is not None
                    and self.max_shift_native < (self.native_size - self.nominal_crop) // 2
                    else ""
                )
                + ". Cut larger native stamps, or a smaller training crop."
            )
        for s in self.out_sizes:
            if s * self.pool_factor > self.native_size:
                raise ValueError(
                    f"out_size {s} needs {s * self.pool_factor} native pixels "
                    f"but native_size is {self.native_size}"
                )

    @property
    def nominal_crop(self) -> int:
        """Native pixels feeding one training image: ``out_size * pool_factor``."""
        return self.out_size * self.pool_factor

    @property
    def shift_bounds_native(self) -> tuple[int, int]:
        """``(min, max)`` displacement of the crop from the stamp centre, native px.

        Fixed at the *reference* size.  With no context border there is nothing
        outside the crop to keep on the stamp, so this depends on the patch
        alone and not on the energy's reach.  Smaller training crops leave more
        room, but letting them wander that far would change the data
        distribution with size -- small patches would mostly land on blank sky
        away from the host -- so every size looks at the reference size's
        neighbourhood.

        The maximum is a half-width, not a span: at the 512/256 defaults the
        stamp supplies 256 px of slack and the crop centre moves +/-128.  It
        used to be the span, with every caller dividing by two, which is one
        division too many to keep writing out.
        """
        room = max(self.native_size - self.nominal_crop, 0) // 2
        hi = room if self.max_shift_native is None else min(room, max(self.max_shift_native, 0))
        return max(self.min_shift_native, 0), hi

    @property
    def shift_note(self) -> str:
        """The shift bounds as a phrase, so every report says the same thing.

        Three of them quote it -- both ``describe`` methods and
        ``prepare_config`` -- and a framing that is off-centre on purpose is
        exactly the kind of thing a reader needs told rather than left to infer
        from a batch figure.
        """
        lo, hi = self.shift_bounds_native
        if lo <= 0:
            return f"+/-{hi} native px"
        return f"{lo}..{hi} native px off centre (radius >= {lo}, " f"per axis <= {hi})"

    @property
    def training_sizes(self) -> tuple[int, ...]:
        """Every size the loader will emit, ``out_size`` first."""
        return (self.out_size,) + tuple(
            s for s in sorted(set(self.out_sizes)) if s != self.out_size
        )


@dataclass
class AugmentConfig:
    """Augmentations that do not touch the noise properties.

    ``dihedral`` and ``translate`` are exact re-indexings.  ``scale_jitter`` is
    *not*: it resamples, which correlates neighbouring pixels slightly.  It is
    off by default for that reason -- turn it on deliberately.
    """

    dihedral: bool = True  # the 8 rotations/reflections of the square
    translate: bool = True  # integer native-pixel shifts of the crop
    scale_jitter: float = 0.0  # +/- fractional deviation from pool_factor


@dataclass
class TrainConfig:
    batch_size: int = 128
    steps: int = 1_000_000
    learning_rate: float = 1e-4
    warmup_steps: int = 2_000
    cosine_decay: bool = False
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    log_every: int = 1000
    seed: int = 0
    #: Validation cadence and size.  Here rather than as a default on
    #: ``train.py`` for the reason everything else in this file is here: a
    #: default that lives in a script is a second source of truth, and two
    #: sources of truth drift.
    eval_every: int = 5000
    eval_size: int = 32
    #: Rungs on the eval's sigma ladder.  Decoupled from ``eval_size``, which it
    #: used to be equal to for the wrong reason: the eval paired example ``i``
    #: with ``sigma[i]``, so one number served as both the number of patches and
    #: the number of noise levels, and the curve it produced was a picture of
    #: which patch got which sigma.  Every patch now sees every rung.
    eval_sigmas: int = 32

    #: Checkpoints spread evenly over the run, rather than an interval that has
    #: to be recomputed every time ``steps`` changes.  The last one lands on the
    #: final step.  0 disables them.
    n_checkpoints: int = 50
    #: Samples drawn from the EMA model at each checkpoint and written as a
    #: square grid, so the run's progress is visible as pictures rather than only
    #: as a loss curve.  0 disables sampling.  64 is an 8x8 grid.
    n_samples: int = 64
    #: Probability-flow ODE steps per sample.  This is the knob that decides
    #: what a checkpoint costs, and it is easy to get badly wrong: Heun takes
    #: two score evaluations per step, each over the whole batch on a canvas 4R
    #: larger than the sample, and a score evaluation is a backward pass because
    #: the score *is* a gradient.  So a checkpoint is ``2 * sample_steps``
    #: batched backward passes.
    #:
    #: Measured on a NERSC GPU: 64 samples at 128 steps is **7 s**, plus a ~10 s
    #: one-off compile.  Ten checkpoints therefore cost about a minute, which is
    #: nothing beside the training they punctuate, so this is not a number worth
    #: economising on.
    #:
    #: It was briefly set to 32 on the strength of a CPU measurement scaled to a
    #: GPU by a guessed factor of 200.  The real ratio for this workload is
    #: ~11000x: a GPU absorbs the batch almost for free where a CPU pays linearly
    #: for it, so scaling across both batch size and hardware at once was never
    #: going to hold.  On a CPU this is hours either way -- use ``n_samples = 0``
    #: there rather than trimming steps.
    sample_steps: int = 128

    def checkpoint_steps(self) -> list[int]:
        """The steps to checkpoint at: ``n_checkpoints`` of them, evenly spread,
        the last landing exactly on ``steps``."""
        if self.n_checkpoints <= 0 or self.steps <= 0:
            return []
        n = min(self.n_checkpoints, self.steps)
        return [round(self.steps * (i + 1) / n) for i in range(n)]


@dataclass
class Config:
    #: Which network computes the score.  ``"energy"`` differentiates a scalar
    #: built from dilated convolutions; ``"ncsnpp"`` is the U-Net, predicting
    #: ``sigma * score`` directly and **not** conservative; ``"ncsnpp_energy"``
    #: is the same U-Net read as a scalar energy, conservative again, which is
    #: what HMC needs -- it requires the potential for its accept/reject step,
    #: not just the gradient.  All sections are always present and serialised --
    #: only the selected one is built -- so switching is one field and does not
    #: invalidate the others.  ``nn.score`` has the trade.
    architecture: str = "energy"
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    ncsnpp: NCSNppConfig = field(default_factory=NCSNppConfig)
    sde: SDEConfig = field(default_factory=SDEConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    patch: PatchConfig = field(default_factory=PatchConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def input_offset(self) -> float:
        """The typical sky level in ``x``: ``log(soften(0))`` at the typical floor.

        Subtracted from the scene before the first layer so the zeros the
        convolutions pad with sit at the sky rather than well below it.

        ``c`` is the *typical* sky floor -- ``floor_sigma`` times the pooled
        sky noise -- because the actual floor varies from cutout to cutout with
        each one's own noise and the padding needs one number.  The pooled
        noise is recovered as ``softening / softening_sigma`` rather than
        stored again; at ``floor_sigma = 0`` this is ``log(s * log 2)``.  Zero
        when the softening has not been measured, which is honest: there is no
        sky level until there is a transform.

        ``standalone/host_prior/_prior.py`` restates this, in the same
        arithmetic, because it is a static field on the module and the two
        loaders have to agree on it to the bit.
        """
        import math

        t = self.transform
        s = t.softening
        if not s:
            return 0.0
        c = 0.0
        if t.floors_enabled and t.softening_sigma > 0:
            c = t.floor_sigma * (s / t.softening_sigma)
        u = -c / s
        sp = math.log1p(math.exp(-abs(u))) + max(u, 0.0)   # softplus(u)
        return math.log(c + s * sp)

    ARCHITECTURES = ("energy", "ncsnpp", "ncsnpp_energy", "ncsnpp_encoder")

    @property
    def model_config(self) -> "EnergyConfig | NCSNppConfig":
        """The section ``architecture`` selects.

        What a resume has to compare, and what a log line should report: the
        *other* section is carried along unchanged and says nothing about the
        model that was trained.
        """
        if self.architecture not in self.ARCHITECTURES:
            raise ValueError(
                f"unknown architecture {self.architecture!r}; "
                f"choose from {list(self.ARCHITECTURES)}"
            )
        return self.energy if self.architecture == "energy" else self.ncsnpp

    def build_model(self, key):
        """The sanctioned way to construct the score network from a config.

        Both architectures need things that belong to no single sub-config:
        ``input_offset`` is the transform's sky level, and NCSN++ additionally
        needs the sigma range, because it conditions on ``t in [0, 1]`` rather
        than on sigma itself.  Building a model by hand with
        ``ConvEnergyNet(config.energy, key=...)`` silently gets an offset of 0,
        and since a checkpoint's skeleton is rebuilt from the saved config, the
        reloaded model would then compute different scores from the same
        weights.  Going through here is what makes those two agree.
        """
        if self.architecture == "energy":
            from .nn.energy import ConvEnergyNet

            return ConvEnergyNet(self.energy, input_offset=self.input_offset, key=key)
        if self.architecture in ("ncsnpp", "ncsnpp_energy", "ncsnpp_encoder"):
            from .nn.ncsnpp import NCSNpp, NCSNppEncoderEnergy, NCSNppEnergy

            if self.sde.sigma_min is None or self.sde.sigma_max is None:
                raise ValueError(
                    "NCSN++ conditions on t = log(sigma / sigma_min) / "
                    "log(sigma_max / sigma_min), so it cannot be built before "
                    "the sigma range is measured. Run "
                    "scripts/prepare_config.py on the shards."
                )
            common = dict(
                sigma_min=self.sde.sigma_min,
                sigma_max=self.sde.sigma_max,
                input_offset=self.input_offset,
                key=key,
            )
            if self.architecture == "ncsnpp":
                return NCSNpp(self.ncsnpp, **common)
            if self.ncsnpp.energy_form == "dae" and self.sde.data_std is None:
                raise ValueError(
                    "the 'dae' energy's prefactor is "
                    "(data_std^2 + sigma^2) / sigma^2, so it cannot be built "
                    "before sde.data_std is measured. Re-run "
                    "scripts/prepare_config.py, or set energy_form to 'sum', "
                    "which does not use it."
                )
            if self.architecture == "ncsnpp_encoder":
                if self.ncsnpp.energy_form != "sum":
                    raise ValueError(
                        "architecture 'ncsnpp_encoder' requires "
                        "energy_form='sum'. The 'dae' form is "
                        "||x - s(x)||^2 / 2 with Tweedie's s = x + sigma * h, "
                        "so it needs h to be a full-resolution denoising "
                        "residual whose Jacobian is about -I/sigma -- that is "
                        "what makes -grad E reduce to the feed-forward output. "
                        "This architecture sums taps at several resolutions "
                        "and nothing drives any one of them to be sigma*score, "
                        "so a coarse tap's Jacobian is a downsampling operator "
                        "and the derivation does not survive. Squaring the "
                        "maps anyway would be a formula without an argument "
                        "behind it."
                    )
                return NCSNppEncoderEnergy(self.ncsnpp, data_std=self.sde.data_std or 1.0, **common)
            return NCSNppEnergy(self.ncsnpp, data_std=self.sde.data_std or 1.0, **common)
        raise ValueError(
            f"unknown architecture {self.architecture!r}; "
            f"choose from {list(self.ARCHITECTURES)}"
        )

    def usable_size_range(self) -> tuple[int, int]:
        """``(smallest, largest)`` training size this config can serve.

        Just the stamp now: the crop is ``out_size * pool_factor`` native pixels
        and it has to come out of ``native_size``.  Under valid convolutions
        this also had to hold ``4R`` of context, which capped a 512 px stamp at
        34 px of reach; same-mode padding removed that, which is the whole
        reason the reach could go to 78.
        """
        p = self.patch
        return 1, p.native_size // p.pool_factor

    def check_sizes(self) -> list[str]:
        """Warnings about the configured training sizes; empty means fine."""
        _, hi = self.usable_size_range()
        out = []
        if self.architecture in ("ncsnpp", "ncsnpp_energy", "ncsnpp_encoder"):
            out += self._ncsnpp_size_warnings()
            out += self._translate_warning()
            return out
        margin = self.energy.loss_margin
        R = self.energy.receptive_radius
        # A size that does not fit the stamp cannot get here: PatchConfig
        # rejects it at construction, and dataclasses.replace re-runs that.
        for s in self.patch.training_sizes:
            if 2 * R >= s:
                out.append(
                    f"size {s} is smaller than the score's reach 2R = {2 * R}: "
                    f"every pixel already sees every other one, so reach past "
                    f"R = {s // 2} adds no sky, only padding -- "
                    f"{100 * geometry.padding_fraction(s, self.energy.dilations, self.energy.kernel_size):.0f}% "
                    f"of the mean receptive field is zeros. Deliberate if you "
                    f"are over-providing reach; otherwise cut R or train on a "
                    f"larger grid (this stamp serves {hi})."
                )
            if margin and 2 * margin >= s:
                out.append(
                    f"size {s} has no loss region left after cropping {margin} "
                    f"px from every side. Reduce energy.loss_margin."
                )
        return out + self._translate_warning()

    def _translate_warning(self) -> list[str]:
        if self.augment.translate and self.patch.shift_bounds_native[1] == 0:
            return [
                f"translation augmentation has no room: native_size "
                f"({self.patch.native_size}) equals out_size * pool_factor. "
                f"Enlarge native_size or reduce out_size -- translation is exact "
                f"and free, and with zero-padded convolutions it is also what "
                f"stops the model learning the host's position instead of its "
                f"shape."
            ]
        return []

    def _ncsnpp_size_warnings(self) -> list[str]:
        """The U-Net halves the grid once per level; a size that does not divide
        evenly loses a row and a column at every odd resolution, and the skip
        concatenation on the way back up then fails on a shape mismatch."""
        divisor = self.ncsnpp.size_divisor
        return [
            f"size {s} is not a multiple of {divisor}, which "
            f"{self.ncsnpp.n_levels} resolutions of halving require. Use a "
            f"multiple of {divisor} or shorten ch_mult."
            for s in self.patch.training_sizes
            if s % divisor
        ]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        sections = {
            "energy": (EnergyConfig, _tuples(d.get("energy", {}), ("channels", "dilations"), 2)),
            "ncsnpp": (NCSNppConfig, _tuples(d.get("ncsnpp", {}), ("ch_mult", "fir_kernel"))),
            "sde": (SDEConfig, d.get("sde", {})),
            "transform": (TransformConfig, d.get("transform", {})),
            "patch": (PatchConfig, _tuples(d.get("patch", {}), ("out_sizes",))),
            "augment": (AugmentConfig, d.get("augment", {})),
            "train": (TrainConfig, d.get("train", {})),
        }
        built = {name: _section(name, kind, raw) for name, (kind, raw) in sections.items()}
        return cls(architecture=d.get("architecture", "energy"), **built)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _section(name: str, kind, raw: dict[str, Any]):
    """Build one config section, refusing a key it does not have.

    A config is written by ``prepare_config.py`` and then sits on disk across
    code changes, so it outlives them.  Without this a renamed field surfaces as
    ``TypeError: __init__() got an unexpected keyword argument``, which is true
    and says nothing about what to do.  The answer is the same whatever the key
    was, so that is what it says.
    """
    known = {f.name for f in dataclasses.fields(kind)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(
            f"config section {name!r} has no field(s) {unknown}; it has "
            f"{sorted(known)}. This config predates the current code; re-run "
            f"scripts/prepare_config.py to write a new one."
        )
    return kind(**raw)


def _tuples(d: dict[str, Any], keys: tuple[str, ...], depth: int = 1) -> dict[str, Any]:
    """JSON round-trips tuples as lists; put them back, ``depth`` levels deep.

    ``EnergyConfig.channels`` is a tuple of tuples -- one per branch -- and it is
    a *static* pytree field, so it has to come back hashable or two models built
    from the same file compare unequal and ``tree_map`` across them fails.
    """
    out = dict(d)
    for k in keys:
        if k in out and out[k] is not None:
            out[k] = tuple(tuple(v) for v in out[k]) if depth == 2 else tuple(out[k])
    return out
