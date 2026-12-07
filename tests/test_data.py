"""The log transform, pooling, augmentation, shards and loader."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from rubin_host_prior.config import BANDS, Config, PatchConfig, TransformConfig
from rubin_host_prior.data import (
    LogFluxTransform,
    usable_rows,
    PatchDataset,
    ShardSet,
    area_resample,
    block_mean,
    dihedral,
    estimate_softening,
    measure_transform,
    log_softplus,
    soften,
    softplus,
    pool_shards,
    pool_to_training_grid,
    random_dihedral,
    suggest_sigma_range,
)
from rubin_host_prior.data.augment import N_DIHEDRAL
from rubin_host_prior.data.synthetic import write_synthetic_shards

from conftest import TINY_ENERGY


# -- transform -------------------------------------------------------------
#
#   forward:  x = log(s * softplus(f / s))        -> log(f) for f >> s
#   model:    f = exp(x)                          strictly positive, no band
#
# The two are deliberately not inverses. A source cannot emit negative flux, so
# the prior's reachable domain in flux space must be positive; measured flux is
# negative wherever noise dips below the subtracted sky, and those pixels are
# carried smoothly towards zero instead of being represented faithfully.


def _transform(softening=4.0, **kw):
    return LogFluxTransform.from_config(
        TransformConfig(softening=softening, **kw)
    )


def test_every_map_is_built_from_the_one_softening_definition():
    """``soften(f) = s*softplus(f/s)`` is the definition; ``forward`` is
    ``log(soften(f)/s)/c`` and ``inverse`` is exactly ``soften``.

    ``forward`` does not literally call ``soften`` -- it goes through
    ``log_softplus``, because below ``f/s = -745`` the softened flux underflows
    to zero in float64 and its log is ``-inf``.  That is a numerical detail, and
    this is what pins the two forms together so it stays one.
    """
    from rubin_host_prior.data.transform import soften

    t = _transform()
    s = t.softening
    f = np.array([[-400.0, -40.0, -4.0, 0.0, 4.0, 40.0, 4e5]])

    assert t.forward(f) == pytest.approx(np.log(soften(f, s)))
    assert t.soften(f) == pytest.approx(soften(f, s))
    assert t.inverse(t.forward(f)) == pytest.approx(soften(f, s), rel=1e-10)

    # And the reason forward is not written that way.  At f/s = -1000 the
    # softened flux underflows to zero and the naive composition is -inf;
    # forward returns the exact limit, f/s + log(s).
    deep = np.array([[-1000.0 * s]])
    assert soften(deep, s)[0, 0] == 0.0
    assert t.forward(deep)[0, 0] == pytest.approx(-1000.0 + np.log(s))

    # Positive everywhere it can be represented.  exp underflows to exactly
    # zero below x = -745 in float64, which is 1e-324 nJy -- far outside
    # anything a sampler reaches, but it is a floor and it is worth knowing it
    # is there rather than believing the map is positive without qualification.
    x = np.linspace(-700, 30, 2000)[None]
    model = t.inverse(x)
    assert np.all(model > 0) and np.all(np.isfinite(model))
    assert np.all(np.diff(model[0]) > 0)  # monotone, so invertible on its image
    assert model == pytest.approx(np.exp(x))
    assert t.inverse(np.array([[-800.0]]))[0, 0] == 0.0


def test_large_fluxes_pass_through_and_negative_ones_vanish_smoothly():
    """Deliberately not an inverse pair: large fluxes come back essentially
    unchanged, negatives approach zero, and there is no floor operation anywhere
    to put a hard edge in."""
    t = _transform()
    bright = np.array([[1e3, 1e4, 1e5, 1e6]])
    assert t.inverse(t.forward(bright)) == pytest.approx(bright, rel=1e-3)

    negative = np.array([[-2e3, -1e3, -50.0, -5.0]])
    back = t.inverse(t.forward(negative))
    assert np.all(back > 0) and np.all(back < t.softening)
    assert np.all(np.diff(back[0]) > 0)
    # inverse_exact does recover them, which is what makes the loss checkable.
    assert t.inverse_exact(t.forward(negative)) == pytest.approx(
        negative, rel=1e-6)
    # Deep negatives go linear in x, which is what keeps the score finite.
    assert np.all(np.isfinite(t.forward(np.array([[-1e6, -2e6, 0.0, 1e12]]))))


def test_the_softening_scale_has_one_source_of_truth():
    """``softening_sigma`` decides how hard the sky is flattened, and it lived
    in two places with different values: TransformConfig said 2.0 (suppress the
    noise) while estimate_softening and prepare_config.py's flag both
    defaulted to the 1.0 of the earlier preserve-the-noise design, which won
    because the script assigned it unconditionally."""
    import inspect

    from rubin_host_prior.data.transform import estimate_softening

    # The value is Connor's to choose -- it went 1.0 -> 2.0 to suppress the sky
    # and back to 1.0 -- and this test is about there being exactly one place
    # that chooses it, so it reads the config rather than restating it.
    assert isinstance(TransformConfig().softening_sigma, float)
    assert (inspect.signature(estimate_softening)
            .parameters["softening_sigma"].default is inspect.Parameter.empty)

    # That the script's flag defers to this rather than overriding it is
    # `test_no_script_decides_a_config_value_for_itself`, which checks the same
    # rule for every flag on every script.


def test_x_is_absolute_log_flux_and_nothing_depends_on_the_band():
    """One scale for all the data, so neither map takes a band index and both
    the flux scale and the sky level are shared.

    x is log(f) for anything bright, which is what lets the prior compose with a
    likelihood in nJy; and zero flux lands at log(s log 2) whatever band the
    pixel came from.  The per-band scale this replaced gave the first property
    but not the second, spreading the sky levels over 1.27 in x for nothing.
    """
    import inspect

    t = _transform(32.0)
    assert t.forward(np.array([[4e5]]))[0, 0] == pytest.approx(np.log(4e5))
    assert t.forward(np.zeros((1, 1)))[0, 0] == pytest.approx(t.sky_level)
    assert t.sky_level == pytest.approx(np.log(32.0 * np.log(2.0)))

    # Not one of these takes a band.
    for name in ("forward", "soften", "inverse", "inverse_exact", "jacobian"):
        params = set(inspect.signature(getattr(t, name)).parameters)
        assert not params & {"band_index", "band", "bands"}, name


def test_the_model_map_needs_no_band_and_its_jacobian_is_the_flux():
    """``inverse`` is exp(x) -- a forward model turning a scene back into nJy
    has no per-band offset to undo, which is the point of the whole change."""
    t = _transform()
    x = np.linspace(-5, 5, 50)[None]
    assert t.inverse(x) == pytest.approx(np.exp(x))
    assert t.jacobian(x) == pytest.approx(t.inverse(x))
    step = 1e-6
    fd = (t.inverse(x + step) - t.inverse(x - step)) / (2 * step)
    assert t.jacobian(x) == pytest.approx(fd, rel=1e-4)


def test_a_config_without_a_softening_scale_says_so():
    """It is None until prepare_config.py measures it, and a transform built
    from that would put the softening's turnover wherever the default landed."""
    with pytest.raises(ValueError, match="prepare_config"):
        LogFluxTransform.from_config(TransformConfig())
    with pytest.raises(ValueError, match="positive"):
        LogFluxTransform.from_config(TransformConfig(softening=-1.0))


def test_log_softplus_is_stable_where_the_naive_form_is_not():
    u = np.array([-800.0, -50.0, -1.0, 0.0, 1.0, 50.0, 800.0])
    got = log_softplus(u)
    assert np.all(np.isfinite(got))
    assert got[-1] == pytest.approx(np.log(800.0), rel=1e-6)
    assert got[0] == pytest.approx(-800.0, rel=1e-9)


def test_measure_pooled_sky_noise_recovers_a_known_sigma():
    """One-sided estimator: median - p15.87 is exactly one sigma for a Gaussian
    and ignores the positive tail that sources contribute."""
    from rubin_host_prior.data import measure_pooled_sky_noise

    rng = np.random.default_rng(0)
    pooled = rng.normal(0.0, 7.0, (60, 32, 32))
    assert measure_pooled_sky_noise(pooled) == pytest.approx(7.0, rel=0.05)


def test_sky_noise_estimator_is_not_inflated_by_sources():
    """Reading only the faint quartile keeps galaxies out of the estimate.

    A plain standard deviation is inflated by an order of magnitude here.
    """
    from rubin_host_prior.data import measure_pooled_sky_noise

    rng = np.random.default_rng(1)
    sky = rng.normal(0.0, 5.0, (40, 48, 48))
    yy, xx = np.mgrid[0:48, 0:48]
    source = 4000.0 * np.exp(-(((xx - 24) ** 2 + (yy - 24) ** 2) / 20.0))
    pooled = sky + source
    assert pooled.std() > 50.0, "the naive std really is badly inflated here"
    assert measure_pooled_sky_noise(pooled) == pytest.approx(5.0, rel=0.1)


def test_source_dominated_patches_cannot_move_the_answer():
    """The estimator does fail on a patch a galaxy fills -- there is no sky left
    to measure.  Taking the median across patches is what makes that harmless.
    """
    from rubin_host_prior.data import measure_pooled_sky_noise

    rng = np.random.default_rng(4)
    pooled = rng.normal(0.0, 5.0, (40, 48, 48))
    yy, xx = np.mgrid[0:48, 0:48]
    filled = 4000.0 * np.exp(-(((xx - 24) ** 2 + (yy - 24) ** 2) / 4000.0))
    pooled[:8] += filled  # a fifth of the patches are hopeless
    assert measure_pooled_sky_noise(pooled) == pytest.approx(5.0, rel=0.1)


def test_softening_measured_not_derived_for_correlated_noise():
    """Coadds are warped, so pixel noise is correlated and averaging P^2 pixels
    reduces it by less than P.  Deriving the pooled noise as sigma/P would be
    about 50% low at a realistic correlation width; measuring it is not."""
    from rubin_host_prior.data import measure_pooled_sky_noise
    from rubin_host_prior.data.synthetic import _convolve, _gaussian_psf

    rng = np.random.default_rng(2)
    native = rng.normal(0.0, 1.0, (120, 96, 96))
    k = _gaussian_psf(9, 0.8)
    native = np.stack([_convolve(n, k) for n in native])
    native /= native.std()  # per-pixel sigma is 1, but neighbours correlate
    native *= 12.0
    pooled = block_mean(native, 3)

    derived = 12.0 / 3.0  # what the old variance-plane route would have given
    truth = float(pooled.std())
    measured = measure_pooled_sky_noise(pooled)

    assert truth > 1.6 * derived, "correlation should inflate the pooled noise"
    assert measured == pytest.approx(truth, rel=0.1)


def test_estimate_softening_scales_the_measured_noise():
    from rubin_host_prior.data import estimate_softening

    rng = np.random.default_rng(3)
    # The median of a handful of per-patch estimates is noisy (~15% with five),
    # which is why the estimator wants a real sample.
    pooled = rng.normal(0.0, 6.0, (120, 64, 64))
    assert estimate_softening(pooled, softening_sigma=2.0) == pytest.approx(
        12.0, rel=0.03)


# -- pooling ---------------------------------------------------------------


def test_block_mean_reduces_noise_by_exactly_the_factor():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1.0, (400, 24, 24))
    p = block_mean(a, 3)
    assert p.shape == (400, 8, 8)
    assert float(p.std()) == pytest.approx(1 / 3, rel=0.02)


def test_block_mean_rejects_indivisible_shapes():
    with pytest.raises(ValueError, match="not divisible"):
        block_mean(np.zeros((10, 10)), 3)


def test_area_resample_equals_block_mean_at_integer_factors():
    """The jitter path must reduce to the exact path when the factor is integral;
    otherwise scale_jitter=0 would not mean 'no interpolation'."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(4, 192, 192)).astype(np.float32)
    np.testing.assert_allclose(area_resample(a, 64), block_mean(a, 3), atol=1e-5)


def test_area_resample_conserves_the_mean():
    rng = np.random.default_rng(2)
    a = rng.normal(5.0, 1.0, (2, 190, 190))
    assert float(area_resample(a, 64).mean()) == pytest.approx(float(a.mean()), rel=1e-6)


def test_nominal_pooling_is_centred_and_exact():
    a = np.arange(224 * 224, dtype=np.float32).reshape(224, 224)
    out = pool_to_training_grid(a, out_size=64, pool_factor=3)
    expected = block_mean(a[16:208, 16:208], 3)
    np.testing.assert_allclose(out, expected)


def test_translation_uses_integer_native_pixels_only():
    """Integer native shifts give sub-output-pixel jitter with no interpolation.

    One native pixel is 1/3 of an output pixel, so this is free sub-pixel
    positional augmentation.  The test: every translated crop must be *exactly*
    a block mean of the native array at some integer offset -- if it were not,
    something had interpolated and the noise would have been altered.
    """
    rng = np.random.default_rng(3)
    a = rng.normal(size=(224, 224)).astype(np.float64)
    room = 224 - 192
    # All exact block means, indexed by their (y, x) native offset.
    exact = {
        (y, x): block_mean(a[y : y + 192, x : x + 192], 3)
        for y in range(room + 1)
        for x in range(room + 1)
    }
    seen = set()
    for seed in range(20):
        out = pool_to_training_grid(
            a, 64, 3, rng=np.random.default_rng(seed), translate=True
        )
        hits = [k for k, v in exact.items() if np.allclose(out, v, atol=1e-12)]
        assert len(hits) == 1, f"crop matched {len(hits)} exact offsets, expected 1"
        seen.add(hits[0])
    assert len(seen) > 5, f"translation produced only {len(seen)} distinct offsets"
    # Offsets must vary in both axes independently, not just along the diagonal.
    assert len({y for y, _ in seen}) > 1 and len({x for _, x in seen}) > 1


def test_scale_jitter_stays_within_the_native_stamp():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(224, 224))
    for _ in range(20):
        out = pool_to_training_grid(
            a, 64, 3, rng=rng, translate=True, scale_jitter=0.10
        )
        assert out.shape == (64, 64)


def test_pooling_refuses_a_too_small_stamp():
    with pytest.raises(ValueError, match="native pixels|not divisible"):
        pool_to_training_grid(np.zeros((100, 100)), 64, 3)


# -- augmentation ----------------------------------------------------------


def test_dihedral_is_a_group_of_order_eight():
    rng = np.random.default_rng(5)
    img = rng.normal(size=(1, 5, 5))
    elements = [dihedral(img, k) for k in range(N_DIHEDRAL)]
    assert len({e.tobytes() for e in elements}) == N_DIHEDRAL
    for i in range(N_DIHEDRAL):
        for j in range(N_DIHEDRAL):
            composed = dihedral(elements[i], j)
            assert any(np.array_equal(composed, e) for e in elements)


def test_dihedral_is_an_exact_reindexing():
    """No interpolation: the multiset of pixel values is unchanged, so the noise
    distribution and its pixel-to-pixel independence are untouched."""
    rng = np.random.default_rng(6)
    img = rng.normal(size=(1, 7, 7))
    for k in range(N_DIHEDRAL):
        np.testing.assert_array_equal(
            np.sort(dihedral(img, k).ravel()), np.sort(img.ravel())
        )


def test_dihedral_rejects_out_of_range():
    with pytest.raises(ValueError):
        dihedral(np.zeros((4, 4)), 8)


def test_random_dihedral_varies_per_example():
    rng = np.random.default_rng(7)
    batch = rng.normal(size=(64, 5, 5))
    out = random_dihedral(batch, rng)
    assert out.shape == batch.shape
    # Each example is some element of D4 applied to itself.
    for i in range(len(batch)):
        assert any(
            np.array_equal(out[i], dihedral(batch[i], k)) for k in range(N_DIHEDRAL)
        )
    assert not np.array_equal(out, batch)


# -- shards and loader -----------------------------------------------------


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("shards")
    write_synthetic_shards(d, n_patches=48, native_size=112, patches_per_shard=16,
                           seed=0)
    return d


def test_shardset_spans_multiple_files(shard_dir):
    ss = ShardSet.from_dir(shard_dir)
    assert len(ss) == 48
    assert len(ss.paths) == 3
    assert ss.native_size == 112
    assert ss.bands == BANDS


def test_prepare_config_measures_without_deciding(tmp_path, shard_dir, monkeypatch):
    """What it writes is what it measured, on top of whatever it started from.

    The regression: it assigned its own flag defaults unconditionally, so every
    config it produced came out at ``out_size`` 64 and ``softening_sigma`` 1.0
    however it was invoked -- the base config's values, and ``config.py``'s,
    were overwritten on the way past.
    """
    import importlib.util
    import sys

    base = Config(energy=TINY_ENERGY)
    base.patch = PatchConfig(native_size=112, out_size=32,
                             pool_factor=3)
    base.transform.softening_sigma = 2.5
    base.save(tmp_path / "base.json")

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "prepare_config", root / "scripts" / "prepare_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    written = tmp_path / "written.json"
    monkeypatch.setattr(sys, "argv", [
        "prepare_config.py", "--shards", str(shard_dir), "--out", str(written),
        "--base-config", str(tmp_path / "base.json"), "--n-stats", "32",
    ])
    module.main()

    out = Config.load(written)
    # Untouched, because nothing on the command line said to touch them.
    assert out.patch.out_size == 32
    assert out.patch.pool_factor == 3
    assert out.transform.softening_sigma == 2.5
    # Measured, which is the script's actual job.
    assert out.transform.softening is not None and out.transform.softening > 0
    assert out.sde.sigma_min < out.sde.sigma_max
    assert out.patch.native_size == 112  # the stamps are as big as they are


def test_prepare_config_keeps_a_value_you_set_yourself(tmp_path, shard_dir,
                                                       monkeypatch, capsys):
    """Setting the field *is* the override -- there is deliberately no flag.

    That only works because the measured fields are None until measured: a
    default would make "chosen" and "not yet known" the same state, and the
    script would have to overwrite both.
    """
    import importlib.util
    import sys

    base = Config(energy=TINY_ENERGY)
    base.patch = PatchConfig(native_size=112, out_size=32,
                             pool_factor=3)
    base.sde.sigma_max = 7.5  # chosen; sigma_min and data_mean left to measure
    base.save(tmp_path / "base.json")

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "prepare_config", root / "scripts" / "prepare_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    written = tmp_path / "written.json"
    monkeypatch.setattr(sys, "argv", [
        "prepare_config.py", "--shards", str(shard_dir), "--out", str(written),
        "--base-config", str(tmp_path / "base.json"), "--n-stats", "32",
    ])
    module.main()

    out = Config.load(written)
    assert out.sde.sigma_max == 7.5, "a value that was set got overwritten"
    assert out.sde.sigma_min is not None and out.sde.data_mean is not None
    # And it is not silent about it: a kept value was not measured against
    # these shards.
    assert "sde.sigma_max = 7.5" in capsys.readouterr().out


def test_prepare_config_refuses_a_softening_that_contradicts_its_sigma(
        tmp_path, shard_dir, monkeypatch):
    """``softening`` in nJy is what the loader reads; ``softening_sigma`` is
    only how the script arrives at it.  Edit the second in a config that still
    carries the first and nothing changes -- the old data, and a config that
    describes different data.  That happened, so the pair is checked.
    """
    import importlib.util
    import sys

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "prepare_config", root / "scripts" / "prepare_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(base, out):
        base.save(tmp_path / "base.json")
        monkeypatch.setattr(sys, "argv", [
            "prepare_config.py", "--shards", str(shard_dir), "--out", str(out),
            "--base-config", str(tmp_path / "base.json"), "--n-stats", "32",
        ])
        module.main()
        return Config.load(out)

    base = Config(energy=TINY_ENERGY)
    base.patch = PatchConfig(native_size=112, out_size=32, pool_factor=3)
    measured = run(base, tmp_path / "first.json")

    # The same config with only the sigma changed: stale, and refused.
    stale = Config.load(tmp_path / "first.json")
    stale.transform.softening_sigma = 8.0 * measured.transform.softening_sigma
    with pytest.raises(SystemExit, match="softening_sigma"):
        run(stale, tmp_path / "stale.json")

    # Cleared, it is re-measured at the new sigma; left consistent, it is kept.
    stale.transform.softening = None
    again = run(stale, tmp_path / "again.json")
    assert again.transform.softening == pytest.approx(
        8.0 * measured.transform.softening, rel=1e-6)
    kept = run(Config.load(tmp_path / "first.json"), tmp_path / "kept.json")
    assert kept.transform.softening == measured.transform.softening


def test_band_counts_reads_the_global_index_not_the_shard_subset(tmp_path):
    """Regression: a run extracting a subset of bands had its counts shifted.

    ``band_idx`` is ``BANDS.index(name)`` -- a *global* index, so g is 1 whether
    or not u was collected, which is what lets runs with different band lists be
    merged.  ``prepare_config.py`` enumerated the shard's own ``bands`` instead
    and compared the position to the stored value, so for a griz run every band
    reported the next band's count and g reported zero -- printed as "no patches
    in ['g']" on a run whose diagnostics plainly showed g-band patches.
    """
    from rubin_host_prior.data.shards import META_DTYPES, ShardWriter

    subset, truth = ("g", "r", "i", "z"), (30, 25, 20, 15)
    w = ShardWriter(tmp_path / "s", native_size=8, patches_per_shard=64,
                    attrs={"bands": list(subset)})
    rng = np.random.default_rng(0)
    for band, n in zip(subset, truth):
        for _ in range(n):
            meta = {k: 0 for k in META_DTYPES}
            meta.update(band_idx=BANDS.index(band), sky_noise=1.0)
            w.add(rng.normal(size=(8, 8)).astype(np.float32), meta)
    w.close()

    ss = ShardSet.from_dir(tmp_path / "s")
    assert ss.bands == subset            # the run's own list, a subset
    counts = ss.band_counts()
    assert [counts[b] for b in subset] == list(truth)
    # Keyed by the global band list, so the bands this run skipped are zero
    # rather than missing -- and none of them is the first of the subset.
    assert counts["u"] == 0 and counts["y"] == 0
    assert set(counts) == set(BANDS)


# -- the shard pool and the prefetcher --------------------------------------
#
# Measured on a NERSC GPU node, 128 stamps out of a 30 GiB campaign: scattered
# across all 41 shards 6.03 s, scattered inside one shard 1.08 s, one whole
# shard read sequentially 2.09 ms/row -- 22x.  Not the file opens (41 of those
# are 86 ms) but locality.  So training never reads a row on its own any more.


def _pool_dataset(tmp_path, n_patches=120, per_shard=10, **kw):
    from rubin_host_prior.data.synthetic import write_synthetic_shards

    d = tmp_path / "shards"
    if not d.exists():
        write_synthetic_shards(d, n_patches=n_patches, native_size=64,
                               patches_per_shard=per_shard, seed=3)
    ss = ShardSet.from_dir(d)
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=64, out_size=16, pool_factor=2))
    pooled, _ = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]
    kw.setdefault("max_in_memory_gb", 1e-9)
    kw.setdefault("pool_shards", 3)
    kw.setdefault("pool_refill_every", 2)
    return ss, PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform), **kw)


def test_training_batches_never_read_scattered_rows(tmp_path, monkeypatch):
    """The whole point.  ``gather`` is for the diagnostics and for a validation
    batch, which need *particular* patches; training needs a great many and does
    not care which, so it goes through the pool and ``gather`` is never called.
    """
    ss, ds = _pool_dataset(tmp_path)
    assert not ds.in_memory

    def boom(*a, **k):
        raise AssertionError("batches() read scattered rows")

    monkeypatch.setattr(type(ss), "gather", boom)
    try:
        it = ds.batches(8, seed=0, prefetch=0)
        for _ in range(12):
            b = next(it)
            assert b.shape == (8, 1, 16, 16) and np.all(np.isfinite(b))
    finally:
        ds.close()


def test_the_pool_mixes_across_every_resident_shard(tmp_path):
    """A batch drawn from one shard would be ~106 distinct galaxies against 127,
    and all of them from one run of the patch-ordered walk -- one region of sky,
    one depth, one seeing.  Drawing across the residency is what avoids that."""
    ss, ds = _pool_dataset(tmp_path, pool_shards=4, pool_refill_every=1000)
    try:
        pool = ds.pool()
        assert pool.n_resident == 4
        assert pool.resident_rows == 40          # 4 shards of 10
        rng = np.random.default_rng(0)
        # Every resident shard must be represented across a few draws.
        # draw now returns (stamps, sky_noise): the floor is per stamp and
        # the pool is the only thing that knows which row each came from.
        rows = np.concatenate([pool.draw(rng, 8)[0] for _ in range(5)])
        whole = ss.load("image")
        which = {int(np.argmin(np.abs(whole - r).sum(axis=(1, 2)))) // 10
                 for r in rows}
        assert len({s for s in pool._slot_shard} & which) == 4
    finally:
        ds.close()


def test_the_pool_reaches_every_shard_eventually(tmp_path):
    """Residency is the shuffle, so coverage has to come from the refill cycle.
    A shuffled cycle, not an independent draw: with replacement a shard can go
    unread for far longer than the cycle and coverage is uneven for no gain."""
    ss, ds = _pool_dataset(tmp_path, pool_shards=3, pool_refill_every=1)
    try:
        it = ds.batches(8, seed=0, prefetch=0)
        seen = set()
        for _ in range(300):
            next(it)
            seen.update(ds.pool()._slot_shard)
        assert seen == set(range(len(ss.paths))), sorted(seen)
    finally:
        ds.close()


def test_the_pool_holds_whole_shards_not_selections(tmp_path):
    """A resident slot is a shard read in one pass -- the thing that is 22x
    cheaper per row than selecting the same rows out of it."""
    ss, ds = _pool_dataset(tmp_path, pool_shards=2, pool_refill_every=10_000)
    try:
        pool = ds.pool()
        whole = ss.load("image")
        for slot, shard in zip(pool._slots, pool._slot_shard):
            lo, hi = ss.offsets[shard], ss.offsets[shard + 1]
            assert len(slot) == hi - lo
            np.testing.assert_array_equal(slot, whole[lo:hi])
    finally:
        ds.close()


def test_a_pool_smaller_than_the_batch_says_so(tmp_path):
    ss, ds = _pool_dataset(tmp_path, pool_shards=1, pool_refill_every=1000)
    try:
        with pytest.raises(ValueError, match="holds 10 rows but a batch of 64"):
            ds.pool().draw(np.random.default_rng(0), 64)
    finally:
        ds.close()


def test_prefetch_changes_the_timing_and_not_the_batches(tmp_path):
    """A background producer must be invisible in the output.  Same seed, same
    batches, whatever the queue depth -- otherwise the thread would be a second
    source of randomness and a run would not be reproducible."""
    _, ds = _pool_dataset(tmp_path, max_in_memory_gb=16.0)
    inline = [b.copy() for b, _ in zip(ds.batches(8, seed=5, prefetch=0), range(6))]
    for depth in (1, 4):
        threaded = [b.copy() for b, _ in
                    zip(ds.batches(8, seed=5, prefetch=depth), range(6))]
        for a, c in zip(inline, threaded):
            np.testing.assert_array_equal(a, c)


def test_prefetch_re_raises_in_the_consumer(tmp_path):
    """Otherwise a failing loader leaves the training loop blocked on an empty
    queue with the traceback in a thread nobody is watching."""
    from rubin_host_prior.data import prefetch

    def source():
        yield 1
        raise RuntimeError("loader broke")

    it = prefetch(source(), depth=2)
    assert next(it) == 1
    with pytest.raises(RuntimeError, match="loader broke"):
        next(it)

    with pytest.raises(ValueError, match="at least 1"):
        next(prefetch(iter([1]), depth=0))


def test_prefetch_finishes_a_finite_source(tmp_path):
    from rubin_host_prior.data import prefetch

    assert list(prefetch(iter(range(50)), depth=3)) == list(range(50))


def test_closing_the_dataset_stops_the_reader(tmp_path):
    ss, ds = _pool_dataset(tmp_path)
    pool = ds.pool()
    assert pool._reader.is_alive()
    ds.close()
    pool._reader.join(timeout=3.0)
    assert not pool._reader.is_alive()
    ds.close()          # idempotent


def test_gather_never_uses_h5py_fancy_indexing(shard_dir):
    """Reading rows by a list is a 32x performance trap, so it is not used.

    ``f[key][list_of_rows]`` goes through HDF5 point selection, which on a
    chunked dataset costs 32 ms per row against 1.0 ms for ``read_direct``
    row-at-a-time -- measured on a warm local SSD, so it is CPU rather than I/O
    and it follows the code to whatever filesystem it runs on.  ``gather``
    therefore walks contiguous runs.  What must not change is the answer, for
    any index order the caller hands it.
    """
    ss = ShardSet.from_dir(shard_dir)
    whole = ss.load("image")
    rng = np.random.default_rng(0)
    cases = {
        "sorted scatter": np.sort(rng.choice(len(ss), 8, replace=False)),
        "unsorted": rng.permutation(len(ss))[:8],
        "one contiguous run": np.arange(3, 11),
        "runs and singletons": np.array([0, 1, 2, 9, 20, 21, len(ss) - 1]),
        "duplicates": np.array([5, 5, 2, 5]),
        "single row": np.array([7]),
        "every row": np.arange(len(ss)),
    }
    for label, idx in cases.items():
        got = ss.gather(idx, "image")
        assert got.shape == (len(idx), ss.native_size, ss.native_size), label
        np.testing.assert_array_equal(got, whole[idx], err_msg=label)


def test_the_storage_mode_is_announced_either_way(shard_dir):
    """Crossing ``max_in_memory_gb`` used to be silent, and used to be a cliff:
    the same config on 2,051 patches cached and on 30,737 fell back to a
    row-by-row read, 0.39 s/step against 2.92 s/step, with nothing in the output
    saying which was running.  It is no longer a cliff -- above the cap batches
    come from a pool of resident shards -- but it is still a different machine
    and still has to say so.
    """
    ss = ShardSet.from_dir(shard_dir)
    config = Config(energy=TINY_ENERGY, patch=PatchConfig(
        native_size=ss.native_size, out_size=24, pool_factor=3))
    pooled, _ = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]
    transform = LogFluxTransform.from_config(config.transform)

    cached = PatchDataset.from_shards(ss, config, transform, max_in_memory_gb=16.0)
    pooled_ds = PatchDataset.from_shards(ss, config, transform,
                                         max_in_memory_gb=1e-9)
    assert cached.in_memory and not pooled_ds.in_memory
    assert "cached in RAM" in cached.storage_note(16.0)
    note = pooled_ds.storage_note(1e-9)
    assert "pool of" in note and "resident" in note
    assert "--max-in-memory-gb" in note      # and how to cache it outright

    # By index the two are the same data; only `batches` differs, and only in
    # which patches it chooses, never in how a chosen patch is rendered.
    idx = np.arange(4)
    np.testing.assert_array_equal(
        cached.make_batch(idx, rng=None, augment=False),
        pooled_ds.make_batch(idx, rng=None, augment=False),
    )
    pooled_ds.close()


def test_load_fills_one_array_rather_than_concatenating(shard_dir):
    """Peak memory, at the size where someone reaches for caching.

    The list-of-shards form held every shard alive while ``concatenate`` built
    the copy, so a 30 GiB set needed 60 GiB to load.  ``read_direct`` into a
    preallocated array needs 30.
    """
    ss = ShardSet.from_dir(shard_dir)
    assert len(ss.paths) > 1, "a single shard would not exercise the fill"
    whole = ss.load("image")
    assert whole.shape == (len(ss), ss.native_size, ss.native_size)
    # Every row is the row gather would have returned for that index.
    probe = np.array([0, len(ss) // 2, len(ss) - 1])
    np.testing.assert_array_equal(whole[probe], ss.gather(probe, "image"))


def test_gather_returns_rows_in_the_requested_order(shard_dir):
    """Reads are reordered per shard for efficiency; the caller must not see it."""
    ss = ShardSet.from_dir(shard_dir)
    all_images = ss.load("image")
    idx = np.array([41, 3, 17, 3, 46, 0])
    got = ss.gather(np.unique(idx), "image")
    np.testing.assert_array_equal(got, all_images[np.unique(idx)])
    scrambled = np.array([30, 5, 44, 12])
    np.testing.assert_array_equal(
        ss.gather(scrambled, "image"), all_images[scrambled]
    )


def test_shard_metadata_is_preserved(shard_dir):
    ss = ShardSet.from_dir(shard_dir)
    assert ss.meta["band_idx"].shape == (48,)
    assert np.all(ss.meta["band_idx"] < 6)
    assert np.all(np.isfinite(ss.meta["sky_noise"]))
    assert np.all(ss.meta["sky_noise"] > 0)


def _dataset(shard_dir, out_size=24):
    ss = ShardSet.from_dir(shard_dir)
    config = Config(
        energy=TINY_ENERGY,
        patch=PatchConfig(
            native_size=ss.native_size,
            out_size=out_size,
            pool_factor=3,
        )
    )
    pooled, pooled_bands = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]
    return ss, config, PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform)
    )


def test_dataset_batches_have_the_right_shape_and_dtype(shard_dir):
    """The loader emits `out_size + 2 * loss_margin`: the nominal crop plus the
    context the loss will crop away again, so the loss lands on all of it."""
    _, config, ds = _dataset(shard_dir)
    batch = next(ds.batches(8, seed=0))
    fed = config.patch.out_size + 2 * config.energy.loss_margin
    assert batch.shape == (8, 1, fed, fed)
    assert batch.dtype == np.float32
    assert np.all(np.isfinite(batch))

def test_validation_batch_is_deterministic_and_unaugmented(shard_dir):
    _, _, ds = _dataset(shard_dir)
    a = ds.validation_batch(8)
    b = ds.validation_batch(8)
    np.testing.assert_array_equal(a, b)


def test_dataset_refuses_shards_smaller_than_the_config(shard_dir):
    ss = ShardSet.from_dir(shard_dir)
    config = Config(patch=PatchConfig(native_size=512, out_size=64, pool_factor=3))
    config.transform.softening = 20.0
    with pytest.raises(ValueError, match="shards hold"):
        PatchDataset.from_shards(
            ss, config, LogFluxTransform.from_config(config.transform)
        )


def test_suggest_sigma_range_covers_the_data(shard_dir):
    _, _, ds = _dataset(shard_dir)
    stats = ds.stats(48)
    lo, hi = suggest_sigma_range(stats, ds.pair_distances(48))
    assert 0 < lo < stats["sky_scatter"]
    assert hi >= stats["per_patch_range_p99"]


def test_the_default_rule_will_not_quietly_fall_back(shard_dir):
    """No silent return of the number this function used to return.

    The two rules differ by ~sqrt(D), so a call that cannot apply the default
    one has to say so rather than hand back the other and let a run be
    configured by whichever branch it happened to take.
    """
    _, _, ds = _dataset(shard_dir)
    stats = ds.stats(48)
    with pytest.raises(ValueError, match="pair_distances"):
        suggest_sigma_range(stats)
    with pytest.raises(ValueError, match="per-pixel"):
        suggest_sigma_range(stats, rule="root-d")
    # ... and the old rule is still reachable, by name.
    _, old = suggest_sigma_range(stats, rule="per-pixel")
    assert old == pytest.approx(
        max(2 * stats["std"], stats["per_patch_range_p99"]))


# -- correlation length ----------------------------------------------------


def _correlated_field(n, size, w, noise, seed=0):
    """White noise smoothed by a Gaussian of width ``w``.

    The autocovariance is then a Gaussian of width ``w*sqrt(2)``, so the 1/e
    crossing sits at exactly ``2w`` -- a field with a known correlation length.
    """
    rng = np.random.default_rng(seed)
    k = np.arange(size) - size // 2
    g = np.exp(-0.5 * (k / w) ** 2)
    g /= np.sqrt((g**2).sum())
    F = np.fft.fft2(np.fft.ifftshift(np.outer(g, g)))
    x = np.real(
        np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, size, size)), axes=(1, 2)) * F,
                     axes=(1, 2))
    )
    x = x / x.std()
    return x + noise * rng.normal(size=x.shape)


@pytest.mark.parametrize("w", [1.5, 3.0, 5.0])
def test_correlation_length_recovers_a_known_field(w):
    from rubin_host_prior.data import correlation_length

    r = correlation_length(_correlated_field(300, 96, w, 0.0))
    assert r["xi"] == pytest.approx(2 * w, rel=0.12)


def test_correlation_length_is_immune_to_uncorrelated_noise():
    """The whole point of renormalising at lag 1.

    Uncorrelated pixel noise is a delta at zero lag and nothing elsewhere, so it
    must not move xi at all -- but a naive 1/e crossing on the raw profile is
    dominated by it.
    """
    from rubin_host_prior.data import correlation_length

    clean = correlation_length(_correlated_field(300, 96, 3.0, 0.0))
    noisy = correlation_length(_correlated_field(300, 96, 3.0, 1.5))
    assert noisy["xi"] == pytest.approx(clean["xi"], rel=0.05)
    assert noisy["noise_fraction"] > 0.5
    naive = correlation_length(_correlated_field(300, 96, 3.0, 1.5),
                               exclude_noise=False)
    assert naive["xi"] < 0.5 * clean["xi"], "naive estimate should be badly wrong"


def test_correlation_length_uses_the_linear_not_circular_autocorrelation():
    """A circular (unpadded) autocorrelation wraps structure round the edges and
    biases xi low, which on this question is the dangerous direction."""
    from rubin_host_prior.data import autocorrelation

    x = _correlated_field(200, 64, 4.0, 0.0)
    prof = autocorrelation(x)
    assert prof[0] == pytest.approx(1.0)
    assert np.all(np.diff(prof[1:12]) < 0)  # monotone decay, no wrap-around bump


def test_streaming_accumulator_matches_the_batch_computation():
    from rubin_host_prior.data.diagnostics import AutocorrelationAccumulator
    from rubin_host_prior.data import correlation_length

    x = _correlated_field(120, 64, 3.0, 1.0)
    acc = AutocorrelationAccumulator(64)
    for patch in x:
        acc.add(patch)
    np.testing.assert_allclose(acc.result()["profile"],
                               correlation_length(x)["profile"], rtol=1e-10)
    assert acc.result()["n_patches"] == 120


def test_accumulator_skips_non_finite_patches():
    from rubin_host_prior.data.diagnostics import AutocorrelationAccumulator

    acc = AutocorrelationAccumulator(16)
    bad = np.zeros((16, 16)); bad[0, 0] = np.nan
    acc.add(bad)
    acc.add(np.random.default_rng(0).normal(size=(16, 16)))
    assert acc.result()["n_patches"] == 1


def test_accumulator_rejects_the_wrong_shape():
    from rubin_host_prior.data.diagnostics import AutocorrelationAccumulator

    with pytest.raises(ValueError, match="expected"):
        AutocorrelationAccumulator(16).add(np.zeros((8, 8)))


def test_reach_advice_brackets_the_regimes():
    from rubin_host_prior.data import reach_advice

    assert "comfortable" in reach_advice(xi=6.0, reach=16)
    assert "marginal" in reach_advice(xi=16.0, reach=16)
    assert "TOO SMALL" in reach_advice(xi=30.0, reach=16)


def test_dataset_reports_correlation_length_in_pooled_pixels(shard_dir):
    _, _, ds = _dataset(shard_dir)
    cl = ds.correlation_length(32)
    assert 0 < cl["xi"] < ds.config.patch.out_size
    assert 0.0 <= cl["noise_fraction"] <= 1.0


# -- variable patch sizes --------------------------------------------------


def test_training_sizes_are_deduplicated_with_the_reference_first():
    pc = PatchConfig(native_size=224, out_size=64, pool_factor=3,
                     out_sizes=(48, 64, 32, 48))
    assert pc.training_sizes == (64, 32, 48)


def test_config_rejects_sizes_the_stamp_cannot_supply():
    with pytest.raises(ValueError, match="needs 288 native pixels"):
        PatchConfig(native_size=224, out_size=64, pool_factor=3,
                    out_sizes=(96,))


def _varsize_dataset(shard_dir, out_sizes):
    ss = ShardSet.from_dir(shard_dir)
    config = Config(energy=TINY_ENERGY, patch=PatchConfig(native_size=ss.native_size, out_size=24, pool_factor=3,
                                      out_sizes=out_sizes))
    pooled, pooled_bands = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]
    return ss, config, PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform)
    )


def test_batches_cycle_sizes_round_robin(shard_dir):
    _, _, ds = _varsize_dataset(shard_dir, (12, 16, 24))
    it = ds.batches(4, seed=0)
    m = 2 * ds.config.energy.loss_margin
    sizes = [next(it).shape[-1] - m for _ in range(9)]
    assert sizes == [24, 12, 16] * 3, sizes


def test_every_size_is_a_valid_pooled_image(shard_dir):
    _, _, ds = _varsize_dataset(shard_dir, (12, 16, 24))
    m = ds.config.energy.loss_margin
    for s in (12, 16, 24):
        b = ds.make_batch(np.arange(4), rng=np.random.default_rng(0), out_size=s)
        assert b.shape == (4, 1, s + 2 * m, s + 2 * m)
        assert np.all(np.isfinite(b))


def test_validation_batch_stays_at_the_reference_size(shard_dir):
    """Otherwise validation losses are not comparable across runs or steps."""
    _, config, ds = _varsize_dataset(shard_dir, (12, 16, 24))
    assert (ds.validation_batch(4).shape[-1]
            == config.patch.out_size + 2 * config.energy.loss_margin)


# -- the crop is the whole story -------------------------------------------
#
# There used to be a context border here: valid convolutions scored only the
# interior, so the loader carried 2R of extra sky on every side for the loss to
# crop away, and reflected the shortfall where the stamp ran out.  That
# reflection is the leading explanation for three architectures that learned no
# structure above ~16 px -- a mirrored border is symmetric at every scale, and
# the large scales were almost all border.  Same-mode convolutions score every
# pixel, so a batch is now exactly the crop, and these pin that down.


def test_a_batch_is_exactly_the_crop(shard_dir):
    """No border, no padding, no reflection: ``out_size`` pooled pixels of sky."""
    _, config, ds = _dataset(shard_dir)
    b = ds.make_batch(np.arange(4), rng=None, augment=False)
    assert b.shape[-1] == config.patch.out_size
    assert np.all(np.isfinite(b))


def test_the_crop_is_a_contiguous_slice_of_the_stamp():
    """A ramp makes it checkable by eye: every row of the output is a row the
    stamp actually has, in order, with nothing invented at either end."""
    a = np.arange(20)[:, None] * np.ones((1, 20))
    out = pool_to_training_grid(a, out_size=10, pool_factor=1)

    assert out.shape == (10, 10)
    # A centred 10 px crop of a 20 px stamp is rows 5..14, in order.
    np.testing.assert_array_equal(out[:, 6], np.arange(5, 15))


def test_the_loader_knows_nothing_about_the_architecture(shard_dir):
    """A batch must not depend on the energy's reach, at all.

    It used to: ``make_batch`` took its context from ``config.energy``, so
    changing the dilations changed the pixels the diagnostics measured.  Now the
    loader reads only ``config.patch``, which is what makes ``xi`` -- the number
    the reach is judged against -- independent of the reach being judged.
    """
    from rubin_host_prior.config import EnergyConfig

    _, config, short = _dataset(shard_dir)
    long_cfg = Config(
        energy=EnergyConfig(channels=((8,) * 5,), dilations=((1, 2, 4, 8, 1),)),
        patch=config.patch,
    )
    long_cfg.transform = config.transform
    assert long_cfg.energy.receptive_radius == 16      # eight times TINY_ENERGY's
    long = PatchDataset.from_shards(short.shards, long_cfg, short.transform)

    idx = np.arange(4)
    np.testing.assert_array_equal(
        short.make_batch(idx, rng=None, augment=False),
        long.make_batch(idx, rng=None, augment=False),
    )
    assert short.stats(16)["mean"] == pytest.approx(long.stats(16)["mean"])
    assert short.correlation_length(16)["xi"] == pytest.approx(
        long.correlation_length(16)["xi"])


def test_small_crops_do_not_wander_off_the_host(shard_dir):
    """Translation room is capped at the reference size's room.

    Without the cap a 16 px crop would roam the whole 112 px stamp and land
    mostly on blank sky, so the data distribution would silently change with
    patch size -- which is not what varying the size is for.
    """
    from rubin_host_prior.data.pooling import pool_to_training_grid

    a = np.arange(224 * 224, dtype=np.float64).reshape(224, 224)
    corners = set()
    rng = np.random.default_rng(0)
    for _ in range(80):
        out = pool_to_training_grid(a, 16, 3, rng=rng, translate=True,
                                    max_translate=16)
        corners.add(int(out[0, 0] // 224))
    assert max(corners) - min(corners) <= 2 * 16
    centre = (224 - 48) // 2
    assert abs((max(corners) + min(corners)) / 2 - centre) <= 2


def _crop_origin(out: np.ndarray, native_size: int, pool_factor: int) -> tuple[int, int]:
    """Recover ``(y0, x0)`` from a pooled ramp, which encodes its own position."""
    # block_mean over a pf x pf block of the ramp y*native + x adds
    # (pf-1)/2 in each direction.
    first = out[0, 0] - (pool_factor - 1) / 2.0 * (native_size + 1.0)
    y0 = int(round(first // native_size))
    return y0, int(round(first - y0 * native_size))


def _shifts(n, *, min_translate, max_translate=None, seed=0, native=224,
            out_size=16, pool_factor=3, translate=True):
    from rubin_host_prior.data.pooling import pool_to_training_grid

    a = np.arange(native * native, dtype=np.float64).reshape(native, native)
    centre = (native - out_size * pool_factor) // 2
    rng = np.random.default_rng(seed)
    got = []
    for _ in range(n):
        out = pool_to_training_grid(a, out_size, pool_factor,
                                    rng=rng if translate else None,
                                    translate=translate,
                                    max_translate=max_translate,
                                    min_translate=min_translate)
        y0, x0 = _crop_origin(out, native, pool_factor)
        got.append((y0 - centre, x0 - centre))
    return np.array(got)


def test_a_zero_minimum_shift_is_the_draw_the_loader_always_made():
    """Byte for byte, including the rng stream.

    The minimum is new and the maximum is not, so the whole feature has to be
    invisible when it is switched off -- otherwise every config written before
    it trains on a different dataset than it used to.
    """
    a = _shifts(200, min_translate=0, max_translate=16, seed=7)
    b = _shifts(200, min_translate=0, max_translate=16, seed=7)
    np.testing.assert_array_equal(a, b)
    assert np.abs(a).max() <= 16
    # Uniform over the square: the centre is reachable and so are the corners.
    assert np.hypot(*a.T).min() < 4
    assert np.abs(a[:, 0]).max() >= 14 and np.abs(a[:, 1]).max() >= 14


def test_a_minimum_shift_keeps_the_host_off_centre():
    """The framing a transient actually has: out from the nucleus, still on the
    host.  Radius for the floor, per axis for the cap -- so the corners of the
    box reach ``max * sqrt 2`` and that is deliberate, not a leak."""
    s = _shifts(600, min_translate=10, max_translate=16, seed=1)
    r = np.hypot(*s.T)
    assert r.min() >= 10
    assert np.abs(s).max() <= 16
    assert r.max() == pytest.approx(16 * np.sqrt(2), abs=1.5)
    # Not a ring: the whole annulus is used, not one radius.
    assert r.std() > 1.0


def test_an_un_augmented_crop_stays_in_the_distribution_it_was_trained_on():
    """With a minimum shift, a centred crop is *outside* the training set.

    So translation off means the nearest allowed position rather than the
    centre -- otherwise ``validation_batch`` and the diagnostic figures would
    all be showing a framing the model never sees.  At a zero minimum it is
    the centre again, which is what it has always been.
    """
    off = _shifts(1, min_translate=12, max_translate=16, translate=False)[0]
    assert np.hypot(*off) >= 12
    centred = _shifts(1, min_translate=0, max_translate=16, translate=False)[0]
    np.testing.assert_array_equal(centred, [0, 0])


def test_the_shift_bounds_are_a_half_width_and_say_so():
    """``shift_bounds_native`` is the displacement, not the span.

    It used to be the span and every caller divided by two, which is the sort
    of thing that reads as correct in four places and is wrong in the fifth.
    """
    p = PatchConfig(native_size=512, out_size=128, pool_factor=2)
    assert p.shift_bounds_native == (0, (512 - 256) // 2)
    assert "+/-128" in p.shift_note

    capped = PatchConfig(native_size=512, out_size=128, pool_factor=2,
                         max_shift_native=40, min_shift_native=20)
    assert capped.shift_bounds_native == (20, 40)
    assert "20" in capped.shift_note and "40" in capped.shift_note


def test_a_minimum_shift_bigger_than_the_stamp_is_refused():
    with pytest.raises(ValueError, match="min_shift_native"):
        PatchConfig(native_size=288, out_size=128, pool_factor=2,
                    min_shift_native=40)  # only +/-16 px of room
    with pytest.raises(ValueError, match="min_shift_native"):
        PatchConfig(native_size=512, out_size=128, pool_factor=2,
                    max_shift_native=10, min_shift_native=30)


def test_the_shift_bounds_round_trip_through_a_config_file(tmp_path):
    c = Config(energy=TINY_ENERGY)
    c.patch = PatchConfig(native_size=512, out_size=128, pool_factor=2,
                          min_shift_native=24, max_shift_native=48)
    c.save(tmp_path / "c.json")
    back = Config.load(tmp_path / "c.json")
    assert back.patch.min_shift_native == 24
    assert back.patch.max_shift_native == 48
    assert back.patch.shift_bounds_native == (24, 48)


def _dataset_with(shard_dir, **patch_kw):
    """A loader on the synthetic shards with a measured transform."""
    ss = ShardSet.from_dir(shard_dir)
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=ss.native_size, out_size=16,
                                      pool_factor=3, **patch_kw))
    pooled, _ = pool_shards(ss, config)
    m = measure_transform(ss, config, pooled)
    config.transform.softening = m["softening"]
    config.transform.pooled_noise_ratio = m["pooled_noise_ratio"]
    return PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform))


def test_the_loader_moves_the_host_when_a_minimum_is_set(shard_dir):
    """End to end: the bright core lands off centre in the images the loader
    yields, which is the only statement that matters."""
    def peak_radius(**extra):
        ds = _dataset_with(shard_dir, **extra)
        x = ds.make_batch(np.arange(min(24, len(ds))),
                          rng=np.random.default_rng(0), augment=True)[:, 0]
        n = x.shape[-1]
        flat = x.reshape(len(x), -1).argmax(axis=1)
        dy, dx = np.divmod(flat, n)
        return np.hypot(dy - (n - 1) / 2, dx - (n - 1) / 2)

    assert peak_radius(min_shift_native=15, max_shift_native=18).mean() > \
        peak_radius(max_shift_native=0).mean()


# -- sigma_max from pairwise distances -------------------------------------


def test_pair_distances_measures_every_pair_and_reports_both_units(shard_dir):
    """The whole-image norm and the per-pixel one, together.

    They differ by ``sqrt(D)`` -- 181 at a 128x128 grid -- and reporting only
    one of them is how a sigma_max comes to be two orders of magnitude short.
    """
    ds = _dataset_with(shard_dir)
    pairs = ds.pair_distances(n=24, seed=0)

    k = pairs["n_patches"]
    assert pairs["n_pairs"] == k * (k - 1) // 2
    assert pairs["dim"] == 16 * 16
    root_d = np.sqrt(pairs["dim"])
    assert pairs["max_per_pixel"] == pytest.approx(pairs["max"] / root_d)
    assert pairs["mean_per_pixel"] == pytest.approx(pairs["mean"] / root_d)
    assert pairs["min"] <= pairs["percentiles"]["50"] <= pairs["max"]
    assert pairs["x_min"] < pairs["x_max"]
    # The point: the whole-image distance is sqrt(D)-ish times the per-pixel
    # spread, so it dwarfs anything read off a histogram of pixel values.
    assert pairs["max"] > 4 * (pairs["x_max"] - pairs["x_min"]) / root_d


def test_the_pairwise_rule_is_what_sets_sigma_max_when_it_is_asked_for(shard_dir):
    """Song & Ermon (2020) Technique 1, and the old heuristic beside it.

    Both are kept: the old one is what every config written before this was
    built from, and a function that quietly returned a number 100x larger
    would make those runs unreproducible.
    """
    from rubin_host_prior.data.dataset import suggest_sigma_range

    ds = _dataset_with(shard_dir)
    stats, pairs = ds.stats(24), ds.pair_distances(n=24, seed=0)

    _, old = suggest_sigma_range(stats, rule="per-pixel")
    lo, new = suggest_sigma_range(stats, pairs)
    assert new == pytest.approx(pairs["max"])
    assert old == pytest.approx(max(2 * stats["std"], stats["per_patch_range_p99"]))
    assert new > old                     # the gap this exists to show
    assert lo < min(old, new)            # sigma_min is untouched by the rule


def test_mode_mixing_depends_on_d_over_sigma_and_not_on_dimension():
    """The load-bearing fact behind ``sigma_max = max pairwise distance``.

    Comparing a *per-pixel* sigma against a *whole-image* distance reads like a
    unit error.  It is not: what decides whether noise can carry a sample from
    one scene to another is the log-likelihood ratio between the two Gaussian
    components, and that is distributed as ``N(-r^2/2, r^2)`` with
    ``r = d/sigma`` -- no ``D`` anywhere.  An isotropic unit normal projected
    onto one direction has unit variance however many directions exist, so
    only the component of the noise along the separation ever matters.

    Measured here across three orders of magnitude in ``D`` so that the rule
    cannot quietly become dimension-dependent.
    """
    rng = np.random.default_rng(0)
    d = 3.0
    seen = {}
    for dim in (64, 1024, 16384):
        for r in (0.5, 1.0, 4.0):
            sigma = d / r
            delta = rng.normal(size=dim)
            delta *= d / np.linalg.norm(delta)
            z = rng.normal(size=(4000, dim))
            ratio = -(z @ delta) / sigma - d**2 / (2 * sigma**2)
            # The analytic law, which is what the rule rests on.  The mean's
            # own standard error is r/sqrt(n), so the tolerance has to scale
            # with r rather than being a fixed number.
            sem = r / np.sqrt(len(ratio))
            assert ratio.mean() == pytest.approx(-0.5 * r**2, abs=4 * sem)
            assert ratio.std() == pytest.approx(r, rel=0.08)
            seen.setdefault(r, []).append(float(np.mean(ratio > -1.0)))

    # Same r, wildly different D: the same confusability, to sampling error.
    for r, got in seen.items():
        assert max(got) - min(got) < 0.03, (r, got)

    # And the criterion itself: at d = sigma the two are substantially
    # confusable, at d = 4 sigma they are not.
    assert seen[1.0][0] > 0.5
    assert seen[4.0][0] < 0.1


def test_the_step_count_rule_tightens_with_dimension():
    """Song & Ermon Technique 2.  The ``sqrt(D)`` that makes ``sigma_max`` large
    makes the ladder fine, and both come from the same thin shell."""
    from rubin_host_prior.data import suggest_n_steps

    small = suggest_n_steps(256, 0.03, 10.0)
    big = suggest_n_steps(16384, 0.03, 10.0)
    assert 1.0 < big["gamma"] < small["gamma"]
    assert big["n_steps"] > small["n_steps"]

    # The hand check: at D = 16384 the shell half-width is 3 and the centre
    # has to sit about 3 sigma out, so sqrt(D) (gamma - 1) ~ 3.
    assert np.sqrt(16384) * (big["gamma"] - 1.0) == pytest.approx(3.0, abs=0.3)

    # A wider schedule needs more steps at the same gamma, log-linearly.
    wide = suggest_n_steps(16384, 0.03, 100.0)
    assert wide["gamma"] == pytest.approx(big["gamma"])
    assert wide["n_steps"] > big["n_steps"]


# -- deep negatives survive the transform ----------------------------------

def test_sky_scatter_matches_the_prediction(shard_dir):
    """The check that the per-band softening scales are right: the log-space sky
    scatter should match 0.721 / softening_sigma, in every band.  It is a check
    on the width; the per-band sky *level* differs by design."""
    from rubin_host_prior.data import expected_sky_scatter

    for ss_val in (1.0, 4.0):
        ss = ShardSet.from_dir(shard_dir)
        config = Config(energy=TINY_ENERGY, patch=PatchConfig(native_size=ss.native_size,
                                          out_size=32,
                                          pool_factor=3))
        config.transform.softening_sigma = ss_val
        # `expected_sky_scatter` is raw sky through the unfloored map, so the
        # blend and the floor both have to be off for the two to be the same
        # number.
        config.transform.sky_smooth_pixels = 0.0
        config.transform.floor_sigma = 0.0
        pooled, pooled_bands = pool_shards(ss, config)
        config.transform.softening = estimate_softening(pooled, ss_val)
        ds = PatchDataset.from_shards(
            ss, config, LogFluxTransform.from_config(config.transform))
        assert ds.stats(48)["sky_scatter"] == pytest.approx(
            expected_sky_scatter(ss_val), rel=0.5)


def test_shards_from_an_older_schema_are_refused(shard_dir, tmp_path):
    """An older shard still *opens* -- the metadata it lacks fills with -1 --
    which is exactly the problem, because a stale set then trains or plots
    without complaint.  Schema 1 stored variance, mask and PSF arrays; schema 2
    added four neighbour columns nothing trained on."""
    import shutil

    import h5py

    from rubin_host_prior.data.shards import SHARD_SCHEMA

    copy = tmp_path / "old"
    shutil.copytree(shard_dir, copy)
    for path in sorted(copy.glob("*.h5")):
        with h5py.File(path, "a") as f:
            del f.attrs["schema"]
    with pytest.raises(ValueError, match="shard schema 1"):
        ShardSet.from_dir(copy)
    assert SHARD_SCHEMA > 1


def test_a_shard_missing_a_metadata_column_is_refused(shard_dir, tmp_path):
    import shutil

    import h5py

    copy = tmp_path / "gappy"
    shutil.copytree(shard_dir, copy)
    with h5py.File(sorted(copy.glob("*.h5"))[0], "a") as f:
        del f["meta"]["sky_noise"]
    with pytest.raises(ValueError, match="sky_noise"):
        ShardSet.from_dir(copy)


def test_patches_with_no_sky_left_to_measure_are_an_error_not_a_guess():
    """A shard set that is all source or all masked has no noise to scale the
    softening by, and inventing one would put the turnover anywhere."""
    from rubin_host_prior.data.transform import measure_pooled_sky_noise

    with pytest.raises(ValueError, match="no patch"):
        measure_pooled_sky_noise(np.full((4, 8, 8), np.nan))


def test_the_softening_is_the_identity_above_its_scale():
    """`s * softplus(f/s)` has one parameter, it is a flux, and above it the map
    is the identity: bright pixels pass through untouched and the whole
    adjustment is confined to the low and negative regime."""
    s = 24.0
    bright = np.array([5.0, 10.0, 100.0, 1e4]) * s
    assert soften(bright, s) == pytest.approx(bright, rel=1e-2)
    assert soften(np.array([10.0 * s]), s) == pytest.approx([10.0 * s], rel=1e-4)

    # Below the scale it bends over and approaches zero from above, without
    # reaching it and without a floor.
    faint = np.array([-10.0, -5.0, -2.0, -1.0, 0.0]) * s
    out = soften(faint, s)
    assert np.all(out > 0) and np.all(np.diff(out) > 0)
    assert soften(np.array([0.0]), s)[0] == pytest.approx(s * np.log(2.0))


def test_softplus_comes_from_the_library_and_agrees_across_backends():
    """numpy.logaddexp and jax.nn.softplus are the stable formulations; the
    hand-rolled branch that used to be here was only ever needed for the *log*
    of softplus, which is a different function's problem."""
    jnp = pytest.importorskip("jax.numpy")

    u = np.array([-800.0, -50.0, -1.0, 0.0, 1.0, 50.0, 800.0])
    got = softplus(u)
    assert np.all(np.isfinite(got))
    assert got[-1] == pytest.approx(800.0, rel=1e-9)   # no overflow
    assert got[3] == pytest.approx(np.log(2.0))
    assert np.allclose(np.asarray(softplus(jnp.asarray(u))), got, atol=1e-4)
    # log(softplus(u)) -> u far negative, where softplus itself underflows.
    assert log_softplus(u)[0] == pytest.approx(-800.0)


# -- the sky floor -----------------------------------------------------------


def test_the_floor_is_a_strict_generalisation_of_the_softening():
    """``floor = 0`` has to reproduce the old one-parameter map *exactly*, or
    every band table and every trained checkpoint predating the floor would
    quietly mean something else."""
    from rubin_host_prior.data.transform import LogFluxTransform, log_softplus

    t = LogFluxTransform(softening=5.0)
    f = np.array([-1e6, -1e4, -3725.0, -100.0, -5.0, 0.0, 1.0, 5.0, 50.0, 1e6])
    old = log_softplus(f / 5.0) + np.log(5.0)
    np.testing.assert_allclose(t.forward(f), old, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t.forward(f, floor=0.0), old, rtol=0, atol=1e-12)
    assert np.all(np.isfinite(t.forward(f)))


def test_the_floor_bounds_x_below_and_leaves_bright_flux_alone():
    from rubin_host_prior.data.transform import LogFluxTransform

    t = LogFluxTransform(softening=1.0)
    f = np.array([-1e4, -10.0, 0.0, 1.0, 10.0, 1e5])
    for c in (1.0, 3.0, 12.0):
        x = t.forward(f, floor=c)
        assert np.all(x >= np.log(c))              # never below the floor
        assert np.all(np.isfinite(x))
        # a bright source is untouched: log(f), not log(f + something)
        assert t.forward(np.array([1e5]), floor=c)[0] == pytest.approx(
            np.log(1e5), rel=1e-9)


def test_the_floor_round_trips_above_itself_and_is_lossy_below():
    """Lossy below the floor is the point -- a pinned pixel has no original
    value left.  Above it the map must still be exactly invertible, because
    that is what says the floor touched nothing it should not have."""
    from rubin_host_prior.data.transform import LogFluxTransform

    t = LogFluxTransform(softening=2.0)
    c = 4.0
    above = np.linspace(c + 1e-3, c + 500.0, 500)
    back = t.inverse_exact(t.forward(above, floor=c), floor=c)
    np.testing.assert_allclose(back, above, rtol=1e-9, atol=1e-9)

    pinned = np.array([c - 200.0])
    assert t.inverse_exact(t.forward(pinned, floor=c), floor=c)[0] < pinned[0]


def test_a_per_stamp_floor_broadcasts_over_a_batch():
    from rubin_host_prior.data.transform import LogFluxTransform

    t = LogFluxTransform(softening=1.0)
    f = np.random.default_rng(0).normal(0.0, 3.0, (4, 8, 8))
    c = np.array([1.0, 2.0, 3.0, 4.0])[:, None, None]
    x = t.forward(f, floor=c)
    assert x.shape == f.shape
    for i in range(4):
        assert x[i].min() >= np.log(c[i, 0, 0])
    np.testing.assert_allclose(t.inverse_exact(x, floor=c), f, atol=1e-9)


def test_the_floor_is_what_the_map_bends_over_to_and_nothing_else():
    """``x = log(c + s * softplus((f - c) / s))``, written out independently.

    There was a separate pedestal below the knee for a while, and a sigmoid
    term to hand the difference back; this is what says both are gone rather
    than switched off.  Zero flux reads a little over the floor, bright flux
    reads itself, and the slope never exceeds one -- which is what having no
    step between sky and object means.
    """
    from rubin_host_prior.data.transform import LogFluxTransform, soften

    s, c = 13.1, 13.1
    t = LogFluxTransform(softening=s)
    f = np.linspace(-200.0, 2000.0, 20001)
    want = c + s * np.logaddexp(0.0, (f - c) / s)
    np.testing.assert_allclose(soften(f, s, np, c), want, rtol=1e-13)
    np.testing.assert_allclose(t.forward(f, c), np.log(want), rtol=1e-13)
    assert float(np.exp(t.sky_level_at(c))) == pytest.approx(
        c + s * np.log1p(np.exp(-1.0)))
    gain = np.diff(soften(f, s, np, c)) / np.diff(f)
    assert gain.min() > 0 and gain.max() <= 1.0 + 1e-9
    with pytest.raises(TypeError):
        t.forward(f, c, 0.1)                    # no pedestal argument to pass


def test_expected_sky_scatter_is_the_slope_at_zero_flux():
    """``0.721 / softening_sigma``, checked against the map itself: the 16-84
    half-range of ``x`` over a unit Gaussian of sky."""
    from rubin_host_prior.data import expected_sky_scatter
    from rubin_host_prior.data.transform import SKY_SLOPE, soften

    u = np.linspace(-8.0, 8.0, 400001)
    w = np.exp(-0.5 * u ** 2)
    w /= w.sum()
    for ss in (1.0, 2.0, 5.0):
        assert expected_sky_scatter(ss) == pytest.approx(SKY_SLOPE / ss)
        lo, hi = np.interp([0.16, 0.84], np.cumsum(w), np.log(soften(u, ss)))
        # a floor only ever tightens it
        lo_c, hi_c = np.interp([0.16, 0.84], np.cumsum(w),
                               np.log(soften(u, ss, np, 1.0)))
        assert hi_c - lo_c < hi - lo
        assert expected_sky_scatter(ss) == pytest.approx(0.5 * (hi - lo), rel=0.05)


def _measured_config(shard_dir):
    """A config with the pooled sky noise measured, like prepare_config."""
    ss = ShardSet.from_dir(shard_dir)
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=ss.native_size, out_size=24,
                                      pool_factor=3))
    pooled, _ = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]
    return ss, config


def test_the_smoothing_refuses_to_guess_the_pooled_noise_ratio(shard_dir):
    """It is measured, not 1: coadd noise is correlated, so pooling reduces it
    by less than ``pool_factor`` and an assumed 1 would put every threshold
    too low.  Better to refuse than to silently cut in the wrong place."""
    ss, config = _measured_config(shard_dir)
    config.transform.pooled_noise_ratio = None
    ds = PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform),
        max_in_memory_gb=16.0)
    try:
        with pytest.raises(ValueError, match="pooled_noise_ratio"):
            ds.make_batch(np.arange(4), rng=np.random.default_rng(0))
    finally:
        ds.close()


# -- the no-data cut -------------------------------------------------------


def _flag_rows(shard_dir, every=4, frac=0.01):
    """Mark every ``every``-th shard row as carrying no-data."""
    import h5py

    flagged = []
    base = 0
    for path in sorted(Path(shard_dir).glob("*.h5")):
        with h5py.File(path, "r+") as f:
            v = f["meta"]["frac_no_data"][:]
            v[:] = 0.0
            v[::every] = frac
            f["meta"]["frac_no_data"][:] = v
            flagged += [base + i for i in range(0, len(v), every)]
            base += len(v)
    return set(flagged)


def test_the_no_data_cut_removes_exactly_the_flagged_rows(tmp_path):
    """The metadata is the only handle on these, so the cut has to be exact.

    DP2 writes no sentinel at a no-data pixel -- not one of 1093 flagged stamps
    has an exact zero or a non-finite, and the values there are ordinary
    negatives overlapping the sky's own tail.  Nothing in the image separates
    them, which is why this is a cut on ``frac_no_data`` and not a detector.
    """
    import dataclasses

    d = tmp_path / "shards"
    write_synthetic_shards(d, n_patches=64, native_size=72, patches_per_shard=16,
                           seed=0)
    flagged = _flag_rows(d)
    ss = ShardSet.from_dir(d)
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=72, out_size=24, pool_factor=3))
    pooled, _ = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]
    transform = LogFluxTransform.from_config(config.transform)

    ds = PatchDataset.from_shards(ss, config, transform, max_in_memory_gb=16.0)
    try:
        assert len(ds) == len(ss) - len(flagged)
        assert ds.n_rejected == len(flagged)
        # band_idx was cut with it, or every index would be out by the count
        assert len(ds.band_idx) == len(ds)
        # and the rows it does present are the clean ones, in order
        assert set(ds._rows.tolist()) == set(range(len(ss))) - flagged
    finally:
        ds.close()

    off = dataclasses.replace(config)
    off.patch = dataclasses.replace(config.patch, max_no_data=-1.0)
    ds = PatchDataset.from_shards(ss, off, transform, max_in_memory_gb=16.0)
    try:
        assert len(ds) == len(ss) and ds.n_rejected == 0
    finally:
        ds.close()


def test_the_pool_also_applies_the_cut(tmp_path):
    """It holds whole shards and draws rows out of them, so it never sees the
    dataset's index map -- without its own filter it would quietly serve the
    rows the dataset thinks it removed."""
    d = tmp_path / "shards"
    write_synthetic_shards(d, n_patches=64, native_size=72, patches_per_shard=16,
                           seed=0)
    flagged = _flag_rows(d)
    ss = ShardSet.from_dir(d)
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=72, out_size=24, pool_factor=3))
    pooled, _ = pool_shards(ss, config)
    _m = measure_transform(ss, config, pooled)
    config.transform.softening = _m["softening"]
    config.transform.pooled_noise_ratio = _m["pooled_noise_ratio"]

    ds = PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform),
        max_in_memory_gb=1e-9, pool_shards=4, pool_refill_every=10**6)
    try:
        pool = ds.pool()
        assert pool.resident_rows == 4 * 16 * 3 // 4      # a quarter flagged
        whole = ss.load("image")
        rng = np.random.default_rng(0)
        served = set()
        for _ in range(30):
            stamps, _noise = pool.draw(rng, 8)
            for a in stamps:
                served.add(int(np.argmin(np.abs(whole - a).sum(axis=(1, 2)))))
        assert not (served & flagged), sorted(served & flagged)
    finally:
        ds.close()


def _stamp_with_a_host_and_a_neighbour(h=96):
    """Dark, but for a 2x2 marker on the stamp centre and a bright block in
    one corner.  The marker is the host: too small to pass a fraction test,
    so a crop holding it passes only because it holds the centre."""
    a = np.zeros((h, h), dtype=np.float32)
    a[h // 2 - 1:h // 2 + 1, h // 2 - 1:h // 2 + 1] = 5.0
    a[4:34, 4:34] = 10.0
    return a


def test_a_crop_holds_the_host_or_enough_bright_pixels():
    """A stamp is cut far larger than most hosts, so most positions of a crop
    in it are sky.  With ``bright_above`` set a position is kept only if the
    crop contains the stamp centre or enough of it is bright."""
    a = _stamp_with_a_host_and_a_neighbour()
    kw = dict(out_size=16, pool_factor=1, translate=True)

    def kinds(n, **extra):
        rng = np.random.default_rng(0)
        report = {}
        held = bright = neither = 0
        for _ in range(n):
            out = pool_to_training_grid(a, rng=rng, report=report, **kw, **extra)
            assert out.shape == (16, 16)
            if (out == 5.0).sum() == 4:
                held += 1
            elif np.mean(out > 1.0) >= 0.2:
                bright += 1
            else:
                neither += 1
        return held, bright, neither, report

    # Left alone, most crops are neither -- which is what there is to fix.
    held, bright, neither, report = kinds(300)
    assert neither > 150 and held > 0 and bright > 0
    assert report == {}

    held, bright, neither, report = kinds(300, bright_above=1.0,
                                          min_bright_fraction=0.2)
    assert neither == 0
    assert held > 30 and bright > 30        # both ways in are used
    assert report["n_draws"] > 300 and report.get("n_gave_up", 0) == 0

    # Not drawn, not searched: the centred crop is what it always was.
    still = pool_to_training_grid(a, out_size=16, pool_factor=1,
                                  bright_above=1.0, min_bright_fraction=0.2)
    assert np.array_equal(still, pool_to_training_grid(a, out_size=16,
                                                       pool_factor=1))


def test_a_stamp_with_nowhere_to_go_gets_its_brightest_try():
    """Held off the centre by ``min_translate`` and asked for more bright
    pixels than any crop has, the search ends and says that it did."""
    from rubin_host_prior.data.pooling import CROP_TRIES

    a = _stamp_with_a_host_and_a_neighbour()
    report = {}
    out = pool_to_training_grid(
        a, out_size=16, pool_factor=1, rng=np.random.default_rng(0),
        translate=True, min_translate=30, bright_above=1.0,
        min_bright_fraction=2.0, report=report)
    assert report == {"n_draws": CROP_TRIES, "n_gave_up": 1}
    # 64 draws over a stamp with a tenth of itself bright: one of them found it
    assert np.mean(out > 1.0) > 0


def test_the_loader_draws_crops_until_one_passes(tmp_path):
    """``patch.min_bright_fraction`` reaches the draw through the loader, with
    bright meaning three of that cutout's own pooled sky sigma."""
    d = tmp_path / "out" / "shards"
    d.mkdir(parents=True)
    write_synthetic_shards(d, n_patches=16, native_size=72, patches_per_shard=16,
                           seed=0)
    ss = ShardSet.from_dir(d)

    def dataset(fraction):
        config = Config(energy=TINY_ENERGY, patch=PatchConfig(
            native_size=72, out_size=12, pool_factor=1,
            min_bright_fraction=fraction))
        config.transform.softening = 5.0
        config.transform.pooled_noise_ratio = 1.0
        return PatchDataset.from_shards(
            ss, config, LogFluxTransform.from_config(config.transform),
            max_in_memory_gb=16.0)

    idx = np.arange(16)
    off, on = dataset(None), dataset(0.5)
    try:
        off.make_batch(idx, rng=np.random.default_rng(0))
        assert off._last_crops == {"n_stamps": 16, "n_draws": 0, "n_gave_up": 0}
        on.make_batch(idx, rng=np.random.default_rng(0))
        assert on._last_crops["n_stamps"] == 16
        assert on._last_crops["n_draws"] > 16          # some were drawn again
        # Unaugmented there is no draw, so nothing to search and no change.
        assert np.array_equal(on.make_batch(idx, augment=False),
                              off.make_batch(idx, augment=False))
        assert on._last_crops["n_draws"] == 0
        # Bright is in units of the cutout's noise; without it, refuse.
        with pytest.raises(ValueError, match="sky_noise"):
            on.batch_from_stamps(on._native_stamps(idx),
                                 rng=np.random.default_rng(0))
    finally:
        off.close()
        on.close()

    with pytest.raises(ValueError, match="min_bright_fraction"):
        PatchConfig(min_bright_fraction=0.0)


def _noisy_rows(shard_dir, every=4, factor=10.0):
    """Give every ``every``-th shard row ``factor`` times the largest sky noise
    in the set.  Returns those rows and a limit that separates them."""
    import h5py

    paths = sorted(Path(shard_dir).glob("*.h5"))
    top = 0.0
    for path in paths:
        with h5py.File(path, "r") as f:
            top = max(top, float(f["meta"]["sky_noise"][:].max()))
    noisy, base = [], 0
    for path in paths:
        with h5py.File(path, "r+") as f:
            v = f["meta"]["sky_noise"][:]
            v[::every] = factor * top
            f["meta"]["sky_noise"][:] = v
            noisy += [base + i for i in range(0, len(v), every)]
            base += len(v)
    return set(noisy), 2.0 * top


def test_the_loader_cuts_on_sky_noise(tmp_path):
    """A set is not one depth, and the sky sits at a floor set by each cutout's
    own noise -- so the shallow end of a set is a different sky level, and
    ``patch.max_sky_noise`` is what leaves it out."""
    import h5py

    d = tmp_path / "out" / "shards"
    d.mkdir(parents=True)
    write_synthetic_shards(d, n_patches=32, native_size=72, patches_per_shard=16,
                           seed=0)
    noisy, limit = _noisy_rows(d)
    ss = ShardSet.from_dir(d)
    everything = set(range(len(ss)))

    def rows(**patch):
        return set(usable_rows(ss, Config(patch=PatchConfig(
            native_size=72, out_size=24, pool_factor=3, **patch))).tolist())

    assert rows(max_sky_noise=None) == everything
    assert rows(max_sky_noise=limit) == everything - noisy
    # At the value itself a stamp is kept: the limit is the largest allowed.
    top = float(np.max(np.asarray(ss.meta["sky_noise"])))
    assert rows(max_sky_noise=top) == everything
    # Switching the no-data cut off does not take this one with it.
    assert rows(max_sky_noise=limit, max_no_data=-1.0) == everything - noisy

    with pytest.raises(ValueError, match="max_sky_noise"):
        PatchConfig(max_sky_noise=0.0)

    # A stamp with no measured noise has nothing to set its floor by.
    with h5py.File(sorted(d.glob("*.h5"))[0], "r+") as f:
        v = f["meta"]["sky_noise"][:]
        v[1] = np.nan
        f["meta"]["sky_noise"][:] = v
    ss = ShardSet.from_dir(d)
    assert rows(max_sky_noise=limit) == everything - noisy - {1}


def test_the_pool_serves_only_what_the_dataset_presents(tmp_path):
    """Every cut, not just the no-data one.  The pool once kept its own
    no-data filter and knew nothing of the rest, so a set too large to cache
    was trained on the stamps the saturation cut had removed -- while the
    startup line counted them as held back."""
    d = tmp_path / "out" / "shards"
    d.mkdir(parents=True)
    write_synthetic_shards(d, n_patches=64, native_size=72, patches_per_shard=16,
                           seed=0)
    noisy, limit = _noisy_rows(d, every=4)
    ss = ShardSet.from_dir(d)
    starred = set(range(1, len(ss), 8))
    _manifest_beside(d, ss, [0.002 if i in starred else 0.0
                             for i in range(len(ss))])
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=72, out_size=24, pool_factor=3,
                                      max_sky_noise=limit,
                                      max_frac_saturated=0.001))
    config.transform.softening = 5.0
    config.transform.pooled_noise_ratio = 1.0

    ds = PatchDataset.from_shards(
        ss, config, LogFluxTransform.from_config(config.transform),
        max_in_memory_gb=1e-9, pool_shards=4, pool_refill_every=10**6)
    try:
        kept = set(range(len(ss))) - noisy - starred
        assert set(ds._rows.tolist()) == kept
        pool = ds.pool()
        assert pool.resident_rows == len(kept)      # all four shards resident
        whole = ss.load("image")
        rng = np.random.default_rng(0)
        served = set()
        for _ in range(40):
            stamps, noise = pool.draw(rng, 8)
            assert np.all(noise <= limit)
            for a in stamps:
                served.add(int(np.argmin(np.abs(whole - a).sum(axis=(1, 2)))))
        assert served <= kept, sorted(served - kept)
        assert len(served) > len(kept) // 2
    finally:
        ds.close()


def test_shards_without_the_column_are_refused_rather_than_passed(tmp_path):
    """An older schema fills a missing column with -1.  Treating that as a pass
    would make the cut silently do nothing, which is the opposite of the point."""
    import h5py

    d = tmp_path / "shards"
    write_synthetic_shards(d, n_patches=32, native_size=72, patches_per_shard=16,
                           seed=0)
    for path in sorted(Path(d).glob("*.h5")):
        with h5py.File(path, "r+") as f:
            f["meta"]["frac_no_data"][:] = -1.0
    ss = ShardSet.from_dir(d)
    config = Config(energy=TINY_ENERGY,
                    patch=PatchConfig(native_size=72, out_size=24, pool_factor=3))
    config.transform.softening = 1.0
    config.transform.pooled_noise_ratio = 2.0
    with pytest.raises(ValueError, match="frac_no_data"):
        PatchDataset.from_shards(
            ss, config, LogFluxTransform.from_config(config.transform),
            max_in_memory_gb=16.0)


def _manifest_beside(shards_dir, ss, saturated):
    """Write a manifest matching ``ss`` row for row, one level up."""
    import pandas as pd

    names = np.asarray(BANDS)
    pd.DataFrame({
        "status": ["accepted"] * len(ss),
        "host_id": np.asarray(ss.meta["host_id"]),
        "band": [str(names[b]) for b in np.asarray(ss.meta["band_idx"], dtype=int)],
        "diag_frac_SATURATED": np.asarray(saturated, dtype=float),
        "diag_frac_INTERPOLATED": np.zeros(len(ss)),
    }).to_parquet(shards_dir.parent / "manifest.parquet", index=False)


def test_the_loader_can_tighten_a_saturation_cut_without_re_extracting(tmp_path):
    """The fractions that catch a saturated star live in the manifest, not in
    the shards, so the loader joins rather than reads a column.

    That is the whole point of the cut being here: ``frac_SATURATED`` is
    recorded at extraction under whatever gate was in force then, and a star
    small enough to show interpolation stripes is one to two orders of
    magnitude below that gate.  Tightening it should not mean collecting the
    set again.
    """
    out = tmp_path / "out"
    d = out / "shards"
    d.mkdir(parents=True)
    write_synthetic_shards(d, n_patches=24, native_size=112,
                           patches_per_shard=12, seed=0)
    ss = ShardSet.from_dir(d)
    # Every fourth stamp carries a star; the rest are clean.
    sat = np.where(np.arange(len(ss)) % 4 == 0, 0.002, 0.0)
    _manifest_beside(d, ss, sat)

    # Cuts off, so ``n_all`` really is every row whatever the config's own
    # limits happen to be -- this test is about the join, not about them.
    base = Config(patch=PatchConfig(native_size=ss.native_size, out_size=24,
                                    pool_factor=3, max_frac_saturated=None,
                                    max_frac_interpolated=None))
    base.transform.softening = 5.0
    base.transform.pooled_noise_ratio = 1.0
    n_all = len(usable_rows(ss, base))

    tight = dataclasses.replace(base)
    tight.patch = dataclasses.replace(base.patch, max_frac_saturated=0.001)
    kept = usable_rows(ss, tight)
    assert len(kept) == n_all - int((sat > 0.001).sum())
    assert not np.any(sat[kept] > 0.001)

    # A limit above every stamp keeps the lot, so the cut is the limit's doing
    # and not the join's.
    loose = dataclasses.replace(base)
    loose.patch = dataclasses.replace(base.patch, max_frac_saturated=0.01)
    assert len(usable_rows(ss, loose)) == n_all


def test_a_manifest_cut_refuses_to_pass_what_it_cannot_look_up(tmp_path):
    """Missing manifest, or one from another run: raise, never pass silently.

    A cut whose whole value is exactness has to fail loudly when it cannot be
    applied -- the same reasoning as the ``-1`` fill check in the no-data cut.
    """
    out = tmp_path / "out"
    d = out / "shards"
    d.mkdir(parents=True)
    write_synthetic_shards(d, n_patches=12, native_size=112,
                           patches_per_shard=12, seed=1)
    ss = ShardSet.from_dir(d)
    # The fixture writes one; take it away to get the case where extraction's
    # output directory was not what the loader was pointed at.
    (out / "manifest.parquet").unlink()
    cfg = Config(patch=PatchConfig(native_size=ss.native_size, out_size=24,
                                   pool_factor=3, max_frac_saturated=0.001,
                                   max_frac_interpolated=None))
    cfg.transform.softening = 5.0
    cfg.transform.pooled_noise_ratio = 1.0

    with pytest.raises(FileNotFoundError, match="no manifest.parquet"):
        usable_rows(ss, cfg)

    # Present, but describing different stamps.
    import pandas as pd
    pd.DataFrame({"status": ["accepted"], "host_id": [-999], "band": ["r"],
                  "diag_frac_SATURATED": [0.0],
                  "diag_frac_INTERPOLATED": [0.0]}).to_parquet(
        out / "manifest.parquet", index=False)
    with pytest.raises(ValueError, match="no accepted row"):
        usable_rows(ss, cfg)


# -- despeckling -----------------------------------------------------------


def test_the_blend_is_the_smooth_image_in_the_sky_and_the_pixels_on_a_source():
    """``lam * flux + (1 - lam) * smooth``, with the weight off the *smoothed*
    flux: zero where the neighbourhood is empty, one where it holds something.
    """
    from rubin_host_prior.data import blend_sky

    rng = np.random.default_rng(0)
    im = rng.normal(0, 1, (3, 32, 32)).astype(np.float32)
    im[1, 8:20, 8:20] += 50.0
    out, lam = blend_sky(im, 1.0, 1.5, 1.5, 0.3)
    assert out.dtype == im.dtype and lam.dtype == im.dtype and out is not im
    assert lam.min() >= 0 and lam.max() <= 1

    # Well inside the source the pixels are themselves, noise and all ...
    core = (slice(1, 2), slice(11, 17), slice(11, 17))
    assert lam[core].min() > 0.9999
    np.testing.assert_allclose(out[core], im[core], rtol=1e-4)
    # ... and in empty sky they are the local mean, which is much quieter.
    assert lam[0].max() < 0.2 and np.median(lam[0]) < 0.02
    assert out[0].std() < 0.5 * im[0].std()


def test_a_lone_bright_pixel_in_empty_sky_does_not_survive_the_blend():
    """The whole reason the weight is taken off the smoothed image.

    Switching on the pixel itself kept the sky's tail past two sigma at full
    height -- 2.3% of the sky as isolated bright pixels.  One pixel does not
    move its neighbourhood's mean, so here it is averaged away with the rest,
    while the same height spread over a source's worth of pixels is kept.
    """
    from rubin_host_prior.data import blend_sky

    im = np.zeros((2, 32, 32), np.float32)
    im[0, 16, 16] = 4.0                      # a 4 sigma noise spike
    im[1, 12:20, 12:20] = 4.0                # a 4 sigma source
    out, lam = blend_sky(im, 1.0, 1.5, 1.5, 0.3)
    assert out[0, 16, 16] < 0.1 * 4.0 and lam[0, 16, 16] < 0.02
    assert out[1, 16, 16] == pytest.approx(4.0, rel=1e-3)


def test_the_blend_is_a_mean_all_the_way_into_the_corners():
    """A constant sky has to come back as that constant at every pixel.  Zero
    padding would pull the border towards zero and reflection would feed it a
    symmetry; the kernel is renormalised by the weight that fell inside the
    stamp instead."""
    from rubin_host_prior.data import blend_sky

    im = np.full((1, 16, 16), -3.0, np.float32)
    out, lam = blend_sky(im, 1.0, 2.0, 1.5, 0.3)
    assert np.abs(out + 3.0).max() < 1e-5
    assert np.ptp(lam) < 1e-6


def test_the_blend_weighs_each_stamp_against_its_own_noise():
    from rubin_host_prior.data import blend_sky

    rng = np.random.default_rng(1)
    one = (5.0 + rng.normal(0, 1, (16, 16))).astype(np.float32)
    im = np.stack([one, one])
    noise = np.array([0.5, 50.0])[:, None, None]
    out, lam = blend_sky(im, noise, 1.0, 1.5, 0.3)
    assert lam[0].min() > 0.999              # ten sigma of its own noise
    assert lam[1].max() < 0.02               # a tenth of a sigma of its own
    np.testing.assert_allclose(out[0], one, rtol=1e-2)
    assert out[1].std() < 0.6 * one.std()


def test_the_blend_settings_are_checked():
    from rubin_host_prior.config import TransformConfig
    from rubin_host_prior.data import blend_sky

    im = np.zeros((1, 8, 8), np.float32)
    with pytest.raises(ValueError, match="width"):
        blend_sky(im, 1.0, 0.0, 1.5, 0.3)
    with pytest.raises(ValueError, match="sky_smooth_pixels"):
        TransformConfig(sky_smooth_pixels=-1.0)
    with pytest.raises(ValueError, match="sky_blend_width"):
        TransformConfig(sky_blend_width=0.0)
    with pytest.raises(ValueError, match="floor_sigma"):
        TransformConfig(floor_sigma=-1.0)
    assert not TransformConfig(sky_smooth_pixels=0.0).smooths_sky
    assert not TransformConfig(floor_sigma=0.0).floors_enabled


def _batch(ss, cfg, n=16):
    ds = PatchDataset.from_shards(
        ss, cfg, LogFluxTransform.from_config(cfg.transform),
        max_in_memory_gb=16.0)
    try:
        return ds.make_batch(np.arange(min(n, len(ds))),
                             rng=np.random.default_rng(0), augment=False)[:, 0]
    finally:
        ds.close()


def test_the_loader_blends_the_sky_and_not_the_sources(shard_dir):
    """End to end, in the one place the chain is applied.  What moves is the
    sky; the bright end stays where it was."""
    import dataclasses

    ss, base = _measured_config(shard_dir)
    on = dataclasses.replace(base)
    on.transform = dataclasses.replace(base.transform, sky_smooth_pixels=1.5,
                                       floor_sigma=0.0)
    off = dataclasses.replace(base)
    off.transform = dataclasses.replace(base.transform, sky_smooth_pixels=0.0,
                                        floor_sigma=0.0)

    rough, quiet = _batch(ss, off), _batch(ss, on)
    assert (rough != quiet).any()
    assert quiet.max() == pytest.approx(rough.max(), rel=1e-4)
    # The sky is the faint half of every frame, and it is what got quieter.
    sky = rough < np.median(rough)
    assert quiet[sky].std() < 0.7 * rough[sky].std()
    # With both off it is the bare map: below zero flux is representable.
    bare = LogFluxTransform.from_config(off.transform)
    assert np.isfinite(rough).all() and rough.min() < bare.sky_level


def test_the_loader_floors_each_stamp_at_its_own_level(shard_dir):
    """End to end: with the floor on nothing sits below its own cutout's
    floor, the sky is flatter than without it, the bright end is where it
    was, and ``input_offset`` -- where the padding has to sit -- follows."""
    import dataclasses

    ss, base = _measured_config(shard_dir)
    on = dataclasses.replace(base)
    on.transform = dataclasses.replace(base.transform, floor_sigma=1.0)
    off = dataclasses.replace(base)
    off.transform = dataclasses.replace(base.transform, floor_sigma=0.0)
    plain, x = _batch(ss, off), _batch(ss, on)

    transform = LogFluxTransform.from_config(on.transform)
    ds = PatchDataset.from_shards(ss, on, transform, max_in_memory_gb=16.0)
    try:
        floors = np.asarray(ds.sky_floor(ds._sky_noise(np.arange(len(x)))))
    finally:
        ds.close()
    assert np.unique(floors).size > 1, floors
    # float32 slack: the batch is single precision and the bound is tight.
    assert (x >= np.log(floors) - 1e-5).all()
    assert x.max() == pytest.approx(plain.max(), rel=1e-4)
    # Within each stamp, not across them: every cutout's sky sits at its own
    # level, so pooled over the batch the floored sky is *wider* than the
    # unfloored one, which shares ``log(s * log 2)``.
    def sky_width(b):
        flat = np.sort(b.reshape(len(b), -1), axis=1)
        return np.median(flat[:, : flat.shape[1] // 2].std(axis=1))

    assert sky_width(x) < sky_width(plain)

    # The typical floor, in the arithmetic the vendored loader repeats.
    t = on.transform
    c = t.floor_sigma * t.softening / t.softening_sigma
    assert on.input_offset == pytest.approx(
        float(transform.sky_level_at(np.float64(c))))
    assert off.input_offset == pytest.approx(transform.sky_level)
    # More noise -> higher floor -> a fixed faint flux reads higher.
    uniq = np.unique(floors)
    probe = np.asarray(transform.forward(np.zeros(uniq.size), floor=uniq))
    assert np.all(np.diff(probe) > 0), (uniq, probe)


def test_the_despeckler_takes_small_blobs_and_leaves_big_ones():
    """Size is the only thing it looks at, once a pixel is over the threshold.

    Built by hand rather than measured, because the point is the rule: a blob
    at the limit goes, one pixel larger stays, and nothing below the threshold
    is touched however small and isolated it is.
    """
    from rubin_host_prior.data import despeckle

    floor, bright = -2.0, 5.0
    im = np.full((1, 16, 16), floor, dtype=np.float32)
    im[0, 2, 2] = bright                       # 1 px
    im[0, 5, 5:9] = bright                     # 4 px, a bar
    im[0, 9, 2:7] = bright                     # 5 px, one over
    im[0, 12:14, 12:14] = bright               # 4 px, a square
    im[0, 0, 15] = 0.0                         # lit but under the threshold

    out, rep = despeckle(im, threshold=1.0, fill=floor, max_pixels=4)
    assert out[0, 2, 2] == floor               # the single pixel
    assert (out[0, 5, 5:9] == floor).all()     # the bar of four
    assert (out[0, 12:14, 12:14] == floor).all()
    assert (out[0, 9, 2:7] == bright).all()    # five survives
    assert out[0, 0, 15] == 0.0                # never a candidate
    assert rep["n_blobs"] == 4
    assert rep["n_blobs_removed"] == 3
    assert rep["n_pixels_removed"] == 1 + 4 + 4
    # It does not modify its input.
    assert im[0, 2, 2] == bright


def test_the_despeckler_counts_diagonal_neighbours_as_one_blob():
    """Eight-connectivity, which is the conservative reading: a diagonal pair
    is one blob of two rather than two blobs of one, so *fewer* things fall
    under the size limit."""
    from rubin_host_prior.data import despeckle

    im = np.full((1, 12, 12), -2.0, dtype=np.float32)
    for i in range(5):                          # a diagonal chain of five
        im[0, 3 + i, 3 + i] = 5.0
    out, rep = despeckle(im, threshold=1.0, fill=-2.0, max_pixels=4)
    assert rep["n_blobs"] == 1
    assert rep["n_pixels_removed"] == 0
    np.testing.assert_array_equal(out, im)


def test_the_despeckler_thresholds_and_fills_each_stamp_at_its_own_level():
    """The usual call passes ``(B, 1, 1)``: every cutout is judged against its
    own sky noise and filled at its own sky level, the same way the floor is.
    """
    from rubin_host_prior.data import despeckle

    im = np.zeros((2, 10, 10), dtype=np.float32)
    im[0] = -2.0
    im[1] = -1.0
    im[0, 4, 4] = 3.0
    im[1, 4, 4] = 3.0
    thr = np.array([1.0, 9.0], dtype=np.float32)[:, None, None]
    fill = np.array([-2.0, -1.0], dtype=np.float32)[:, None, None]

    out, rep = despeckle(im, thr, fill, max_pixels=4)
    assert out[0, 4, 4] == -2.0          # over its threshold, removed, own fill
    assert out[1, 4, 4] == 3.0           # under its threshold, kept
    assert rep["n_pixels_removed"] == 1


def test_the_despeckler_agrees_with_scipys_labelling_on_random_fields():
    """The rule stated independently: a pixel goes iff ``ndimage.label`` says
    its component is small enough.  Guards the bookkeeping -- the background
    label, the size histogram, the per-stamp fill -- against a reshuffle."""
    from scipy import ndimage

    from rubin_host_prior.data import despeckle

    rng = np.random.default_rng(0)
    im = rng.normal(size=(4, 48, 48)).astype(np.float32)
    for max_pixels in (1, 4, 9):
        out, _ = despeckle(im, threshold=1.5, fill=-99.0, max_pixels=max_pixels)
        for a, b in zip(im, out):
            lab, n = ndimage.label(a > 1.5, structure=np.ones((3, 3), bool))
            sizes = np.bincount(lab.ravel(), minlength=n + 1)
            small = sizes <= max_pixels
            small[0] = False
            np.testing.assert_array_equal(b == -99.0, small[lab])


def test_a_zero_limit_leaves_the_batch_exactly_alone():
    """Off is off: the same array back, not a copy that happens to match."""
    from rubin_host_prior.data import despeckle

    im = np.random.default_rng(1).normal(size=(2, 8, 8)).astype(np.float32)
    out, rep = despeckle(im, threshold=-10.0, fill=0.0, max_pixels=0)
    assert out is im
    assert rep["n_pixels_removed"] == 0


def test_the_loader_despeckles_after_the_map(shard_dir):
    """End to end, and in the one place the chain is applied -- so the
    transform figure shows what the network is handed rather than a cleaner
    picture of it.

    What it removes has to come off the *faint* end: the blobs are defined by
    a threshold in sky noise, so the bright end of the histogram cannot move.
    """
    import dataclasses

    ss, on = _measured_config(shard_dir)
    on.transform = dataclasses.replace(on.transform, despeckle_max_pixels=4,
                                       despeckle_sigma=2.0,
                                       sky_smooth_pixels=0.0)
    off = dataclasses.replace(on)
    off.transform = dataclasses.replace(on.transform, despeckle_max_pixels=0)

    def batch(cfg):
        ds = PatchDataset.from_shards(
            ss, cfg, LogFluxTransform.from_config(cfg.transform),
            max_in_memory_gb=16.0)
        try:
            b = ds.make_batch(np.arange(min(16, len(ds))),
                              rng=np.random.default_rng(0), augment=False)
            return b[:, 0], dict(ds._last_despeckle)
        finally:
            ds.close()

    plain, plain_rep = batch(off)
    clean, rep = batch(on)
    assert plain_rep["n_pixels_removed"] == 0
    assert rep["n_pixels_removed"] > 0
    assert rep["n_blobs_removed"] <= rep["n_blobs"]

    moved = plain != clean
    assert moved.any()
    # Every change is downward, and onto one of the per-stamp sky levels.
    assert (clean[moved] < plain[moved]).all()
    assert len(np.unique(clean[moved])) <= len(plain)
    # The bright end is untouched: the threshold is a few sigma of sky.
    assert clean.max() == plain.max()
    assert np.percentile(clean, 99.9) == pytest.approx(
        np.percentile(plain, 99.9), rel=1e-6)
