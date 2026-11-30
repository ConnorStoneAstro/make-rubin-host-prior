"""Euclid extraction: the tile-major walk end to end, on a tile made here.

No network.  The archive is three functions -- which tiles exist, which hosts
a tile holds, fetch its files -- and the walk is tested with those replaced by
a small mosaic written to disk in the real layout: ADU/s with ``MAGZERO``, an
RMS map holding 1e16 where there is no data, OR-combined VIS flags.  The HTTP
pieces are tested against fake sessions, since what they get wrong (a short
transfer, a job that errors) does not show up in a happy-path run.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from rubin_host_prior.config import BANDS, Config
from rubin_host_prior.data import ShardSet
from rubin_host_prior.data.dataset import usable_rows
from rubin_host_prior.euclid import archive
from rubin_host_prior.euclid.config import (EuclidExtractionConfig,
                                            EuclidHostCuts, EuclidPatchCuts,
                                            EuclidStamps, Tiles)
from rubin_host_prior.euclid.extract import Tile, extract_patches
from rubin_host_prior.euclid.quality import (VIS_FLAGS, fill_from_neighbours,
                                             fill_small_holes, gate,
                                             replaced_noise, unknown_bits)
from rubin_host_prior.selection import Run

fits = pytest.importorskip("astropy.io.fits")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

SIDE = 900
SIZE = 128
MAGZERO = 24.5
TO_NJY = 10 ** ((31.4 - MAGZERO) / 2.5)
SKY = 0.004                      # ADU/s per pixel, as on a real wide tile
TILE = 102000001
CRVAL = (60.0, -45.0)
SCALE = 0.1 / 3600.0


def _bit(name):
    return 1 << VIS_FLAGS[name]


def _header():
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CUNIT1"], h["CUNIT2"] = "deg", "deg"
    h["CRVAL1"], h["CRVAL2"] = CRVAL
    h["CRPIX1"], h["CRPIX2"] = SIDE / 2, SIDE / 2
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -SCALE, 0.0, 0.0, SCALE
    h["MAGZERO"] = MAGZERO
    h["BUNIT"] = "ADU/s"
    h["RESAMPT1"] = "BILINEAR"
    return h


def _sky(x, y):
    """Sky position of 0-based pixel (x, y), through the same header."""
    from astropy.wcs import WCS

    ra, dec = WCS(_header()).all_pix2world(x, y, 0)
    return float(ra), float(dec)


#: Hosts by 0-based pixel centre.  The last three are there to be rejected.
GOOD = [(200, 200), (450, 300), (300, 650), (700, 500)]
SATURATED = (600, 750)
EDGE = (30, 450)
LONE_HOLE = (205, 230)           # inside the first good host's stamp


def _write_tile(directory, rng):
    yy, xx = np.mgrid[:SIDE, :SIDE]
    image = rng.normal(0.0, SKY, (SIDE, SIDE))
    for x, y in GOOD + [SATURATED, EDGE]:
        image += 2.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 6.0 ** 2))
    rms = np.full((SIDE, SIDE), SKY)
    flags = np.zeros((SIDE, SIDE), dtype=np.int32)
    flags[rng.random((SIDE, SIDE)) < 0.2] |= _bit("COSMIC")
    flags[image > 5 * SKY] |= _bit("OBJECTS")

    # A saturated star beside one host: a flagged core with no data in it.
    sx, sy = SATURATED[0] + 30, SATURATED[1]
    core = (xx - sx) ** 2 + (yy - sy) ** 2 < 7 ** 2
    flags[core] |= _bit("SAT")
    hole = (xx - sx) ** 2 + (yy - sy) ** 2 < 4 ** 2
    image[hole], rms[hole] = 0.0, 1e16
    # And a lone pixel that took a cosmic ray in every exposure.
    image[LONE_HOLE[1], LONE_HOLE[0]] = 0.0
    rms[LONE_HOLE[1], LONE_HOLE[0]] = 1e16

    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for plane, data in (("image", image.astype(">f4")), ("rms", rms.astype(">f4")),
                        ("flag", flags)):
        paths[plane] = directory / f"{plane}.fits"
        fits.PrimaryHDU(data, header=_header()).writeto(paths[plane])
    return paths, image


def _hosts(points, first_id=1):
    rows = []
    for k, (x, y) in enumerate(points):
        ra, dec = _sky(x, y)
        rows.append({"object_id": first_id + k, "right_ascension": ra,
                     "declination": dec, "tile_index": TILE,
                     "flux_vis_sersic": 100.0, "point_like_prob": 0.0,
                     "det_quality_flag": 0})
    return pd.DataFrame(rows)


@pytest.fixture
def fake_archive(tmp_path, monkeypatch):
    """The three archive calls, answered from a tile written under tmp_path."""
    rng = np.random.default_rng(3)
    cache = tmp_path / "cache"
    state = {"hosts": _hosts(GOOD + [SATURATED, EDGE]), "downloads": 0,
             "cache": cache, "tiles": [TILE]}

    def tile_table(survey, session=None):
        return pd.DataFrame([{"tile_index": t, "ra": CRVAL[0], "dec": CRVAL[1],
                              "release_name": "DR1_R2", "zero_point": MAGZERO,
                              "image_file": "image.fits", "rms_file": "rms.fits",
                              "flag_file": "flag.fits"} for t in state["tiles"]])

    def fetch_tile(row, cache_dir, session=None):
        state["downloads"] += 1
        paths, state["image"] = _write_tile(
            cache_dir / str(int(row["tile_index"])), rng)
        return paths

    monkeypatch.setattr(archive, "tile_table", tile_table)
    monkeypatch.setattr(archive, "tile_hosts",
                        lambda tile, survey, cuts, session=None: state["hosts"])
    monkeypatch.setattr(archive, "fetch_tile", fetch_tile)
    monkeypatch.setattr(archive, "new_session", lambda: None)
    return state


def _config(tmp_path, state, **tiles):
    return EuclidExtractionConfig(
        out=str(tmp_path / "out"),
        tiles=Tiles(cache_dir=str(state["cache"]), **tiles),
        stamps=EuclidStamps(native_size=SIZE, patches_per_shard=3),
        run=Run(n_stamps=None, seed=0),
    )


# -- the walk ---------------------------------------------------------------


def test_the_walk_writes_centred_stamps_in_njy(tmp_path, fake_archive):
    summary = extract_patches(_config(tmp_path, fake_archive))

    assert summary["counts"]["stamps_accepted"] == len(GOOD)
    shards = ShardSet.from_dir(tmp_path / "out" / "shards")
    assert len(shards) == len(GOOD)
    assert shards.bands == ("vis",)
    assert shards.band_counts()["vis"] == len(GOOD)
    assert set(shards.meta["band_idx"]) == {BANDS.index("vis")}
    assert set(shards.meta["tract"]) == {TILE}
    np.testing.assert_allclose(shards.meta["pixel_scale"], 0.1, rtol=1e-4)
    # The RMS map's median, converted with the image's own zero point.
    np.testing.assert_allclose(shards.meta["sky_noise"], SKY * TO_NJY, rtol=1e-5)

    images = shards.load()
    for k in range(len(shards)):
        # The stamp is the tile's pixels at the recorded origin, times the
        # zero-point factor and nothing else.
        y0, x0 = int(shards.meta["y0"][k]), int(shards.meta["x0"][k])
        expected = fake_archive["image"][y0:y0 + SIZE, x0:x0 + SIZE] * TO_NJY
        same = expected != 0                 # the filled hole is the exception
        np.testing.assert_allclose(images[k][same], expected[same], rtol=1e-5)
        # And the host is in the middle of it.
        peak = np.unravel_index(np.argmax(images[k]), images[k].shape)
        assert abs(peak[0] - SIZE // 2) <= 2 and abs(peak[1] - SIZE // 2) <= 2


def test_every_attempt_is_in_the_manifest_with_its_reason(tmp_path, fake_archive):
    extract_patches(_config(tmp_path, fake_archive))
    man = pd.read_parquet(tmp_path / "out" / "manifest.parquet")

    assert len(man) == len(GOOD) + 2
    by_id = man.set_index("host_id")
    saturated, edge = len(GOOD) + 1, len(GOOD) + 2
    assert by_id.loc[edge, "reasons"] == "off_the_tile"
    reasons = by_id.loc[saturated, "reasons"]
    assert "saturated_core:" in reasons and "no_data:" in reasons
    assert (by_id.loc[list(range(1, len(GOOD) + 1)), "status"] == "accepted").all()
    # The OR-combined cosmic-ray plane is recorded and is not a reason.
    assert (man["diag_frac_COSMIC"].dropna() > 0.1).all()
    assert not man["reasons"].fillna("").str.contains("COSMIC").any()


def test_a_lone_hole_is_filled_and_a_saturated_core_is_not(tmp_path, fake_archive):
    summary = extract_patches(_config(tmp_path, fake_archive))
    man = pd.read_parquet(tmp_path / "out" / "manifest.parquet").set_index("host_id")

    assert man.loc[1, "diag_n_filled"] == 1
    assert man.loc[1, "diag_frac_no_data"] == 0
    assert man.loc[1, "diag_frac_SATURATED"] == 0
    assert man.loc[len(GOOD) + 1, "diag_frac_no_data"] > 0
    assert man.loc[len(GOOD) + 1, "diag_frac_SATURATED"] > 0
    assert summary["counts"]["stamps_with_holes_filled"] == 1
    assert summary["counts"]["stamps_with_a_ghost_filled"] == 0
    images = ShardSet.from_dir(tmp_path / "out" / "shards").load()
    assert not (images == 0).any()


def test_the_loader_reads_the_set_with_its_manifest_cuts_on(tmp_path, fake_archive):
    """``usable_rows`` joins the manifest on (host_id, band name) and reads the
    saturation and interpolation fractions under Rubin's column names."""
    extract_patches(_config(tmp_path, fake_archive))
    shards = ShardSet.from_dir(tmp_path / "out" / "shards")
    config = Config()
    assert config.patch.max_frac_saturated is not None
    # Lift the interpolation limit, whatever it is, so the test is about the
    # join and not about how much of a small stamp one filled hole is.
    config.patch.max_frac_interpolated = 1.0
    assert len(usable_rows(shards, config)) == len(GOOD)


def test_object_ids_reach_the_manifest_and_the_shards_exactly(tmp_path, fake_archive):
    """Euclid's ids are 6e17, past what a float64 holds: a row read back as
    floats rounds them to the nearest 128."""
    first = -605731725452271075
    assert int(float(first)) != first
    fake_archive["hosts"] = _hosts(GOOD, first_id=first)
    extract_patches(_config(tmp_path, fake_archive))

    want = {first + k for k in range(len(GOOD))}
    man = pd.read_parquet(tmp_path / "out" / "manifest.parquet")
    assert {int(v) for v in man["host_id"]} == want
    shards = ShardSet.from_dir(tmp_path / "out" / "shards")
    assert {int(v) for v in shards.meta["host_id"]} == want
    hosts = pd.read_parquet(tmp_path / "out" / "hosts.parquet")
    assert {int(v) for v in hosts["object_id"]} == want


def test_the_tile_is_deleted_unless_kept(tmp_path, fake_archive):
    extract_patches(_config(tmp_path, fake_archive))
    assert not (fake_archive["cache"] / str(TILE)).exists()

    config = _config(tmp_path, fake_archive, keep=True)
    config.out = str(tmp_path / "kept")
    extract_patches(config)
    assert (fake_archive["cache"] / str(TILE) / "image.fits").exists()


def test_the_walk_stops_at_the_target_and_skips_empty_tiles(tmp_path, fake_archive):
    config = _config(tmp_path, fake_archive)
    config.run.n_stamps = 2
    assert extract_patches(config)["counts"]["stamps_accepted"] == 2

    fake_archive["hosts"] = fake_archive["hosts"].iloc[:0]
    fake_archive["downloads"] = 0
    config.out = str(tmp_path / "empty")
    summary = extract_patches(config)
    assert fake_archive["downloads"] == 0
    assert summary["counts"]["tiles_downloaded"] == 0


def test_a_host_in_two_tiles_is_cut_once(tmp_path, fake_archive):
    """Tiles overlap and each has its own catalogue, so a galaxy in the overlap
    is listed by both.  Here the second tile lists nothing else, and so is
    never downloaded."""
    fake_archive["tiles"] = [TILE, TILE + 1]
    fake_archive["hosts"] = _hosts(GOOD[:2])
    summary = extract_patches(_config(tmp_path, fake_archive))
    assert summary["counts"]["stamps_accepted"] == 2
    assert summary["counts"]["hosts_dropped_as_duplicates"] == 2
    assert fake_archive["downloads"] == 1


def test_positions_that_miss_their_galaxies_end_the_run(tmp_path, fake_archive):
    """A wrong pixel convention cuts sky without raising anything."""
    rng = np.random.default_rng(0)
    empty = [(int(x), int(y)) for x, y in rng.integers(100, 180, (25, 2))
             if (x - 200) ** 2 + (y - 200) ** 2 > 40 ** 2]
    fake_archive["hosts"] = _hosts(empty)
    config = _config(tmp_path, fake_archive)
    config.hosts.dedupe_radius_arcsec = 0.0
    with pytest.raises(RuntimeError, match="empty centre"):
        extract_patches(config)


def test_an_explicit_tile_that_is_not_usable_is_refused(tmp_path, fake_archive):
    with pytest.raises(ValueError, match="not usable"):
        extract_patches(_config(tmp_path, fake_archive, indices=[999]))


def test_a_truncated_plane_is_refused(tmp_path):
    paths, _ = _write_tile(tmp_path / "t", np.random.default_rng(0))
    data = paths["rms"].read_bytes()
    paths["rms"].write_bytes(data[:len(data) // 2])
    with pytest.raises(RuntimeError, match="Delete it"):
        Tile(paths)


# -- the gate ---------------------------------------------------------------


def _cuts(**kw):
    """Explicit tolerances, so these tests say what they assume."""
    base = dict(max_plane_fraction={"GHOST": 0.001}, max_inner_plane_fraction={},
                inner_fraction=0.34, max_saturated_core=0.0, fill_holes_up_to=4,
                max_no_data=0.0, max_inner_no_data=0.0, ghost_fill_sigma=1.5,
                max_ghost_fill=0.1, max_variance_step=None,
                min_centre_sigma=None, max_peaks=None)
    base.update(kw)
    return dict(EuclidPatchCuts(**base).gate_kwargs(),
                rng=np.random.default_rng(0))


def _stamp(rng, n=64):
    return (rng.normal(0, 1, (n, n)).astype(np.float32),
            np.ones((n, n), np.float32), np.zeros((n, n), np.int32))


def test_small_holes_are_filled_from_their_neighbours_and_large_ones_left():
    image = np.full((20, 20), 5.0, np.float32)
    hole = np.zeros((20, 20), bool)
    hole[3, 3] = True                     # one pixel
    hole[10:12, 10:12] = True             # four
    hole[15:18, 2:5] = True               # nine: over the limit
    image[hole] = 0.0
    out, filled = fill_small_holes(image, hole, 4)

    assert filled.sum() == 5
    np.testing.assert_allclose(out[3, 3], 5.0)
    np.testing.assert_allclose(out[10:12, 10:12], 5.0)
    assert (out[15:18, 2:5] == 0).all() and not filled[15:18, 2:5].any()
    assert image[3, 3] == 0               # the input is not modified
    # Off, it fills nothing.
    assert not fill_small_holes(image, hole, 0)[1].any()
    # A hole touching ``keep`` is left whatever its size.
    keep = np.zeros((20, 20), bool)
    keep[3, 3] = True
    out, filled = fill_small_holes(image, hole, 4, keep=keep)
    assert out[3, 3] == 0 and filled.sum() == 4


def test_a_fill_uses_only_valid_pixels_however_far_they_are():
    image = np.full((40, 40), 3.0, np.float32)
    mask = np.zeros((40, 40), bool)
    mask[:, 10:30] = True                 # wider than a width-1 kernel reaches
    image[mask] = -50.0
    bad = np.zeros((40, 40), bool)
    bad[:, 9] = True                      # a neighbour that must not be used
    image[bad] = 1e6
    out = fill_from_neighbours(image, mask, 1.0, valid=~bad)
    np.testing.assert_allclose(out[mask], 3.0, rtol=1e-5)
    assert (out[~mask] == image[~mask]).all()


def test_the_gate_counts_only_what_the_fill_left():
    image, rms, flags = _stamp(np.random.default_rng(0))
    rms[5, 5] = 1e16
    image[5, 5] = 0.0
    out, reasons, diag = gate(image, rms, flags, **_cuts())
    assert not reasons and diag["n_filled"] == 1 and out[5, 5] != 0
    assert diag["sky_noise"] == 1.0       # the 1e16 does not reach the median

    rms[20:30, 20:30] = 1e16
    _, reasons, diag = gate(image, rms, flags, **_cuts())
    assert any(r.startswith("no_data") for r in reasons)
    assert diag["frac_no_data"] == pytest.approx(100 / 64 ** 2)


def test_the_gate_applies_plane_tolerances_by_name():
    image, rms, flags = _stamp(np.random.default_rng(0))
    flags[:8, :8] |= _bit("GHOST")
    flags[::2] |= _bit("COSMIC")
    _, reasons, diag = gate(image, rms, flags, **_cuts())
    assert [r.split(":")[0] for r in reasons] == ["GHOST"]
    assert diag["frac_COSMIC"] == 0.5
    assert diag["frac_GHOST"] == pytest.approx(64 / 64 ** 2)
    # Loosened, the same stamp passes.
    loose = _cuts(max_plane_fraction={"GHOST": 0.5})
    assert not gate(image, rms, flags, **loose)[1]


def test_a_saturated_core_is_a_hole_with_the_saturation_flag_in_it():
    """The SAT plane alone is cosmic rays that the stack rejected; a hole
    alone is a cosmic ray in every exposure.  Only both together is a star."""
    cuts = _cuts(fill_holes_up_to=40)
    image, rms, flags = _stamp(np.random.default_rng(0))
    flags[40:50, 40:50] |= _bit("SAT")              # flagged, with data
    rms[10:12, 10:13] = 1e16                         # a hole, not flagged
    image[10:12, 10:13] = 0.0
    out, reasons, diag = gate(image, rms, flags, **cuts)
    assert not reasons
    assert diag["frac_SAT"] == pytest.approx(100 / 64 ** 2)
    assert diag["frac_SATURATED"] == 0 and diag["n_filled"] == 6
    assert (out[10:12, 10:13] != 0).all()

    # The same hole with the flag on it is a core: smaller than the fill
    # limit, and still not filled.
    flags[10:12, 10:13] |= _bit("SAT")
    out, reasons, diag = gate(image, rms, flags, **cuts)
    assert [r.split(":")[0] for r in reasons] == ["saturated_core", "no_data"]
    assert diag["frac_SATURATED"] == pytest.approx(6 / 64 ** 2)
    assert diag["n_filled"] == 0 and (out[10:12, 10:13] == 0).all()


def _ghost_stamp(n=96):
    """Sky with a flagged line eight pixels wide down it, dark over rows
    20-59 and harmless elsewhere; and a dark patch that carries no flag."""
    rng = np.random.default_rng(1)
    image = rng.normal(0, 0.7, (n, n)).astype(np.float32)
    rms = np.ones((n, n), np.float32)
    flags = np.zeros((n, n), np.int32)
    flags[:, 40:48] |= _bit("SATXTALKGHOST")
    dark = np.zeros((n, n), bool)
    dark[20:60, 41:47] = True
    image[dark] -= 4.0
    image[70:80, 70:80] -= 4.0
    return image, rms, flags, dark


def test_the_dark_part_of_a_crosstalk_ghost_is_filled_and_no_more():
    image, rms, flags, dark = _ghost_stamp()
    out, reasons, diag = gate(image, rms, flags, **_cuts())
    changed = out != image

    assert not reasons
    assert changed[dark].all()
    # Only flagged pixels, and only near the dark stretch: the rest of the
    # line is sky and is left as sky.
    assert not changed[:, :40].any() and not changed[:, 48:].any()
    assert not changed[:15].any() and not changed[65:].any()
    assert diag["n_ghost_filled"] == changed.sum()
    assert diag["frac_INTERPOLATED"] == pytest.approx(changed.mean())
    # Filled from the sky either side and given its noise back, so it is sky
    # again: the mean alone would have a scatter of about 0.1.
    assert abs(out[dark].mean()) < 0.2 and 0.5 < out[dark].std() < 0.9
    # The draw is the generator's: the same one gives the same stamp.
    np.testing.assert_array_equal(out, gate(image, rms, flags, **_cuts())[0])
    # Dark without the flag is not a ghost.
    np.testing.assert_array_equal(out[70:80, 70:80], image[70:80, 70:80])


def test_replaced_pixels_get_the_noise_of_the_resampled_mosaic():
    """Two thirds of the RMS map beside them, correlated at a quarter with the
    next pixel along an axis and not at all two along."""
    n = 200
    rms = np.full((n, n), 3.0, np.float32)
    rms[:, 100:] = 6.0                    # a strip covered by fewer exposures
    replaced = np.zeros((n, n), bool)
    replaced[20:180, 20:80] = True
    replaced[20:180, 120:180] = True
    rms[replaced] = 1e16                  # what the map says in a hole
    valid = np.ones((n, n), bool)
    valid[:, 95:105] = False

    noise = np.zeros((n, n), np.float32)
    noise[replaced] = replaced_noise(rms, replaced, valid,
                                     np.random.default_rng(3))
    left, right = noise[20:180, 20:80], noise[20:180, 120:180]
    assert left.std() == pytest.approx(2.0, rel=0.05)
    assert right.std() == pytest.approx(4.0, rel=0.05)
    assert abs(left.mean()) < 0.1

    def corr(a, b):
        return np.corrcoef(a.ravel(), b.ravel())[0, 1]
    assert corr(left[:, 1:], left[:, :-1]) == pytest.approx(0.25, abs=0.03)
    assert corr(left[1:], left[:-1]) == pytest.approx(0.25, abs=0.03)
    assert abs(corr(left[:, 2:], left[:, :-2])) < 0.03

    # Nothing valid to take a level from: no noise, rather than 1e16 of it.
    assert not replaced_noise(rms, replaced, np.zeros((n, n), bool),
                              np.random.default_rng(3)).any()


def test_a_ghost_can_be_left_alone_or_made_a_rejection():
    image, rms, flags, dark = _ghost_stamp()
    out, reasons, diag = gate(image, rms, flags, **_cuts(ghost_fill_sigma=None))
    assert not reasons and diag["n_ghost_filled"] == 0
    np.testing.assert_array_equal(out, image)

    out, reasons, diag = gate(image, rms, flags, **_cuts(max_ghost_fill=0.0))
    assert [r.split(":")[0] for r in reasons] == ["crosstalk_ghost"]
    assert diag["n_ghost_filled"] >= dark.sum()
    np.testing.assert_array_equal(out, image)        # rejected, so not mended

    # A flagged line with nothing dark under it costs nothing.
    quiet = np.random.default_rng(2).normal(0, 0.7, image.shape).astype(np.float32)
    out, reasons, diag = gate(quiet, rms, flags, **_cuts(max_ghost_fill=0.0))
    assert not reasons and diag["n_ghost_filled"] == 0


def test_the_gate_refuses_names_and_bits_it_does_not_know():
    image, rms, flags = _stamp(np.random.default_rng(0))
    with pytest.raises(ValueError, match="not VIS flag names"):
        gate(image, rms, flags, **_cuts(max_plane_fraction={"SATURATED": 0.1}))
    with pytest.raises(ValueError, match="real sources"):
        gate(image, rms, flags, **_cuts(max_plane_fraction={"OBJECTS": 0.1}))
    flags[0, 0] = 1 << 27
    assert unknown_bits(flags) == 1 << 27
    with pytest.raises(ValueError, match=r"bit\(s\) \[27\]"):
        gate(image, rms, flags, **_cuts())


# -- the catalogue ----------------------------------------------------------


def test_the_host_cuts_reach_the_adql():
    cuts = EuclidHostCuts(max_mag=20.0, min_mag=12.0, min_reff_arcsec=1.5,
                          max_reff_arcsec=40.0, max_sersic_index=None,
                          max_spurious_prob=0.3)
    q = archive.host_adql(7, "deep", cuts)
    assert "dr1.mer_catalogue_deep_survey" in q and "dr1.mer_morphology_deep_survey" in q
    assert "c.tile_index = 7" in q
    assert "c.flux_vis_sersic >= 36.3078" in q          # 20.0 mag in uJy
    assert "m.sersic_sersic_vis_radius >= 1.5" in q
    assert "m.sersic_sersic_vis_radius <= 40" in q
    assert "c.spurious_prob <= 0.3" in q
    assert "sersic_sersic_vis_index <=" not in q


def test_a_missing_point_like_probability_passes_and_quality_bits_do_not():
    table = pd.DataFrame({
        "object_id": [1, 2, 3, 4, 5],
        "point_like_prob": [0.0, np.nan, 0.9, 0.0, 0.0],
        "det_quality_flag": [0, 2, 0, 4, 2 | 128],
    })
    cuts = EuclidHostCuts(max_point_like_prob=0.5,
                          reject_quality=("saturated", "vis_star_mask"))
    assert list(archive.select_hosts(table, cuts)["det_quality_flag"]) == [0, 2]


def _campaign(tmp_path, state, monkeypatch, n_tiles=5):
    """A config over ``n_tiles`` tiles whose hosts have ids of their own, as
    the catalogue's do: each object belongs to one tile."""
    state["tiles"] = [TILE + k for k in range(n_tiles)]

    def tile_hosts(tile, survey, cuts, session=None):
        hosts = state["hosts"].copy()
        hosts["object_id"] += 1000 * (tile - TILE)
        return hosts

    monkeypatch.setattr(archive, "tile_hosts", tile_hosts)
    config = _config(tmp_path, state)
    # The fake tiles are one piece of sky under five names.
    config.hosts = dataclasses.replace(config.hosts, dedupe_radius_arcsec=0.0)
    return config


def test_parts_take_whole_tiles_and_between_them_every_tile(
        tmp_path, fake_archive, monkeypatch):
    config = _campaign(tmp_path, fake_archive, monkeypatch)
    whole = extract_patches(config)
    order = [t["tile_index"] for t in whole["tiles"]]
    assert sorted(order) == fake_archive["tiles"]

    parts = [extract_patches(config, part=(k, 2)) for k in range(2)]
    # Positions k, k+n, ... of the one shuffled order, which the seed fixes.
    assert [t["tile_index"] for t in parts[0]["tiles"]] == order[0::2]
    assert [t["tile_index"] for t in parts[1]["tiles"]] == order[1::2]
    assert [p["counts"]["tiles_available"] for p in parts] == [3, 2]
    assert [p["counts"]["part"] for p in parts] == [[0, 2], [1, 2]]

    # Each writes under its own directory, and the same stamps as one job.
    ids = []
    for k in range(2):
        man = pd.read_parquet(tmp_path / "out" / "parts" / str(k) / "manifest.parquet")
        ids += man.loc[man["status"] == "accepted", "host_id"].tolist()
    one = pd.read_parquet(tmp_path / "out" / "manifest.parquet")
    assert sorted(ids) == sorted(one.loc[one["status"] == "accepted", "host_id"])
    assert len(ids) == len(set(ids)) == 5 * len(GOOD)


def test_a_part_takes_its_share_of_the_stamps(tmp_path, fake_archive, monkeypatch):
    config = _campaign(tmp_path, fake_archive, monkeypatch)
    config.run = dataclasses.replace(config.run, n_stamps=5)
    counts = [extract_patches(config, part=(k, 2))["counts"] for k in range(2)]
    assert [c["stamps_requested"] for c in counts] == [3, 3]
    assert [c["stamps_accepted"] for c in counts] == [3, 3]

    with pytest.raises(RuntimeError, match="got no tiles"):
        extract_patches(config, part=(5, 6))
    with pytest.raises(ValueError, match="0 <= k < n"):
        extract_patches(config, part=(2, 2))


def test_merged_parts_are_a_set_the_loader_reads(tmp_path, fake_archive, monkeypatch):
    """``merge_parts.py`` is the DP2 extractor's and needs to know nothing
    about where the parts came from."""
    import importlib.util

    config = _campaign(tmp_path, fake_archive, monkeypatch)
    for k in range(2):
        extract_patches(config, part=(k, 2))
    spec = importlib.util.spec_from_file_location(
        "merge_parts",
        Path(__file__).resolve().parent.parent / "scripts" / "merge_parts.py")
    merge_parts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge_parts)
    merged = merge_parts.merge(tmp_path / "out", repack=8)

    assert merged["counts"]["stamps_accepted"] == 5 * len(GOOD)
    assert merged["counts"]["tiles_available"] == 5
    shards = ShardSet.from_dir(tmp_path / "out" / "shards")
    assert len(shards) == 5 * len(GOOD)
    assert shards.attrs["survey"] == "wide"
    loader = Config()
    loader.patch.max_frac_interpolated = 1.0
    assert len(usable_rows(shards, loader)) == 5 * len(GOOD)


def test_hosts_come_back_in_one_order_whatever_the_archive_sent():
    """The archive keeps no row order between two runs of one query, and the
    walk shuffles what it is given with the run's seed."""
    table = pd.DataFrame({"object_id": [5, -3, 9, 1],
                          "point_like_prob": [0.0] * 4,
                          "det_quality_flag": [0] * 4})
    cuts = EuclidHostCuts()
    a = archive.select_hosts(table, cuts)
    b = archive.select_hosts(table.iloc[::-1], cuts)
    assert list(a["object_id"]) == list(b["object_id"]) == [-3, 1, 5, 9]
    with pytest.raises(ValueError, match="unknown name"):
        EuclidHostCuts(reject_quality=("satureted",))


def test_one_mosaic_per_tile_takes_the_latest_release_and_drops_the_ambiguous():
    table = pd.DataFrame({
        "tile_index":   [1, 1, 2, 3, 3, 3],
        "release_name": ["DR1_R1", "DR1_R2", "DR1_R1", "DR1_R2", "DR1_R2", "DR1_R1"],
        "image_file":   ["a", "b", "c", "d", "e", "f"],
    })
    kept = archive.one_mosaic_per_tile(table)
    assert list(kept["tile_index"]) == [1, 2]
    assert list(kept["image_file"]) == ["b", "c"]


def test_tiles_in_cone_measures_on_the_sphere():
    table = pd.DataFrame({"ra": [60.0, 61.0, 60.0], "dec": [-45.0, -45.0, -46.5]})
    # One degree of RA at dec -45 is 0.71 deg on the sky.
    assert len(archive.tiles_in_cone(table, 60.0, -45.0, 0.8)) == 2


# -- the wire ---------------------------------------------------------------


class _Response:
    def __init__(self, status=200, text="", headers=None, body=b""):
        self.status_code, self.text, self.headers = status, text, headers or {}
        self._body = body

    def raise_for_status(self):
        assert self.status_code == 200

    def iter_content(self, chunk):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_run_adql_follows_the_job_to_its_result(monkeypatch):
    monkeypatch.setattr(archive, "_POLL_SECONDS", 0.0)
    phases = iter(["QUEUED", "EXECUTING", "COMPLETED"])

    class Session:
        def post(self, url, **kw):
            assert url.endswith("/async") and kw["data"]["FORMAT"] == "csv"
            return _Response(303, headers={"Location": "https://tap/job/1"})

        def get(self, url, **kw):
            if url.endswith("/phase"):
                return _Response(text=next(phases))
            assert url == "https://tap/job/1/results/result"
            return _Response(text="tile_index,n\n5,2\n")

    table = archive.run_adql("SELECT 1", session=Session())
    assert table.to_dict("list") == {"tile_index": [5], "n": [2]}


def test_run_adql_reports_a_failed_job(monkeypatch):
    class Session:
        def post(self, url, **kw):
            return _Response(303, headers={"Location": "https://tap/job/1"})

        def get(self, url, **kw):
            return _Response(text="ERROR" if url.endswith("/phase")
                             else "no such column")

    with pytest.raises(RuntimeError, match="no such column"):
        archive.run_adql("SELECT nope", session=Session())


def test_download_reuses_a_complete_file_and_refuses_a_short_transfer(tmp_path):
    class Session:
        def __init__(self, body, length):
            self.body, self.length, self.calls = body, length, 0

        def get(self, url, **kw):
            self.calls += 1
            return _Response(headers={"Content-Length": str(self.length)},
                             body=self.body)

    dest = tmp_path / "t" / "plane.fits"
    assert archive.download("https://x/plane.fits", dest,
                            Session(b"abcdef", 6)).read_bytes() == b"abcdef"
    # A complete copy is not rewritten.
    archive.download("https://x/plane.fits", dest, Session(b"zzzzzz", 6))
    assert dest.read_bytes() == b"abcdef"
    # A transfer that stops early is tried again, and if it keeps stopping
    # leaves nothing that looks like a file.
    short = tmp_path / "t" / "short.fits"
    session = Session(b"abc", 6)
    with pytest.raises(RuntimeError, match="cut short"):
        archive.download("https://x/short.fits", short, session)
    assert session.calls == archive._ATTEMPTS
    assert not short.exists() and not list(short.parent.glob("*.part"))


# -- the config -------------------------------------------------------------


def test_the_config_refuses_what_it_does_not_recognise(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text("survey: wide\nhosts:\n  max_magnitude: 20\n")
    with pytest.raises(ValueError, match="max_magnitude"):
        EuclidExtractionConfig.load(path)
    path.write_text("survey: medium\n")
    with pytest.raises(ValueError, match="survey must be one of"):
        EuclidExtractionConfig.load(path)
    path.write_text("tiles:\n  ra: 60.0\n")
    with pytest.raises(ValueError, match="go together"):
        EuclidExtractionConfig.load(path)

    monkeypatch.delenv("PSCRATCH", raising=False)
    with pytest.raises(RuntimeError, match="PSCRATCH"):
        Tiles().resolved_cache_dir()
    monkeypatch.setenv("PSCRATCH", "/scratch/me")
    assert str(Tiles().resolved_cache_dir()) == "/scratch/me/euclid_tiles"


def test_the_shipped_config_loads():
    root = Path(__file__).resolve().parent.parent
    for name in ("euclid_extraction.yaml", "euclid_extraction_deep.yaml"):
        config = EuclidExtractionConfig.load(root / name)
        assert config.patches.gate_kwargs()
        assert json.dumps(config.describe())
