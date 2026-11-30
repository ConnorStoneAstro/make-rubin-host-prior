"""Build a training set of host-galaxy cutouts from Euclid DR1 VIS mosaics.

The same shards as ``rubin.extract`` writes, from a different sky: download a
MER tile, cut a stamp around every host in it, delete the tile.  Needs astropy
and requests and nothing else -- no LSST stack, no token.

**The shape of a run.**  Tile-major, because the unit of cost is the tile: its
three planes are 4.4 GB to move and cost the same for one host or three
hundred.  Tiles are walked in a shuffled order; for each, one ADQL query
returns its hosts *first*, so a tile with none is never downloaded, then the
planes are fetched, memory-mapped and sliced.

**What a stamp is.**  ``native_size`` mosaic pixels, 0.1 arcsec each, centred
on the host, as delivered:

* **nJy.**  The mosaics are in ADU/s with the zero point in ``MAGZERO``, read
  from each file -- 24.5 for VIS so far, which is 575.4 nJy per ADU/s.  The
  RMS map is in the same unit and gets the same factor.
* **Background as delivered**, ``background_restored=0`` in every shard.  It
  is subtracted twice upstream: once per exposure, which cannot be undone, and
  once on the mosaic, whose model is distributed and could be added back.
  The pipeline is tuned for arcsecond-sized galaxies and over-subtracts the
  outskirts of large ones.
* **Correlated noise.**  The mosaics are resampled bilinearly
  (``RESAMPT1``), so neighbouring pixels correlate at about 0.3; see
  ``euclid.quality`` for what that does to ``sky_noise``.
* **Two kinds of pixel replaced**: cosmic-ray holes, and the dark part of a
  crosstalk ghost, each by the mean of its neighbours plus a draw of sky
  noise.  The only edits made to pixels; ``euclid.quality``.  The draw is
  seeded by ``run.seed`` and the host's id, so a host's stamp is the same
  whatever was walked before it.

**The shard columns that are Rubin's.**  ``tract`` holds the tile index and
``x0``/``y0`` the stamp origin in that tile's 0-based pixels, so a stamp still
maps back to the sky.  ``patch`` and the cell and visit columns have no
counterpart and are left at the writer's fill.

**Splitting a campaign across jobs.**  ``part=(k, n)`` walks the tiles at
positions ``k, k+n, k+2n, ...`` of the shuffled order, takes ``n_stamps / n``
as its share, and writes to ``<out>/parts/k``; ``scripts/merge_parts.py``
puts the parts together.  Whole tiles, because the tile is the unit of cost.
The manifest is written when a run ends, so a single job that dies on its
last tile leaves shards nothing can read; split, it costs that part, which
can be run again by itself.  Parts cannot see each other's hosts and do not
need to: the catalogue gives each object to one tile (470 hosts over seven
adjacent deep tiles, none within an arcsecond of another tile's), so the
duplicate check is a guard inside a part and nothing more.

Nothing here falls back.  A file whose length is not what its header says, a
flag bit the dictionary does not name, a WCS that does not round-trip, a first
tile where no host shows a centre: each ends the run.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from ..config import BANDS
from ..data.diagnostics import AutocorrelationAccumulator
from ..data.shards import ShardWriter
from ..rubin.extract import Stopwatch, _distribution, _write_manifest, _write_table
from ..selection import AB_ZEROPOINT
from . import archive
from .config import EuclidExtractionConfig
from .quality import VIS_FLAGS, gate

log = logging.getLogger(__name__)

BAND = "vis"
DATASET_TYPE = "euclid_mer_bgsub_mosaic"

#: Maximum separation between where a stamp landed and where it was asked for.
CENTRE_TOLERANCE_ARCSEC = 0.2

#: How many stamps may come back with an empty centre before the run concludes
#: it is not cutting where the catalogue points.
CENTRE_CHECK_AFTER = 20


class Tile:
    """A tile's three planes, memory-mapped, and its WCS."""

    def __init__(self, paths: dict[str, Path]):
        from astropy.io import fits
        from astropy.wcs import WCS

        self._hdus = {}
        self.data = {}
        for plane, path in paths.items():
            hdul = fits.open(path, memmap=True, do_not_scale_image_data=True)
            hdu = hdul[0]
            h = hdu.header
            want = (len(h.tostring()) + abs(h["BITPIX"]) // 8
                    * h["NAXIS1"] * h["NAXIS2"])
            got = Path(path).stat().st_size
            # FITS pads to 2880, so the file may run a block over, never under.
            if not want <= got < want + 2880:
                raise RuntimeError(
                    f"{path} is {got} bytes and its header describes {want}. "
                    f"Delete it and run again.")
            self._hdus[plane] = hdul
            self.data[plane] = hdu.data
        header = self._hdus["image"][0].header
        self.shape = self.data["image"].shape
        for plane, d in self.data.items():
            if d.shape != self.shape:
                raise RuntimeError(
                    f"the {plane} plane is {d.shape} and the image {self.shape}; "
                    f"they are not the same mosaic.")
        if self.data["flag"].dtype.kind != "i":
            raise RuntimeError(
                f"the flag plane is {self.data['flag'].dtype}, not integer")
        self.unit = str(header.get("BUNIT", ""))
        self.zero_point = float(header["MAGZERO"])
        rms_zero = float(self._hdus["rms"][0].header["MAGZERO"])
        if rms_zero != self.zero_point:
            raise RuntimeError(
                f"image MAGZERO is {self.zero_point} and RMS MAGZERO {rms_zero}")
        #: nJy per image unit.
        self.to_njy = float(10 ** ((AB_ZEROPOINT - self.zero_point) / 2.5))
        self.resampling = str(header.get("RESAMPT1", ""))
        self.wcs = WCS(header)

    def close(self) -> None:
        self.data.clear()
        for hdul in self._hdus.values():
            hdul.close()
        self._hdus.clear()

    def sky_to_pixel(self, ra: float, dec: float) -> tuple[float, float]:
        """0-based fractional pixel ``(x, y)``."""
        x, y = self.wcs.all_world2pix(ra, dec, 0)
        return float(x), float(y)

    def pixel_to_sky(self, x: float, y: float) -> tuple[float, float]:
        ra, dec = self.wcs.all_pix2world(x, y, 0)
        return float(ra), float(dec)

    def pixel_scale(self, x: float, y: float) -> float:
        """Arcsec per pixel, by stepping one pixel through the WCS."""
        ra0, dec0 = self.pixel_to_sky(x, y)
        ra1, dec1 = self.pixel_to_sky(x + 1.0, y)
        return float(np.hypot((ra1 - ra0) * np.cos(np.deg2rad(dec0)),
                              dec1 - dec0) * 3600.0)

    def stamp(self, x: float, y: float, size: int):
        """``(image nJy, rms nJy, flags, (y0, x0))`` centred on ``(x, y)``,
        or None when the box does not fit on the tile."""
        iy, ix = int(round(y)), int(round(x))
        y0, x0 = iy - size // 2, ix - size // 2
        ny, nx = self.shape
        if y0 < 0 or x0 < 0 or y0 + size > ny or x0 + size > nx:
            return None
        box = (slice(y0, y0 + size), slice(x0, x0 + size))
        image = self.data["image"][box].astype(np.float32) * np.float32(self.to_njy)
        rms = self.data["rms"][box].astype(np.float32) * np.float32(self.to_njy)
        flags = self.data["flag"][box].astype(np.int32)
        return image, rms, flags, (y0, x0)


def choose_tiles(config: EuclidExtractionConfig, table, rng) -> "object":
    """The tiles to walk, in walking order."""
    t = config.tiles
    if t.indices is not None:
        known = set(table["tile_index"])
        missing = [i for i in t.indices if i not in known]
        if missing:
            raise ValueError(
                f"tile(s) {missing} are not usable {config.survey}-survey VIS "
                f"tiles: either not in the release under that survey, or one "
                f"of the tiles with several mosaics (see euclid.archive).")
        return table.set_index("tile_index").loc[list(t.indices)].reset_index()
    if t.radius_deg is not None:
        table = archive.tiles_in_cone(table, t.ra, t.dec, t.radius_deg)
        if not len(table):
            raise ValueError(
                f"no {config.survey}-survey tile is centred within "
                f"{t.radius_deg} deg of ({t.ra}, {t.dec})")
    return table.iloc[rng.permutation(len(table))].reset_index(drop=True)


def _new(ra, dec, seen_ra, seen_dec, radius_arcsec: float) -> np.ndarray:
    """Which of ``(ra, dec)`` are farther than the radius from every seen host."""
    keep = np.ones(len(ra), dtype=bool)
    if not len(seen_ra) or radius_arcsec <= 0:
        return keep
    sra, sdec = np.asarray(seen_ra), np.asarray(seen_dec)
    r = radius_arcsec / 3600.0
    for i in range(len(ra)):
        near = np.abs(sdec - dec[i]) < r
        if near.any():
            d = np.hypot((sra[near] - ra[i]) * np.cos(np.deg2rad(dec[i])),
                         sdec[near] - dec[i])
            keep[i] = not (d < r).any()
    return keep


def output_dir(config: EuclidExtractionConfig,
               part: tuple[int, int] | None = None) -> Path:
    """Where a run writes: ``out``, or ``out/parts/k`` for part ``k``."""
    return Path(config.out) if part is None else (
        Path(config.out) / "parts" / str(part[0]))


def extract_patches(config: EuclidExtractionConfig, session=None,
                    part: tuple[int, int] | None = None) -> dict:
    """Walk tiles until ``run.n_stamps`` cutouts are written.

    Every attempt goes into the manifest, rejections included, with the reason
    and the diagnostics; those statistics are the selection function.

    ``part=(k, n)`` runs one of ``n`` jobs of a campaign; the module docstring
    says what a part takes and where it writes.
    """
    import pandas as pd

    if part is not None and not 0 <= part[0] < part[1]:
        raise ValueError(f"part must be (k, n) with 0 <= k < n, got {part}")
    rng = np.random.default_rng(config.run.seed)
    out_dir = output_dir(config, part)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = config.tiles.resolved_cache_dir()
    session = session or archive.new_session()
    size = config.stamps.native_size
    n_stamps = config.run.n_stamps
    gate_kwargs = config.patches.gate_kwargs()
    clock = Stopwatch()

    with clock("tile table"):
        tiles = choose_tiles(config, archive.tile_table(config.survey, session), rng)
    if part is not None:
        index, n_parts = part
        n_all = len(tiles)
        tiles = tiles.iloc[index::n_parts].reset_index(drop=True)
        if not len(tiles):
            raise RuntimeError(
                f"part {index} of {n_parts} got no tiles: there are only "
                f"{n_all} to walk, so asking for more parts than that leaves "
                f"some with nothing to do.")
        if n_stamps is not None:
            # n_stamps is the campaign's total: a part takes its share.
            n_stamps = -(-n_stamps // n_parts)
        log.info("part %d of %d: %d of %d tiles, %s cutouts", index, n_parts,
                 len(tiles), n_all, n_stamps if n_stamps is not None else "all")
    log.info("%d %s-survey tile(s) to draw from; mosaics go to %s",
             len(tiles), config.survey, cache_dir)

    records: list[dict] = []
    host_tables = []
    tile_log: list[dict] = []
    writer: ShardWriter | None = None
    acf = AutocorrelationAccumulator(size)
    seen_ra: list[float] = []
    seen_dec: list[float] = []
    n_accepted = n_tried = n_off_tile = n_duplicates = 0
    n_gated = n_centred = 0

    for _, row in tiles.iterrows():
        if n_stamps is not None and n_accepted >= n_stamps:
            break
        tile_index = int(row["tile_index"])
        with clock("host queries"):
            hosts = archive.tile_hosts(tile_index, config.survey, config.hosts,
                                       session)
        fresh = _new(hosts["right_ascension"].to_numpy(),
                     hosts["declination"].to_numpy(), seen_ra, seen_dec,
                     config.hosts.dedupe_radius_arcsec)
        n_duplicates += int((~fresh).sum())
        hosts = hosts[fresh]
        hosts = hosts.iloc[rng.permutation(len(hosts))].reset_index(drop=True)
        entry = {"tile_index": tile_index, "hosts": len(hosts), "accepted": 0}
        tile_log.append(entry)
        if not len(hosts):
            log.info("tile %d has no hosts; not downloaded", tile_index)
            continue

        log.info("tile %d: %d hosts", tile_index, len(hosts))
        with clock("download"):
            paths = archive.fetch_tile(row, cache_dir, session)
        tile = Tile(paths)
        entry.update(zero_point=tile.zero_point, unit=tile.unit)
        try:
            n_walked = 0
            # Column by column, not ``iterrows``: a row of mixed integers
            # and floats comes back as float64, and an ``object_id`` of 6e17
            # is then rounded to the nearest 128.
            for hid, ra, dec in zip(
                    hosts["object_id"].to_numpy(dtype=np.int64).tolist(),
                    hosts["right_ascension"].to_numpy(dtype=float).tolist(),
                    hosts["declination"].to_numpy(dtype=float).tolist()):
                if n_stamps is not None and n_accepted >= n_stamps:
                    break
                n_walked += 1
                n_tried += 1
                seen_ra.append(ra)
                seen_dec.append(dec)
                rec = {"host_id": hid, "band": BAND, "tile_index": tile_index}

                x, y = tile.sky_to_pixel(ra, dec)
                got_ra, got_dec = tile.pixel_to_sky(x, y)
                sep = float(np.hypot((got_ra - ra) * np.cos(np.deg2rad(dec)),
                                     got_dec - dec) * 3600.0)
                rec.update(x=x, y=y, centre_sep_arcsec=sep)
                if not sep <= CENTRE_TOLERANCE_ARCSEC:
                    raise RuntimeError(
                        f"host {hid} was placed at pixel ({x:.1f}, {y:.1f}) of "
                        f"tile {tile_index}, which projects back {sep:.2f}\" "
                        f"from where it was asked for.")

                with clock("stamp pixels"):
                    cut = tile.stamp(x, y, size)
                if cut is None:
                    n_off_tile += 1
                    rec.update(status="rejected", reasons="off_the_tile")
                    records.append(rec)
                    continue
                image, rms, flags, (y0, x0) = cut

                with clock("gate"):
                    image, reasons, diag = gate(
                        image, rms, flags, **gate_kwargs,
                        rng=np.random.default_rng(
                            (config.run.seed, hid % 2 ** 64)))
                rec.update({f"diag_{k}": v for k, v in diag.items()})

                # A pixel convention the wrong way round does not raise: it
                # cuts sky, and every stamp fails the centre check.
                n_gated += 1
                n_centred += not any(r.startswith("empty_centre") for r in reasons)
                if (n_gated == CENTRE_CHECK_AFTER and not n_centred
                        and gate_kwargs["min_centre_sigma"] is not None):
                    raise RuntimeError(
                        f"the first {CENTRE_CHECK_AFTER} stamps all have an "
                        f"empty centre. The catalogue positions are not "
                        f"landing on their galaxies: the WCS, the pixel "
                        f"origin, or the catalogue-to-mosaic pairing is wrong.")

                if reasons:
                    rec.update(status="rejected", reasons=";".join(reasons))
                    records.append(rec)
                    continue

                if writer is None:
                    writer = ShardWriter(
                        out_dir / "shards",
                        native_size=size,
                        prefix=config.run.prefix,
                        patches_per_shard=config.stamps.patches_per_shard,
                        dataset_type=DATASET_TYPE,
                        attrs={
                            "release": "Euclid DR1",
                            "survey": config.survey,
                            "bands": json.dumps([BAND]),
                            "flux_units": "nJy",
                            "source_units": tile.unit,
                            "resampling": tile.resampling,
                            "correlated_noise": 1,
                            "pixel_origin": "tile",
                            "background_restored": 0,
                            "holes_filled_up_to": gate_kwargs["fill_holes_up_to"],
                            "ghosts_filled": int(
                                gate_kwargs["ghost_fill_sigma"] is not None),
                            "filled_pixels_have_noise": 1,
                            "vis_flags": VIS_FLAGS,
                        },
                    )
                acf.add(image)
                writer.add(image, meta={
                    "band_idx": BANDS.index(BAND),
                    "x0": x0,
                    "y0": y0,
                    "ra": ra,
                    "dec": dec,
                    "pixel_scale": tile.pixel_scale(x, y),
                    "sky_noise": diag["sky_noise"],
                    "host_id": hid,
                    "tract": tile_index,
                    "variance_step": diag["variance_step"],
                    "frac_no_data": diag["frac_no_data"],
                })
                rec.update(status="accepted", patch_index=n_accepted)
                records.append(rec)
                n_accepted += 1
                entry["accepted"] += 1
            host_tables.append(hosts.iloc[:n_walked])
            log.info("tile %d: %d of %d hosts walked, %d cutouts so far%s",
                     tile_index, n_walked, len(hosts), n_accepted,
                     f" of {n_stamps}" if n_stamps else "")
        finally:
            tile.close()
        # Only once the tile has been cut without error: a run that stops on a
        # flag bit it does not know should not cost the download as well.
        if not config.tiles.keep:
            shutil.rmtree(cache_dir / str(tile_index), ignore_errors=True)

    if n_stamps is not None and n_accepted < n_stamps:
        log.warning(
            "produced %d of the %d cutouts asked for, having walked all %d "
            "tile(s). Widen the tile selection or the host cuts -- read "
            "rejection_counts in the summary first",
            n_accepted, n_stamps, len(tiles))

    paths = writer.close() if writer is not None else []
    if host_tables:
        _write_table(out_dir / "hosts", pd.concat(host_tables, ignore_index=True))
    summary = _write_manifest(out_dir, records)
    # ``_write_manifest`` reports percentiles for Rubin's diagnostics; these
    # are the ones this gate has.
    summary["diagnostic_percentiles"] = _percentiles(records)
    acf_result = acf.result()
    accepted = [r for r in records if r.get("status") == "accepted"]
    summary.update(
        release="Euclid DR1",
        survey=config.survey,
        counts={
            "part": list(part) if part else None,
            # A part's own tiles, so that the parts add up to the campaign's.
            "tiles_available": len(tiles),
            "tiles_queried": len(tile_log),
            "tiles_downloaded": sum(1 for t in tile_log if t["hosts"]),
            "hosts_tried": n_tried,
            "hosts_dropped_as_duplicates": n_duplicates,
            "hosts_too_near_the_tile_edge": n_off_tile,
            "stamps_attempted": summary.pop("n_attempts"),
            "stamps_accepted": n_accepted,
            "stamps_rejected": summary.pop("n_rejected"),
            "stamps_requested": n_stamps,
            # Of the stamps written: how many had pixels replaced, and why.
            "stamps_with_holes_filled": sum(
                r["diag_n_filled"] > 0 for r in accepted),
            "stamps_with_a_ghost_filled": sum(
                r["diag_n_ghost_filled"] > 0 for r in accepted),
            "shards_written": len(paths),
        },
        tiles=tile_log,
        seconds=clock.summary(),
        shards=[str(p) for p in paths],
        dataset_type=DATASET_TYPE,
        vis_flags=VIS_FLAGS,
        sky_noise_njy=_distribution(r["diag_sky_noise"] for r in accepted),
        correlation_length_native_flux_px=acf_result["xi"],
        correlation_length_noise_fraction=acf_result["noise_fraction"],
        correlation_length_n_patches=acf_result["n_patches"],
        correlation_profile_native_flux=acf_result["profile"],
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("\n%s", describe_summary(summary))
    return summary


def _percentiles(records: list[dict]) -> dict[str, dict[str, float]]:
    """Percentiles of every diagnostic over every attempt, accepted or not --
    which is what a tolerance should be chosen from.  All-zero ones are left
    out, since most planes are never set."""
    keys = sorted({k for r in records for k in r if k.startswith("diag_")})
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = np.asarray([r[key] for r in records if key in r], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size < 2 or not vals.any():
            continue
        pcts = np.percentile(vals, [5, 25, 50, 75, 90, 95, 99])
        out[key.removeprefix("diag_")] = {
            f"p{p}": float(v) for p, v in zip((5, 25, 50, 75, 90, 95, 99), pcts)}
    return out


def describe_summary(summary: dict) -> str:
    """The run in a few lines."""
    c = summary.get("counts", {})
    lines = [
        f"{c.get('tiles_downloaded', 0)} tile(s) downloaded of "
        f"{c.get('tiles_queried', 0)} queried ({c.get('tiles_available', 0)} "
        f"available)",
        f"{c.get('hosts_tried', 0)} hosts walked -> "
        f"{c.get('stamps_accepted', 0)} cutouts written, "
        f"{c.get('stamps_rejected', 0)} rejected "
        f"({c.get('hosts_too_near_the_tile_edge', 0)} too near a tile edge); "
        f"{c.get('hosts_dropped_as_duplicates', 0)} duplicates dropped",
    ]
    if c.get("stamps_accepted"):
        lines.append(
            f"  of those written, {c.get('stamps_with_holes_filled', 0)} had "
            f"cosmic-ray holes filled and "
            f"{c.get('stamps_with_a_ghost_filled', 0)} a crosstalk streak")
    reasons = summary.get("rejection_counts") or {}
    if reasons:
        lines.append("  most common reasons: "
                     + ", ".join(f"{k} {v}" for k, v in list(reasons.items())[:6]))
        lines.append("  (a stamp can fail several gates, so these sum to more "
                     "than the rejections)")
    noise = summary.get("sky_noise_njy") or {}
    if noise:
        lines.append(f"sky noise (RMS map median): {noise.get('min'):.2f}-"
                     f"{noise.get('max'):.2f} nJy per pixel, median "
                     f"{noise.get('p50'):.2f}")
    seconds = summary.get("seconds") or {}
    if seconds:
        lines.append(f"time: {sum(seconds.values()):.0f}s total -- "
                     + ", ".join(f"{k} {v:.0f}s" for k, v in seconds.items()))
    return "\n".join(lines)
