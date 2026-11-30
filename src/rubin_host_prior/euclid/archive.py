"""Where Euclid DR1 lives: ESA's TAP service for tables, IRSA's bucket for pixels.

Both are public and neither takes a token, so nothing here authenticates.

**Catalogue: ESA.**  The Euclid Science Archive's TAP service answers ADQL
against the ``dr1`` schema anonymously.  Queries go through the asynchronous
endpoint and come back as CSV: a job has no row limit to run into, and CSV
sidesteps the VOTable parser, which chokes on some DR1 columns.

**Pixels: IRSA.**  The archive at ESAC serves one file per request through a
download service; IRSA mirrors the release as plain uncompressed FITS in a
public S3 bucket, which is an ordinary HTTPS GET with no client library.  The
layout is ``dr1/MER/<tile>/VIS/<file name>``, with the file names exactly as
the ESA tables give them.

**A tile is three files.**  The background-subtracted mosaic, its RMS map and
its flag map, each ``5760 + 4 * side^2`` bytes: 1.47 GB for a wide tile (19200
px, 32'), 0.42 GB for a deep one (10200 px, 17').  The archive's ``checksum``
column does not match what IRSA serves -- ESA stores the files compressed --
so a download is checked by its length, against the server's and against what
its own header says it should be.

**One mosaic per tile, or the tile is skipped.**  ``dr1.mosaic_product`` holds
several mosaics for some tiles: the same tile reprocessed for a later
``release_name``, and, in the calibration fields, one mosaic per visit under
the same mode and purpose (tile 102159190 has sixteen).  The first case is
resolved by taking the latest release.  The second cannot be, because nothing
in the catalogue says which mosaic its positions were measured on, so those
tiles are left out and counted.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import requests

from .config import EuclidHostCuts

log = logging.getLogger(__name__)

TAP_URL = "https://eas.esac.esa.int/tap-server/tap"
BUCKET_URL = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com"

#: What each ``survey`` setting reads.  The catalogue pairing was checked by
#: tile index: wide tile 102024491 has 107,536 rows in the wide-survey table,
#: deep tile 101293157 has 49,851 in the deep-survey one.
SURVEYS: dict[str, dict[str, str]] = {
    "wide": {
        "catalogue": "dr1.mer_catalogue_wide_survey",
        "morphology": "dr1.mer_morphology_wide_survey",
        "processing_mode": "WIDE",
        "purpose": "DATA_RELEASE",
    },
    "deep": {
        "catalogue": "dr1.mer_catalogue_deep_survey",
        "morphology": "dr1.mer_morphology_deep_survey",
        "processing_mode": "DEEP",
        "purpose": "DATA_RELEASE_DEEP",
    },
}

#: The three planes of a tile, and the column of ``tile_table`` naming each.
PLANES = {"image": "image_file", "rms": "rms_file", "flag": "flag_file"}

#: Columns of the host table.  ``sersic_sersic_vis_radius`` is in arcsec.
HOST_COLUMNS = (
    "c.object_id", "c.right_ascension", "c.declination", "c.tile_index",
    "c.flux_vis_sersic", "c.flux_detection_total", "c.point_like_prob",
    "c.spurious_prob", "c.det_quality_flag", "c.flag_vis",
    "m.sersic_sersic_vis_radius", "m.sersic_sersic_vis_index",
    "m.sersic_sersic_vis_axis_ratio", "m.sersic_angle",
)

_POLL_SECONDS = 2.0
_CHUNK = 8 << 20
_ATTEMPTS = 3


def new_session() -> requests.Session:
    """A session that retries what is safe to retry.

    Not a nicety: ESA's TAP server closes idle connections without saying so,
    and the next request on a pooled connection then fails with
    ``RemoteDisconnected`` -- which, in a walk, is the host query that follows
    every tile's download.  Everything sent here is safe to send twice: a GET
    of a job's phase, a result or a file, and the POST that starts a job, whose
    worst case is a second anonymous job that the archive deletes on its own.
    """
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    retry = Retry(total=6, backoff_factor=1.0,
                  allowed_methods=("GET", "HEAD", "POST"),
                  status_forcelist=(500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def run_adql(query: str, url: str = TAP_URL, timeout: float = 1800.0,
             session: requests.Session | None = None):
    """Run ``query`` as an asynchronous TAP job and return a DataFrame."""
    import pandas as pd

    s = session or new_session()
    r = s.post(f"{url}/async", timeout=120, allow_redirects=False, data={
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
        "PHASE": "RUN", "QUERY": query})
    job = r.headers.get("Location")
    if r.status_code != 303 or not job:
        raise RuntimeError(
            f"TAP did not start a job (HTTP {r.status_code}): {r.text[:500]}")
    deadline = time.monotonic() + timeout
    while True:
        phase = s.get(f"{job}/phase", timeout=120).text.strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            detail = s.get(f"{job}/error", timeout=120).text[:1000]
            raise RuntimeError(f"TAP job {phase}: {detail}\nquery: {query}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"TAP job still {phase} after {timeout:.0f} s: {job}")
        time.sleep(_POLL_SECONDS)
    r = s.get(f"{job}/results/result", timeout=600)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def tile_table(survey: str, session: requests.Session | None = None):
    """One row per usable VIS tile of ``survey``, with its three file names.

    Columns: ``tile_index, ra, dec, release_name, zero_point, image_file,
    rms_file, flag_file``.  Tiles with more than one mosaic in their latest
    release are dropped; see the module docstring.
    """
    s = SURVEYS[survey]
    table = run_adql(
        "SELECT p.tile_index, p.ra, p.dec, p.release_name, p.zero_point, "
        "p.file_name AS image_file, r.file_name AS rms_file, "
        "f.file_name AS flag_file "
        "FROM dr1.mosaic_product AS p "
        "JOIN dr1.aux_mosaic AS r ON r.mosaic_product_oid = p.mosaic_product_oid "
        "JOIN dr1.aux_mosaic AS f ON f.mosaic_product_oid = p.mosaic_product_oid "
        "WHERE p.instrument_name = 'VIS' "
        f"AND p.processing_mode = '{s['processing_mode']}' "
        f"AND p.purpose = '{s['purpose']}' "
        "AND r.stype = 'RMS' AND f.stype = 'FLAG'",
        session=session)
    return one_mosaic_per_tile(table)


def one_mosaic_per_tile(table):
    """Keep each tile's latest release; drop tiles still ambiguous after that."""
    latest = table.groupby("tile_index")["release_name"].transform("max")
    table = table[table["release_name"] == latest]
    n = table.groupby("tile_index")["tile_index"].transform("size")
    if (n > 1).any():
        log.info("%d tile(s) have several mosaics in one release and are "
                 "left out", table.loc[n > 1, "tile_index"].nunique())
    return table[n == 1].sort_values("tile_index").reset_index(drop=True)


def tiles_in_cone(table, ra: float, dec: float, radius_deg: float):
    """Rows of ``table`` whose tile centre lies within the cone."""
    a, d = np.deg2rad(table["ra"].to_numpy()), np.deg2rad(table["dec"].to_numpy())
    a0, d0 = np.deg2rad(ra), np.deg2rad(dec)
    cos_sep = (np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0))
    return table[np.rad2deg(np.arccos(np.clip(cos_sep, -1, 1))) <= radius_deg]


def host_adql(tile_index: int, survey: str, cuts: EuclidHostCuts) -> str:
    """The host query for one tile.  Every cut that can run on the service."""
    s = SURVEYS[survey]
    faint, bright = cuts.flux_range_ujy
    where = [
        f"c.tile_index = {int(tile_index)}",
        "c.vis_det = 1",
        f"c.flux_vis_sersic >= {faint:.6g}",
        f"c.flux_vis_sersic <= {bright:.6g}",
        f"m.sersic_sersic_vis_radius >= {cuts.min_reff_arcsec:.6g}",
        f"m.sersic_sersic_vis_radius <= {cuts.max_reff_arcsec:.6g}",
    ]
    if cuts.max_sersic_index is not None:
        where.append(f"m.sersic_sersic_vis_index <= {cuts.max_sersic_index:.6g}")
    if cuts.max_spurious_prob is not None:
        where.append(f"c.spurious_prob <= {cuts.max_spurious_prob:.6g}")
    return (f"SELECT {', '.join(HOST_COLUMNS)} "
            f"FROM {s['catalogue']} AS c "
            f"JOIN {s['morphology']} AS m ON c.object_id = m.object_id "
            f"WHERE {' AND '.join(where)}")


def select_hosts(table, cuts: EuclidHostCuts):
    """The cuts ADQL is a poor fit for: a NULL that must pass, and bit tests.

    Returned sorted by ``object_id``.  The archive promises no row order and
    does not keep one between two runs of the same query, and the walk
    shuffles what it is given: without the sort a seed fixes nothing.
    """
    keep = np.ones(len(table), dtype=bool)
    if cuts.max_point_like_prob is not None:
        p = table["point_like_prob"].to_numpy(dtype=float)
        keep &= ~(p > cuts.max_point_like_prob)       # NaN passes
    if cuts.quality_mask:
        q = table["det_quality_flag"].to_numpy(dtype=np.int64)
        keep &= (q & cuts.quality_mask) == 0
    return table[keep].sort_values("object_id").reset_index(drop=True)


def tile_hosts(tile_index: int, survey: str, cuts: EuclidHostCuts,
               session: requests.Session | None = None):
    """Hosts in one tile that pass every catalogue cut."""
    return select_hosts(run_adql(host_adql(tile_index, survey, cuts),
                                 session=session), cuts)


def file_url(tile_index: int, file_name: str) -> str:
    return f"{BUCKET_URL}/dr1/MER/{int(tile_index)}/VIS/{file_name}"


def download(url: str, dest: Path, session: requests.Session | None = None) -> Path:
    """Fetch ``url`` to ``dest``, unless a complete copy is already there.

    Written to ``dest + '.part'`` and renamed, so an interrupted transfer never
    leaves something that looks like a file.  "Complete" is the server's
    Content-Length; a short or long file is fetched again.  A transfer that
    breaks is tried ``_ATTEMPTS`` times from the start before the run ends.
    """
    s = session or new_session()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with s.get(url, stream=True, timeout=120) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"GET {url} returned HTTP {r.status_code}")
                size = int(r.headers["Content-Length"])
                if dest.exists() and dest.stat().st_size == size:
                    log.info("already have %s", dest.name)
                    return dest
                log.info("downloading %s (%.2f GB)", dest.name, size / 1e9)
                with open(part, "wb") as f:
                    for chunk in r.iter_content(_CHUNK):
                        f.write(chunk)
            got = part.stat().st_size
            if got == size:
                part.replace(dest)
                return dest
            problem = f"got {got} bytes of {size}; the transfer was cut short"
        except requests.RequestException as exc:
            problem = f"{type(exc).__name__}: {exc}"
        log.warning("%s: %s (attempt %d of %d)", dest.name, problem, attempt,
                    _ATTEMPTS)
    part.unlink(missing_ok=True)
    raise RuntimeError(f"{url}: {problem}, {_ATTEMPTS} times over. Run again.")


def fetch_tile(row, cache_dir: Path,
               session: requests.Session | None = None) -> dict[str, Path]:
    """Download a tile's three planes, in parallel, into ``cache_dir/<tile>/``."""
    from concurrent.futures import ThreadPoolExecutor

    tile = int(row["tile_index"])
    jobs = {plane: (file_url(tile, row[column]),
                    Path(cache_dir) / str(tile) / row[column])
            for plane, column in PLANES.items()}
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = {plane: pool.submit(download, url, dest, session)
                   for plane, (url, dest) in jobs.items()}
        return {plane: f.result() for plane, f in futures.items()}
