#!/usr/bin/env python
"""Extract a VIS host-galaxy training set from Euclid DR1.

Runs anywhere with a network connection and somewhere to put 4.4 GB at a time:
it needs astropy and requests, not the LSST stack, and no token.

    python scripts/extract_euclid_patches.py --config euclid_extraction.yaml

Everything the run does comes from that file, as with
``extract_dp2_patches.py``, and it writes the same things: ``<out>/shards/*.h5``,
``<out>/manifest.parquet``, ``<out>/hosts.parquet`` and ``<out>/summary.json``.
Read ``rejection_counts`` and ``diagnostic_percentiles`` in the summary before
trusting the set.

A large run is better split, because the manifest is written at the end and a
job that dies before then leaves shards nothing can read:

    for k in 0 1 2 3 4 5 6 7; do
        python scripts/extract_euclid_patches.py --config euclid_extraction_deep.yaml --part $k --of 8
    done
    python scripts/merge_parts.py --out data/euclid_hosts_deep --repack 1024

Each part writes ``<out>/parts/K``; a part that failed is run again by itself.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from rubin_host_prior.euclid.config import EuclidExtractionConfig
from rubin_host_prior.euclid.extract import (BAND, describe_summary,
                                             extract_patches, output_dir)

#: Shipped with the repository, not generated.
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "euclid_extraction.yaml"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG),
                   help=f"run description (default: {DEFAULT_CONFIG})")
    p.add_argument("--part", type=int, default=None, metavar="K",
                   help="run only part K of a campaign split across --of jobs. "
                        "Whole tiles go to a part; results land in "
                        "<out>/parts/K and scripts/merge_parts.py --out <out> "
                        "assembles them")
    p.add_argument("--of", type=int, default=None, metavar="N",
                   help="how many parts the campaign is split into. n_stamps in "
                        "the config is the campaign total; a part takes its "
                        "share")
    p.add_argument("--no-plots", action="store_true",
                   help="skip the diagnostic figures written to <out>/diagnostics")
    p.add_argument("--verbose", "-v", action="count", default=0,
                   help="DEBUG instead of the default INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # urllib3 announces every retry at WARNING, and ESA's TAP server drops idle
    # connections often enough that this would be most of the log.
    logging.getLogger("urllib3").setLevel(logging.ERROR)

    # Which slice of a campaign this job runs is a property of the job, not of
    # the run, so it is a flag and not a config key: as extract_dp2_patches.py.
    if (args.part is None) != (args.of is None):
        p.error("--part and --of go together")
    part = None if args.part is None else (args.part, args.of)
    if part is not None and not 0 <= args.part < args.of:
        p.error(f"--part must be in [0, {args.of}), got {args.part}")

    config = EuclidExtractionConfig.load(args.config)
    print(f"config: {args.config}")
    print(config.describe())
    if part is not None:
        print(f"part {args.part} of {args.of} -> {output_dir(config, part)}")

    summary = extract_patches(config, part=part)
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "correlation_profile_native_flux"},
                     indent=2, default=str))
    print()
    print(describe_summary(summary))

    if not args.no_plots and summary["counts"]["stamps_accepted"]:
        # Never let a plotting failure cost a completed extraction.
        try:
            _write_plots(output_dir(config, part))
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "diagnostic plots failed (%r); the data is fine", exc)


def _write_plots(out: Path) -> None:
    import pandas as pd

    from rubin_host_prior import plots
    from rubin_host_prior.data import ShardSet

    shards = ShardSet.from_dir(out / "shards")
    for path in plots.make_all(
            shards, hosts=pd.read_parquet(out / "hosts.parquet"),
            manifest=pd.read_parquet(out / "manifest.parquet"),
            out_dir=out / "diagnostics", band=BAND):
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
