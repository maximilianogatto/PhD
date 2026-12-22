"""Console interface: everything is in the config file (see README.md and config_template.jsonc).

    optimum_filter template config.json                # a config to fill in (every key, with what it does)
    optimum_filter info     config.json                # check it: the files, their length, the volts scale
    optimum_filter build    config.json [-o DIR]       # the filter -> build_dir/filter.npz (+ build.log, figures)
    optimum_filter apply    FILTER.npz config.json [-o DIR]    # the filter on every segment -> apply_dir/results.h5

`optimum_filter` is bin/optimum_filter, or `python -m optimum_filter` from the folder holding the package.
Open the results in a notebook:  r = load_results("APPLY_DIR/results.h5")
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from .config import TEMPLATE_PATH, Config


def cmd_template(args: argparse.Namespace) -> None:
    path = Path(args.path)
    if path.exists() and not args.force:
        sys.exit(f"{path} exists; use --force to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE_PATH, path)
    print(f"wrote {path}: set recording (daq_run + channel, or the files), then: optimum_filter info {path}")


def cmd_info(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config)
    cfg.validate()
    r, n = cfg.recording, cfg.n_samples()
    print(f"{r.name}: {len(r.files)} file(s), {r.rate:,.2f} S/s, {r.datatype}, "
          f"volts = {cfg.offset_v:+g} + code * {r.volts_per_code:.6g}")
    for f, k in zip(r.files, n):
        print(f"  {Path(f).name}: {k:,} samples = {k / r.rate / 60:.1f} min")
    print(f"  total {sum(n) / r.rate / 3600:.2f} h; segments {cfg.segment_list()}, N = {cfg.analysis.N} samples = {cfg.analysis.N / r.rate * 1e3:g} ms")
    print(f"  build -> {cfg.build_dir}\n  apply -> {cfg.apply_dir}")
    if cfg.metadata:
        print("  metadata: " + ", ".join(f"{k}={v}" for k, v in cfg.metadata.items() if not isinstance(v, (list, dict))))


def cmd_build(args: argparse.Namespace) -> None:
    from .pipeline import build
    path = build(args.config, args.output, verbose=args.verbose)
    print(f"\nfilter, log and figures -> {path.parent}\n  apply it:  optimum_filter apply {path} {args.config}")


def cmd_apply(args: argparse.Namespace) -> None:
    from .pipeline import apply
    path = apply(args.filter, args.config, args.output, verbose=args.verbose)
    print(f"\nresults, log and figures -> {path.parent}\n  open them:  load_results(\"{path}\")")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="optimum_filter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("template", help="write a config to fill in (every key, with what it does)")
    s.add_argument("path"); s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_template)

    s = sub.add_parser("info", help="check a config and its files")
    s.add_argument("config"); s.set_defaults(func=cmd_info)

    s = sub.add_parser("build", help="build the filter from analysis.segments -> build_dir/filter.npz")
    s.add_argument("config")
    s.add_argument("-o", "--output", help="folder for the filter, log and figures (default: build_dir)")
    s.add_argument("-v", "--verbose", action="store_true", help="more detail: the statistics of every segment, the pre-trigger's printout")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("apply", help="apply a saved filter to every segment of analysis.segments")
    s.add_argument("filter"); s.add_argument("config")
    s.add_argument("-o", "--output", help="folder for the results, log and figures (default: apply_dir)")
    s.add_argument("-v", "--verbose", action="store_true", help="more detail: the statistics of every segment, the pre-trigger's printout")
    s.set_defaults(func=cmd_apply)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
