"""Command line: ``bcigym benchmark`` and ``bcigym demo``."""

from __future__ import annotations

import argparse

from . import __version__
from .benchmark import RECIPES, format_table, leaderboard
from .envs import CursorBCIEnv
from .metrics import summarize
from .neural import SCENARIOS
from .session import run

_DIGITS = {"targets_per_min": 1, "success_rate": 2, "bitrate_bps": 2}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bcigym", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("benchmark", help="reference decoders against the drift scenarios")
    b.add_argument("--subjects", type=int, default=4)
    b.add_argument("--minutes", type=float, default=5.0)
    b.add_argument("--units", type=int, default=96)
    b.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    b.add_argument("--decoders", nargs="+", default=list(RECIPES), choices=list(RECIPES))
    b.add_argument("--metric", nargs="+", default=["targets_per_min"],
                   choices=["targets_per_min", "success_rate", "bitrate_bps"],
                   help="one or more; all are computed in the same run")
    b.add_argument("--markdown", action="store_true")

    d = sub.add_parser("demo", help="calibrate one decoder and use it for a minute")
    d.add_argument("--decoder", default="linear", choices=list(RECIPES))
    d.add_argument("--scenario", default="stable", choices=list(SCENARIOS))
    d.add_argument("--subject", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        board = leaderboard(
            {k: RECIPES[k] for k in args.decoders},
            args.scenarios,
            subjects=args.subjects,
            minutes=args.minutes,
            score_last_minutes=min(2.0, args.minutes),
            n_units=args.units,
        )
        for metric in args.metric:
            print(f"{metric} in the last {min(2.0, args.minutes):g} of {args.minutes:g} "
                  f"minutes, mean of {args.subjects} subjects")
            print(format_table(board, metric, markdown=args.markdown, digits=_DIGITS[metric]))
            print()
        return 0

    decoder = RECIPES[args.decoder](CursorBCIEnv(subject=args.subject))
    env = CursorBCIEnv(subject=args.subject, scenario=args.scenario)
    block = run(env, decoder, duration_s=60.0, seed=0)
    stats = summarize(block.trials, block.duration_s)
    print(f"{args.decoder}, scenario {args.scenario}, one minute of use:")
    print(f"  {stats['targets_per_min']:.0f} targets per minute, "
          f"{100 * stats['success_rate']:.0f} % of trials successful, "
          f"{stats['movement_time_s']:.2f} s to reach a target, "
          f"{stats['bitrate_bps']:.2f} bits per second")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
