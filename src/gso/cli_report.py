"""``gso report``: summary of one or more ``gso live`` JSONL exports (text, optional HTML)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gso import live_report
from gso.cli_capture import write_atomic

EXIT_USAGE = 2
EXIT_IO_ERROR = 3

_EPILOG = (
    "Reads JSONL written by `gso live --export` (a leftover .partial is fine; a torn last\n"
    "line is skipped). Several files of one observation are stitched by time: a file that\n"
    "starts later wins from its first sample on, whatever the argument order.\n"
    "Processes are shown as 'process A', 'process B', ... unless --show-pids is given,\n"
    "because an export can hold other users' PIDs.\n"
    "Phases are estimated from steps in total device memory (--phase-mib, --phase-min-s).\n"
    "exit codes: 0 done  2 usage error (no readable records, several GPUs without --uuid)\n"
    "            3 cannot write --html"
)


def add_parser(sub) -> None:
    p = sub.add_parser(
        "report",
        help="summary of gso live JSONL exports (text, optional HTML)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    p.add_argument(
        "files", metavar="FILE", nargs="+", help="JSONL from gso live --export"
    )
    p.add_argument(
        "--html",
        metavar="PATH",
        default=None,
        help="also write a self-contained HTML page",
    )
    p.add_argument(
        "--uuid", default=None, help="GPU UUID to report when the files hold several"
    )
    p.add_argument(
        "--show-pids", action="store_true", help="show PIDs instead of anonymous names"
    )
    p.add_argument(
        "--phase-mib",
        type=float,
        default=live_report.PHASE_QUANTUM_MIB,
        help=f"memory step that counts as a new phase (default {live_report.PHASE_QUANTUM_MIB})",
    )
    p.add_argument(
        "--phase-min-s",
        type=float,
        default=live_report.PHASE_MIN_S,
        help=f"shortest phase in seconds (default {live_report.PHASE_MIN_S:g})",
    )


def run(args) -> int:
    err = sys.stderr
    if args.phase_mib <= 0 or args.phase_min_s < 0:
        print("gso report: --phase-mib must be > 0 and --phase-min-s >= 0", file=err)
        return EXIT_USAGE
    try:
        recs, info = live_report.load_records(args.files)
        rep = live_report.build(
            recs,
            uuid=args.uuid,
            show_pids=args.show_pids,
            quantum_mib=args.phase_mib,
            min_s=args.phase_min_s,
        )
    except live_report.ReportError as e:
        print(f"gso report: {e}", file=err)
        return EXIT_USAGE
    print(live_report.to_text(rep, info), end="")
    if args.html:
        try:
            write_atomic(Path(args.html), live_report.to_html(rep, info))
        except OSError as e:
            print(f"gso report: cannot write {args.html}: {e}", file=err)
            return EXIT_IO_ERROR
        print(f"gso report: wrote {args.html}", file=err)
    return 0
