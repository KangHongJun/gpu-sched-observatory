"""``gso analyze``: the capture report for an nsys file made elsewhere.

For a workload gso cannot launch itself (another account, a container), run
``nsys profile -t cuda --duration 10 -o NAME CMD`` there and hand the .nsys-rep or the
exported .sqlite to this command. It prints the same summary as ``gso capture``, kernel
breakdown included, and with ``--out`` writes summary.json and timeline.txt.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from gso.cli_capture import format_summary_lines, write_atomic
from gso.trace.nsys_capture import build_export_command
from gso.trace.nsys_sqlite import MASKED_GLOBAL_PID
from gso.trace.report import build_report

EXIT_USAGE = 2
EXIT_IO_ERROR = 3
EXIT_UNAVAILABLE = 4
EXIT_FAILED = 5
EXPORT_TIMEOUT_S = 600

_EPILOG = (
    "Accepts FILE.nsys-rep (exported with nsys, which must be installed) or FILE.sqlite\n"
    "(from `nsys export --type sqlite`). A file with CUDA kernel rows is read as a launched\n"
    "capture, one without as a global capture. GPU numbers are the ones recorded in the file\n"
    "(the machine where it was captured). Without --gpu, the GPU that ran kernels is used;\n"
    "if several did, --gpu is required.\n"
    "To make a file for a workload gso cannot launch (another account, a container):\n"
    "  nsys profile -t cuda --duration 10 -o NAME CMD ...\n"
    "exit codes:\n"
    "  0 done   2 usage error   3 I/O error writing --out   4 nsys needed but not found\n"
    "  5 the file could not be exported or read"
)


def add_parser(sub) -> None:
    p = sub.add_parser(
        "analyze",
        help="capture report (kernel breakdown included) for an nsys file made elsewhere",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    p.add_argument("file", metavar="FILE", help=".nsys-rep or .sqlite from nsys")
    p.add_argument(
        "--gpu", type=int, default=None, help="GPU index the report is about"
    )
    p.add_argument(
        "--out",
        metavar="DIR",
        default=None,
        help="also write summary.json and timeline.txt (and the exported .sqlite) to DIR",
    )


def kernel_gpus(path: Path) -> dict[int, int]:
    """``gpuId -> kernel time (ns)`` for kernels that map to a GPU; empty if none do."""
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        try:
            rows = conn.execute(
                "SELECT d.gpuId, SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k"
                " JOIN TARGET_INFO_CUDA_DEVICE d ON d.cudaId = k.deviceId"
                " AND d.pid = (k.globalPid >> 24) & 16777215"
                " WHERE d.gpuId IS NOT NULL GROUP BY d.gpuId"
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
    finally:
        conn.close()
    return {g: t for g, t in rows}


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ).fetchone()
        is not None
    )


def file_mode_and_masked(path: Path) -> tuple[str, bool]:
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        mode = (
            "launched" if _has_table(conn, "CUPTI_ACTIVITY_KIND_KERNEL") else "global"
        )
        masked = False
        if _has_table(conn, "GPU_CONTEXT_SWITCH_EVENTS"):
            masked = (
                conn.execute(
                    "SELECT 1 FROM GPU_CONTEXT_SWITCH_EVENTS WHERE globalPid = ? LIMIT 1",
                    (MASKED_GLOBAL_PID,),
                ).fetchone()
                is not None
            )
    finally:
        conn.close()
    return mode, masked


def _export(rep: Path, dest_dir: Path) -> Path:
    from gso.capability import detect

    nsys = detect().nsys_path
    if nsys is None:
        raise FileNotFoundError(
            "nsys not found (needed to read .nsys-rep): set NSYS or put nsys on PATH, "
            "or pass the .sqlite from `nsys export --type sqlite`"
        )
    out = dest_dir / (rep.name.removesuffix(".nsys-rep") + ".sqlite")
    proc = subprocess.run(
        build_export_command(nsys, rep, out),
        capture_output=True,
        text=True,
        timeout=EXPORT_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
        raise RuntimeError(
            f"nsys export failed (exit {proc.returncode})"
            + (f": {tail[0]}" if tail else "")
        )
    return out


def run(args) -> int:
    err = sys.stderr
    src = Path(args.file)
    if not src.is_file():
        print(f"gso analyze: not a file: {src}", file=err)
        return EXIT_USAGE
    if args.gpu is not None and args.gpu < 0:
        print("gso analyze: --gpu must be >= 0", file=err)
        return EXIT_USAGE
    out = Path(args.out) if args.out else None
    if out is not None:
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"gso analyze: cannot create {out}: {e}", file=err)
            return EXIT_IO_ERROR
    with tempfile.TemporaryDirectory(prefix="gso-analyze-") as tmp:
        sqlite_path = src
        if src.name.endswith(".nsys-rep"):
            try:
                sqlite_path = _export(src, out if out is not None else Path(tmp))
            except FileNotFoundError as e:
                print(f"gso analyze: {e}", file=err)
                return EXIT_UNAVAILABLE
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                print(f"gso analyze: {e}", file=err)
                return EXIT_FAILED
        try:
            mode, masked = file_mode_and_masked(sqlite_path)
            gpu = args.gpu
            if gpu is None:
                gpus = kernel_gpus(sqlite_path)
                if len(gpus) != 1:
                    have = ", ".join(str(g) for g in sorted(gpus)) or "none"
                    print(
                        f"gso analyze: give --gpu (GPUs with kernels in the file: {have})",
                        file=err,
                    )
                    return EXIT_USAGE
                (gpu,) = gpus
            summary, timeline = build_report(
                sqlite_path, gpu=gpu, mode=mode, masked=masked
            )
        except (ValueError, sqlite3.Error) as e:
            print(f"gso analyze: could not read the file: {e}", file=err)
            return EXIT_FAILED
    summary["source_file"] = src.name
    for line in format_summary_lines(summary):
        print(line)
    if out is not None:
        try:
            write_atomic(
                out / "summary.json",
                json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
            )
            write_atomic(out / "timeline.txt", timeline)
        except OSError as e:
            print(f"gso analyze: I/O error writing the report: {e}", file=err)
            return EXIT_IO_ERROR
        print(
            f"gso analyze: wrote {out / 'summary.json'}, {out / 'timeline.txt'}",
            file=err,
        )
    return 0
