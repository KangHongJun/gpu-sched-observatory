"""``gso capture``: one on-demand Nsight Systems capture, then summary.json and timeline.txt."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path

from gso.capability import detect
from gso.trace import container_session
from gso.trace.nsys_capture import (
    MAX_DURATION_S,
    MIN_DURATION_S,
    CaptureCancelled,
    CaptureError,
    CaptureUnavailable,
    capture,
)
from gso.trace.report import UNMAPPED_MARK, build_report
from gso.tui.widgets import NA

EXIT_USAGE = 2
EXIT_IO_ERROR = 3
EXIT_UNAVAILABLE = 4
EXIT_FAILED = 5
EXIT_INTERRUPTED = 130
CONTAINER_DEFAULT_DURATION_S = 5

_EPILOG = (
    f"Runs ONE on-demand capture of {MIN_DURATION_S}-{MAX_DURATION_S} s. Without a command after '--' it is a GLOBAL capture:\n"
    "context-switch events of every process on every GPU (the report covers --gpu only);\n"
    "no CUDA kernel intervals. With a command after '--' the command is launched under nsys\n"
    "and its kernel intervals are captured. For a launched command CUDA_DEVICE_ORDER=PCI_BUS_ID\n"
    "and CUDA_VISIBLE_DEVICES=<gpu> are always set; if CUDA_VISIBLE_DEVICES is already set to\n"
    "anything else, gso refuses (exit 2) instead of running the command on another GPU.\n"
    "The launched command is NOT ended when the capture ends unless --end-target is given.\n"
    "Never uses sudo; without root, other users' processes appear masked (summary: masked true).\n"
    "Writes DIR/summary.json, DIR/timeline.txt, DIR/capture.sqlite (and capture.nsys-rep with\n"
    "--keep-rep).\n"
    "--container NAME records a container started under 'gso nsys-wrap' (kernels only, no\n"
    "context-switch data); --gpu and --out are then optional and --duration defaults to 5.\n"
    "With --out it also keeps capture.nsys-rep and capture.sqlite. --stop ends that session.\n"
    "exit codes:\n"
    "  0 done   2 usage error   3 I/O error writing the report   4 nsys not available\n"
    "  5 capture failed   130 interrupted"
)


def _duration(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if not MIN_DURATION_S <= v <= MAX_DURATION_S:
        raise argparse.ArgumentTypeError(
            f"must be {MIN_DURATION_S}..{MAX_DURATION_S}, got {text}"
        )
    return v


def add_parser(sub) -> None:
    p = sub.add_parser(
        "capture",
        help="run one on-demand nsys capture and write a summary and a text timeline",
        usage="gso capture --gpu N --out DIR [--duration D] [--end-target] [--keep-rep] [-- CMD ...]\n       gso capture --container NAME [--gpu N] [--out DIR] [--duration D] [--stop]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    p.add_argument(
        "--gpu",
        type=int,
        help="GPU index the report is about (required without --container)",
    )
    p.add_argument(
        "--duration",
        type=_duration,
        default=None,
        help=f"capture length in seconds, {MIN_DURATION_S}..{MAX_DURATION_S} "
        f"(default {MAX_DURATION_S}, with --container {CONTAINER_DEFAULT_DURATION_S})",
    )
    p.add_argument(
        "--out",
        metavar="DIR",
        help="output directory (created if missing; required without --container)",
    )
    p.add_argument(
        "--container",
        metavar="NAME",
        help="record a container started under 'gso nsys-wrap' (label, docker name or id)",
    )
    p.add_argument(
        "--stop",
        action="store_true",
        help="with --container: stop its nsys session instead of capturing",
    )
    p.add_argument(
        "--end-target",
        action="store_true",
        help="end the launched command when the capture ends (needs a command after '--')",
    )
    p.add_argument(
        "--keep-rep",
        action="store_true",
        help="keep capture.nsys-rep (deleted by default)",
    )


def validate(parser: argparse.ArgumentParser, args, target: list[str] | None) -> None:
    """All checks happen before nsys runs; the output directory is created only right before
    ``capture()`` (see ``run_capture``)."""
    if args.stop and args.container is None:
        parser.error("--stop needs --container")
    if args.container is not None:
        if target is not None:
            parser.error("--container cannot be combined with a command after '--'")
        if args.end_target:
            parser.error("--end-target does not apply to --container")
        if args.keep_rep:
            parser.error("--keep-rep does not apply to --container (--out keeps it)")
    elif args.gpu is None:
        parser.error("the following arguments are required: --gpu")
    elif args.out is None:
        parser.error("the following arguments are required: --out")
    if target is not None and not target:
        parser.error("nothing follows '--': give the command to launch")
    if args.end_target and target is None:
        parser.error("--end-target needs a command after '--'")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be >= 0")
    if args.duration is None:
        args.duration = (
            MAX_DURATION_S if args.container is None else CONTAINER_DEFAULT_DURATION_S
        )
    if args.out is None:
        args.target = target
        return
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if target is not None and inherited is not None and inherited != str(args.gpu):
        parser.error(
            f"CUDA_VISIBLE_DEVICES={inherited!r} is set in this environment and is not "
            f"exactly --gpu {args.gpu}; the launched command would not run on the GPU "
            "being reported. Unset it or set it to the --gpu index."
        )
    out = Path(args.out)
    if out.exists() and not out.is_dir():
        parser.error(f"--out is not a directory: {args.out}")
    probe = out
    while not probe.exists():
        probe = probe.parent
    if not probe.is_dir():
        parser.error(f"cannot create --out below a non-directory: {probe}")
    if not os.access(probe, os.W_OK | os.X_OK):
        parser.error(f"directory is not writable: {probe}")
    args.target = target


def _target_env(gpu: int) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, then ``os.replace``."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _pct(x) -> str:
    return NA if x is None else f"{x * 100:.1f}%"


def _ms(x) -> str:
    return NA if x is None else f"{x:.3f} ms"


def format_summary_lines(s: dict) -> list[str]:
    """Key numbers with their caveats: ``N/A`` for unknown, ``≥`` for lower bounds, then every
    summary note and dropped-event hint."""
    ctx = s["ctx"]
    container = s["mode"] == "container"
    launched = s["mode"] in ("launched", "container")
    rate = ctx["switch_rate_per_s"]
    if container:
        rate_line = "context switch rate: N/A (container capture: kernels only)"
    elif launched:
        rate_line = "context switch rate: N/A (launched capture: only around the launched process)"
    elif rate is None:
        rate_line = f"context switch rate: {NA}"
    elif ctx["switch_rate_is_lower_bound"]:
        rate_line = (
            f"context switch rate: ≥ {rate:.1f} /s (lower bound: masked rows present)"
        )
    else:
        rate_line = f"context switch rate: {rate:.1f} /s"
    win = s["window_s"]
    lines = [
        (
            f"GPU {s['gpu']}, mode {s['mode']}, window {NA if win is None else f'{win:.2f} s'}, "
            f"masked: {'yes' if s['masked'] else 'no'} (on-demand capture)"
        ),
        rate_line,
    ]
    if (
        not launched
    ):  # in launched mode the shares are not meaningful here; they stay in the file
        for pc in ctx["per_context"]:
            r = pc["restores_per_s"]
            lines.append(
                f"context pid {pc['pid']}: restores {NA if r is None else f'{r:.1f}'} /s | "
                f"share restore_save {_pct(pc['restore_save']['share'])} (estimate), "
                f"hold {_pct(pc['hold']['share'])} (estimate)"
            )
    k = s["kernel"]
    unmapped = any(UNMAPPED_MARK in n for n in s["notes"])
    if s["mode"] == "global":
        lines.append("kernels: N/A (global capture records no kernels)")
    elif k["count"] is None:
        why = (
            " (kernels could not be mapped to this GPU, see notes)" if unmapped else ""
        )
        lines.append(f"kernels: {NA}{why}")
    else:
        lower = "≥ " if unmapped else ""
        why = (
            " (some kernels could not be mapped to this GPU, see notes)"
            if unmapped
            else ""
        )
        lines.append(
            f"kernels: {lower}{k['count']}, duration p50 {_ms(k['duration_ms']['p50_ms'])}{why}"
        )
    lines.append(
        f"launch-to-start p50 (CUDA API call start -> kernel start, estimate): "
        f"{_ms(k['launch_to_start_ms']['p50_ms'])}"
    )
    lines += format_breakdown_lines(s.get("kernel_breakdown"))
    lines += [f"note: {n}" for n in s["notes"]]
    lines += [f"warning: dropped: {h}" for h in s["dropped_hints"]]
    return lines


def _mb(b) -> str:
    return NA if b is None else f"{b / 1e6:.1f} MB"


def format_breakdown_lines(b: dict | None, name_width: int = 90) -> list[str]:
    """Kernel time by category, matrix precision, attention share, memory ops, top kernels.
    Empty when there is no breakdown (global capture, or no kernel data)."""
    if not b or b["kernel_time_ms"] is None:
        return []
    g = b["gpu"]
    lines = [
        (
            f"kernel time: {b['kernel_time_ms']:.1f} ms in {b['kernels']} kernels "
            f"(sum of kernel durations; overlapping streams can exceed wall time)"
        ),
        (
            f"GPU busy (kernels + memory ops, first start -> last end over "
            f"{_ms(g['span_ms'])}): {_pct(g['busy_share'])}; idle in gaps >= 1 ms: "
            f"{_pct(g['long_gap_share'])} ({g['long_gaps']} gaps), "
            f"gap p50 {_ms(g['gaps']['p50_ms'])}"
        ),
        "kernel time by category (from kernel names, estimate):",
    ]
    for c in b["categories"]:
        lines.append(
            f"  {c['category']:<12} {_pct(c['share']):>6}  {c['time_ms']:>10.1f} ms  "
            f"{c['count']} kernels"
        )
    mp = b["matrix_precision"]
    lines.append(
        f"matrix kernels (attention + gemm + conv, {mp['matrix_time_ms']:.1f} ms): "
        f"tensor core {_pct(mp['tensor_share'])}, fp32 {_pct(mp['fp32_share'])}, "
        f"unknown {_pct(mp['unknown_share'])} (from kernel names, estimate)"
    )
    lines.append(
        f"attention kernels: {_pct(b['attention_upper_bound_share'])} of kernel time "
        "(the most a faster attention kernel could save)"
    )
    for m in b["memory_ops"]:
        lines.append(
            f"memory op {m['kind']}: {m['count']} ops, {m['time_ms']:.1f} ms, {_mb(m['bytes'])}"
        )
    lines.append("top kernels by time:")
    for t in b["top_kernels"]:
        name = t["name"]
        if len(name) > name_width:
            name = name[: name_width - 1] + "…"
        lines.append(
            f"  {_pct(t['share']):>6}  {t['category']:<12} {t['precision'] or '-':<7} "
            f"{t['count']:>7}x  {name}"
        )
    lines += [f"note: {n}" for n in b["notes"]]
    return lines


@contextlib.contextmanager
def _sigint_sets(cancel: threading.Event):
    """While capturing, the first Ctrl+C sets ``cancel`` so nsys start/stop finish and the
    session is stopped; a second Ctrl+C raises KeyboardInterrupt. Main thread only."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def on_sigint(signum, frame):
        if cancel.is_set():
            raise KeyboardInterrupt
        cancel.set()
        print(
            "gso: stopping the nsys session… (Ctrl+C again to abort)", file=sys.stderr
        )

    prev = signal.signal(signal.SIGINT, on_sigint)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev if prev is not None else signal.SIG_DFL)


def _run_container(args) -> int:
    err = sys.stderr
    cs = container_session
    try:
        if args.stop:
            c = cs.resolve(cs.list_wrapped()[0], args.container)
            cs.stop(c)
            print(f"gso: stopped nsys session {c.session} in {c.name}", file=err)
            return 0
        caps = detect()
        if args.gpu is not None and args.gpu not in {g.index for g in caps.gpus}:
            print(f"gso: --gpu {args.gpu} is not a GPU on this machine", file=err)
            return EXIT_USAGE
        c = cs.resolve(cs.list_wrapped()[0], args.container)
        out = Path(args.out) if args.out else None
        if out is not None:
            try:
                out.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                print(f"gso: cannot create {out}: {e}", file=err)
                return EXIT_IO_ERROR
        cancel = threading.Event()
        with (
            tempfile.TemporaryDirectory(prefix="gso-capture-") as tmp,
            _sigint_sets(cancel),
        ):
            # Ctrl+C sets cancel; record stops the session and removes its file.
            summary, timeline = cs.capture_container(
                c,
                args.duration,
                out if out is not None else Path(tmp),
                caps,
                args.gpu,
                cancel,
                keep_files=out is not None,
            )
    except (KeyboardInterrupt, CaptureCancelled):
        print("gso: interrupted", file=err)
        return EXIT_INTERRUPTED
    except cs.StillRecording as e:
        if e.interrupted:
            print(f"gso: interrupted; {e}", file=err)
            return EXIT_INTERRUPTED
        print(f"gso: container capture failed: {e}", file=err)
        return EXIT_FAILED
    except (cs.DockerUnavailable, CaptureUnavailable) as e:
        print(f"gso: {e}", file=err)
        return EXIT_UNAVAILABLE
    except cs.ContainerError as e:
        print(f"gso: container capture failed: {e}", file=err)
        return EXIT_FAILED
    except (CaptureError, ValueError, sqlite3.Error) as e:
        print(f"gso: could not read the capture: {e}", file=err)
        return EXIT_FAILED
    for line in format_summary_lines(summary):
        print(f"gso: {line}", file=err)
    if out is not None:
        try:
            write_atomic(
                out / "summary.json",
                json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
            )
            write_atomic(out / "timeline.txt", timeline)
        except OSError as e:
            print(f"gso: I/O error writing the report: {e}", file=err)
            return EXIT_IO_ERROR
        names = ("summary.json", "timeline.txt", "capture.nsys-rep", "capture.sqlite")
        print("gso: wrote " + ", ".join(str(out / n) for n in names), file=err)
    return 0


def run_capture(args) -> int:
    if args.container is not None:
        return _run_container(args)
    err = sys.stderr
    target = args.target
    try:
        caps = detect()
        try:
            Path(args.out).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"gso: cannot create {args.out}: {e}", file=err)
            return EXIT_IO_ERROR
        res = capture(
            args.duration,
            Path(args.out),
            caps,
            target=target,
            name="capture",
            env=_target_env(args.gpu) if target is not None else None,
            end_target=args.end_target,
        )
        if not args.keep_rep:
            with contextlib.suppress(FileNotFoundError):
                res.rep_path.unlink()
        for w in res.warnings:
            print(f"gso: warning: {w}", file=err)
        summary, timeline = build_report(
            res.sqlite_path, gpu=args.gpu, mode=res.mode, masked=res.masked
        )
    except KeyboardInterrupt:
        print("gso: interrupted", file=err)
        return EXIT_INTERRUPTED
    except CaptureUnavailable as e:
        print(f"gso: {e}", file=err)
        return EXIT_UNAVAILABLE
    except CaptureError as e:
        print(f"gso: capture failed: {e}", file=err)
        return EXIT_FAILED
    except (ValueError, sqlite3.Error) as e:
        print(f"gso: could not read the capture: {e}", file=err)
        return EXIT_FAILED
    for line in format_summary_lines(summary):
        print(f"gso: {line}", file=err)
    out = Path(args.out)
    try:
        write_atomic(
            out / "summary.json",
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )
        write_atomic(out / "timeline.txt", timeline)
    except OSError as e:
        print(f"gso: I/O error writing the report: {e}", file=err)
        return EXIT_IO_ERROR
    paths = [out / "summary.json", out / "timeline.txt", res.sqlite_path]
    if args.keep_rep:
        paths.append(res.rep_path)
    print("gso: wrote " + ", ".join(str(p) for p in paths), file=err)
    if res.mode == "launched" and not res.target_terminated:
        print(
            "gso: the launched command was not ended by this capture and may still be "
            "running; it ends on its own",
            file=err,
        )
    return 0
