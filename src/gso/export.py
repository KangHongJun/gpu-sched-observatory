"""JSONL / CSV export of metric records. Standard library only (no Textual)."""

from __future__ import annotations

import contextlib
import csv
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from gso.buffer import RingBuffer
from gso.record import Record, from_json, to_json

CSV_COLUMNS = (
    "ts_ns",
    "gpu_uuid",
    "pid",
    "context_id",
    "stream_id",
    "metric",
    "value",
    "unit",
    "source",
    "scope",
    "quality",
)
SUPPORTED_EXTENSIONS = (".jsonl", ".csv")


def _cell(v) -> str:
    return "" if v is None else str(v)


def csv_row(r: Record) -> list[str]:
    return [
        _cell(r.ts_ns),
        r.gpu_uuid,
        _cell(r.pid),
        _cell(r.context_id),
        _cell(r.stream_id),
        r.metric,
        ""
        if r.value is None
        else repr(float(r.value)),  # shortest string that round-trips
        r.unit,
        r.source,
        r.scope.value,
        r.quality.value,
    ]


def _format_of(path) -> str:
    ext = Path(path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"unsupported export extension {ext or '(none)'!r}; use one of "
            + ", ".join(SUPPORTED_EXTENSIONS)
        )
    return ext[1:]


def check_export_path(path) -> None:
    """Raise ValueError if the format cannot be chosen from the extension."""
    _format_of(path)


def _write_atomic(path, body: Callable[[object], int]) -> int:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            n = body(f)
        mode = path.stat().st_mode & 0o7777 if path.exists() else 0o644
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return n


def write_jsonl(records: Iterable[Record], path) -> int:
    def body(f) -> int:
        n = 0
        for r in records:
            f.write(to_json(r) + "\n")
            n += 1
        return n

    return _write_atomic(path, body)


def write_csv(records: Iterable[Record], path) -> int:
    def body(f) -> int:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        n = 0
        for r in records:
            w.writerow(csv_row(r))
            n += 1
        return n

    return _write_atomic(path, body)


def write_records(records: Iterable[Record], path) -> int:
    """Write in the format chosen by the extension (.jsonl or .csv, case-insensitive)."""
    fmt = _format_of(path)
    return write_jsonl(records, path) if fmt == "jsonl" else write_csv(records, path)


def read_jsonl(path) -> list[Record]:
    with open(path, encoding="utf-8") as f:
        return [from_json(line) for line in f if line.strip()]


class _Stream:
    """Appending writer, flushed after every ``write``.

    Data goes to ``<path>.partial``; the target is untouched until
    ``commit()`` atomically replaces it. ``commit()`` with zero records keeps the target and removes
    the partial. ``close()`` just closes, leaving the partial in place when it holds data (use it
    after an I/O error); a stream dropped without either leaves the flushed data in the partial.
    A non-empty partial left by an earlier run that ended abruptly is not overwritten: it is
    renamed to ``<path>.partial.<n>`` (the first free n), named in ``preserved``.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.partial_path = self.path.with_name(self.path.name + ".partial")
        self.count = 0
        self.preserved: Path | None = _preserve(self.partial_path)
        self._f = open(self.partial_path, "w", encoding="utf-8", newline="")  # noqa: SIM115
        try:
            self._start()
            self._f.flush()
        except BaseException:
            self._f.close()
            with contextlib.suppress(OSError):
                self.partial_path.unlink()
            raise

    @property
    def target(self) -> str:
        return str(self.path)

    def _start(self) -> None:
        pass

    def _emit(self, r: Record) -> None:
        raise NotImplementedError

    def write(self, records: Iterable[Record]) -> int:
        n = 0
        try:
            for r in records:
                self._emit(r)
                n += 1
        finally:
            self.count += n
            if not self._f.closed:
                with contextlib.suppress(OSError):
                    self._f.flush()
        return n

    def close(self) -> None:
        if not self._f.closed:
            with contextlib.suppress(OSError):
                self._f.close()
        if self.count == 0:
            with contextlib.suppress(OSError):
                self.partial_path.unlink()

    def commit(self) -> None:
        """Finish an orderly run: replace the target with the partial (if anything was written)."""
        if self._f.closed and not self.partial_path.exists():
            return  # already committed or discarded
        self._f.close()
        if self.count == 0:
            with contextlib.suppress(OSError):
                self.partial_path.unlink()
            return
        os.replace(self.partial_path, self.path)


class JsonlStream(_Stream):
    def _emit(self, r: Record) -> None:
        self._f.write(to_json(r) + "\n")


class CsvStream(_Stream):
    def _start(self) -> None:
        self._csv = csv.writer(self._f, lineterminator="\n")
        self._csv.writerow(CSV_COLUMNS)

    def _emit(self, r: Record) -> None:
        self._csv.writerow(csv_row(r))


def _preserve(partial: Path) -> Path | None:
    """Move a non-empty leftover partial out of the way; return where it went."""
    try:
        if partial.stat().st_size == 0:
            return None
    except OSError:
        return None
    n = 1
    while True:
        dest = partial.with_name(f"{partial.name}.{n}")
        if not dest.exists():
            os.replace(partial, dest)
            return dest
        n += 1


def open_stream(path) -> _Stream:
    return (JsonlStream if _format_of(path) == "jsonl" else CsvStream)(path)


def part_path(path, n: int) -> Path:
    """``obs.jsonl`` -> ``obs-0003.jsonl``."""
    p = Path(path)
    return p.with_name(f"{p.stem}-{n:04d}{p.suffix}")


class RotatingStream:
    """A stream that starts a new numbered file every ``period_s`` seconds.

    Files are ``<stem>-0001<suffix>``, ``<stem>-0002<suffix>``... next to ``path``; each is
    written through its own ``.partial`` and committed when the next one starts, so a crash
    loses at most the open part's commit (its data stays in the partial). Numbering continues
    after the highest part already present, so a restarted run never overwrites earlier parts.
    Rotation happens on ``write`` and only after the open part holds data. Same interface as
    a single stream: ``write``, ``commit``, ``close``, ``count``, ``partial_path``.
    """

    def __init__(
        self, path, period_s: float, clock: Callable[[], float] = time.monotonic
    ):
        if not period_s > 0:
            raise ValueError(f"rotation period must be > 0, got {period_s}")
        self.path = Path(path)
        self.period_s = period_s
        self._clock = clock
        self.files: list[Path] = []  # committed parts, in order
        self.preserved: Path | None = None
        self._done = 0
        self._next = self._first_free()
        self._cur = open_stream(part_path(self.path, self._next))
        self._next += 1
        self._started = clock()
        self._finished = False

    def _first_free(self) -> int:
        pat = re.compile(
            re.escape(self.path.stem)
            + r"-(\d{4,})"
            + re.escape(self.path.suffix)
            + r"(\.partial(\.\d+)?)?$"
        )
        nums = [
            int(m.group(1))
            for f in self.path.parent.iterdir()
            if (m := pat.match(f.name))
        ]
        return max(nums, default=0) + 1

    @property
    def count(self) -> int:
        return self._done + (0 if self._finished else self._cur.count)

    @property
    def partial_path(self) -> Path:
        return self._cur.partial_path

    @property
    def target(self) -> str:
        """For messages: the parts written, e.g. ``obs-0001.jsonl .. obs-0004.jsonl``."""
        files = self.files or [self._cur.path]
        if len(files) == 1:
            return str(files[0])
        return f"{files[0]} .. {files[-1].name} ({len(files)} files)"

    def _rotate(self) -> None:
        new = open_stream(part_path(self.path, self._next))
        try:
            self._cur.commit()
        except BaseException:
            new.close()
            raise
        self.files.append(self._cur.path)
        self._done += self._cur.count
        self._cur = new
        self._next += 1
        self._started = self._clock()

    def write(self, records: Iterable[Record]) -> int:
        if self._cur.count and self._clock() - self._started >= self.period_s:
            self._rotate()
        return self._cur.write(records)

    def close(self) -> None:
        self._cur.close()

    def commit(self) -> None:
        if self._finished:
            return
        if self._cur.count:
            self._cur.commit()
            self.files.append(self._cur.path)
            self._done += self._cur.count
        else:
            self._cur.close()
        self._finished = True


class Drainer:
    """Copies a ``RingBuffer`` into a sink exactly once and in push order.

    The cursor (a push sequence number) moves one record at a time, only after that record reached
    the sink, so an exception of any kind (Ctrl-C, I/O error) leaves it at the first unwritten
    record. ``lost`` totals records the ring overwrote before they could be read; it is added when
    first observed and never again for a re-read range.
    """

    def __init__(self, buffer: RingBuffer, sink) -> None:
        self._buffer = buffer
        self._sink = sink
        self.cursor = 0
        self.lost = 0

    def drain(self) -> int:
        records, nxt, lost = self._buffer.read_from(self.cursor)
        self.lost += lost
        self.cursor = nxt - len(
            records
        )  # sequence number of records[0]; skips the lost range
        n = 0
        for r in records:
            self._sink.write([r])
            self.cursor += 1
            n += 1
        return n
