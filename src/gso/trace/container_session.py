"""gso로 감싼 컨테이너의 nsys 세션: 찾고, 상태를 보고, 켜서 기록한다.

컨테이너는 ``nsys launch --session=gso-<label>``로 시작되어 있고 라벨 ``gso.nsys``를 가진다.
이 모듈은 docker CLI만 부른다(sudo 없음). 호출한 사용자가 시작한 컨테이너만 다룬다.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from gso.capability import Capabilities
from gso.trace.nsys_capture import (
    EXPORT_TIMEOUT_S,
    CaptureCancelled,
    CaptureUnavailable,
    _remove,
    _run_in_group,
    _tail,
    _validate_name,
    build_export_command,
)
from gso.trace.nsys_sqlite import gpu_ids_by_uuid, kernel_gpus
from gso.trace.report import build_report

LABEL = "gso.nsys"
NSYS_MOUNT = "/opt/gso-nsys"
SESSION_PREFIX = "gso-"
FLUSH_INTERVAL_MS = 1000
START_TIMEOUT_S = 30
STOP_TIMEOUT_S = EXPORT_TIMEOUT_S
CP_TIMEOUT_S = 120
RM_TIMEOUT_S = 10
DOCKER_TIMEOUT_S = 10
_NSYS = f"{NSYS_MOUNT}/bin/nsys"
_CANCEL_POLL_S = 0.2
# every "the session may still be recording" text starts with this (the TUI looks for it)
STILL_RECORDING = "nsys session may still be recording in"


def still_recording(name: str) -> str:
    return f"{STILL_RECORDING} {name}"


class ContainerError(Exception):
    """컨테이너 단계 실패(docker 명령 실패, 시간 초과, 세션 상태 문제)."""


class DockerUnavailable(ContainerError):
    """docker를 실행할 수 없거나 데몬이 응답하지 않는다."""


class StillRecording(ContainerError):
    """nsys stop이 실패했거나 끝났는지 모른다: 세션이 계속 기록 중일 수 있다.

    ``interrupted``는 이 일이 취소(Ctrl+C, cancel) 도중에 생겼는지."""

    def __init__(self, name: str, detail: str, interrupted: bool = False):
        super().__init__(f"{still_recording(name)}: {detail}")
        self.interrupted = interrupted


def _is_interrupt(exc: BaseException) -> bool:
    return isinstance(exc, (KeyboardInterrupt, CaptureCancelled))


@dataclass(frozen=True)
class WrappedContainer:
    id: str  # 전체 id
    name: str  # docker 이름
    label: str  # gso.nsys 라벨 값
    pid: int  # 컨테이너 init의 호스트 PID

    @property
    def session(self) -> str:
        return SESSION_PREFIX + self.label


def _docker(run, argv, timeout, what, unavailable=False):
    try:
        res = run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        cls = DockerUnavailable if unavailable else ContainerError
        raise cls(f"{what} timed out after {timeout}s") from e
    except OSError as e:
        cls = DockerUnavailable if unavailable else ContainerError
        raise cls(f"{what} failed to run: {e}") from e
    return res


def _checked(run, argv, timeout, what, unavailable=False):
    res = _docker(run, argv, timeout, what, unavailable)
    if res.returncode != 0:
        cls = DockerUnavailable if unavailable else ContainerError
        raise cls(
            f"{what} failed (exit {res.returncode}): {_tail(res.stdout, res.stderr)}"
        )
    return res


def _real_uid(status: Path) -> int | None:
    try:
        for line in status.read_text().splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def list_wrapped(
    run=None, uid: int | None = None, proc_root: Path = Path("/proc")
) -> tuple[list[WrappedContainer], list[tuple[str, str]]]:
    """(내 컨테이너들, [(docker 이름, 건너뛴 이유)])."""
    run = run or _run_in_group
    uid = os.getuid() if uid is None else uid
    res = _checked(
        run,
        [
            "docker",
            "ps",
            "--filter",
            f"label={LABEL}",
            "--format",
            '{{.ID}}\t{{.Names}}\t{{.Label "gso.nsys"}}',
        ],
        DOCKER_TIMEOUT_S,
        "docker ps",
        unavailable=True,
    )
    rows = [ln.split("\t") for ln in res.stdout.splitlines() if ln.strip()]
    rows = [r for r in rows if len(r) >= 3]
    if not rows:
        return [], []
    names = {r[0]: (r[1], r[2]) for r in rows}
    ins = _checked(
        run,
        ["docker", "inspect", "--format", "{{.Id}}\t{{.State.Pid}}", *names],
        DOCKER_TIMEOUT_S,
        "docker inspect",
        unavailable=True,
    )
    mine: list[WrappedContainer] = []
    skipped: list[tuple[str, str]] = []
    for line in ins.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        full, pid_s = parts[0].strip(), parts[1].strip()
        short = next((s for s in names if full.startswith(s)), None)
        if short is None:
            continue
        name, label = names[short]
        pid = int(pid_s) if pid_s.isdigit() else 0
        owner = _real_uid(proc_root / str(pid) / "status") if pid > 0 else None
        if owner is None:
            skipped.append((name, "cannot read owner"))
        elif owner != uid:
            skipped.append((name, "started by another user"))
        else:
            mine.append(WrappedContainer(id=full, name=name, label=label, pid=pid))
    return mine, skipped


def containers_on_gpu(
    containers: Iterable[WrappedContainer],
    pids: Iterable[int],
    proc_root: Path = Path("/proc"),
) -> list[WrappedContainer]:
    """GPU를 쓰는 pid 중 하나라도 cgroup에 컨테이너 전체 id가 보이면 그 컨테이너."""
    cgroups = []
    for pid in pids:
        try:
            cgroups.append((proc_root / str(pid) / "cgroup").read_text())
        except OSError:
            continue
    return [c for c in containers if any(c.id in cg for cg in cgroups)]


def resolve(containers: Iterable[WrappedContainer], name: str) -> WrappedContainer:
    """라벨, docker 이름, id 접두사 순으로 하나를 고른다."""
    cs = list(containers)
    by_label = [c for c in cs if c.label == name]
    if len(by_label) > 1:
        names = ", ".join(c.name for c in by_label)
        raise ContainerError(
            f"label {name!r} matches several containers ({names}); use the docker name"
        )
    if by_label:
        return by_label[0]
    by_name = [c for c in cs if c.name == name]
    if by_name:
        return by_name[0]
    by_id = [c for c in cs if name and c.id.startswith(name)]
    if len(by_id) == 1:
        return by_id[0]
    if len(by_id) > 1:
        names = ", ".join(c.name for c in by_id)
        raise ContainerError(
            f"id prefix {name!r} matches several containers ({names}); "
            "use the docker name"
        )
    raise ContainerError(f"no gso-wrapped container of yours matches {name!r}")


def _exec_argv(c: WrappedContainer, *args: str) -> list[str]:
    return ["docker", "exec", c.id, *args]


def session_state(c: WrappedContainer, run=None) -> str | None:
    """``nsys sessions list``에서 이 컨테이너 세션의 STATE. 없으면 None."""
    run = run or _run_in_group
    res = _checked(
        run,
        _exec_argv(c, _NSYS, "sessions", "list"),
        DOCKER_TIMEOUT_S,
        "nsys sessions list",
    )
    for line in res.stdout.splitlines():
        f = line.split()
        # ID TIME STATE LAUNCH NAME
        if len(f) >= 5 and f[-1] == c.session:
            return f[2]
    return None


def stop(c: WrappedContainer, run=None) -> None:
    run = run or _run_in_group
    _checked(
        run,
        _exec_argv(c, _NSYS, "stop", f"--session={c.session}"),
        STOP_TIMEOUT_S,
        "nsys stop",
    )


def _remove_remote(c: WrappedContainer, run, rep: str) -> None:
    with contextlib.suppress(ContainerError):
        _checked(run, _exec_argv(c, "rm", "-f", rep), RM_TIMEOUT_S, "rm capture file")


def _stop_unconfirmed_start(
    c: WrappedContainer, run, rep: str, exc: BaseException, what: str
) -> None:
    """``nsys start``가 끝났는지 모를 때: 세션을 끄고 파일을 지운다. 끄지 못하면
    ``StillRecording``(원인은 ``exc``)."""
    try:
        stop(c, run)
    except ContainerError as e:
        raise StillRecording(
            c.name, f"{what} and nsys stop failed: {e}", _is_interrupt(exc)
        ) from exc
    finally:
        _remove_remote(c, run, rep)


def record(
    c: WrappedContainer,
    duration_s: int,
    host_dir: Path,
    cancel: threading.Event,
    run=None,
    clock_ns=time.time_ns,
    monotonic=time.monotonic,
) -> Path:
    """세션을 ``duration_s`` 동안 켜고 끈 뒤 보고서를 ``host_dir/capture.nsys-rep``로 복사한다."""
    run = run or _run_in_group
    _validate_name(c.label)
    state = session_state(c, run)
    if state is None:
        raise ContainerError(f"no nsys session {c.session} in {c.name}")
    if state != "Launched":
        raise ContainerError(
            f"nsys session {c.session} in {c.name} is already {state}; "
            f"run: gso capture --container {c.label} --stop"
        )
    remote = f"/tmp/gso-cap-{clock_ns()}"
    rep = f"{remote}.nsys-rep"
    dest = Path(host_dir) / "capture.nsys-rep"
    start_argv = _exec_argv(
        c,
        _NSYS,
        "start",
        f"--session={c.session}",
        "--sample=none",
        "--cpuctxsw=none",
        "-o",
        remote,
        "--force-overwrite=true",
    )
    try:
        _checked(run, start_argv, START_TIMEOUT_S, "nsys start")
    except ContainerError as e:
        if not isinstance(e.__cause__, subprocess.TimeoutExpired):
            raise  # nsys start answered with an error (or docker did not run): not started
        # the docker client was killed, but the start inside may still take effect
        _stop_unconfirmed_start(
            c, run, rep, e, f"nsys start timed out after {START_TIMEOUT_S}s"
        )
        raise ContainerError(
            f"nsys start timed out after {START_TIMEOUT_S}s; the session was stopped"
        ) from e
    except BaseException as e:  # Ctrl+C killed the docker exec running nsys start
        _stop_unconfirmed_start(c, run, rep, e, "nsys start was interrupted")
        raise
    cancelled = False
    try:
        try:
            deadline = monotonic() + duration_s
            while True:
                left = deadline - monotonic()
                if left <= 0:
                    break
                if cancel.wait(min(_CANCEL_POLL_S, left)):
                    cancelled = True
                    break
        except BaseException as exc:
            # 대기가 예외로 끝나도 세션은 끈다. 끄지 못하면 그렇다고 알린다.
            try:
                stop(c, run)
            except ContainerError as e:
                raise StillRecording(c.name, str(e), _is_interrupt(exc)) from exc
            raise
        try:
            stop(c, run)
        except ContainerError as e:
            raise StillRecording(c.name, str(e), cancelled) from e
        except KeyboardInterrupt as e:  # the docker exec running nsys stop was killed
            raise StillRecording(c.name, "nsys stop was interrupted", True) from e
        if not cancelled:
            try:
                _checked(
                    run,
                    ["docker", "cp", f"{c.id}:{rep}", str(dest)],
                    CP_TIMEOUT_S,
                    "docker cp",
                )
            except ContainerError:
                with contextlib.suppress(FileNotFoundError):
                    dest.unlink()
                raise
    finally:
        _remove_remote(c, run, rep)
    if cancelled:
        raise CaptureCancelled("capture cancelled")
    return dest


def _norm_uuid(uuid: str) -> str:
    return uuid.lower().removeprefix("gpu-")


def _match_gpu(
    sqlite: Path, caps: Capabilities, gpu: int | None
) -> tuple[int, int, bool]:
    """``(파일의 GPU id, 호스트 GPU index, UUID 없이 가정했는지)``."""
    by_uuid = gpu_ids_by_uuid(sqlite)
    kernel = kernel_gpus(sqlite)
    if gpu is None:
        if len(kernel) != 1:
            raise ValueError("cannot tell which host GPU the container used")
        (fid,) = kernel
        host = {_norm_uuid(g.uuid): g.index for g in caps.gpus}
        for u, i in by_uuid.items():
            if i == fid and u in host:
                return fid, host[u], False
        raise ValueError("cannot match the container's GPU to a host GPU")
    info = next((g for g in caps.gpus if g.index == gpu), None)
    if info is not None and _norm_uuid(info.uuid) in by_uuid:
        return by_uuid[_norm_uuid(info.uuid)], gpu, False
    if len(kernel) == 1:
        (fid,) = kernel
        return fid, gpu, True
    raise ValueError(f"cannot match the container's GPU to host GPU {gpu}")


def capture_container(
    c: WrappedContainer,
    duration_s: int,
    out_dir: Path,
    caps: Capabilities,
    gpu: int | None,
    cancel: threading.Event,
    run=None,
    keep_files: bool = False,
) -> tuple[dict, str]:
    """컨테이너 세션을 기록해 내보내고, 호스트 GPU 번호로 보고서를 만든다.

    ``gpu``는 호스트 index(None이면 파일의 유일한 커널 GPU에서 찾는다). export 실패는
    ``ContainerError``. ``keep_files=False``이면 어떤 경로에서도 .nsys-rep/.sqlite를 지운다.
    """
    if caps.nsys_path is None:
        raise CaptureUnavailable("nsys not found on the host")
    out_dir = Path(out_dir)
    run = run or _run_in_group
    sqlite = out_dir / "capture.sqlite"
    rep = out_dir / "capture.nsys-rep"
    try:
        rep = record(c, duration_s, out_dir, cancel, run)
        argv = build_export_command(caps.nsys_path, rep, sqlite)
        res = _docker(run, argv, EXPORT_TIMEOUT_S, "nsys export")
        if res.returncode != 0:
            raise ContainerError(
                f"nsys export failed (exit {res.returncode}): "
                f"{_tail(res.stdout, res.stderr)}"
            )
        if cancel.is_set():
            raise CaptureCancelled("capture cancelled")
        fid, host, assumed = _match_gpu(sqlite, caps, gpu)
        summary, timeline = build_report(
            sqlite, gpu=fid, mode="container", masked=False
        )
    finally:
        if not keep_files:
            _remove(rep, sqlite)
    summary["gpu"] = host
    summary["container"] = c.name
    if assumed:
        summary["notes"].append("GPU matched by assumption (no UUID match)")
    summary["notes"].append(f"nsys session in container {c.name} (host GPU {host})")
    return summary, timeline
