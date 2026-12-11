# nsys Kernel Capture of a Container — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** From `gso live` (F4) or `gso capture --container`, record a few seconds of CUDA kernels inside a container that was started under `nsys launch`, and show the kernel analysis `gso analyze` already produces.

**Architecture:** A new `gso/trace/container_session.py` owns every docker call (find the user's wrapped containers, check the nsys session, start/stop/copy/remove) behind an injected subprocess-style `run`, and `capture_container()` turns one recording into `(summary, timeline)` with the existing report code under a new summary mode `"container"`. The CLI (`gso capture --container`, `gso nsys-wrap`, `gso doctor`) and the TUI (F4 confirm screen, worker, quit) only call that module.

**Tech Stack:** Python 3, Textual, pytest, docker CLI, Nsight Systems CLI 2026.6.1.

**Spec:** `docs/specs/2026-12-11-nsys-container-session.md`

## Global Constraints

- Never use sudo. docker is used with the user's own rights.
- `docker exec` only into a running container that has the label `gso.nsys` **and** whose `State.Pid` real uid (`/proc/<pid>/status` `Uid:` first field) equals `os.getuid()`. Never exec into any other container.
- Names: label `gso.nsys=<name>`, nsys session `gso-<name>`, nsys mount point `/opt/gso-nsys` (so `/opt/gso-nsys/bin/nsys`), in-container output `/tmp/gso-cap-<ts>.nsys-rep`. `<name>` follows `nsys_capture._validate_name` (letters, digits, `-_.`).
- Capture duration is `MIN_DURATION_S..MAX_DURATION_S` (5..10) from `nsys_capture`; `gso capture --container` defaults to 5.
- Once `nsys start` succeeded, `nsys stop` and the in-container `rm -f` run on every exit path (success, cancel, timeout, exception). A failed stop leaves the status text `nsys session may still be recording in <container>`.
- Cancel never kills a `docker exec` that is running `nsys start` or `nsys stop`; cancel is honoured only while waiting out the duration.
- Timeouts: `nsys start` 30 s, `nsys stop` 120 s (`EXPORT_TIMEOUT_S`), `docker cp` 120 s, `rm` 10 s, `docker ps`/`inspect`/`sessions list` 10 s. On gso live quit during a container capture: wait at most 40 s, then exit with the "may still be recording" message.
- Summary mode `"container"` is additive: `global` and `launched` keep their fields and texts. Summary gets `"container": <docker name>`.
- Host files: the TUI keeps only summary and timeline text and deletes `.nsys-rep`/`.sqlite`; the CLI keeps them only under `--out`.
- Public repo: no real GPU UUIDs, PCI ids, host names, IPs, company domains or other users' PIDs in committed files (tests use fake UUIDs like `GPU-00000000-0000-0000-0000-000000000002`). Run `.superpowers/sdd/2026-11-25-gso-mvp/public-check.sh` before any push.
- GPU experiments only on GPU 2; keep them short.
- Commit identity: `git -c user.name=StarMine -c user.email=40516203+KangHongJun@users.noreply.github.com commit`, message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. docker missing or no permission (`docker ps` exits non-zero or `FileNotFoundError`) → F4 falls back to the global capture with one line `nsys containers: <reason>`; CLI exits `EXIT_UNAVAILABLE` with the message; never a traceback. (Task 2, Task 5, Task 6 tests.)
2. The container stops during the recording (`nsys stop`/`docker cp` fail with "No such container") → `ContainerError` with the tail of docker's stderr, host temp files removed. (Task 2 test.)
3. nsys cannot run in the container (wrong glibc, mount missing) → `nsys sessions list` or `start` fails → `ContainerError` naming the container and the tail; `rm` still attempted only after a successful start. (Task 2 test.)
4. A PID disappears or `/proc/<pid>/status` is unreadable between `docker inspect` and the ownership check → that container is skipped with reason `cannot read owner`, others still listed. (Task 2 test.)
5. F4 pressed again while discovery or a recording runs → `capture already running`, no second worker. (Task 6 test.)

---

### Task 1: Pick the CUDA flush interval (controller, real GPU, no code)

Run by the controller, not a subagent: it needs GPU 2 and docker.

**Files:**
- Modify: `docs/specs/2026-12-11-nsys-container-session.md` §5.4 (record the result)

- [ ] **Step 1:** Rebuild the spike from the spec's §3 setup (workload `work.cu`, manual `--device /dev/nvidia2 …` docker run because `--gpus` injects nothing on this host). Launch with `--cuda-flush-interval=1000` added to `nsys launch`, record 5 s, run `gso analyze`.
- [ ] **Step 2:** Pass: no `CUPTI buffers … might be missing` warning, and it/s during capture within 5 % of the run without the flag. If it fails, try 500; if both fail keep 1000 and rely on the shown warning.
- [ ] **Step 3:** Write the chosen value into spec §5.4 as `FLUSH_INTERVAL_MS = <n>`, remove the spike container, commit `docs: pick the nsys CUDA flush interval`.

### Task 2: `container_session` — find, check and record

**Files:**
- Create: `src/gso/trace/container_session.py`
- Modify: `src/gso/trace/nsys_sqlite.py` (add `gpu_ids_by_uuid`)
- Test: `tests/test_container_session.py`, `tests/test_nsys_sqlite.py`

**Interfaces:**
- Consumes: `nsys_capture._run_in_group` (default `run`), `_tail`, `_validate_name`, `EXPORT_TIMEOUT_S`.
- Produces:
  - constants `LABEL = "gso.nsys"`, `NSYS_MOUNT = "/opt/gso-nsys"`, `SESSION_PREFIX = "gso-"`, `FLUSH_INTERVAL_MS` (Task 1 value), `START_TIMEOUT_S = 30`, `STOP_TIMEOUT_S = EXPORT_TIMEOUT_S`, `CP_TIMEOUT_S = 120`, `RM_TIMEOUT_S = 10`, `DOCKER_TIMEOUT_S = 10`
  - `class ContainerError(Exception)`, `class DockerUnavailable(ContainerError)`
  - `@dataclass(frozen=True) WrappedContainer(id: str, name: str, label: str, pid: int)` with property `session -> str` (`"gso-" + label`)
  - `list_wrapped(run=None, uid: int | None = None, proc_root: Path = Path("/proc")) -> tuple[list[WrappedContainer], list[tuple[str, str]]]` — (mine, [(docker name, reason)]) ; reasons exactly `"started by another user"`, `"cannot read owner"`
  - `containers_on_gpu(containers, pids: Iterable[int], proc_root=Path("/proc")) -> list[WrappedContainer]` — a container matches when its full id appears in `/proc/<pid>/cgroup` of any pid
  - `resolve(containers, name: str) -> WrappedContainer`
  - `session_state(c, run=None) -> str | None` — the STATE column of `nsys sessions list` for `c.session`, `None` if absent
  - `record(c, duration_s: int, host_dir: Path, cancel: threading.Event, run=None, clock_ns=time.time_ns, monotonic=time.monotonic) -> Path` — returns `host_dir / "capture.nsys-rep"`
  - `stop(c, run=None) -> None`
  - `nsys_sqlite.gpu_ids_by_uuid(path) -> dict[str, int]` — normalised uuid (lowercase, without leading `gpu-`) → `TARGET_INFO_GPU.id`; `{}` if the table is missing

Docker argv (tests assert these exactly; `<id>` is the full container id):
```
docker ps --filter label=gso.nsys --format {{.ID}}\t{{.Names}}\t{{.Label "gso.nsys"}}
docker inspect --format {{.Id}}\t{{.State.Pid}} <short ids...>
docker exec <id> /opt/gso-nsys/bin/nsys sessions list
docker exec <id> /opt/gso-nsys/bin/nsys start --session=gso-<label> --sample=none --cpuctxsw=none -o /tmp/gso-cap-<ts> --force-overwrite=true
docker exec <id> /opt/gso-nsys/bin/nsys stop --session=gso-<label>
docker cp <id>:/tmp/gso-cap-<ts>.nsys-rep <host_dir>/capture.nsys-rep
docker exec <id> rm -f /tmp/gso-cap-<ts>.nsys-rep
```
`<ts>` = `clock_ns()` at start. Tests use a `FakeDocker` callable (subprocess.run-compatible, records argv, answers by argv prefix, can raise `TimeoutExpired`/return non-zero) and a tmp `proc_root` with `<pid>/status` and `<pid>/cgroup` files.

- [ ] **Step 1: Write the failing tests** in `tests/test_container_session.py`:
  - `test_list_wrapped_keeps_only_my_containers`: two labelled containers, pid 100 uid 1003, pid 200 uid 1001, `uid=1003` → mine `[WrappedContainer(id=<full id A>, name="infer", label="infer", pid=100)]`, skipped `[("other", "started by another user")]`.
  - `test_list_wrapped_skips_unreadable_owner`: pid without status file → skipped reason `"cannot read owner"`.
  - `test_list_wrapped_docker_missing_raises_unavailable`: run raises `FileNotFoundError` → `DockerUnavailable`; non-zero exit → `DockerUnavailable` whose message contains docker's stderr tail.
  - `test_containers_on_gpu_matches_cgroup`: pid 300 cgroup `0::/system.slice/docker-<full id A>.scope` → `[A]`; pids without a match → `[]`.
  - `test_resolve_by_label_then_name_then_id`: label `infer` unique → it; two containers labelled `infer` → `resolve(cs, "infer")` raises `ContainerError` listing both docker names; `resolve(cs, "infer-2")` (docker name) and `resolve(cs, <12-char id prefix>)` → that one; unknown → `ContainerError`.
  - `test_session_state_parses_list`: output with header and row `1034  00:05  Launched  1  gso-infer` → `"Launched"`; no row → `None`.
  - `test_record_runs_start_wait_stop_copy_rm_in_order`: argv sequence equals the last five commands above in order (sessions list, start, stop, cp, rm), returns `host_dir / "capture.nsys-rep"`; fake `monotonic` shows the wait was `duration_s`.
  - `test_record_refuses_busy_session`: state `"Started"` → `ContainerError` whose message contains `gso capture --container infer --stop`; no `start` call.
  - `test_record_cancel_stops_and_removes`: cancel set during the wait → `CaptureCancelled` raised after `stop` and `rm` ran.
  - `test_record_stop_failure_reports_may_still_be_recording`: stop exits 1 → `ContainerError` containing `nsys session may still be recording in infer`; `rm` still called.
  - `test_record_copy_failure_cleans_up`: `docker cp` exits 1 with `No such container` → `ContainerError` with that text, `rm` attempted, no file left in `host_dir`.
  - `test_record_start_failure_does_not_stop`: start exits 1 → `ContainerError` with stderr tail; neither `stop` nor `rm` called.
  - in `tests/test_nsys_sqlite.py`: `test_gpu_ids_by_uuid` on a tiny sqlite with `TARGET_INFO_GPU(id, uuid)` rows `(0, "GPU-00000000-0000-0000-0000-000000000002")` → `{"00000000-0000-0000-0000-000000000002": 0}`; missing table → `{}`.
- [ ] **Step 2:** `uv run pytest tests/test_container_session.py tests/test_nsys_sqlite.py -q` → FAIL (module missing).
- [ ] **Step 3:** Implement the interfaces above. `record` waits with `cancel.wait(min(0.2, left))` loops; wrap stop/rm in `try/finally` after a successful start; the default `run` is `_run_in_group` without `cancel`.
- [ ] **Step 4:** Same pytest command → PASS; `uv run ruff check src tests` clean.
- [ ] **Step 5:** Commit `feat: find and record a gso-wrapped container's nsys session`.

### Task 3: `capture_container` and the `"container"` summary mode

**Files:**
- Modify: `src/gso/trace/container_session.py` (add `capture_container`)
- Modify: `src/gso/trace/report.py` (`_notes` for `"container"`)
- Modify: `src/gso/cli_capture.py` (`format_summary_lines` for `"container"`)
- Test: `tests/test_container_session.py`, `tests/test_report.py`, `tests/test_cli_capture.py`

**Interfaces:**
- Consumes: Task 2 `record`, `gpu_ids_by_uuid`; `nsys_capture.build_export_command`, `report.build_report`, `cli_analyze.kernel_gpus`, `Capabilities.gpus[i].uuid`, `Capabilities.nsys_path`.
- Produces: `capture_container(c: WrappedContainer, duration_s: int, out_dir: Path, caps: Capabilities, gpu: int | None, cancel: threading.Event, run=None, keep_files: bool = False) -> tuple[dict, str]` — `gpu` is the host index (`None` = take it from the file, CLI only). Raises `CaptureUnavailable` when `caps.nsys_path` is None, `ContainerError`/`CaptureCancelled` from `record`, `ValueError` when the GPU cannot be matched.

GPU matching rule (spec §5.5): look up the host GPU's normalised uuid in `gpu_ids_by_uuid`; found → report on that file id. Not found and the file has exactly one kernel GPU → use it and append note `GPU matched by assumption (no UUID match)`. Otherwise `ValueError("cannot match the container's GPU to host GPU <n>")`. With `gpu=None`: the single kernel GPU's uuid → host index via `caps.gpus`; no match → `ValueError`.

Summary after `build_report(sqlite, gpu=<file id>, mode="container", masked=False)`: set `summary["gpu"] = <host index>`, `summary["container"] = c.name`, append note `nsys session in container <name> (host GPU <n>)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_capture_container_maps_file_gpu_to_host_index`: fake `record` writes a fixture rep path; fake export writes a sqlite built from the existing launched fixture plus `TARGET_INFO_GPU` row id 0 with the fake uuid of host GPU 2 → `summary["gpu"] == 2`, `summary["mode"] == "container"`, `summary["container"] == "infer"`, notes contain `nsys session in container infer (host GPU 2)`; `out_dir` empty afterwards when `keep_files=False`.
  - `test_capture_container_single_gpu_fallback_note`: no uuid match, one kernel GPU → note `GPU matched by assumption (no UUID match)`.
  - `test_capture_container_no_nsys_raises_unavailable`.
  - in `tests/test_report.py`: `test_container_mode_notes`: notes do not contain `직접 실행한 프로세스 주변` and contain `컨테이너 nsys 세션 캡처는 컨텍스트 전환을 기록하지 않습니다.`
  - in `tests/test_cli_capture.py`: `test_format_summary_lines_container`: first line contains `mode container`, a line equals `context switch rate: N/A (container capture: kernels only)`, kernel-share lines are printed as for `launched`.
- [ ] **Step 2:** Run those tests → FAIL.
- [ ] **Step 3:** Implement; in `format_summary_lines` treat `container` like `launched` except for the rate line text above.
- [ ] **Step 4:** Tests PASS, full `uv run pytest -q` PASS, ruff clean.
- [ ] **Step 5:** Commit `feat: analyse a container capture with host GPU numbers`.

### Task 4: `gso nsys-wrap`

**Files:**
- Create: `src/gso/cli_nsys_wrap.py`
- Modify: `src/gso/cli.py` (register subcommand `nsys-wrap`)
- Test: `tests/test_cli_nsys_wrap.py`

**Interfaces:**
- Consumes: Task 2 constants; `capability.detect` nsys lookup (`_find_nsys`).
- Produces: `add_parser(sub)`, `render(nsys_path: str, name: str) -> str`, `run(args) -> int`.

`render` output (exact headings; `<root>` = `Path(nsys_path).resolve().parent.parent`, `<F>` = `FLUSH_INTERVAL_MS`):
```
# add to `docker run`:
  -u $(id -u):$(id -g) -v <root>:/opt/gso-nsys:ro --label gso.nsys=<name>
# put in front of the container command:
  /opt/gso-nsys/bin/nsys launch --session-new=gso-<name> --trace=cuda --cuda-flush-interval=<F> --
# docker compose:
  user: "<uid>:<gid>"
  volumes: ["<root>:/opt/gso-nsys:ro"]
  labels: {gso.nsys: "<name>"}
  entrypoint: ["/opt/gso-nsys/bin/nsys", "launch", "--session-new=gso-<name>", "--trace=cuda", "--cuda-flush-interval=<F>", "--"]
# note: nsys from the host needs a container glibc at least as new as the host's
#       (checked on Ubuntu 24.04 images). Then press F4 in `gso live`.
```
(`<uid>:<gid>` from `os.getuid()/os.getgid()` in the compose block; the docker line keeps the literal `$(id -u):$(id -g)`.)

- [ ] **Step 1: Failing tests:** `test_render_mounts_install_root` (nsys at `<tmp>/nsys/2026.6.1/bin/nsys` → mount `<tmp>/nsys/2026.6.1:/opt/gso-nsys:ro`), `test_render_uses_session_and_label`, `test_bad_name_is_usage_error` (`"a b"` → exit `EXIT_USAGE`), `test_no_nsys_is_unavailable` (exit `EXIT_UNAVAILABLE`, message `nsys not found`), `test_root_without_bin_nsys_is_unavailable`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** PASS + ruff.
- [ ] **Step 5:** Commit `feat: gso nsys-wrap prints how to start a container under nsys`.

### Task 5: `gso capture --container` and `gso doctor`

**Files:**
- Modify: `src/gso/cli_capture.py` (`add_parser`, `validate`, `run_capture`)
- Modify: `src/gso/cli.py` (`format_doctor` gets container lines)
- Test: `tests/test_cli_capture.py`, `tests/test_capability.py` (or wherever `format_doctor` is tested)

**Interfaces:**
- Consumes: Task 2 `list_wrapped`, `resolve`, `stop`, `session_state`; Task 3 `capture_container`, `format_summary_lines`.
- Produces: options `--container NAME`, `--stop`; `format_doctor(caps, dcgmi, containers: tuple[list, list] | str | None = None)` where a `str` is the docker error.

Rules: `--gpu` and `--out` stay required without `--container` (same messages as today, checked in `validate`); with `--container` both are optional and `--duration` defaults to 5. `--container` with a command after `--` or with `--end-target` → usage error. `--stop` needs `--container`; it runs `stop()` and prints `gso: stopped nsys session gso-<label> in <name>`. With `--out`: write `summary.json`, `timeline.txt`, and keep `capture.nsys-rep` + `.sqlite` there. Exit codes: `DockerUnavailable`/`CaptureUnavailable` → `EXIT_UNAVAILABLE`, `ContainerError`/`ValueError` → `EXIT_FAILED`, `CaptureCancelled`/Ctrl+C → `EXIT_INTERRUPTED`, bad combination → `EXIT_USAGE`.

Doctor lines: `nsys containers: docker unavailable (<reason>)` | `nsys containers: none labelled gso.nsys` | per container `nsys container <name>: session gso-<label> <state or "missing">`, per skipped `nsys container <name>: skipped (<reason>)`.

- [ ] **Step 1: Failing tests:** `test_container_without_gpu_and_out_is_allowed`, `test_gpu_and_out_still_required_without_container`, `test_container_with_command_is_usage_error`, `test_stop_needs_container`, `test_container_capture_prints_summary` (patched `list_wrapped`/`capture_container`), `test_container_capture_docker_missing_exit_unavailable`, `test_container_out_keeps_rep_and_sqlite`, `test_stop_prints_stopped`, `test_doctor_lists_containers_and_skips`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** full suite PASS + ruff.
- [ ] **Step 5:** Commit `feat: gso capture --container and container lines in gso doctor`.

### Task 6: F4 in `gso live` for containers

**Files:**
- Modify: `src/gso/tui/capture_job.py` (add `container_runner`)
- Modify: `src/gso/tui/timeline_view.py` (`ConfirmCaptureScreen`, `capture_label`)
- Modify: `src/gso/tui/app.py` (`action_capture`, `_confirmed`, `action_quit`, status/titles)
- Test: `tests/test_tui_capture.py`

**Interfaces:**
- Consumes: Task 2 `list_wrapped`, `containers_on_gpu`, `WrappedContainer`, `DockerUnavailable`; Task 3 `capture_container`.
- Produces:
  - `capture_job.container_runner(c: WrappedContainer) -> CaptureRunner` (same call signature as `run_global_capture`; deletes host files; returns `CaptureReport`)
  - `ConfirmCaptureScreen(duration_s, gpu, containers: Sequence[WrappedContainer] = (), note: str | None = None)` now dismisses with `WrappedContainer | Literal["global"] | None`
  - `LiveApp(..., container_finder: Callable[[list[int]], tuple[list[WrappedContainer], str | None]] | None = None, container_runner_factory=container_runner)`; the default finder calls `list_wrapped` + `containers_on_gpu` and returns `([], "<reason>")` on `DockerUnavailable`.

Behaviour:
- F4: if a capture or discovery is running → notice `capture already running`. Otherwise run the finder in a thread (`asyncio.to_thread`) with the PIDs of the current Processes rows, then push the confirm screen.
- Confirm screen with containers: title `Capture kernels in container "<name>" (GPU <n>)` for the first; rows `container`, `duration`, `cost` (`none while waiting; about -20 % for the first second and about -3 % for the rest of the capture`), `scope` (`this container only, not other users' processes`); buttons `Capture <name>` (primary, one per container), `Global capture`, `Cancel`. `y`/Enter → first container. Without containers: today's screen plus, when `note` is set, the line `nsys containers: <note>` or `no gso-wrapped container on this GPU — see gso nsys-wrap`.
- Status while recording: `recording kernels in <name> · <k> / <D> s`.
- F3 title / `capture_label` for a container report: `kernels: <name> · HH:MM:SS`. Processes title gets `CTX SW/s (…)` only when `summary["mode"] == "global"`.
- Quit during a container capture: set cancel, wait at most 40 s for the worker, then `self.exit(message="nsys session may still be recording in <name>")` if it did not finish.

- [ ] **Step 1: Failing tests** (existing pilot helpers): `test_f4_with_container_offers_container_first` (finder returns one → screen text has `Capture kernels in container "infer" (GPU 2)` and buttons `Capture infer`, `Global capture`), `test_f4_enter_runs_container_runner` (factory called with that container; report shown in F3 with title `kernels: infer`), `test_f4_global_button_runs_global_runner`, `test_f4_docker_unavailable_note_and_global`, `test_f4_twice_while_finding_says_already_running`, `test_ctxsw_title_only_for_global_report`, `test_quit_during_container_capture_waits_and_reports` (runner blocks past 40 s with a fake clock → exit message `nsys session may still be recording in infer`). Update existing tests that expected `dismiss(True)` to the new return values.
- [ ] **Step 2:** Run `uv run pytest tests/test_tui_capture.py -q` → FAIL. **Step 3:** Implement. **Step 4:** full suite PASS + ruff.
- [ ] **Step 5:** Commit `feat: F4 records the kernels of a gso-wrapped container`.

### Task 7: README and real check

**Files:**
- Modify: `README.md` (section "Why is my program slow? (containers)": `gso nsys-wrap`, F4, `gso capture --container`, the glibc note, that DCGM conflicts do not affect it)

- [ ] **Step 1:** Write the README section with a sample `gso nsys-wrap --name infer` output and a shortened result block (synthetic numbers, no real ids).
- [ ] **Step 2 (controller, GPU 2):** start the spike workload in a container exactly as `gso nsys-wrap` prints (plus the manual `--device` workaround for this host), run `uv run gso capture --container <name> --duration 5`, then `gso live --gpu 2` → F4 → Enter, and check F3 shows `kernels: <name>` with GPU 2. Then `docker exec <c> ls /tmp` shows no `gso-cap-*`. Remove the container.
- [ ] **Step 3:** Full suite, ruff, public check (`history hits: 0`), commit `docs: README for container kernel capture`.
