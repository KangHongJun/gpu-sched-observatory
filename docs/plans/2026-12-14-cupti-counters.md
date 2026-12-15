# CUPTI Counters Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show GR / SM / Tensor activity (and SM occupancy or DRAM) in `gso live` on Jetson Orin from CUPTI PM sampling, through a small root-only helper `gso-pmsample`, with the same path selectable on servers via `--counters cupti`.

**Architecture:** A C++ helper (`src/gso/native/pmsample.cpp`, built on the target by `gso cupti build`) samples GPU-wide counters and prints one line per interval, like `dcgmi dmon`. A `CuptiProvider` runs it as a child (`sudo -n …` on Jetson, `docker exec -i gso-cupti …` on servers) and emits `cupti.*` records. A shared kind table maps each counter kind to its DCGM and CUPTI metric names, so the screen and the report show whichever exists.

**Tech Stack:** Python ≥3.10 (no new dependencies), C++17 + g++, CUPTI PM Sampling + Profiler Host API (CUPTI API ≥ 24 / CUDA 12.6), Textual (existing), docker (server only).

**Spec:** `docs/specs/2026-12-14-cupti-counters.md`

**Base branch:** `design/cupti-counters` (stacked on `design/jetson-live`, PR #13).

**Before execution:** the controller asks the user for the Jetson FP16 → FP32 probe result (spec §3 "아직 확인 안 됨"). If Tensor does not fall below 5 % in the FP32 phase, stop and revisit the `tensor_active` mapping with the user before Task 2.

## Global Constraints

- Python `>=3.10`; no new Python dependencies; no Textual import outside `gso.tui`.
- gso itself never runs `sudo` except as the prefix of the helper command `sudo -n <path>`; it never runs `sudo` with a password prompt (`-n` always).
- NOPASSWD sudoers guidance names only the root-owned copy `/usr/local/bin/gso-pmsample`; never a path the user can write.
- Counter kinds, in this order everywhere: `gr_active`, `sm_active`, `sm_occupancy`, `tensor_active`, `dram_active`.
- CUPTI records: metric `cupti.<kind>`, unit `%`, source `cupti`, `Scope.DEVICE`.
- Kind → DCGM metric: `gr_active`→`dcgm.gr_engine_active`, `sm_active`→`dcgm.sm_active`, `sm_occupancy`→`dcgm.sm_occupancy`, `tensor_active`→`dcgm.tensor_active`, `dram_active`→`dcgm.dram_active`.
- Chart labels: `GPU Active (GR)`, `SM Active`, `Tensor Active`, `DRAM Active`, `SM Occupancy`.
- Helper protocol (stdout, one line each, flushed): `# gso-pmsample 1 chip=<chip> device=<n> trigger=time|sysclk`; `# fields <kind> ...`; zero or more `# dropped <kind>: <reason>`; then per interval `GPU <n> <v> ...` with `N/A` for a missing value, values in % with one decimal. Exit codes: 0 ok, 1 other error, 3 no permission for counters, 4 PM sampling not available.
- Helper command resolution, first match: `--pmsample-cmd`, env `GSO_PMSAMPLE_CMD`, (servers) running container `gso-cupti` → `docker exec -i gso-cupti gso-pmsample`, (Jetson) root-owned `/usr/local/bin/gso-pmsample` → `sudo -n /usr/local/bin/gso-pmsample`, (Jetson) built binary → `sudo -n <built>`.
- Built binary: `$XDG_DATA_HOME/gso/bin/gso-pmsample`, default `~/.local/share/gso/bin/gso-pmsample`.
- `--counters auto|dcgm|cupti|none`, default `auto`; auto = `cupti` on Jetson, `dcgm` on servers. Server behaviour with no `--counters` flag is byte-for-byte unchanged (detect, collector, doctor, screen, export, report).
- Server container: name `gso-cupti`, default image `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`, `--cap-add SYS_ADMIN`, `--gpus` required with no default. Server CUPTI is untested and the README says so.
- Never on this server: run `gso live`/`gso doctor`/`gso cupti start`, docker, the helper, or any GPU work. Compile-only checks for C++. Tests use fakes.
- Public repo: no host names, IPs, user names, serials, home paths, real GPU UUIDs in committed files; `bash .superpowers/sdd/2026-11-25-gso-mvp/public-check.sh` ends with `history hits: 0`.
- Commits: `git -c user.name=StarMine -c user.email=40516203+KangHongJun@users.noreply.github.com commit`, message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. No push.

## Review Focus

1. `sudo -n` needs a password (stderr `sudo: a password is required`, exit 1): the status line says `needs sudo — run "sudo -v" first, or add a sudoers rule (gso doctor)` and the provider waits `retry_max_s` between attempts (no tight retry loop). → Task 3 test `test_password_required_message_and_backoff`.
2. gso exits or the screen closes while the helper runs: no `gso-pmsample` (or `sudo`) process is left. → Task 3 test `test_stop_reaps_child_and_closes_stdin`; Task 2 helper exits on stdin EOF (manual check in Task 8 script).
3. A helper line with fewer values than fields, `N/A`, `nan`, or a stray non-protocol line: per-kind DROPPED, never an exception, the stray line kept as the error tail. → Task 1 test `test_parse_row_short_and_bad_values`.
4. A kind the chip could not fit (`# dropped dram_active: needs 2 passes`): UNSUPPORTED records for that kind; on screen the fourth chart is `SM Occupancy`. → Task 3 test `test_dropped_kind_is_unsupported`; Task 5 test `test_tegra_cupti_fourth_chart_is_occupancy_without_dram`.
5. Jetson with no helper built: the current Jetson charts (GPU Load, Clock %) stay, status shows `counters: gso-pmsample not built (run "gso cupti build")`, doctor says the same. → Task 4 test `test_tegra_auto_without_helper_is_none`; Task 5 test `test_tegra_without_counters_keeps_load_charts`.

---

### Task 1: Counter kinds, protocol parser, helper command resolution

**Files:**
- Create: `src/gso/counters.py`
- Test: `tests/test_counters.py`

**Interfaces:**
- Produces:
  - `KINDS: tuple[str, ...]` (Global Constraints order); `CUPTI_METRIC: dict[str, str]` (`kind → "cupti.<kind>"`); `DCGM_METRIC: dict[str, str]`; `LABEL: dict[str, str]`.
  - `SOURCE = "cupti"`, `CONTAINER = "gso-cupti"`, `CMD_ENV = "GSO_PMSAMPLE_CMD"`, `ROOT_COPY = "/usr/local/bin/gso-pmsample"`, `EXIT_NO_PERMISSION = 3`, `EXIT_NO_PM_SAMPLING = 4`.
  - `built_path(environ=None) -> str`.
  - `@dataclass Header: chip: str = ""; device: str = ""; trigger: str = ""; fields: list[str]; dropped: dict[str, str]`.
  - `parse_header_line(line: str, header: Header) -> bool` — updates `header` from a `#` line; True if it was a protocol `#` line.
  - `parse_row(line: str, fields: Sequence[str]) -> dict[str, float | None] | None` — None if not a `GPU <n> …` row; missing/`N/A`/non-finite → None.
  - `resolve_pmsample_cmd(arg: str | None, *, platform: str, environ=None, run=subprocess.run, which=shutil.which, stat=os.stat, isfile=os.path.isfile) -> tuple[list[str] | None, str]` — `(argv, source)` or `(None, reason)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_kinds_and_names():
    assert KINDS == ("gr_active", "sm_active", "sm_occupancy", "tensor_active", "dram_active")
    assert CUPTI_METRIC["tensor_active"] == "cupti.tensor_active"
    assert DCGM_METRIC["gr_active"] == "dcgm.gr_engine_active"
    assert LABEL["sm_occupancy"] == "SM Occupancy"

def test_parse_header_lines():
    h = Header()
    assert parse_header_line("# gso-pmsample 1 chip=GA10B device=0 trigger=sysclk", h)
    assert parse_header_line("# fields gr_active sm_active sm_occupancy tensor_active dram_active", h)
    assert parse_header_line("# dropped dram_active: needs 2 passes", h)
    assert (h.chip, h.device, h.trigger) == ("GA10B", "0", "sysclk")
    assert h.fields == list(KINDS)
    assert h.dropped == {"dram_active": "needs 2 passes"}
    assert not parse_header_line("hello", h)

def test_parse_row():
    f = list(KINDS)
    assert parse_row("GPU 0 99.3 89.7 23.9 56.5 N/A", f) == {
        "gr_active": 99.3, "sm_active": 89.7, "sm_occupancy": 23.9,
        "tensor_active": 56.5, "dram_active": None}

def test_parse_row_short_and_bad_values():
    f = list(KINDS)
    assert parse_row("GPU 0 1.0 nan", f) == {
        "gr_active": 1.0, "sm_active": None, "sm_occupancy": None,
        "tensor_active": None, "dram_active": None}
    assert parse_row("FAIL cuptiPmSamplingEnable: ...", f) is None
    assert parse_row("", f) is None

def test_built_path_honours_xdg():
    assert built_path({"XDG_DATA_HOME": "/x"}) == "/x/gso/bin/gso-pmsample"
    assert built_path({"HOME": "/h"}) == "/h/.local/share/gso/bin/gso-pmsample"

def test_resolve_order_arg_env():
    assert resolve_pmsample_cmd("my helper", platform="tegra", environ={})[0] == ["my", "helper"]
    cmd, src = resolve_pmsample_cmd(None, platform="tegra", environ={"GSO_PMSAMPLE_CMD": "a b"})
    assert (cmd, src) == (["a", "b"], "GSO_PMSAMPLE_CMD")

def test_resolve_tegra_prefers_root_copy():
    # stat() fake: ROOT_COPY owned by uid 0 → ["sudo", "-n", ROOT_COPY]
def test_resolve_tegra_ignores_root_copy_not_owned_by_root():
    # ROOT_COPY uid 1000 → falls through to the built binary
def test_resolve_tegra_built_binary():
    # only built_path exists → ["sudo", "-n", built_path(env)]
def test_resolve_tegra_nothing_built():
    assert resolve_pmsample_cmd(None, platform="tegra", environ={"HOME": "/h"},
                                isfile=lambda p: False, stat=_raise)[0] is None
    # reason == 'gso-pmsample not built (run "gso cupti build")'
def test_resolve_server_container():
    # fake run: docker inspect gso-cupti → "true" → ["docker", "exec", "-i", "gso-cupti", "gso-pmsample"]
def test_resolve_server_no_container():
    # reason == 'gso-cupti container not running (run "gso cupti start --gpus N")'
```

Write the four commented tests fully with fakes in the same style (no real filesystem or docker).

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_counters.py -q`
Expected: FAIL (`ModuleNotFoundError: gso.counters`)

- [ ] **Step 3: Implement `src/gso/counters.py`**

Reuse `capability.container_running` for the container check. `resolve_pmsample_cmd` never checks the root copy on servers and never checks the container on Jetson.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_counters.py -q`
Expected: PASS

- [ ] **Step 5: Commit** — `feat: counter kinds, gso-pmsample protocol and command resolution`

---

### Task 2: `gso-pmsample` helper and `gso cupti build`

**Files:**
- Create: `src/gso/native/pmsample.cpp`, `src/gso/cli_cupti.py`
- Modify: `src/gso/cli.py` (register `cli_cupti.add_parser`, dispatch `cupti`)
- Test: `tests/test_cli_cupti_build.py`

**Interfaces:**
- Consumes: Task 1 `built_path`, `ROOT_COPY`, `KINDS`, exit codes.
- Produces:
  - `cli_cupti.add_parser(sub)`: `gso cupti {build,start,stop,status}` (start/stop/status filled in Task 7; this task makes them print `not implemented yet` and return 2).
  - `cli_cupti.source_path() -> pathlib.Path` — `importlib.resources.files("gso") / "native" / "pmsample.cpp"`.
  - `cli_cupti.find_cupti(cuda_home: str, find=...) -> tuple[str, str] | None` — `(include_dir, lib_dir)` holding `cupti_pmsampling.h` / `libcupti.so*`.
  - `cli_cupti.build_argv(src: str, out: str, cuda_home: str, inc: str, lib: str, has_stubs: bool) -> list[str]` — `g++ -O2 -std=c++17 <src> -o <out> -I<cuda>/include -I<inc> -L<lib> [-L<cuda>/lib64/stubs] -Wl,-rpath,<lib> -lcupti -lcuda`.
  - Helper CLI: `gso-pmsample [--device N | --uuid GPU-…] [--interval-ms N (default 1000, >=100)] [--metrics k1,k2] [--seconds N (0 = until stopped, default 0)] [--list]`.

Helper behaviour (port from `spike/jetson-pm-sampling:spikes/jetson-pm-sampling/pm_probe.cpp`, which ran on the Orin Nano):
- Candidate CUPTI metrics per kind, tried in order (one table in the file):
  - `gr_active`: `gr__cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm_active`: `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm_occupancy`: `sm__warps_active.avg.pct_of_peak_sustained_elapsed`
  - `tensor_active`: `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`, then `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `dram_active`: `dram__throughput.avg.pct_of_peak_sustained_elapsed`, then the sum of `mcc__dram_throughput_srcnode_gpu_op_read.avg.pct_of_peak_sustained_elapsed` and `…_op_write…` (both must be accepted; otherwise the kind is dropped with reason `not supported on <chip>`).
- Keep-order when not all fit in one pass: drop in the order `dram_active`, `sm_occupancy`, `gr_active`, `sm_active` (tensor last), reason `needs <n> passes`.
- Trigger: `GPU_TIME_INTERVAL` 100 ms first; if refused, `GPU_SYSCLK_INTERVAL` with interval = sysclk Hz × 0.1 when the sys clock rate is readable (builder's choice of source), else 10,000,000 cycles. Average all completed samples per `--interval-ms`; a period with no sample prints `N/A` for every kind.
- `hwBufferAppendMode` set only when the struct has it (the spike's template detection).
- Ruling (spec §5.5): the server matches the GPU by passing `--uuid` to the helper instead of reading a `uuid=` field from its header; same effect, one less protocol field.
- `--uuid`: pick the CUDA device whose `cuDeviceGetUuid` matches (`GPU-xxxxxxxx-xxxx-…` text form); no match → stderr + exit 1.
- Exit 3 when any CUPTI call returns `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`; exit 4 when `cupti_pmsampling` calls return `CUPTI_ERROR_NOT_SUPPORTED`/`CUPTI_ERROR_NOT_COMPATIBLE` or no kind is supported.
- Stops cleanly (Stop, Disable, Deinitialize) on SIGINT, SIGTERM, and stdin EOF (a reader thread blocks on `read(0, …)`), and at `--seconds`.

`gso cupti build` options: `--cuda-home` (default `$CUDA_HOME` else `/usr/local/cuda`), `--out` (default `built_path()`). It creates the out directory, runs `build_argv`, prints the result path, then prints:
`for long or unattended runs, install a root-owned copy and allow it in sudoers:` / `  sudo install -o root -g root -m 755 <out> /usr/local/bin/gso-pmsample` / `  echo "$USER ALL=(root) NOPASSWD: /usr/local/bin/gso-pmsample" | sudo tee /etc/sudoers.d/gso-pmsample`. It never runs sudo. Missing header → exit 1 with `cupti_pmsampling.h not found under <cuda>: PM sampling needs CUDA 12.6 or newer`. Missing `g++` → exit 1 naming it.

- [ ] **Step 1: Write the failing tests** (`tests/test_cli_cupti_build.py`)

```python
def test_source_is_packaged():
    assert cli_cupti.source_path().name == "pmsample.cpp" and cli_cupti.source_path().is_file()

def test_build_argv():
    argv = cli_cupti.build_argv("s.cpp", "/o/gso-pmsample", "/cuda", "/cuda/inc", "/cuda/lib", True)
    assert argv[:4] == ["g++", "-O2", "-std=c++17", "s.cpp"]
    assert "-L/cuda/lib64/stubs" in argv and "-Wl,-rpath,/cuda/lib" in argv
    assert argv[-2:] == ["-lcupti", "-lcuda"]

def test_find_cupti_targets_layout(tmp_path):
    # tmp tree: targets/aarch64-linux/include/cupti_pmsampling.h, targets/aarch64-linux/lib/libcupti.so.12
    assert cli_cupti.find_cupti(str(tmp_path)) == (inc, lib)

def test_build_without_header_fails(tmp_path, capsys):
    rc = cli_cupti.main_build(cuda_home=str(tmp_path), out=str(tmp_path / "o"), run=_never)
    assert rc == 1 and "PM sampling needs CUDA 12.6 or newer" in capsys.readouterr().err

def test_build_prints_root_copy_hint_and_never_sudo(tmp_path, capsys):
    calls = []
    rc = cli_cupti.main_build(..., run=lambda argv, **kw: calls.append(argv) or _ok())
    out = capsys.readouterr().out
    assert rc == 0 and all(a[0] != "sudo" for a in calls)
    assert "sudo install -o root -g root -m 755" in out and "/usr/local/bin/gso-pmsample" in out
```

(`main_build(cuda_home, out, run=subprocess.run, which=shutil.which) -> int` is the testable core of the `build` action.)

- [ ] **Step 2: Run tests to verify they fail** — `uv run pytest tests/test_cli_cupti_build.py -q` → FAIL

- [ ] **Step 3: Write `pmsample.cpp` and `cli_cupti.py`**

- [ ] **Step 4: Compile-check the helper (no run)**

```bash
S=$(mktemp -d); C=$(ls -d ~/.cache/uv/archive-v0/*/nvidia/cuda_cupti | head -1); T=$(dirname $(ls ~/.cache/uv/archive-v0/*/triton/backends/nvidia/include/cuda.h | head -1))
ln -sf $C/lib/libcupti.so.12 $S/libcupti.so; ln -sf $(ldconfig -p | awk '/libcuda.so.1 /{print $NF; exit}') $S/libcuda.so
g++ -O2 -std=c++17 -Wall src/gso/native/pmsample.cpp -o $S/p -I$T -I$C/include -L$S -lcupti -lcuda && echo OK-12.8
```
Then copy `cupti_pmsampling.h` to `$S/old/`, delete the `hwBufferAppendMode` member and the `AppendMode` enum (as the spike did), and `g++ -fsyntax-only … -I$S/old` first → `OK`. Do not run the binary.

- [ ] **Step 5: Run tests** — `uv run pytest tests/test_cli_cupti_build.py -q` → PASS; `uv build` and confirm `gso/native/pmsample.cpp` is in the wheel (`unzip -l dist/*.whl | grep pmsample`).

- [ ] **Step 6: Commit** — `feat: gso-pmsample CUPTI helper and gso cupti build`

---

### Task 3: `CuptiProvider`

**Files:**
- Create: `src/gso/providers/cupti.py`, `src/gso/providers/_child.py`
- Modify: `src/gso/providers/dcgm.py` (use `_child.reap` instead of its own `_reap`; behaviour unchanged)
- Test: `tests/test_cupti_provider.py`

**Interfaces:**
- Consumes: Task 1 `Header`, `parse_header_line`, `parse_row`, `KINDS`, `CUPTI_METRIC`, `SOURCE`, exit codes.
- Produces:
  - `_child.reap(proc) -> None` (the current `DcgmProvider._reap` body).
  - `CuptiProvider(gpu_uuid: str, buffer: RingBuffer, cmd: Sequence[str], *, device: int | None = 0, uuid: str | None = None, interval_ms: int = 1000, popen=subprocess.Popen, clock_ns=time.time_ns, retry_min_s=1.0, retry_max_s=30.0)` with `start()`, `stop()`, `running`, `error: str | None`, `failures`, `last_failure`, `header: Header | None`, `trigger: str | None` (from the header).
  - argv: `[*cmd, "--uuid", uuid]` if `uuid` else `[*cmd, "--device", str(device)]`, then `"--interval-ms", str(interval_ms), "--seconds", "0"`.

Ruling (spec §5.4 over §5.6): the helper runs until stopped (`--seconds 0`) and is respawned only after it fails, because a respawn after the sudo cache expires would need a password. Leftovers are prevented by stdin EOF and terminate.

Behaviour: Popen with `stdin=subprocess.PIPE, stdout=PIPE, stderr=STDOUT, text=True, bufsize=1`. Each row → one record per kind in `KINDS`: kind not in `header.fields` or in `header.dropped` → `unsupported(...)`; value None → DROPPED; else MEASURED. Error text by exit: code 3 → `no permission for GPU counters (needs root)`; code 4 → `PM sampling not available (needs CUDA 12.6+ and a Turing or newer GPU)`; a tail line containing `a password is required` → `needs sudo — run "sudo -v" first, or add a sudoers rule (gso doctor)`; else `gso-pmsample exited with code N: <last line>`. For those three, the next retry waits `retry_max_s`. `stop()` closes stdin, then `_child.reap`.

- [ ] **Step 1: Write the failing tests** (fake popen as in `tests/test_dcgm_provider.py`)

```python
HEADER = ["# gso-pmsample 1 chip=GA10B device=0 trigger=sysclk\n",
          "# fields gr_active sm_active sm_occupancy tensor_active dram_active\n",
          "# dropped dram_active: needs 2 passes\n"]

def test_argv_device_and_uuid():
    assert _provider(cmd=["sudo", "-n", "/b/gso-pmsample"])._argv() == [
        "sudo", "-n", "/b/gso-pmsample", "--device", "0", "--interval-ms", "1000", "--seconds", "0"]
    assert "--uuid" in _provider(uuid="GPU-abc", device=None)._argv()

def test_rows_become_cupti_records():
    # HEADER + "GPU 0 99.3 89.7 23.9 56.5 N/A\n" → cupti.gr_active 99.3 MEASURED, unit "%", source "cupti"

def test_dropped_kind_is_unsupported():
    # same input → cupti.dram_active Quality.UNSUPPORTED

def test_trigger_from_header():
    # provider.trigger == "sysclk" after the header

def test_exit_3_message():
    # child prints nothing, exits 3 → error == "no permission for GPU counters (needs root)"

def test_exit_4_message():

def test_password_required_message_and_backoff():
    # child prints "sudo: a password is required", exits 1 →
    # error starts with 'needs sudo — run "sudo -v" first'; the fake sleep/wait saw retry_max_s

def test_stop_reaps_child_and_closes_stdin():
    # after stop(): fake proc.stdin.closed is True and terminate() or wait() was called

def test_dcgm_provider_still_reaps():  # existing dcgm tests keep passing; this pins the shared helper
```

- [ ] **Step 2: Run** — `uv run pytest tests/test_cupti_provider.py -q` → FAIL
- [ ] **Step 3: Implement** `_child.py`, `cupti.py`; switch `dcgm.py` to `_child.reap`.
- [ ] **Step 4: Run** — `uv run pytest tests/test_cupti_provider.py tests/test_dcgm_provider.py -q` → PASS
- [ ] **Step 5: Commit** — `feat: CuptiProvider reads gso-pmsample lines`

---

### Task 4: Wire counters into detect, collector and `gso live`

**Files:**
- Modify: `src/gso/capability.py`, `src/gso/collector.py`, `src/gso/cli.py`
- Test: `tests/test_counters_wiring.py`

**Interfaces:**
- Consumes: Task 1 `resolve_pmsample_cmd`; Task 3 `CuptiProvider`.
- Produces:
  - `@dataclass CountersStatus: source: str = "none"  # "dcgm" | "cupti" | "none"; cmd: list[str] = []; cmd_source: str = ""; reason: str = ""`.
  - `Capabilities.counters: CountersStatus` (default factory → `CountersStatus()`).
  - `select_counters(caps: Capabilities, requested: str, pmsample_arg: str | None, *, resolve=resolve_pmsample_cmd) -> CountersStatus` in `capability.py`. Rules: Jetson `auto`/`cupti` → `cupti` if a command resolves, else `none` with the resolver's reason; Jetson `dcgm` → `none`, reason `DCGM is not available on Jetson`; server `auto`/`dcgm` → `dcgm` (reason empty, even if DCGM is down: the DCGM path reports that itself); server `cupti` → `cupti` or `none` with the reason; `none` → `none`, reason `turned off (--counters none)`.
  - `CollectorStatus.counters_source: str = "none"`, `CollectorStatus.counters_error: str | None = None`, `CollectorStatus.counters_trigger: str | None = None`.
  - `Collector(..., cupti_provider=None)`: when `caps.counters.source == "cupti"` builds `CuptiProvider(gpu.uuid, buffer, caps.counters.cmd, device=0 if tegra else None, uuid=None if tegra else gpu.uuid, interval_ms=dcgm_interval_ms)`, starts/stops it with the collector, and does not build the DCGM provider; when `source == "none"` on a server, no DCGM provider either and no DCGM placeholder records.
  - CLI: `gso live` and `gso doctor` gain `--counters {auto,dcgm,cupti,none}` (default `auto`) and `--pmsample-cmd CMD`. `build_collection` sets `caps.counters = select_counters(...)` after `resolve_gpu`. `--dcgm-interval-ms` help becomes `DCGM / CUPTI counter interval in ms, >= 100 (default 1000)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_server_default_is_dcgm_and_collector_unchanged():
    caps = _server_caps(); caps.counters = select_counters(caps, "auto", None)
    assert caps.counters.source == "dcgm"
    # Collector built with a fake dcgm_provider still starts it; no CuptiProvider created

def test_server_cupti_skips_dcgm():
    # resolve returns (["docker","exec","-i","gso-cupti","gso-pmsample"], "container") →
    # Collector creates CuptiProvider with uuid=gpu.uuid, device=None; DcgmProvider never built

def test_server_none_has_no_dcgm_placeholders():
    # tick pushes no dcgm.* records

def test_tegra_auto_with_helper_is_cupti():
    # device=0, uuid=None, cmd from resolve

def test_tegra_auto_without_helper_is_none():
    st = select_counters(_tegra_caps(), "auto", None,
                         resolve=lambda *a, **k: (None, 'gso-pmsample not built (run "gso cupti build")'))
    assert st.source == "none" and "gso cupti build" in st.reason

def test_tegra_dcgm_request_is_none():

def test_collector_status_carries_counters_error():
    # fake provider.error = "needs sudo — ..." → status.counters_error == that, counters_source == "cupti"
    # fake provider.trigger = "sysclk" → status.counters_trigger == "sysclk"

def test_live_parser_counters_choices():
    args = build_parser().parse_args(["live", "--counters", "cupti", "--pmsample-cmd", "x y"])
    assert args.counters == "cupti" and args.pmsample_cmd == "x y"
```

- [ ] **Step 2: Run** — `uv run pytest tests/test_counters_wiring.py -q` → FAIL
- [ ] **Step 3: Implement.** `live_buffer_capacity` stays as is (five counter records per counter tick, as for DCGM).
- [ ] **Step 4: Run** — `uv run pytest -q` (whole suite; server tests must pass untouched) → PASS
- [ ] **Step 5: Commit** — `feat: --counters selects DCGM or CUPTI; Jetson uses gso-pmsample`

---

### Task 5: Live screen

**Files:**
- Modify: `src/gso/tui/app.py`
- Test: `tests/test_tui_counters.py`

**Interfaces:**
- Consumes: Task 1 `CUPTI_METRIC`, `LABEL`; Task 4 `caps.counters`, `CollectorStatus.counters_*`.
- Produces: `_counter_charts(recs, source: str) -> list[tuple[str, str, str]]` — for `cupti`: `[(GPU Active (GR), cupti.gr_active, green), (SM Active, cupti.sm_active, cyan), (Tensor Active, cupti.tensor_active, magenta), (fourth)]`, fourth = `(DRAM Active, cupti.dram_active, yellow)` if any recent `cupti.dram_active` record is not UNSUPPORTED, else `(SM Occupancy, cupti.sm_occupancy, yellow)`.

Chart rules in `_history_text`: server with `dcgm` → unchanged. Any platform with `cupti` → the four counter charts, with a fifth line on top: `("GPU Load", "gpu.util", "white")` on Jetson, `_CHART_NVML` on servers. Jetson with `none` → `_CHART_TEGRA` unchanged. Server with `none` → `_CHART_NVML` alone. Title capture mark text stays.

Status line: with `cupti`, add `counters: cupti (<trigger>)` while it runs without error, `counters: <counters_error>` on error. With `none` on Jetson, add `counters: <caps.counters.reason>`. The `DCGM:` part is shown only when `source == "dcgm"`.

- [ ] **Step 1: Write the failing tests** (reuse the helpers of `tests/test_tui_tegra.py`)

```python
def test_tegra_cupti_charts_and_load_line():
    # labels in order: GPU Load, GPU Active (GR), SM Active, Tensor Active, DRAM Active
    # (recent cupti.dram_active MEASURED)

def test_tegra_cupti_fourth_chart_is_occupancy_without_dram():
    # cupti.dram_active UNSUPPORTED → fourth label "SM Occupancy"

def test_tegra_without_counters_keeps_load_charts():
    # counters none → labels == ["GPU Load", "GPU Clock % of max"]; status has 'gso cupti build'

def test_cupti_status_shows_trigger_and_error():
    # counters_trigger "sysclk" → "counters: cupti (sysclk)"; counters_error "needs sudo — …" → shown, no "DCGM:"

def test_server_dcgm_screen_unchanged():
    # existing DCGM chart labels and the "DCGM:" status part as before
```

- [ ] **Step 2: Run** — `uv run pytest tests/test_tui_counters.py -q` → FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** — `uv run pytest -q` → PASS
- [ ] **Step 5: Commit** — `feat: counter charts from CUPTI in gso live`

---

### Task 6: Doctor and report

**Files:**
- Modify: `src/gso/counters.py` (probe), `src/gso/cli.py` (`format_doctor`, doctor dispatch), `src/gso/live_report.py`
- Test: `tests/test_counters_doctor_report.py`

**Interfaces:**
- Consumes: Task 1, Task 4 `CountersStatus`.
- Produces:
  - `@dataclass CounterProbe: ok: bool; header: Header | None; rows: int; error: str | None`.
  - `probe_counters(cmd: list[str], *, device: int | None, uuid: str | None, run=subprocess.run, timeout_s: float = 20) -> CounterProbe` — runs `[*cmd, (--device N | --uuid U), "--interval-ms", "1000", "--seconds", "2"]`, `stdin=DEVNULL`, parses with Task 1, maps exit codes and the password message exactly like Task 3 (share one function `counters.explain_failure(rc: int | None, tail: str) -> str` used by both).
  - `format_doctor(..., counters: CountersStatus | None = None, probe: CounterProbe | None = None)`.

Doctor lines, appended after the DCGM/Tegra block, only when `counters` is given and (`platform == "tegra"` or `counters.source == "cupti"`):
- `counters: cupti (<cmd_source>)` or `counters: none - <reason>`
- `  gso-pmsample command: <shlex.join(cmd)>` when a command exists
- probe ok: `  test run: chip <chip>, trigger <trigger>, kinds <fields minus dropped, space separated>`; one `  dropped <kind>: <reason>` per dropped kind
- probe failed: `  test run failed: <error>`
- Jetson, always: `  sudoers (unattended runs): install a root-owned copy, see "gso cupti build"`
The doctor dispatch runs `probe_counters` only in those cases. Server doctor output without `--counters` stays byte-identical (extend the existing literal test).

Report: `live_report` loads records; if there are `cupti.*` device records and no `dcgm.*` device records, it maps each `cupti.<kind>` to its `DCGM_METRIC` name before analysis and records `counters = "CUPTI"` (else `"DCGM"` when `dcgm.*` exist, else `"-"`). Text report gains a line `counters: <CUPTI|DCGM|->` after the existing header lines; the HTML chart title becomes `Device activity (<CUPTI|DCGM>) and NVML util`. Reports from existing DCGM files are otherwise unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_probe_ok():
    # fake run stdout = HEADER + 2 rows, rc 0 → ok, header.chip "GA10B", rows 2

def test_probe_password_required():
    # rc 1, stdout "sudo: a password is required" → error startswith 'needs sudo'

def test_doctor_tegra_counters_lines():
    # contains "counters: cupti (" , "test run: chip GA10B, trigger sysclk, kinds gr_active sm_active sm_occupancy tensor_active",
    # "  dropped dram_active: needs 2 passes", "sudoers (unattended runs)"

def test_doctor_tegra_not_built():
    # "counters: none - gso-pmsample not built (run \"gso cupti build\")"

def test_doctor_server_default_unchanged():
    # format_doctor(server caps, counters=CountersStatus("dcgm")) == the existing literal

def test_report_maps_cupti_to_counter_rows():
    # jsonl with cupti.sm_active 80 and cupti.tensor_active 50 → text has "counters: CUPTI" and SM active mean 80.0

def test_report_dcgm_file_unchanged_except_counters_line():
```

- [ ] **Step 2: Run** — FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** — `uv run pytest -q` → PASS
- [ ] **Step 5: Commit** — `feat: gso doctor test-runs gso-pmsample; reports read CUPTI counters`

---

### Task 7: `gso cupti start|stop|status` (server container, untested on hardware)

**Files:**
- Modify: `src/gso/cli_cupti.py`
- Test: `tests/test_cli_cupti_container.py`

**Interfaces:**
- Consumes: Task 1 `CONTAINER`; Task 2 `source_path`, `build_argv` (container side uses fixed paths).
- Produces: `cli_cupti.run(args, *, run=subprocess.run, out=None, err=None) -> int` for start/stop/status; `--gpus` and `--image` (default `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`) on `start`.

Same shape and messages as `cli_dcgm.run` (status prints `gso-cupti: running|stopped|not created`; stop on a non-running container prints `…, nothing to stop`; existing stopped container + `--gpus` prints the same `--gpus is ignored` note; missing container without `--gpus` → exit 2). Create:
`docker run -d --name gso-cupti --gpus <value> --cap-add SYS_ADMIN -v <source_path()>:/opt/gso/pmsample.cpp:ro <image> sleep infinity`, then `docker exec gso-cupti sh -c "<build command for /usr/local/bin/gso-pmsample against /usr/local/cuda>"`; a failed build prints its last stderr line, removes nothing, exits 1. Reuse `cli_dcgm._gpus_value` and `cli_dcgm._docker` (import them; no copy).

- [ ] **Step 1: Write the failing tests** (fake `run` recording argv, like `tests/test_dcgm_cmd.py`)

```python
def test_status_not_created(): ...
def test_start_requires_gpus(): ...  # rc 2
def test_start_creates_with_sys_admin_and_mount():
    # argv contains "--cap-add", "SYS_ADMIN", "--gpus", '"device=2"' (as _gpus_value gives), the :ro mount, "sleep", "infinity"
def test_start_builds_inside_container():
    # second docker call is ["docker", "exec", "gso-cupti", "sh", "-c", <contains "g++" and "/usr/local/bin/gso-pmsample">]
def test_build_failure_reports_and_exits_1(): ...
def test_stop_running(): ...
```

- [ ] **Step 2: Run** — FAIL
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run** — `uv run pytest -q` → PASS
- [ ] **Step 5: Commit** — `feat: gso cupti start/stop/status for servers (untested on hardware)`

---

### Task 8: README, Jetson check script, real-board check

**Files:**
- Modify: `README.md`, `docs/limitations.md`, `scripts/jetson_check.sh`
- Test: `tests/test_live_report.py` (only if a new report assertion is needed; otherwise none)

README (English, like the rest): in "### Jetson Orin" add "SM and Tensor Core activity (CUPTI, needs sudo)": `gso cupti build`, `sudo -v`, `gso live`; the 15-minute sudo cache is per terminal (tmux panes, ssh sessions, systemd do not share it); the root-owned copy + sudoers line from Task 2 for unattended runs and the warning never to allow a user-writable path; charts shown (GR, SM, Tensor, SM Occupancy; DRAM only if the chip fits it); counters are exclusive (ncu / nsys GPU metrics / DCGM profiling on the same GPU fail while gso samples). Under servers: `--counters cupti` with `gso cupti start --gpus N`, marked **untested**. `docs/limitations.md`: add the exclusivity and the untested server path.

`scripts/jetson_check.sh`: add, before the existing steps, `$GSO cupti build` and `sudo -v`; replace the torch load with a two-phase load (10 s FP16 matmul, then 10 s FP32 with `torch.backends.cuda.matmul.allow_tf32 = False`), each phase writing its start/end epoch seconds to `${TMPDIR:-/tmp}/gso-jetson-phases.txt`; lengthen the headless export to 30 s; the python summary prints per-phase means of `cupti.sm_active` and `cupti.tensor_active` and the pass criteria: FP16 tensor > 20, FP32 tensor < 5, SM > 50 in both phases, and no `Traceback` in the logs. Keep `GSO=${GSO:-gso}` and the existing ready-marker logic.

- [ ] **Step 1: Edit docs and script.** `bash -n scripts/jetson_check.sh` → no output.
- [ ] **Step 2: Full checks** — `uv run pytest -q`, `uv run ruff check src tests scripts`, `uv run ruff format --check src tests scripts`, public check → `history hits: 0`.
- [ ] **Step 3: Commit** — `docs: CUPTI counters on Jetson; jetson_check covers FP16/FP32 tensor activity`
- [ ] **Step 4: Real-board check (user, after the final review):** on the Orin Nano and the AGX Orin, `git pull && GSO="uv run gso" bash scripts/jetson_check.sh`, plus `sudo -v && uv run gso live` for 20 s under `load.py`; paste the output. Pass = the criteria above on both boards. Fix mismatches before any push/PR.
