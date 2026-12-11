# gso live on Jetson Orin — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `gso live`, `gso live --headless` and `gso doctor` work on a Jetson Orin (JetPack 6.2, no root): GPU load, clock and cap, power mode, temperature, power, shared RAM and the user's own GPU processes, read from sysfs/procfs instead of NVML.

**Architecture:**
- **Reading the device:** A new `gso/tegra.py` finds the Tegra iGPU and its sysfs paths once, and returns them as `TegraInfo`. It also reads the power mode with `nvpmodel -q`.
- **Sampling:** A new `gso/providers/tegra.py` (`TegraProvider`) samples those paths every tick into the existing `Record` stream. It uses the same interface as `NvmlProvider`.
- **Choosing the path:** `capability.detect()` uses Tegra when the device tree says `nvidia,tegra` and the probe finds a GPU, and NVML otherwise. The Collector, doctor and TUI branch on `caps.platform`.

**Tech Stack:** Python ≥3.10, Textual, pytest. No new dependencies.

**Spec:** `docs/specs/2026-12-11-jetson-live.md`

## Global Constraints

- **No root or sudo.**
  - Nothing may require root.
  - An unreadable file is a missing value: Record `DROPPED` if the file exists but the read fails, `UNSUPPORTED` if the file is absent. It is never an exception that reaches the TUI.
- **Server behaviour unchanged.** With no `nvidia,tegra` in `<root>/proc/device-tree/compatible`, `detect()` behaves exactly as today (`platform == "nvml"`), and all existing tests pass unchanged.
- **Python 3.10 compatible** (JetPack 6.2's python3). Do not use `typing.Self`, `ExceptionGroup`, `tomllib` or 3.11+ syntax.
- **Units and scales:**
  - `load` is per mille, so `/10` gives %.
  - devfreq `cur_freq`, `max_freq` and `available_frequencies` are in Hz, so `/1e6` gives MHz.
  - thermal `temp` is in m°C, so `/1000` gives °C.
  - INA3221 `inN_input` is in mV and `currN_input` is in mA, so W = mV × mA / 1e6.
- **Metric names:**
  - Same names as on servers: `gpu.util`, `gpu.mem_used` (= MemTotal − MemAvailable, in MiB), `gpu.power` (the rail whose label contains `GPU`), `gpu.temp` (`gpu-thermal`).
  - New: `gpu.temp_tj` (`tj-thermal`), `gpu.clock` and `gpu.clock_max` (MHz), `gpu.clock_pct` (= cur_freq / hardware max × 100), `board.power` (rail `VDD_IN` only).
  - Always UNSUPPORTED on Tegra: `gpu.enc_util`, `gpu.dec_util`, and per process `proc.mem_used` and `proc.sm_util`.
  - `proc.is_mps` is always 0.
  - `source = "tegra"`.
- **Rails are never summed.**
  - Known board-total rail names: `("VDD_IN",)`.
  - The GPU rail is the first label (in hwmon/channel order) that contains `GPU`.
- **GPU process devices:** a process counts when one of its fd links points at `/dev/nvhost-gpu`, `/dev/nvhost-as-gpu`, `/dev/nvgpu/igpu0/channel`, `/dev/nvgpu/igpu0/as` or `/dev/nvgpu/igpu0/tsg`. Nothing else counts.
- **`nvpmodel`:** look it up on `PATH`, else use `/usr/sbin/nvpmodel`. Timeout 2 s. Refresh every 30 s. A failure keeps the previous value, which starts as `None`. It never stops sampling.
- **GpuInfo on Tegra:**

  | field | value |
  |---|---|
  | `index` | 0 |
  | `uuid` | `"TEGRA-" + slug(model)`, where slug = lowercase, runs of non-alphanumerics → `-`, stripped |
  | `name` | model string from `<root>/proc/device-tree/model` (NULs stripped) |
  | `driver` | `"R36.4.7"` built from the first line of `<root>/etc/nv_tegra_release` |
  | `mig_enabled` | False |
  | `mem_total_mib` | MemTotal / 1024 |
  | `power_limit_w` | None |

- **Tests use fake roots** under `tmp_path`, built by `tests/tegra_fixtures.py` from the real values in spec §3. Never read the real `/sys` in a test.
- **Public repo:** no Jetson host names, IPs, user names or serial numbers in committed files. Model strings and generic sysfs paths are fine. Run `.superpowers/sdd/2026-11-25-gso-mvp/public-check.sh` before any push.
- **Commits:** `git -c user.name=StarMine -c user.email=40516203+KangHongJun@users.noreply.github.com commit`, with the message ending in `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A server (x86, no device tree) or an ARM box that is not Tegra:** `detect()` returns `platform == "nvml"` and never calls the Tegra probe's sysfs reads beyond `compatible`. (Task 3 test `test_detect_non_tegra_uses_nvml`.)
2. **A value that cannot be read while running:** AGX's `gpu-thermal` raises `BlockingIOError` (EAGAIN) while the GPU idles, and a `currN_input` can be missing. That metric becomes DROPPED or UNSUPPORTED and every other metric is still emitted. (Task 2 tests.)
3. **A different board layout:** two INA3221 chips (`1-0040/hwmon1` and `1-0041/hwmon2`), and no `VDD_IN`. Rails are found by globbing labels. `board.power` is UNSUPPORTED and `gpu.power` uses `VDD_GPU_SOC`. (Task 1 AGX fixture test.)
4. **`nvpmodel` missing, failing or hanging:** `power_mode` stays `None`, then shows the last good value, and a tick never takes longer than about 2 s because of it. (Task 1 and Task 2 tests.)
5. **A process that exits or denies access during the fd scan:** it is skipped silently. The other processes are still found, and the user's own processes are found. (Task 2 test.)

---

### Task 1: Find the Tegra GPU and its paths

**Files:**
- Create: `src/gso/tegra.py`
- Create: `tests/tegra_fixtures.py`
- Test: `tests/test_tegra_probe.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class Rail:
    label: str          # "VDD_GPU_SOC"
    volt_path: str      # .../inN_input (mV)
    curr_path: str      # .../currN_input (mA)

@dataclass(frozen=True)
class TegraInfo:
    model: str                  # "NVIDIA Jetson AGX Orin Developer Kit"
    l4t: str | None             # "R36.4.3"
    load_path: str
    devfreq_dir: str            # .../class/devfreq/17000000.gpu
    hw_max_mhz: float | None    # max of available_frequencies
    rails: tuple[Rail, ...]     # every rail found, hwmon order
    gpu_rail: Rail | None       # first label containing "GPU"
    board_rail: Rail | None     # label in BOARD_RAILS
    gpu_temp_path: str | None   # thermal_zone*/temp whose type == "gpu-thermal"
    tj_temp_path: str | None    # type == "tj-thermal"
    mem_total_mib: float | None

BOARD_RAILS = ("VDD_IN",)
NVPMODEL_FALLBACK = "/usr/sbin/nvpmodel"
NVPMODEL_TIMEOUT_S = 2

def is_tegra(root: str = "/") -> bool
def probe(root: str = "/") -> TegraInfo | None
def gpu_info(info: TegraInfo) -> GpuInfo            # the GpuInfo row from Global Constraints
def query_power_mode(run=subprocess.run, which=shutil.which) -> str | None
```

  `tests/tegra_fixtures.py` provides `make_nano(root: Path) -> Path` and `make_agx(root: Path) -> Path`. Each writes a fake tree with spec §3's values:
  - `proc/device-tree/{compatible,model}`, `etc/nv_tegra_release`, `proc/meminfo`
  - `sys/devices/platform/17000000.gpu/load`
  - `sys/class/devfreq/17000000.gpu/{cur_freq,max_freq,available_frequencies,governor}`
  - `sys/class/thermal/thermal_zone*/{type,temp}`
  - `sys/bus/i2c/drivers/ina3221/<addr>/hwmon/hwmonN/{inN_label,inN_input,currN_input}`

  For AGX, also write `in7_label` "sum of shunt voltages" with no `curr7_input`.

- [ ] **Step 1: Write the failing tests** in `tests/test_tegra_probe.py`:

```python
def test_probe_nano(tmp_path):
    info = probe(str(make_nano(tmp_path)))
    assert info.model.startswith("NVIDIA Jetson Orin Nano")
    assert info.l4t == "R36.4.7"
    assert info.hw_max_mhz == 1020.0
    assert [r.label for r in info.rails] == ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
    assert info.gpu_rail.label == "VDD_CPU_GPU_CV"
    assert info.board_rail.label == "VDD_IN"
    assert info.gpu_temp_path.endswith("/temp") and info.tj_temp_path.endswith("/temp")

def test_probe_agx_two_chips_no_vdd_in(tmp_path):
    info = probe(str(make_agx(tmp_path)))
    assert info.l4t == "R36.4.3"
    assert info.hw_max_mhz == 1300.5
    assert [r.label for r in info.rails] == ["VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0", "VDDQ_VDD2_1V8AO"]
    assert info.gpu_rail.label == "VDD_GPU_SOC"
    assert info.board_rail is None          # rails are never summed

def test_sum_of_shunt_voltages_is_not_a_rail(tmp_path): ...   # no Rail labelled "sum of shunt voltages"
def test_is_tegra_false_without_device_tree(tmp_path): assert not is_tegra(str(tmp_path))
def test_is_tegra_false_for_other_arm(tmp_path): ...          # compatible "raspberrypi,4-model-b\0brcm,bcm2711\0"
def test_probe_none_without_gpu_devfreq(tmp_path): ...        # tegra compatible but no */devfreq/*.gpu -> None
def test_gpu_info_row(tmp_path):
    g = gpu_info(probe(str(make_agx(tmp_path))))
    assert (g.index, g.uuid, g.driver, g.mig_enabled, g.power_limit_w) == (
        0, "TEGRA-nvidia-jetson-agx-orin-developer-kit", "R36.4.3", False, None)
def test_query_power_mode_parses_first_line(): ...           # stdout "NV Power Mode: MODE_50W\n3\n" -> "MODE_50W"
def test_query_power_mode_fallback_path(): ...               # which() -> None: argv[0] == "/usr/sbin/nvpmodel"
def test_query_power_mode_timeout_or_error_is_none(): ...    # TimeoutExpired, FileNotFoundError, rc != 0 -> None; timeout kwarg == 2
```

- [ ] **Step 2: Run and see them fail.**
  Run: `uv run pytest tests/test_tegra_probe.py -q`
  Expected: ImportError for `gso.tegra`.

- [ ] **Step 3: Implement `src/gso/tegra.py`.**
  - Find the GPU's devfreq directory with a glob on `sys/class/devfreq/*.gpu`.
  - Look for the load file at `sys/devices/platform/<name>/load` first, then glob `sys/devices/platform/**/<name>/load`.
  - Find rails with a glob on `sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label`, sorted by path then channel number. Skip a label when its `curr` file is absent.
  - Read files with `errors="replace"`. Any `OSError` while probing an optional item leaves that item `None`.

- [ ] **Step 4: Run and see them pass.**
  Run: `uv run pytest tests/test_tegra_probe.py -q`
  Expected: all pass.

- [ ] **Step 5: Commit** with the message `feat: find a Jetson Orin GPU and its sysfs paths`.

---

### Task 2: TegraProvider

**Files:**
- Create: `src/gso/providers/tegra.py`
- Test: `tests/test_tegra_provider.py`

**Interfaces:**
- Consumes: `TegraInfo`, `Rail` and `query_power_mode` from Task 1, and the fixtures.
- Produces:

```python
SOURCE = "tegra"
PROC_SCAN_EVERY_S = 5
POWER_MODE_REFRESH_S = 30
GPU_DEVICES = ("/dev/nvhost-gpu", "/dev/nvhost-as-gpu",
               "/dev/nvgpu/igpu0/channel", "/dev/nvgpu/igpu0/as", "/dev/nvgpu/igpu0/tsg")

class TegraProvider:
    def __init__(self, info: TegraInfo, uuid: str, root: str = "/",
                 read_text=None, power_mode_query=None, clock_s=time.monotonic) -> None
    power_mode: str | None      # last good nvpmodel answer
    def open(self) -> None      # first power-mode query
    def close(self) -> None
    def sample(self, now_ns: int) -> list[Record]
```

  - `read_text(path) -> str` is injectable so a test can raise `BlockingIOError`.
  - `power_mode_query() -> str | None` defaults to `query_power_mode`.

- [ ] **Step 1: Write the failing tests.** `vals(recs)` maps metric → value for device records.

```python
def test_sample_agx_values(tmp_path):
    root = make_agx(tmp_path)
    p = TegraProvider(probe(str(root)), "TEGRA-x", root=str(root), power_mode_query=lambda: "MODE_50W")
    p.open()
    v = vals(p.sample(1))
    assert v["gpu.util"] == 0.0
    assert v["gpu.clock"] == 306.0 and v["gpu.clock_max"] == 816.0
    assert round(v["gpu.clock_pct"], 1) == round(306 / 1300.5 * 100, 1)
    assert round(v["gpu.power"], 3) == round(19880 * 120 / 1e6, 3)     # VDD_GPU_SOC
    assert v["gpu.temp_tj"] == 50.375
    assert p.power_mode == "MODE_50W"
    assert all(r.source == "tegra" for r in p.sample(2))

def test_board_power_unsupported_on_agx(tmp_path): ...       # board.power quality UNSUPPORTED, value None
def test_board_power_nano(tmp_path): ...                     # board.power == 5040 * 904 / 1e6
def test_mem_used_is_total_minus_available(tmp_path): ...    # nano meminfo -> (7802744 - 3972696) / 1024
def test_gpu_thermal_eagain_is_dropped(tmp_path):
    # read_text raises BlockingIOError for the gpu-thermal path:
    # gpu.temp is DROPPED, and gpu.temp_tj and gpu.util are still MEASURED
    ...
def test_enc_dec_unsupported(tmp_path): ...
def test_process_scan_finds_own_gpu_processes(tmp_path):
    # fake proc/<pid>/fd links:
    #   pid 100 -> /dev/nvgpu/igpu0/channel   (counted)
    #   pid 200 -> /dev/nvgpu/igpu0/ctrl only (not counted)
    #   pid 300 -> fd dir raises PermissionError (skipped)
    # expect proc records only for 100: proc.mem_used and proc.sm_util UNSUPPORTED, proc.is_mps 0.0
    ...
def test_process_scan_runs_every_5_s(tmp_path): ...          # fake clock: scan at t=0, cached at t=4, rescan at t=5
def test_power_mode_refresh_keeps_last_good(tmp_path): ...   # query returns "MAXN_SUPER", then None at t=30 -> still "MAXN_SUPER"
def test_power_mode_not_queried_every_tick(tmp_path): ...    # 10 samples within 29 s -> the query is called once
```

- [ ] **Step 2: Run and see them fail.**
  Run: `uv run pytest tests/test_tegra_provider.py -q`
  Expected: ImportError.

- [ ] **Step 3: Implement `TegraProvider`.**
  - Follow `NvmlProvider` (`_rec`, `_unsup`, `_dropped`).
  - Return the cached process records between scans.
  - Process names are not part of the provider; the Collector already reads `/proc/<pid>/comm`.

- [ ] **Step 4: Run and see them pass.**
  Run: `uv run pytest tests/test_tegra_provider.py -q`

- [ ] **Step 5: Commit** with the message `feat: sample a Jetson Orin GPU from sysfs`.

---

### Task 3: Detect Tegra; choose the provider; `--gpu` optional

**Files:**
- Modify: `src/gso/capability.py` (`Capabilities`, `detect()`)
- Modify: `src/gso/collector.py` (`CollectorStatus`, `Collector.__init__`, `_tick`, `_refresh_mps`)
- Modify: `src/gso/cli.py` (`--gpu` on `live`, `build_collection`, the GPU check in `run_headless`)
- Test: `tests/test_capability.py`, `tests/test_collector.py`, `tests/test_cli_live.py`

**Interfaces:**
- Consumes: `is_tegra`, `probe` and `gpu_info` from Task 1, and `TegraProvider` from Task 2.
- Produces:
  - `Capabilities.platform: str = "nvml"` (`"nvml" | "tegra"`)
  - `Capabilities.tegra: TegraInfo | None = None`
  - `detect(..., root: str = "/")`
  - `CollectorStatus.power_mode: str | None = None`, copied from the provider each tick
  - `cli.resolve_gpu(args_gpu: int | None, caps) -> int | str`, which returns the index or a usage-error message

- [ ] **Step 1: Write the failing tests.**

```python
def test_detect_tegra(tmp_path):
    caps = detect(nvml=FakeNvmlRaises(), root=str(make_nano(tmp_path)), run=..., which=lambda c: None)
    assert caps.platform == "tegra" and caps.tegra is not None
    assert [g.index for g in caps.gpus] == [0] and caps.nvml_error is None
    assert caps.dcgm.available is False and caps.dcgm.reason == "not available on Jetson"
    assert caps.mps_active is False

def test_detect_tegra_does_not_touch_nvml(tmp_path): ...    # nvml fake records calls -> no nvmlInit
def test_detect_non_tegra_uses_nvml(tmp_path): ...          # empty root + working fake nvml -> platform "nvml", same gpus as today
def test_collector_uses_tegra_provider(tmp_path): ...       # caps.platform == "tegra": no NvmlProvider or DcgmProvider built, no MPS query, records have source "tegra"
def test_collector_status_power_mode(tmp_path): ...         # after one tick, status.power_mode == the provider's value
def test_resolve_gpu_single_gpu_default(): assert resolve_gpu(None, caps_with([0])) == 0
def test_resolve_gpu_many_needs_flag(): assert "--gpu" in resolve_gpu(None, caps_with([0, 1, 2]))  # message lists 0, 1, 2
def test_resolve_gpu_explicit_kept(): assert resolve_gpu(2, caps_with([0, 1, 2])) == 2
def test_live_without_gpu_on_tegra_builds(tmp_path): ...    # build_live(parse_args(["live"])) with detect patched to tegra caps -> app watches GPU 0
```

- [ ] **Step 2: Run and see them fail.**
  Run: `uv run pytest tests/test_capability.py tests/test_collector.py tests/test_cli_live.py -q`

- [ ] **Step 3: Implement.**
  - **`detect()`:** check `is_tegra(root)` first. When it is true and `probe(root)` returns info:
    - build caps from `gpu_info(info)`
    - `DcgmStatus(available=False, reason="not available on Jetson", fields={})`
    - `nsys_path` as today
    - `mps_active=False`
    - do not import `pynvml`

    Otherwise run today's path unchanged.
  - **`--gpu`:** change it to `default=None`. `build_collection` calls `resolve_gpu` after `detect()`. On a string result it prints `gso: <msg>` and exits 2. Every later use reads the resolved index.
  - **Collector:** when `caps.platform == "tegra"`:
    - build `TegraProvider(caps.tegra, gpu.uuid)` in the NVML provider's slot
    - skip DCGM and the MPS refresh
    - keep reporting errors through `nvml_error`, with the prefix `Tegra: `

- [ ] **Step 4: Run** the three test files, then `uv run pytest -q`.
  Expected: everything passes, and the existing tests pass unchanged.

- [ ] **Step 5: Commit** with the message `feat: use the Tegra provider on Jetson; --gpu optional with one GPU`.

---

### Task 4: `gso doctor` on Jetson

**Files:**
- Modify: `src/gso/cli.py` (`format_doctor`)
- Test: `tests/test_capability.py` (where the `format_doctor` tests live)

**Interfaces:**
- Consumes: `caps.platform`, `caps.tegra` and `query_power_mode`.
- Produces: `format_doctor(caps, dcgmi=None, containers=None, power_mode=None)`.

- [ ] **Step 1: Write the failing test** `test_doctor_tegra_agx`, using AGX fixture caps and `power_mode="MODE_50W"`. The output must contain these lines exactly:

```
platform: tegra (NVIDIA Jetson AGX Orin Developer Kit, L4T R36.4.3)
gpu load: <root>/sys/devices/platform/17000000.gpu/load
gpu clock: 306 / 816 MHz (hardware max 1300 MHz)
power rails: VDD_GPU_SOC, VDD_CPU_CV, VIN_SYS_5V0, VDDQ_VDD2_1V8AO (gpu: VDD_GPU_SOC, board: none)
power mode: MODE_50W
memory bandwidth (EMC): not available without root
```

  The output also has no `DCGM:` line and no `MPS active:` line. A second test, `test_doctor_server_unchanged`, checks that a server caps object gives byte-for-byte the same text as before.

- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.** For `platform == "tegra"`:
  - The `GPUs` table keeps its columns, with `DCGM id` shown as `-`.
  - Then come the lines above. The `nsys:` and `root:` lines and the container lines stay as they are.
  - `cmd_doctor` passes `query_power_mode()` only on Tegra.
- [ ] **Step 4: Run and see them pass.**
- [ ] **Step 5: Commit** with the message `feat: gso doctor shows Jetson sysfs sources`.

---

### Task 5: The live screen on Jetson

**Files:**
- Modify: `src/gso/tui/app.py` (`_header_text`, `_history_text`, `_status_text`)
- Modify: `src/gso/tui/widgets.py`, only if a helper for MHz is needed
- Test: new `tests/test_tui_tegra.py` (reuse helpers from `tests/test_tui_live.py`)

**Interfaces:**
- Consumes: `caps.platform`, `caps.tegra`, `CollectorStatus.power_mode`, and the metrics from Global Constraints.
- Produces: `_CHART_TEGRA = [("GPU Load", "gpu.util", "green"), ("GPU Clock % of max", "gpu.clock_pct", "cyan")]`.

- [ ] **Step 1: Write the failing tests.** Drive `GsoApp` with Tegra caps (AGX fixture) and a buffer pre-filled with Records:
  - `gpu.util` 42
  - `gpu.clock` 612
  - `gpu.clock_max` 816
  - `gpu.clock_pct` 47.1
  - `gpu.temp` DROPPED
  - `gpu.temp_tj` 56
  - `gpu.power` 2.4
  - `board.power` UNSUPPORTED
  - `gpu.mem_used` 14027

```python
async def test_tegra_header(...):
    line1, line2 = header_plain(app)
    assert "NVIDIA Jetson AGX Orin Developer Kit" in line1 and "L4T R36.4.3" in line1
    assert "power mode MODE_50W" in line1 and "MPS" not in line1
    assert "CLK 612 / 816 MHz (capped 816 of 1300)" in line1
    assert "TEMP tj 56 C" in line1                  # gpu temp dropped: tj only
    assert "POW 2.4 W (VDD_GPU_SOC)" in line1
    assert "NVDEC" not in line1 and "NVENC" not in line1
    assert "RAM" in line2 and "shared" in line2 and "MEM" not in line2

async def test_tegra_header_gpu_temp_present(...): ...   # gpu.temp 54 -> "TEMP 54 C (tj 56)"
async def test_tegra_not_capped(...): ...                # clock_max == hw max -> "CLK 612 / 1300 MHz" with no "capped"
async def test_tegra_charts(...): ...                    # history shows "GPU Load" and "GPU Clock % of max", no "GPU Active (GR)" and no "NVML"
async def test_tegra_status_has_no_dcgm_line(...): ...   # status text has no "DCGM:"
async def test_server_header_unchanged(...): ...         # existing NVML header test still passes as is
```

- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.** Branch on `self._caps.platform == "tegra"` in the three methods.
  - **Line 1:** badge, model, `  L4T <l4t> · power mode <mode or N/A>`. On the right, the sensors `CLK …`, `TEMP …` and `POW …`.
  - **Line 2:** the `GPU` meter, and the `RAM` meter labelled `RAM` with the text `<used>/<total> shared`.
  - **Charts:** use `_CHART_TEGRA` in place of the DCGM and NVML lists. Charts stay 0–100 %.
  - **Status:** skip the DCGM part. Show `Tegra: <err>` in place of `NVML: <err>`.
- [ ] **Step 4: Run** the new tests, then `uv run pytest -q`.
- [ ] **Step 5: Commit** with the message `feat: gso live screen for Jetson Orin`.

---

### Task 6: Reports, README, and the real check on Nano and AGX

**Files:**
- Modify: `src/gso/live_report.py`, only if the test below fails
- Modify: `README.md`
- Create: `scripts/jetson_check.sh`
- Test: `tests/test_live_report.py`

- [ ] **Step 1: Write a failing-or-passing test** `test_report_ignores_tegra_only_metrics`. A JSONL with `source "tegra"` and the new metrics (`gpu.clock`, `gpu.clock_pct`, `gpu.temp_tj`, `board.power`) must make `gso report` produce text without error. The existing `gpu.util` and `gpu.power` lines must show values.
- [ ] **Step 2: Run it,** and fix `live_report.py` only if it fails.
- [ ] **Step 3: Add the README section** "Jetson Orin" under Usage:
  - install with `pip install -e .`, or `uv sync` with Python 3.10
  - `gso doctor`
  - `gso live` with no `--gpu`
  - what is shown and what is N/A, with reasons: EMC needs root; per-process GPU values are not exposed; F4 needs nsys
  - mention that the AGX example shows `capped 816 of 1300` under MODE_50W

  Use no host names.
- [ ] **Step 4: Write `scripts/jetson_check.sh`** (read-only). It runs:
  - `gso doctor`
  - `timeout 15 gso live --headless --duration 10 --export /tmp/gso-jetson.jsonl`
  - a one-line summary of the exported metrics (`python3 -c` that counts records per metric and source)
  - a small CUDA load if `python3 -c "import torch"` works (10 s of matmul on `cuda`), else a note asking for any CUDA program to be started meanwhile

  Then it prints the `gso live --headless` output during that load.
- [ ] **Step 5: Run** `uv run pytest -q`, `uv run ruff check src tests scripts`, `uv run ruff format --check src tests scripts` and the public check. Commit with the message `docs: Jetson Orin in README; jetson_check.sh`.
- [ ] **Step 6: Real check (user, on Orin Nano and AGX Orin).** The controller cannot reach the Jetsons. Ask the user to run `git pull && bash scripts/jetson_check.sh` on each board, then run `gso live` for 10 s while a CUDA program runs, and paste the output and a screenshot or the screen text. Pass criteria per board:
  - doctor shows `platform: tegra` with that board's rails
  - headless exports `gpu.util`, `gpu.clock`, `gpu.temp_tj` and `gpu.power` with `source tegra`
  - `gpu.util` rises above 0 under the CUDA load
  - the CUDA process appears in the process table
  - no traceback

  Fix any mismatch, for example the process device list, in a follow-up commit with a test.
