# gpu-sched-observatory
See who actually runs on your GPU, and when. A TUI for context switching, kernel overlap, and CUDA MPS impact.

`gso` is a Python tool for NVIDIA GPUs that sit between `nvtop`-style monitors and a full
Nsight Systems session. It answers questions that GPU utilisation alone cannot:

- Which resource inside the GPU is saturating (SM, Tensor pipes, DRAM)?
- Which processes take turns on the GPU, and how often does the context change?
- What does CUDA MPS change for throughput and tail latency, measured as an A/B run?

It is an MVP. Read [Limitations](#limitations) before trusting any number: several metrics
are estimates and the tool says so on screen.

## What it shows

| Command | What you get |
|---|---|
| `gso doctor` | What can be measured on this machine: GPUs, driver, MIG, DCGM, nsys, root, MPS. |
| `gso dcgm` | Starts, stops or shows the DCGM container (`gso-dcgm`) the other commands then use on their own. |
| `gso live` | An nvtop-style terminal screen for one GPU: a header with GPU and memory bars, temperature, power, NVDEC and NVENC; a per-process table; and thin line charts of the history, one per DCGM metric (GPU Active (GR), SM Active, Tensor Active, DRAM Active; up to 5 minutes, as wide as the terminal; SM Occupancy is collected for `--export` and `gso report` but not charted). `F2` metrics, `F3` timeline, `F4` capture, `F5` compare. |
| `gso capture` | One on-demand Nsight Systems capture (5 to 10 s). Writes a JSON summary and a text timeline of context intervals. A launched capture adds a kernel breakdown. |
| `gso analyze` | The same report for an nsys file captured elsewhere (another account, a container). |
| `gso bench` | An MPS A/B benchmark of two workloads on one GPU under five MPS conditions. |
| `gso compare` | A comparison report (terminal and optional markdown) of a `gso bench` run. |
| `gso report` | A summary (terminal and optional HTML) of one or more `gso live --export` JSONL files. |

### Screens

Live view, drawn from **synthetic data** to show the layout (a scripted pattern: idle, a
steady load, then a varying one; regenerate it with `scripts/demo_live_screenshot.py`). The
numbers are not a measurement. A measured 0 sits on a chart's baseline; time with no sample,
such as before gso started, is left blank, never drawn as zero.

![Live view](docs/images/live.svg)

F5 compare view, loaded with `--bench-dir` from a real two-process memory-bound run
(n=3 repetitions; see the caveats in the example below):

![F5 compare view](docs/images/compare.svg)

F3 timeline, from a stored 10 s global capture of two contending processes on GPU 1. It
shows the same intervals under both context-interval constructions (`restore_save` and
`hold`), which are estimates and differ from each other. The header row shows `N/A` because
this screenshot was rendered from the stored capture without live collection:

![F3 timeline](docs/images/timeline.svg)

## Requirements

- Linux x86_64, an NVIDIA GPU, and an NVIDIA driver (NVML is used through `nvidia-ml-py`).
  Verified with driver 580.126.20.
- Python 3.10 or newer. Developed and tested with Python 3.12.
- [`uv`](https://docs.astral.sh/uv/) is used in the examples below.
- Optional, each unlocks more:
  - **DCGM** (`dcgmi` and a running host engine, for example the NVIDIA DCGM container) for
    SM Active, SM Occupancy, Tensor Active and DRAM Active. Without it, or while it fails
    (for example another profiler holds the GPU), those charts are empty, a GPU Util (NVML)
    chart is shown on top, and everything else still works. `gso dcgm start --gpus all` runs it in a
    container (see [Setting up another server](#setting-up-another-server)). gso finds the GPU's DCGM id by its UUID (`dcgmi discovery -l`),
    so a container that numbers GPUs differently needs no extra option; `--dcgm-gpu-index`
    overrides the lookup.
  - **Nsight Systems (`nsys`)** for `gso capture`, the live capture key, and profiled bench
    runs. Verified with 2026.6.1.
  - **CUDA MPS** (`nvidia-cuda-mps-control`) for `gso bench`.
  - The `bench` dependency group (PyTorch, TensorRT, ONNX, ...) for the benchmark workloads.

### Root and non-root

gso never calls `sudo`. Everything was verified without root. In that mode:

- nsys global capture works and decodes PIDs for your own processes.
- **Other users' processes appear as one masked context without a PID.** Timestamp
  precision for them may also be lower.
- What a root capture would show instead was **not** verified. The related verdicts in
  [`docs/verification/RESULTS.md`](docs/verification/RESULTS.md) (G2 and G4) are marked
  provisional for that reason. If you capture as root yourself, expect differences and
  treat the masking notes in the output as not applicable.

## Install

As a command on your PATH (live, capture, analyze, compare, report, doctor, dcgm):

```bash
uv tool install git+https://github.com/KangHongJun/gpu-sched-observatory
gso --help
uv tool upgrade gso           # later, to update
```

From a clone, which you need for the benchmark workloads and for development (the examples
below use this form, `uv run gso ...`; with the tool install, drop `uv run`):

```bash
git clone https://github.com/KangHongJun/gpu-sched-observatory
cd gpu-sched-observatory
uv sync                       # live, capture, compare, doctor
uv sync --group bench         # additionally, the benchmark workloads
uv run gso --help
```

For development: `uv sync --group dev && uv run pytest -q`.

### Setting up another server

1. Install uv without root, if the server has none:
   `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Install gso: `uv tool install git+https://github.com/KangHongJun/gpu-sched-observatory`
3. Start DCGM in a container (needs docker with the NVIDIA runtime, no sudo):

   ```bash
   gso dcgm start --gpus all       # or only some host GPUs: --gpus 2, --gpus 0,2
   gso doctor                      # DCGM: available, dcgmi command: docker exec gso-dcgm dcgmi
   gso live --gpu 0
   ```

   `gso dcgm start` creates the container `gso-dcgm` from
   `nvcr.io/nvidia/cloud-native/dcgm:4.8.0-ubuntu24.04` (`--image` to change it) and waits
   until the host engine answers. Run again, it restarts a stopped container (its GPU list
   is kept; `docker rm gso-dcgm` first to change it). `gso dcgm stop` stops it and
   `gso dcgm status` shows its state. `--gpus` has no default, so you choose which GPUs it
   may see.

Which `dcgmi` the commands use, first match wins: `--dcgmi-cmd`, the `GSO_DCGMI_CMD`
environment variable (for a DCGM somewhere else, e.g. `export GSO_DCGMI_CMD="docker exec
my-dcgm dcgmi"`), the `gso-dcgm` container while it runs, else `dcgmi` on PATH.
`gso doctor` prints the one it used.

Optional, **untested on hardware**: CUPTI counters instead of DCGM. `gso cupti start --gpus N`
runs a helper container (`gso-cupti`, default image
`nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`, `--cap-add SYS_ADMIN`; `--gpus` has no
default), then `gso live --gpu N --counters cupti`. `gso cupti stop` and `gso cupti status`
manage it. The counters are exclusive (see Jetson Orin below). Without `--counters`, servers
keep using DCGM.

The server needs no clone and no build: gso needs only the NVIDIA driver, `nvidia-ml-py` and
`textual`. For a server without internet, build a wheel here with `uv build` and install it
there with `uv tool install ./dist/gso-*.whl`; its two dependencies must then come from a
local package index or wheel directory (`--find-links`).

## Usage

Every command that touches a GPU (`live`, `capture`, `bench`) requires `--gpu`, except on
a machine with exactly one GPU (a Jetson), where it may be left out. There is no
default GPU on a multi-GPU machine, so you never touch a GPU by accident on a shared machine. `doctor` and
`compare` take no `--gpu`.

### `gso doctor`

```bash
uv run gso doctor
uv run gso doctor --dcgmi-cmd "docker exec my-dcgm dcgmi"   # a DCGM gso does not find itself
```

Lists the GPUs with driver, MIG state and DCGM id, and reports whether DCGM, nsys, root and
MPS are available, with the reason when something is not. The DCGM id column is `-` for a
GPU that DCGM does not list and `N/A` when the DCGM GPU list could not be read.

### `gso live`

```bash
uv run gso live --gpu 0
uv run gso live --gpu 0 --interval 1.0 --dcgm-interval-ms 100
uv run gso live --gpu 0 --bench-dir results/run1      # enables the F5 Compare view
uv run gso live --gpu 0 --headless --duration 60 --export metrics.jsonl
uv run gso live --gpu 0 --headless --export obs.jsonl --rotate 3600   # until Ctrl-C/SIGTERM
```

- `--interval` is the refresh period (default 1 s, at least 0.1). `--dcgm-interval-ms`
  is the DCGM sampling period (default 1000, at least 100). 100 ms sampling is an option;
  in one test it stayed within run-to-run variation (see [Overhead](#overhead)).
- `--export PATH` writes metric records as `.jsonl` or `.csv`. In the interactive screen the
  file is written when you quit and holds the last 5 minutes at most. With `--headless`
  it is streamed for the whole run.
- `--headless` runs without the screen, for `--duration SECONDS` or, without it, until
  Ctrl-C or SIGTERM. Both end the run in an orderly way and the export is still committed.
  Exit codes: 0 records written, 1 nothing written, 2 usage error, 3 write error (data kept
  in `PATH.partial`), 130 interrupted (Ctrl-C or SIGTERM).
- For long runs:
  - **`--rotate SECONDS`** starts a new numbered file every SECONDS: `obs-0001.jsonl`,
    `obs-0002.jsonl` and so on. Each finished part is complete on disk. A restarted run
    continues the numbering and never overwrites earlier parts.
  - **A run that is killed** (`kill -9`, power loss) leaves its data, flushed every second,
    in `PATH.partial`. The next run with the same path moves it to `PATH.partial.1` (the
    first free number) instead of overwriting it.
- On an MPS GPU the CTX SW/s column reads `N/A (MPS)` (see Limitations).
- **F4** records kernels. For a gso-wrapped container it records that container's kernels
  (see [Why is my program slow? (containers)](#why-is-my-program-slow-containers)).

### Jetson Orin

gso runs on Jetson Orin without root (SM and Tensor Core activity needs sudo, see below). The sysfs layouts it reads were checked on an Orin
Nano Super (L4T R36.4.7) and an AGX Orin (L4T R36.4.3); run `scripts/jetson_check.sh` to
verify on your board. Orin NX should work but was not checked. Thor (JetPack 7), Xavier and older boards, and JetPack 5 are not supported.

```bash
pip install -e .          # with the system python3 (3.10), or: uv sync
gso doctor                # shows platform: tegra, the power rails it found, nvpmodel
gso live                  # no --gpu needed: a Jetson has exactly one GPU
```

The header shows the power mode and the clock against the cap, for example:

```
power mode MODE_50W  CLK 612 / 816 MHz (capped 816 of 1300)  TEMP tj 56 C  POW 2.4 W (VDD_GPU_SOC)
```

`capped 816 of 1300` means the power mode limits the GPU clock to 816 MHz although the
hardware goes up to 1300 MHz (seen on an AGX Orin in `MODE_50W`). When a Jetson is slow,
check this first. The RAM meter is labelled `shared` because the GPU uses system memory.
GPU load and clock are charted ("GPU Load", "GPU Clock % of max").

Not available on Jetson, and shown as `N/A`:

- Memory bandwidth (EMC) is not measured: it needs root. `gso doctor` says so.
- Per-process GPU utilization and GPU memory: the driver does not expose them without
  root. The process table lists the processes that have the GPU device open.
- F4 kernel recording: it needs `nsys`, which JetPack does not install by default.
- DCGM and MPS metrics: they do not exist on Jetson and are not probed.

#### SM and Tensor Core activity (CUPTI, needs sudo)

The Jetson GPU has no DCGM. gso can read SM and Tensor Core activity from CUPTI through a
small helper, `gso-pmsample`, that it builds on the board. Reading the counters needs root.

```bash
gso cupti build           # builds ~/.local/share/gso/bin/gso-pmsample (needs the CUDA toolkit)
sudo -v                   # caches your sudo password for about 15 minutes
gso live                  # --counters auto uses CUPTI on a Jetson
```

- The sudo cache belongs to one terminal. tmux panes, other ssh sessions and systemd
  services do not share it, so run `sudo -v` in the terminal that runs `gso live`.
- For long or unattended runs, install a root-owned copy and allow only that copy in
  sudoers (`gso cupti build` prints these lines after a successful build):

  ```bash
  sudo install -o root -g root -m 755 ~/.local/share/gso/bin/gso-pmsample /usr/local/bin/gso-pmsample
  echo "$USER ALL=(root) NOPASSWD: /usr/local/bin/gso-pmsample" | sudo tee /etc/sudoers.d/gso-pmsample
  sudo visudo -cf /etc/sudoers.d/gso-pmsample
  ```

  After rebuilding, re-run the install line: gso prefers `/usr/local/bin/gso-pmsample`.
  The binary loads libcupti from the CUDA lib dir, so `gso cupti build` prints these lines
  only when that directory and its parents are root-owned and not group/world-writable;
  otherwise use `sudo -v` per terminal instead of a NOPASSWD rule.

  Never allow a path that your user can write (such as the built binary under
  `~/.local`): anyone who can replace it gets root.
- Charts: GPU Active (GR), SM Active and Tensor Active; DRAM Active only if the chip
  supports it. SM Occupancy is collected for `--export` and `gso report` but not charted,
  as on the DCGM screen. The metrics are `cupti.gr_active`, `cupti.sm_active`,
  `cupti.sm_occupancy`, `cupti.tensor_active` and `cupti.dram_active`.
- `--counters auto|dcgm|cupti|none` picks the source (default `auto`); `--pmsample-cmd` or
  the `GSO_PMSAMPLE_CMD` environment variable replaces the helper command.
- **The counters are exclusive.** While gso samples, Nsight Compute, Nsight Systems GPU
  metrics and DCGM profiling on the same GPU fail.
  Stop them before running gso, and do not start them while it runs.

The power shown is one INA3221 rail, never a sum: the header `POW` is the rail whose name
contains `GPU`, shown with its label. Board power (`board.power`, the `VDD_IN` rail, Nano
and NX only) is in the headless export, not on the screen. If a board uses other rail
names, power is `N/A` and `gso doctor` lists the rails it found.

To check a board end to end (builds the CUPTI helper and asks for sudo once):

```bash
bash scripts/jetson_check.sh                      # or: GSO="uv run gso" bash scripts/jetson_check.sh
```

It runs `gso doctor`, a 10 s headless observation (with a short CUDA load if PyTorch
with CUDA is installed, otherwise start any CUDA program yourself), and prints a summary
of the exported metrics.

### `gso capture`

```bash
# global capture: context switches of every process, report covers --gpu only
uv run gso capture --gpu 0 --out out/cap1 --duration 10

# launched capture: the command runs under nsys and its kernel intervals are captured
uv run gso capture --gpu 0 --out out/cap2 -- python my_workload.py
```

Runs **one on-demand capture** of 5 to 10 s (default 10). It is not continuous monitoring.
Writes `summary.json`, `timeline.txt` and `capture.sqlite` (and `capture.nsys-rep` with
`--keep-rep`). `--end-target` ends the launched command when the capture ends. Exit codes:
0 done, 2 usage error, 3 write error, 4 nsys not available, 5 capture failed, 130
interrupted.

For a docker container use `gso capture --container NAME [--stop]` (see
[containers](#why-is-my-program-slow-containers)).

A launched capture also prints a **kernel breakdown** (`kernel_breakdown` in
`summary.json`):

- kernel time by category: attention, gemm, conv, norm, softmax, reduce, copy/layout,
  elementwise, other
- for matrix kernels (attention, gemm, conv), the share that runs on tensor cores (half,
  bf16, tf32, int8) versus FP32 SIMT
- the attention share, which is the most a faster attention kernel could save
- memory copies and memsets
- GPU busy time and idle gaps of 1 ms or more between the first and the last GPU operation
- the top kernels by time

Category and precision come from kernel names only, so they are estimates. A name that no
rule matches counts as `other` or `unknown`, not as a guess.

### Why is my program slow? (containers)

When a program runs in a docker container, `gso` can record the CUDA kernels of that
container and show why the GPU is not busy: idle gaps between kernels, many tiny kernels,
whether matrix kernels use tensor cores, and how much time goes to gemm or attention.

It records with `nsys` and uses **no GPU performance counters**, so it works even when the
DCGM profiling fields are blocked by another DCGM on the machine (for example a cluster
dcgm-exporter).

**One-time setup.** Start the container under `nsys launch`. `gso nsys-wrap` prints the
flags; it only prints and runs nothing:

```text
$ uv run gso nsys-wrap --name infer
# add to `docker run`:
  -u $(id -u):$(id -g) -v /opt/nvidia/nsight-systems-cli/2026.6.1:/opt/gso-nsys:ro --label gso.nsys=infer
# put in front of the container command:
  /opt/gso-nsys/bin/nsys launch --session-new=gso-infer --trace=cuda --cuda-flush-interval=1000 --
# docker compose:
  user: "1000:1000"
  volumes: ["/opt/nvidia/nsight-systems-cli/2026.6.1:/opt/gso-nsys:ro"]
  labels: {gso.nsys: "infer"}
  entrypoint: ["/opt/gso-nsys/bin/nsys", "launch", "--session-new=gso-infer", "--trace=cuda", "--cuda-flush-interval=1000", "--"]
# note: nsys from the host needs a container glibc at least as new as the host's
#       (checked on Ubuntu 24.04 images). Then press F4 in `gso live`.
```

For example:

```bash
docker run --gpus all --name infer \
  -u $(id -u):$(id -g) -v /opt/nvidia/nsight-systems-cli/2026.6.1:/opt/gso-nsys:ro --label gso.nsys=infer \
  my-image \
  /opt/gso-nsys/bin/nsys launch --session-new=gso-infer --trace=cuda --cuda-flush-interval=1000 -- \
  python serve.py
```

The container must run as **your own uid** (the `-u` line). Containers of other users, or
started as root, are skipped; `gso doctor` lists them as `skipped (...)`.

**Record it.**

- In `gso live`, press **F4**. Container capture is the default button; Global capture is
  still available on the same screen.
- From the shell: `uv run gso capture --container infer` (5 s by default; `--gpu` and
  `--out` are optional here, and `--out` keeps `capture.nsys-rep`, `capture.sqlite`,
  `summary.json` and `timeline.txt`).
- `uv run gso capture --container infer --stop` ends a session left recording.

A container capture records kernels only, with no context-switch data. Cost, measured on one
workload: none while waiting, about -20 % throughput in the first second and about -3 % for
the rest of the capture.

Example result (synthetic numbers, shortened):

```text
GPU busy 12.8 %, idle in gaps 84.9 %
kernels: 99,966
gemm 82.7 % of kernel time, tensor core 100 %
```

**Limits.** The host `nsys` has to run inside the container (glibc; checked on Ubuntu 24.04
images). Kubernetes pods are not supported. The CUPTI warning "buffers ... might be
missing" is shown as it is.

### `gso analyze`

```bash
# where the workload runs (another account, a container):
nsys profile -t cuda --duration 10 -o app python run_app.py
# here:
uv run gso analyze app.nsys-rep           # or app.sqlite from `nsys export --type sqlite`
uv run gso analyze app.sqlite --gpu 1 --out out/app
```

Prints the `gso capture` report, kernel breakdown included, for a file gso did not capture
itself. GPU numbers are the ones recorded in the file. Without `--gpu`, it uses the GPU that
ran kernels. If several GPUs did, `--gpu` is required. Reading a `.nsys-rep` needs `nsys`
installed here. Exit codes: 0 done, 2 usage error, 3 write error, 4 nsys not available, 5
the file could not be exported or read.

### `gso bench`

```bash
uv run gso bench --gpu 2 --a small_kernels --b small_kernels --out out/bench1
uv run gso bench --gpu 2 --a decode --b fp16_matmul --out out/bench2 \
    --conditions mps_off mps_100_100 --duration 20 --warmup 5
```

Runs workloads A and B together on one GPU under `mps_off`, `mps_100_100`, `mps_50_50`,
`mps_70_30` and `mps_30_70` (or the subset given by `--conditions`). Workloads:
`small_kernels`, `membound`, `fp16_matmul`, `trt_infer` (only with the tensorrt package), `decode`. Per condition: one
untimed warm-up and at least three measured repetitions (`--reps`, default 3). Results go
to `OUT/results.jsonl` and `OUT/run.json`. `--profile` adds one on-demand nsys capture per
repetition; profiled and unprofiled rows must not be compared.

Safety behaviour:

- The MPS daemon is user-scoped, started per MPS condition and stopped afterwards.
- A safety check runs before each repetition. It fails if the GPU has a
  compute process (plain or MPS) that this run did not start, if any MPS control daemon or
  server exists on the machine that this run did not start, or if safety cannot be
  established (for example NVML cannot list the processes). A failing check is retried for
  5 s, because this run's own MPS server may still be exiting; if it keeps failing, the run
  aborts.
- During each repetition the GPU is sampled once per second, and the check runs again right
  after it. If a foreign process was seen in either, the repetition's rows are written but
  marked unfair and excluded from the statistics, and the run aborts (exit code 3).
- No `sudo`, no clock locking. The GPU is cooled down between repetitions (at most 60 s).

Exit codes: 0 complete, 1 incomplete (failed repetitions), 2 usage error, 3 aborted for
safety, 4 internal error, 130 interrupted.

### `gso compare`

```bash
uv run gso compare out/bench1
uv run gso compare out/bench1 --md out/bench1/report.md
```

Reads `results.jsonl` (and `run.json`) and prints the report. Only repetitions that are ok
and fair enter the statistics; excluded ones are counted. Unknown values are `N/A`. The
same report is shown in the F5 view of `gso live --bench-dir`.

### `gso report`

```bash
# observe without a screen, then summarize
uv run gso live --gpu 1 --headless --duration 1800 --export out/obs.jsonl
uv run gso report out/obs.jsonl --html out/obs.html

# an observation split over several files (e.g. after a restart) is stitched by time
uv run gso report out/obs1.jsonl out/obs2.jsonl.partial
```

Prints, and with `--html` writes as a self-contained page with charts:

- means over the active window, which runs from the first to the last process sample
- each process's lifetime, memory peak and mean SM util
- phases, estimated from steps in total device memory (`--phase-mib`, default 256;
  `--phase-min-s`, default 20)
- N/A sample counts

Processes are shown as `process A`, `process B`, ... because an export can hold other
users' PIDs. `--show-pids` shows the PIDs. Several files are stitched by time: a file that
starts later wins from its first sample on, whatever the argument order. A `.partial` file
from an interrupted run is accepted, and a torn last line is skipped and counted. Exit
codes: 0 done, 2 usage error (no readable records, several GPUs without `--uuid`), 3 cannot
write `--html`.

## Example results

One small run, to show what the report looks like and not to benchmark anything:
two `small_kernels` processes on one RTX A5000, 30 s per repetition, n=3 repetitions per
condition, mean throughput in iterations per second.

| Condition | A requested % | A | B requested % | B |
|---|---|---|---|---|
| mps_off | N/A | 6131 | N/A | 6113 |
| mps_100_100 | 100 | 49607 | 100 | 48336 |
| mps_50_50 | 50 | 48717 | 50 | 48452 |
| mps_70_30 | 70 | 48224 | 30 | 37078 |
| mps_30_70 | 30 | 37535 | 70 | 50538 |

Read it with these caveats:

- The server-side thread percentage stayed 100 in every condition; the table shows
  what was **requested** per client. `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is an upper bound,
  not a guaranteed share.
- Conditions ran in a fixed order, so GPU temperature drift (start temperature 47 to 57 C
  across conditions) is confounded with the condition.
- Three repetitions only. These are two tiny-kernel processes on one shared machine; MPS
  helped a lot here, but in a separate run of a TensorRT plus small-kernel pair at 50/50
  the TensorRT process got about 31% slower. Do not generalise.
- DCGM was unavailable on this host, so no SM, Tensor or DRAM columns.

More runs, including a memory-bound pair (+8% with MPS), a profiled run, and a run that
was aborted on purpose when a foreign process appeared on the GPU, are summarised in
[`docs/verification/RESULTS.md`](docs/verification/RESULTS.md) (Task 24 and Task 25;
written in Korean).

## Overhead

Measured once: two small-kernel processes on one GPU, n=3 repetitions per condition, 30 s
each.

| Collector | Change in total throughput |
|---|---|
| DCGM sampling at 100 ms | +0.12%, inside run-to-run variation (the baseline varied by 0.46%) |
| nsys global capture, 10 s inside the 30 s run | -6.94% averaged over 30 s (the drop inside the 10 s window is larger and was not measured separately) |

One workload, one GPU, three repetitions: do not generalise. nsys capture is on-demand for
this reason. It is not an always-on collector.

## Verified environment

- GPU: NVIDIA RTX A5000
- Driver: 580.126.20
- OS: Linux x86_64
- Nsight Systems: 2026.6.1
- Python: 3.12 (the project requires 3.10 or newer)
- All measurements came from **one shared multi-GPU machine**, without root, with
  MPS off except where a benchmark condition turned it on for its own user-scoped daemon.

- Jetson: sysfs layouts checked on an Orin Nano Super (L4T R36.4.7) and an AGX Orin
  (L4T R36.4.3); run `scripts/jetson_check.sh` to verify on your board.

Other GPUs, drivers, nsys versions, MIG, vGPU, and Jetson boards not listed above were not
tested.

## Limitations

Full list: [`docs/limitations.md`](docs/limitations.md). The short version:

- Unsupported or unknown metrics show `N/A`, never `0`.
- nsys is **on-demand capture** of 5 to 10 s, not a continuous view.
- Context time outside a context's interval is **not** switching overhead.
- Both context-interval constructions (`restore_save` and `hold`) are **estimates** and
  they disagree. gso shows both and does not merge them.
- Kernel-interval overlap is **not** SM-level concurrency.
- Device counters cannot be split by PID. Per-PID attribution is an estimate.
- Tensor Active is pipe activity, not FLOPS.
- On MPS GPUs context-switch events were not recorded, so CTX SW/s is `N/A (MPS)`.
- `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is an upper bound. gso reports "requested" and
  "server" values and never claims a limit was "applied".
- Without root, other users' processes are masked; root behaviour is unverified
  (provisional).

## Not implemented yet

- Jetson: Thor (JetPack 7), Xavier and older, JetPack 5; EMC bandwidth and per-process GPU
  values (they need root); nsys capture on Jetson (untested).
- A CUPTI real-time collector and CUPTI PM sampling. CUPTI launch injection was tried in a
  spike; attaching to an already running process and per-PID switch records were not
  confirmed.
- Kernel queue delay (submission to start). The nsys export does not contain submission
  times. An API-call-to-kernel-start estimate is provided instead.
- Kernel overlap between independent processes in a single capture.
- Fixed request-rate workloads. Benchmark workloads are closed-loop (maximum speed).
- GPU clock locking (needs privileges).
- Multi-GPU views, a Prometheus exporter, automatic bottleneck detection.

## Repository notes

- Design spec: `docs/specs/` (Korean). Verification notes and gate results:
  `docs/verification/` (Korean; `nsys-schema.md` documents the nsys SQLite export
  schema that the loader reads).
- Comparison with other GPU monitors was not re-verified and is intentionally left out.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
