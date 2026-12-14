# gso live on Jetson Orin (설계)

## 1. 왜

서버에서 쓰는 `gso live`를 젯슨에서도 같은 명령, 같은 화면, 같은 단축키로 쓴다. 목적은 서버와 같다. "젯슨에서 내 프로그램이 기대보다 느릴 때 왜 그런지" 보는 것이다.

젯슨에서는 서버와 다른 원인이 흔하다. GPU를 다 쓰고 있는데도 느린 경우가 많다. 클럭이 전력 모드나 발열 때문에 낮게 묶여 있는 경우다. 그래서 서버 화면을 그대로 옮기는 것만으로는 부족하다. 클럭, 전력 모드, 온도, 전력도 같이 보여야 한다.

## 2. 목표 / 비목표 / 실패 조건

**목표**
- Jetson Orin 계열(Orin Nano, Orin NX, AGX Orin)에서 JetPack 6.2(L4T r36.4) 기준으로 동작한다. root는 필요 없다.
  - **완료 기준은 Orin Nano와 AGX Orin 실기 확인이다.** (사용자 결정)
  - NX는 실기 없이 최선을 다하는 수준이다. 경로는 고정하지 않고 탐색한다.
  - 레일 이름을 모르는 보드에서는 전력이 N/A로 나오고, `gso doctor`가 찾은 레일 목록을 보여 준다.
- `gso live`, `gso doctor`, headless 기록(`gso live --headless --export`)이 젯슨에서 동작한다.
- 화면에 나오는 것:
  - GPU 부하
  - GPU 클럭(현재/최대)
  - 전력 모드
  - 온도
  - 보드 전력
  - 공유 RAM 사용량
  - GPU를 쓰는 내 프로세스
- 서버(NVML) 동작과 기존 테스트는 바뀌지 않는다.

**비목표 (이번 범위 밖)**
- 메모리 대역폭(EMC) 사용률. root가 아니면 tegrastats에도 나오지 않는다. jtop 서비스를 통하면 얻을 수 있지만 별도 설치가 필요하다. 화면에는 `N/A`로 둔다.
- 프로세스별 GPU 사용률과 프로세스별 GPU 메모리. root 없이 얻을 수 없다.
- F4 nsys 커널 기록. 확인한 젯슨에는 nsys가 없다. F4를 누르면 기존처럼 nsys가 없다는 안내가 나온다.
- DCGM과 MPS. 젯슨에는 없다. 탐지를 아예 하지 않는다.
- Jetson Thor(JetPack 7), Xavier 이하, JetPack 5.

**실패 조건 (동작해도 실패로 본다)**
- 젯슨이 아닌 서버에서 Tegra 경로가 잘못 잡혀 NVML 대신 쓰이는 경우
- 젯슨에서 읽을 수 없는 값(예: cv 온도 존의 EAGAIN)이 예외로 화면을 멈추는 경우. 그런 값은 `N/A`로 내려앉아야 한다.
- 남의 프로세스를 건드리거나, sudo나 root를 요구하는 경우

## 3. 실기에서 확인한 사실 (root 아님, Python 3.10)

| 항목 | Orin Nano Super (L4T R36.4.7) | AGX Orin 64GB (L4T R36.4.3) |
|---|---|---|
| device tree | (Nano) | `compatible`에 `nvidia,tegra234` |
| GPU 부하 | `/sys/devices/platform/17000000.gpu/load` (0–1000 ‰). 같은 값이 `bus@0/…`, `gpu.0/…`에도 있다 | 같음 |
| GPU 클럭 | `/sys/class/devfreq/17000000.gpu/{cur_freq,max_freq}`: 306 / 1020 MHz | 306 / **816** MHz. `available_frequencies` 최댓값은 1300.5 MHz다. **MODE_50W 때문에 상한이 낮춰진 실제 사례** |
| 온도 | gpu, cpu, soc0–2, tj 읽힘. cv0–2는 EAGAIN | **gpu-thermal도 EAGAIN이다(GPU가 쉴 때).** cpu, soc, tj는 읽힌다 |
| 전력 레일 (INA3221) | `1-0040`: `VDD_IN`, `VDD_CPU_GPU_CV`, `VDD_SOC` | `1-0040`: `VDD_GPU_SOC`, `VDD_CPU_CV`, `VIN_SYS_5V0`. `1-0041`: `VDDQ_VDD2_1V8AO`. **`VDD_IN` 없음** |
| 전력 계산 확인 | VDD_IN 5.04 V × 0.904 A = 4.56 W. tegrastats는 4.64 W | VDD_GPU_SOC 19.88 V × 0.120 A = 2.39 W. tegrastats는 2.385 W |
| 전력 모드 | `nvpmodel -q` → `MAXN_SUPER` | `MODE_50W`. PATH에 sbin이 있다 |
| 메모리 | MemTotal 7.4 GiB | 61 GiB |
| NVML | `nvidia-smi`가 nvmap 권한 오류로 실패한다 | (확인 안 함. Tegra 경로를 쓰므로 상관없다) |
| tegrastats | EMC 값이 없다 | EMC 값이 없다 |
| GPU 장치 | `/dev/nvhost-*-gpu`, `/dev/nvgpu/igpu0/*` | `/dev/nvgpu/igpu0/`에 `as`, `channel`, `ctrl`, `ctxsw`, `dbg`, `nvsched`, `power`, `prof*`, `sched`, `tsg` |

hwmon 번호(`hwmon1`)와 i2c 주소(`1-0040`)는 모델마다 다를 수 있다. 그래서 고정 경로를 쓰지 않고 탐색한다(§5.1).

## 4. 접근

| 방법 | 장점 | 단점 | 결정 |
|---|---|---|---|
| **A. sysfs와 procfs를 직접 읽기** | root, 추가 패키지, 하위 프로세스가 모두 필요 없다. 가짜 sysfs 디렉터리로 이 서버에서 테스트할 수 있다 | 모델마다 경로와 레일 이름이 달라 탐색 로직이 필요하다 | **채택** |
| B. `tegrastats` 출력 파싱 | 세 모델을 도구 하나로 커버한다 | 텍스트 형식이 버전마다 다르다. 하위 프로세스가 계속 떠 있다. root가 아니면 EMC가 없어 sysfs보다 나은 점이 없다 | 기각 |
| C. jtop 라이브러리 | 정보가 가장 많다. EMC도 있다 | sudo로 설치한 서비스가 필요하다. 모든 젯슨에 있지 않다 | 기각. EMC가 필요해지면 선택 기능으로 다시 검토한다 |

이 결정은 실기 확인 결과(EMC가 root 아니면 없음)를 보고 내 판단으로 정했다. 사용자는 "젯슨에서도 gso live를 쓰게"라고 요청했다.

## 5. 설계

### 5.1 탐지

`capability.detect()`의 동작은 다음과 같다.
1. 먼저 Tegra인지 본다. `/proc/device-tree/compatible`에 `nvidia,tegra`가 들어 있고 `tegra.probe()`가 GPU를 찾으면 Tegra다. x86 서버에는 device tree가 없으므로 잘못 잡힐 일이 없다.
2. Tegra이면 NVML이 동작하더라도 Tegra 경로를 쓴다. NVML 화면에는 클럭, 전력 모드, 상한 정보가 없기 때문이다. 이때 `GpuInfo` 하나(index 0)를 만들고 `Capabilities.platform = "tegra"`로 둔다.
3. Tegra가 아니면 지금처럼 NVML만 쓴다(`platform = "nvml"`). 서버 동작은 그대로다.
4. `pynvml` import는 Tegra 경로에서 하지 않는다. Tegra가 아닌 경로에서 import가 실패하면 지금처럼 NVML 오류로 보여 준다.
5. 테스트를 위해 `detect()`에 `sys_root`, `proc_root`를 주입할 수 있게 한다. 기존 테스트는 존재하지 않는 루트를 기본값으로 받는다. 그래야 개발 서버의 실제 `/sys`가 테스트에 섞이지 않는다.

**`--gpu`:** 지금은 필수다(`cli.py`의 `required=True`). 이를 선택으로 바꾼다.
- 생략했을 때 탐지된 GPU가 정확히 하나면 그 GPU를 쓴다.
- 여러 개면 지금과 같은 사용법 오류를 내고, GPU 목록을 함께 보여 준다.
- 젯슨에서는 `gso live`만 쳐도 된다. 단일 GPU 서버에서도 생략할 수 있게 되는데, 해가 없는 변화다. (내 판단)

`tegra.probe()`가 찾는 것:
- **GPU:** `/sys/devices/platform/**/17000000.gpu/load`처럼, devfreq 이름이 `*.gpu`이고 같은 이름의 플랫폼 장치에 `load`가 있는 경로. 모델 이름은 `/proc/device-tree/model`에서 읽는다.
- **전력:** `/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label`을 모두 훑어 `{레일 이름: (in 경로, curr 경로)}`를 만든다.
- **온도:** `thermal_zone*`에서 type이 `gpu-thermal`인 존. `tj-thermal`도 따로 기록한다.

`GpuInfo` 값:

| 필드 | 값 |
|---|---|
| index | 0 |
| name | 모델 문자열. 예: "Jetson Orin Nano Engineering Reference Developer Kit Super" |
| uuid | 합성값 `TEGRA-<모델 slug>` (실제 시리얼은 쓰지 않는다) |
| driver | L4T 릴리스. 예: "R36.4.7" |
| mem_total_mib | MemTotal |
| power_limit_w | None |

`--gpu`의 기본값과 검증은 지금 규칙(caps.gpus 안의 index)을 그대로 따른다. 젯슨에서는 0만 유효하다.

### 5.2 TegraProvider (`src/gso/providers/tegra.py`)

`NvmlProvider`와 같은 인터페이스(`open`, `close`, `sample(now_ns) -> list[Record]`)를 따른다. `source = "tegra"`. 경로 루트를 주입할 수 있어서(`sys_root`, `proc_root`), 테스트는 가짜 디렉터리로 한다.

| metric | 단위 | 출처 | 비고 |
|---|---|---|---|
| `gpu.util` | % | `load` / 10 | NVML과 같은 metric 이름이라 기존 차트와 표가 그대로 쓴다 |
| `gpu.mem_used` | MiB | MemTotal − MemAvailable | **공유 RAM**이다. 화면 라벨은 "RAM"(§5.4) |
| `gpu.power` | W | 이름에 `GPU`가 들어간 레일의 mV × mA / 1e6 | Nano와 NX는 `VDD_CPU_GPU_CV`(CPU 포함), AGX는 `VDD_GPU_SOC`(SoC 포함)다. 레일 이름이 보드마다 달라서 화면에는 **레일 이름을 함께** 표시한다. 해당 레일이 없으면 UNSUPPORTED다. 레일을 합치지 않는다 (내 판단) |
| `board.power` | W | `VDD_IN` | 보드 전체 입력 전력이다. Nano와 NX에만 있고, AGX에서는 UNSUPPORTED다. AGX 레일을 합쳐서 전체 전력을 만들지 않는다. 어느 레일이 겹치는지 확인할 수 없기 때문이다 (내 판단) |
| `gpu.temp_tj` | C | `tj-thermal` / 1000 | 새 metric. 칩 최고 온도로, 발열로 속도가 내려가는지 판단하는 기준이다 |
| `gpu.temp` | C | `gpu-thermal` / 1000 | AGX에서는 GPU가 쉴 때 EAGAIN이 나서 DROPPED다. 화면은 이때 tj만 보여 준다 |
| `gpu.clock` | MHz | devfreq `cur_freq` / 1e6 | 새 metric |
| `gpu.clock_max` | MHz | devfreq `max_freq` / 1e6 | 새 metric. 전력 모드에 따라 달라진다 |
| `gpu.enc_util`, `gpu.dec_util` | % | — | UNSUPPORTED |
| `proc.mem_used`, `proc.sm_util` | — | — | 프로세스마다 UNSUPPORTED |
| `proc.is_mps` | | 0 | |

값 하나를 읽다 실패하면(OSError, EAGAIN, 파싱 실패) 그 metric만 DROPPED가 된다. 파일이 아예 없으면 UNSUPPORTED다. NVML provider와 같은 규칙이다.

**프로세스 목록:** `/proc/*/fd/*`의 링크 대상이 `/dev/nvhost-gpu`, `/dev/nvhost-as-gpu`, 또는 `/dev/nvgpu/igpu0/{channel,as,tsg}`인 프로세스를 찾는다. CUDA 컨텍스트가 여는 장치들이다. `ctrl`, `power`, `prof*`, `dbg`, `sched`, `nvsched*`, `nvhost-ctrl-*`처럼 모니터링이나 제어용 장치만 연 프로세스는 넣지 않는다. 이 장치 목록은 실기 확인(§6)에서 CUDA 프로그램을 돌려 검증한다. 표의 열은 서버와 같고, 값이 없는 열은 N/A다. 남의 프로세스는 fd를 읽을 수 없으므로(권한 오류) 조용히 건너뛴다. 결과적으로 내 프로세스만 나온다. 이 스캔은 몇 틱에 한 번만 해도 된다. 주기는 구현자가 정한다(§7).

**전력 모드:** 매 틱 읽지 않는다. 시작할 때와 이후 30초마다 `nvpmodel -q`의 첫 줄을 읽어 provider 속성(`power_mode`)에 둔다.
- 실행 파일은 PATH에서 찾고, 없으면 `/usr/sbin/nvpmodel`을 쓴다. root가 아닌 사용자의 PATH에는 `/usr/sbin`이 없을 수 있기 때문이다.
- 타임아웃은 2초다. 걸리거나 실패하면 이전 값을 유지하고 샘플링은 계속한다. Record는 숫자만 담으므로 Record로 넣지 않는다. 화면은 이 속성을 읽는다. `nvpmodel`이 없거나 실패하면 None이다.

**클럭 상한:** `/sys/class/devfreq/17000000.gpu/available_frequencies`의 최댓값을 `gpu.clock_hw_max`로 한 번 읽어 둔다.
- `max_freq`가 그보다 작으면 상한이 낮춰진 상태다. 원인은 전력 모드일 수도 있고, 사용자 설정이나 발열일 수도 있어서 구분하지 않는다.
- 화면에는 원인을 짐작하지 않고 `capped 624 of 1020 MHz`처럼 사실만 보여 준다.
- 발열은 `gpu.temp_tj`를 같이 보여 주는 것으로 판단할 수 있게 한다. 따로 감지하지는 않는다. (내 판단)

### 5.3 Collector

- `Collector`는 `caps.platform == "tegra"`이면 `NvmlProvider` 대신 `TegraProvider`를 만든다.
- DCGM 시작과 MPS 확인은 건너뛴다.
- 오류 문자열은 기존 `nvml_error` 필드를 그대로 쓰고, 화면 표시는 "Tegra: …"로 한다. 필드 이름을 바꿀지는 구현자가 정한다.

### 5.4 화면

레이아웃과 단축키는 그대로다. 바뀌는 것만 적는다.

```
 GPU 0  Jetson Orin Nano Super · L4T R36.4.7 · power mode MAXN_SUPER
 GPU  42%  ███████░░░░░░░░   CLK  612 / 816 MHz (capped 816 of 1300)   TEMP 54 C (tj 56)
 POW  2.4 W (VDD_GPU_SOC)   board N/A
 RAM  3.5 / 7.4 GiB ███████░░░░░░  (shared CPU+GPU)        EMC N/A
 ┌ GPU Load (tegra) ──────────────────────┐ ┌ GPU Clock % of max ───────────┐
 │ ▁▂▅▇█▇▅▂▁ ...                          │ │ ▁▁▃▅▆▆▅▃ ...                  │
 └────────────────────────────────────────┘ └───────────────────────────────┘
 PID    USER  NAME        GPU MEM  SM %
 4121   me    python3     N/A      N/A
```

- **헤더:** 모델, L4T, 전력 모드를 보여 준다.
  - 클럭 상한이 낮춰져 있으면 `CLK 612 / 624 MHz (capped 624 of 1020)`처럼 표시한다.
  - `TEMP`에는 GPU 온도와 TJ 온도를 함께 표시한다. 예: `TEMP 54 C (tj 56)`.
- **메모리 막대:** 라벨을 "RAM"으로 하고 "(shared CPU+GPU)"를 붙인다.
- **차트:** DCGM 차트 자리에 두 개를 그린다. "GPU Load (tegra)"는 `gpu.util`이고, "GPU Clock % of max"는 `gpu.clock_pct`(현재 클럭 ÷ 하드웨어 최대 × 100)다. 기존 차트가 모두 0–100 %라서 같은 틀을 쓴다. MHz 값은 헤더에 나온다. (계획 단계에서 정함)
- **EMC:** `N/A`로 표시하고, 이유("needs root")는 `gso doctor`에서 설명한다.
- **CTX SW/s 열과 F4:** 동작은 그대로다. nsys가 없으면 기존 안내가 나온다.

### 5.5 gso doctor

젯슨에서는 NVML과 DCGM 줄 대신 다음을 보여 준다.

```
platform: tegra (Jetson Orin Nano Engineering Reference Developer Kit Super, L4T R36.4.7)
gpu load: /sys/devices/platform/17000000.gpu/load  ok
gpu clock: /sys/class/devfreq/17000000.gpu  306 / 1020 MHz (governor nvhost_podgov)
power rails: VDD_GPU_SOC, VDD_CPU_CV, VIN_SYS_5V0, VDDQ_VDD2_1V8AO (gpu: VDD_GPU_SOC, board: none)
power mode: MAXN_SUPER
memory bandwidth (EMC): not available without root
nsys: not found
```

### 5.6 headless와 export

같은 Record 형식으로 내보낸다. `source = "tegra"`이고, `gpu.clock`과 `gpu.clock_max`가 추가된다. `gso report`가 모르는 metric은 무시해야 한다. 지금 동작이 그런지 구현자가 확인한다.

## 6. 제약

- root와 sudo를 쓰지 않는다. 남의 프로세스는 읽으려다 권한 오류가 나면 건너뛸 뿐이고, 그 밖에는 건드리지 않는다.
- Python 3.10에서 동작해야 한다(젯슨 JetPack 6.2 기본 버전). 새 의존성은 없다.
- 서버 동작은 그대로다. NVML이 GPU를 주면 Tegra 코드는 아무것도 하지 않는다.
- 테스트는 가짜 sysfs/procfs 디렉터리로 한다. 이 서버에서 전체 테스트가 통과해야 한다.
- 공개 저장소 위생: 젯슨의 호스트 이름, IP, 사용자 이름, 시리얼은 커밋하지 않는다. 모델 이름과 일반 경로는 넣어도 된다.
- 실기 확인: 이 서버에서는 젯슨에 접속할 수 없다. 최종 확인은 사용자가 젯슨에서 하고, 출력을 붙여 준다.
  - 순서: `git clone` → `uv sync` 또는 `pip install -e .` → `gso doctor` → `gso live` 10초 → headless 10초
  - 그 사이 GPU 부하를 만들 간단한 CUDA 또는 PyTorch 작업이 필요하다. 어떤 것을 쓸지는 계획에서 정한다.

## 7. 구현자에게 맡기는 것

- 프로세스 스캔 주기. 다만 1초 틱에서 `/proc` 전체를 훑는 비용이 화면 갱신을 늦추면 안 된다.
- `nvml_error` 필드 이름을 그대로 쓸지, 더 일반적인 이름으로 바꿀지
- 차트 색과 헤더 문구의 세부
- 탐색 실패(GPU를 못 찾음)일 때 오류 문구. 단, "NVML init failed"와 "no Tegra GPU found"를 둘 다 보여 줘야 한다.
