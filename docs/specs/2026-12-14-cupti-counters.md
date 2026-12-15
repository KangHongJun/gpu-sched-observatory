# CUPTI 카운터: 젯슨과 서버의 SM / Tensor 활성율 (설계)

## 1. 왜

서버의 `gso live`는 DCGM에서 GR Active, SM Active, Tensor Active, DRAM Active를 받아 그래프로 그린다. "GPU가 바쁘다"가 실제로 SM을 채우는 건지, Tensor Core를 쓰는 건지 여기서 구분된다. 젯슨에는 DCGM이 없어서 지금은 GPU load(바쁜 시간 비율)와 클럭만 보인다. 사용자는 젯슨에서도 SM 활성율과 Tensor 활성율을 그래프로 보고 싶어 한다.

같은 값을 CUPTI PM Sampling으로 GPU 전체에서 직접 읽을 수 있다. 젯슨 실기에서 시험해 확인했다(§3). 이번 작업은 젯슨을 먼저 지원한다. 다만 수집기는 플랫폼에 묶이지 않게 만들어 서버에서도 DCGM 대신 선택해 쓸 수 있게 한다. (사용자 결정: "서버에서도 쓸 수 있게 설계")

## 2. 목표 / 비목표 / 실패 조건

**목표**
- 젯슨 Orin(JetPack 6.2, CUDA 12.6)의 `gso live` 화면에 GR / SM / Tensor 활성율 그래프가 나온다. 칩이 한 번에 읽을 수 있으면 SM 점유율과 DRAM도 나온다. headless 기록과 `gso report`에도 들어간다.
- root가 필요한 부분은 작은 수집 프로그램 `gso-pmsample` 하나로 한정한다. gso 자체(화면, 기록 파일)는 일반 사용자로 돈다. (사용자 결정: 젯슨에서 sudo는 허용)
- 서버(Turing 이후 dGPU)에서도 `--counters cupti`로 같은 수집기를 쓸 수 있다. 서버의 기본값은 지금처럼 DCGM이다.
- 수집기가 없거나, 권한이 없거나, 도중에 죽어도 화면은 멈추지 않는다. 카운터 그래프만 N/A가 되고 이유가 상태줄과 `gso doctor`에 나온다. DCGM처럼 다시 띄운다.
- **완료 기준:** Orin Nano와 AGX Orin 실기 확인. 서버 경로는 코드와 테스트까지 넣고, 실기 확인은 하지 않는다(사용자 결정: "젯슨만"). README에 "서버 CUPTI는 확인 안 됨"으로 적는다.

**비목표**
- 프로세스별 카운터. PM Sampling은 GPU 전체 값이다.
- 서버에서 DCGM을 기본에서 빼는 것. 서버 확인이 끝난 뒤 따로 판단한다.
- MIG, Windows, CUDA 12.6 미만, Xavier 이하.
- F4 nsys 기록과의 연동. 카운터 수집 중에는 다른 프로파일러가 같은 GPU의 카운터를 못 쓴다(§5.7). 연동은 다음 단계다.
- 미리 빌드한 바이너리 배포. 대상 기기에서 빌드한다.

**실패 조건 (동작해도 실패로 본다)**
- gso 전체를 root로 띄워야 하는 경우
- 수집기 오류가 예외로 화면을 멈추거나, 수집기 프로세스가 gso 종료 뒤에도 남는 경우
- 서버에서 `--counters cupti`를 주지 않았는데 CUPTI가 쓰이는 경우. 또는 DCGM 경로의 동작이 바뀌는 경우
- 사용자가 쓰기 권한을 가진 파일을 sudo로 실행하도록 안내하는 경우(권한 상승 구멍, §5.4)

## 3. 실기에서 확인한 사실 (Orin Nano Super, JetPack 6.2, sudo)

시험 프로그램: `spike/jetson-pm-sampling` 브랜치의 `pm_probe.cpp`.

- CUPTI API 버전 24(CUDA 12.6)에 PM Sampling API가 있다. 단 `CUpti_PmSampling_SetConfig_Params.hwBufferAppendMode` 필드는 없다(12.8에는 있음). 헤더 경로는 `/usr/local/cuda/targets/aarch64-linux/include`, 라이브러리는 `/usr/local/cuda/targets/aarch64-linux/lib`.
- `cuptiDeviceGetChipName` → `GA10B`. sudo로 카운터 가용성 조회, Enable, Start가 모두 성공했다. 일반 사용자 권한은 시험하지 않았다(NVIDIA 문서상 Tegra는 root 필요).
- PM Sampling에서 받아 준 지표:
  - `gr__cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm__warps_active.avg.pct_of_peak_sustained_elapsed`
  - `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm__pipe_fma_cycles_active...`, `sm__throughput...`
- 거부된 지표: `sm__pipe_tensor_op_hmma_cycles_active`, `dram__throughput`. GA10B의 메모리 지표는 `mcc__dram_throughput_srcnode_gpu_op_read/write` 계열이다(아직 시험하지 않음).
- 한 번에(1 pass) 읽을 수 있는 건 위 앞의 네 개까지다. 6개는 15 pass, 5개는 2 pass가 필요했다. PM Sampling은 1 pass만 허용한다.
- 시간 기준 트리거(`GPU_TIME_INTERVAL`)는 거부됐다. sys clock 기준 1,000만 클럭으로 돌렸고 1초에 샘플이 50~90개 나왔다. sys clock은 가변이다.
- 다른 프로세스(일반 사용자로 돈 torch FP16 행렬곱)의 작업이 잡혔다. 부하 중 GR 99%, SM 약 88%, 점유율 약 20%, Tensor 약 57%.
- **아직 확인 안 됨:** FP32(TF32 끔) 구간에서 Tensor가 0 근처로 떨어지는지, AGX Orin, 부하 전에도 GR/SM이 약 45%였던 이유(보드에 다른 GPU 작업이 있었는지). 구현 착수 전에 사용자에게 받는다.

## 4. 방식

| 방식 | 내용 | 판단 |
|---|---|---|
| **A. 별도 수집 프로그램 + 출력 줄 읽기** | C++ `gso-pmsample`이 CUPTI로 샘플링해 주기마다 한 줄을 출력한다. gso는 DCGM의 `dcgmi dmon`처럼 자식 프로세스로 띄워 읽는다. | **선택 (사용자 결정).** root 범위가 이 프로그램 하나로 좁다. 검증된 DCGM 구조를 따른다. 수집기가 죽어도 화면이 산다. 젯슨과 서버가 같은 코드를 쓴다. 대신 대상 기기에서 빌드해야 한다. |
| B. Python ctypes로 CUPTI 직접 호출 | 빌드 없이 gso 프로세스 안에서 호출 | gso 전체가 root여야 하고 기록 파일이 root 소유가 된다. CUPTI 버전별 구조체 차이(12.6/12.8)를 ctypes로 맞추기가 깨지기 쉽다. |
| C. NVIDIA cupti-python | 공식 Python 바인딩 | CUDA 13 이상이 필요해 JetPack 6.2에서 못 쓴다. |

## 5. 설계

### 5.1 수집 프로그램 `gso-pmsample`

- 소스: `src/gso/native/pmsample.cpp`. hatchling은 패키지 디렉터리 안의 파일을 wheel에 같이 넣으므로, 편집 설치든 `uv tool install`이든 `importlib.resources`로 경로를 찾는다. 서버 컨테이너에는 그 파일을 읽기 전용으로 마운트한다.
- 명령: 새 `gso cupti` 그룹(build, start, stop, status)만 추가한다. `gso dcgm`은 바뀌지 않는다.
- 시험 프로그램을 다듬는다. 구조체에 없는 필드는 C++ 템플릿 감지로 건너뛴다(12.6 대응, 이미 시험 프로그램에 있음).
- 인자: `--device N`(CUDA 장치 번호), `--interval-ms N`(출력 주기, 기본 1000), `--metrics a,b,...`(종류 이름, 생략 시 전부), `--seconds N`(유한 실행, 0이면 무한), `--list`(칩 지표 목록 출력 후 종료).
- 지표는 "종류"(kind) 이름으로 다룬다: `gr_active`, `sm_active`, `sm_occupancy`, `tensor_active`, `dram_active`. 종류마다 CUPTI 지표 후보를 순서대로 둔다. 후보는 이 표 하나로만 관리한다.
  - `gr_active`: `gr__cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm_active`: `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`
  - `sm_occupancy`: `sm__warps_active.avg.pct_of_peak_sustained_elapsed`
  - `tensor_active`: `sm__pipe_tensor_cycles_active...`, 다음 `sm__pipe_tensor_op_hmma_cycles_active...`
  - `dram_active`: `dram__throughput.avg.pct_of_peak_sustained_elapsed`, 다음 GA10B용 `mcc__dram_throughput_srcnode_gpu_op_read`/`write`의 pct 합. 정확한 식은 구현 때 실기 `--list`와 시험으로 정한다.
- `tensor_active`의 `hmma` 후보는 GA10B에서는 거부됐다. 그 후보는 서버(Turing 등)용이다.
- 장치: 젯슨은 iGPU 하나라 항상 `--device 0`이다. UUID로 짝 맞추기는 서버(컨테이너)에서만 한다. (내 판단)
- 1 pass에 맞지 않으면 우선순위가 낮은 종류부터 뺀다. 우선순위는 tensor, sm, gr, occupancy, dram 순으로 높다. 빠진 종류는 출력에서 `N/A`이고 머리줄에 이유가 적힌다.
- 트리거: 시간 기준 100ms를 먼저 시도한다. 거부되면 sys clock 기준으로 바꾸고, 간격은 현재 sys clock 주파수에서 약 100ms가 되도록 정한다(실패 시 1,000만 클럭). 출력 주기 안의 샘플을 평균한다.
- 출력 프로토콜(stdout, 한 줄씩, flush):
  - 시작 시 `# gso-pmsample 1 chip=GA10B device=0 trigger=time|sysclk`
  - 다음 `# fields gr_active sm_active sm_occupancy tensor_active dram_active`
  - 빠진 종류마다 `# dropped dram_active: needs 2 passes`
  - 주기마다 `GPU 0 99.3 89.7 23.9 56.5 N/A`. 값은 %, 소수 1자리.
  - 오류는 stderr 한 줄과 0이 아닌 종료 코드. 권한 부족은 종료 코드 3, PM Sampling 없음(CUDA가 낮거나 지원하지 않는 GPU)은 4, 기타는 1.
- SIGINT/SIGTERM과 stdin EOF(부모 종료)에서 Stop/Disable로 정리하고 끝낸다. gso가 죽어도 남지 않게 하기 위해서다.

### 5.2 빌드와 설치: `gso cupti build`

- 대상 기기에서 `g++`와 CUDA의 CUPTI 헤더로 빌드한다. 시험의 `build.sh` 로직을 Python으로 옮긴다: `CUDA_HOME` 또는 `/usr/local/cuda` 아래에서 `cupti_pmsampling.h`와 `libcupti.so`를 찾고, 링크는 `-lcupti -lcuda`(stubs 경로 있으면 사용), rpath는 CUPTI 라이브러리 경로.
- 결과물: `~/.local/share/gso/bin/gso-pmsample` (`XDG_DATA_HOME` 존중). 헤더가 없으면 "이 CUDA에는 PM Sampling이 없다(12.6 이상 필요)"로 끝난다.
- `--install-root` 안내: sudoers 규칙을 쓰려면 root 소유 복사본이 필요하다(§5.4). gso는 sudo를 직접 실행하지 않는다. 대신 사용자가 칠 명령을 출력한다: `sudo install -o root -g root -m 755 <빌드 결과> /usr/local/bin/gso-pmsample`.

### 5.3 실행 방식: 어떤 명령으로 띄우나

DCGM의 `dcgmi` 결정 규칙과 같은 모양으로, 먼저 맞는 것을 쓴다.
1. `--pmsample-cmd "..."`
2. 환경변수 `GSO_PMSAMPLE_CMD`
3. 서버: `gso-cupti` 컨테이너가 돌고 있으면 `docker exec -i gso-cupti gso-pmsample`(§5.5)
4. 젯슨: `/usr/local/bin/gso-pmsample`(root 소유)이 있으면 `sudo -n /usr/local/bin/gso-pmsample`, 없으면 빌드 결과를 `sudo -n <경로>`로 실행

`sudo -n`은 비밀번호를 묻지 않는다. 비밀번호가 필요하면 바로 실패한다. 그때 상태줄은 "counters: needs sudo — run `sudo -v` first, or add a sudoers rule (gso doctor)"이다.

### 5.4 젯슨의 권한

- 가장 간단한 길: `gso live` 전에 같은 터미널에서 `sudo -v`. sudo 자격 캐시가 살아 있는 동안 동작한다(기본 15분). 수집기는 한 번 뜨면 계속 돌아서, 캐시가 만료되어도 그 실행은 유지된다. 재시작이 필요할 때만 다시 묻게 된다.
  - 이 캐시는 기본적으로 터미널(tty)마다 따로다. tmux의 다른 창, 새 ssh 세션, systemd/cron에서는 공유되지 않는다. 그런 곳에서 돌리면 sudoers 규칙을 써야 한다. 그래서 수집기 오류에는 언제나 두 길이 함께 안내된다. (내 판단)
  - 수집기 자식 프로세스는 `sudo -n` 실행 때 gso와 같은 터미널을 물려받으므로, `sudo -v`를 한 터미널에서 gso를 띄우면 캐시가 적용된다.
- 오래 돌리기(headless 장시간 기록): root 소유 `/usr/local/bin/gso-pmsample`에 NOPASSWD sudoers 규칙을 둔다. README에 규칙 한 줄을 적는다. **사용자가 쓸 수 있는 경로의 파일을 NOPASSWD로 실행하게 하는 규칙은 안내하지 않는다.** 그 파일을 바꾸면 아무 명령이나 root로 돌릴 수 있기 때문이다.

### 5.5 서버의 권한: 컨테이너

- 공유 서버에서는 sudo를 쓰지 않는다. `gso dcgm start`와 같은 모양의 `gso cupti start --gpus 2`를 둔다. 컨테이너 `gso-cupti`를 만든다:
  - CUDA devel 이미지를 쓴다(예: `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`, `--image`로 변경). CUPTI 헤더와 g++가 들어 있다.
  - `--gpus device=<지정>`, `--cap-add SYS_ADMIN`을 준다. 프로파일링이 관리자로 제한된 드라이버 설정에서 컨테이너 안의 CAP_SYS_ADMIN으로 카운터를 열 수 있는지가 핵심 가정이다. §6의 서버 확인으로 검증한다.
  - 시작할 때 컨테이너 안에서 `pmsample.cpp`를 빌드한다(소스는 읽기 전용 마운트).
  - `gso cupti stop`과 `gso cupti status`를 둔다. `--gpus`에는 기본값이 없다.
- 장치 번호: 컨테이너 안에서는 보이는 GPU만 0부터 번호가 붙는다. gso는 DCGM 때 UUID로 짝을 맞춘 것처럼 UUID로 맞춘다. 수집기 머리줄에 장치 UUID를 넣는다(`uuid=GPU-…`, 화면에는 출력하지 않음).
- 같은 GPU에서 DCGM 프로파일링과 CUPTI는 동시에 못 돈다. `--counters cupti`이면 gso는 DCGM 수집기를 띄우지 않는다. 그래도 외부의 `gso-dcgm`가 같은 GPU를 프로파일링 중이면 수집기가 실패하고, 그 오류를 그대로 보여 준다.

### 5.6 gso 쪽

- **지표 이름:** 새 출처 `cupti`, 이름은 `cupti.gr_active`, `cupti.sm_active`, `cupti.sm_occupancy`, `cupti.tensor_active`, `cupti.dram_active`(단위 %). `dcgm.*`를 재사용하지 않는 건 기록 파일에서 출처가 섞이지 않게 하기 위해서다. 화면과 리포트는 "카운터 종류 → (dcgm 이름, cupti 이름)" 표 하나로 둘 중 있는 값을 쓴다. 기존 기록 파일과 리포트 결과는 그대로다. (내 판단)
- **Provider:** `src/gso/providers/cupti.py`의 `CuptiProvider`. 구조는 `DcgmProvider`와 같다: 자식 프로세스, 줄 파싱, 유한 실행 후 재시작, 지수 백오프 재시도, `.error`와 `.running`. 종료 코드 3과 4는 재시도해도 소용없으므로 백오프 최대값으로 기다린다. 공통 부분은 필요한 만큼만 뽑아 두 provider가 같이 쓴다.
- **선택 규칙(`--counters auto|dcgm|cupti|none`, 기본 auto):**
  - 젯슨: auto는 cupti다. 실행 명령을 정할 수 없으면(빌드 안 됨) 카운터 없이 지금 화면을 쓴다.
  - 서버: auto는 dcgm이다. 지금과 같다.
  - cupti를 명시했는데 못 쓰면 오류 이유를 보이고 카운터 없이 계속한다.
- **Capabilities:** `caps.counters`(선택된 출처, 실행 명령, 이유)를 추가한다. 시작 시 수집기를 띄우지는 않는다. 파일과 컨테이너 존재만 본다.
- **화면:** 젯슨에서 cupti가 돌면 차트가 서버의 DCGM 차트와 같은 구성이 된다: GR / SM / Tensor, 네 번째는 DRAM이 받아졌으면 DRAM, 아니면 SM 점유율. GA10B 측정으로는 DRAM이 1 pass에 들어가지 않으므로 젯슨은 지금으로서는 점유율이 나온다. 메모리 대역폭은 이번 완료 기준이 아니다. (내 판단) 그 위에 지금의 GPU Load 줄을 둔다(서버의 NVML 줄 자리). cupti가 안 돌면 지금의 젯슨 차트(Load, Clock %)다. 헤더는 바뀌지 않는다. 상태줄에 `counters: cupti (sysclk)` 또는 오류 이유를 넣는다.
- **doctor:** 카운터 출처, 실행 명령, 빌드 결과 경로, 수집기를 짧게(`--seconds 2`) 실제로 돌린 결과(칩, 받은 종류, 빠진 종류와 이유, 오류)를 보여 준다. 서버에서는 `--counters cupti`일 때만 실제로 돌린다.
- **report / export:** `cupti.*`가 기록에 그대로 들어간다. 리포트는 위 표를 따라 dcgm이든 cupti든 같은 줄에 보여 주고, 출처를 한 단어로 붙인다.

### 5.7 다른 프로파일러와의 충돌

수집 중에는 같은 GPU의 성능 카운터를 다른 도구(ncu, nsys GPU metrics, DCGM 프로파일링)가 쓸 수 없다. 반대로 다른 도구가 먼저 쓰고 있으면 수집기가 실패한다. 이번에는 오류를 보여 주는 데서 그친다. F4 캡처 중 일시정지는 다음 단계다. README에 적는다.

## 6. 검증

- **Python 테스트:** 가짜 수집기 출력으로 `CuptiProvider`를 시험한다(DCGM 테스트처럼 가짜 popen). 대상은 파싱, `N/A`, dropped 줄, 종료 코드 3/4, 재시작, 선택 규칙, 화면 차트 구성, doctor 문구, 리포트 표. 서버 경로가 바뀌지 않는 것을 고정 테스트로 둔다.
- **C++:** 이 서버에서는 컴파일과 링크만 확인한다(실행은 하지 않음). 12.6처럼 필드가 없는 헤더로도 컴파일한다.
- **젯슨 실기(사용자가 실행):** Orin Nano와 AGX Orin. 스크립트 하나로 다음을 확인한다: `gso cupti build`, `sudo -v`, `gso doctor`, FP16 → FP32 부하를 건 10초 headless 기록. 통과 기준은 FP16 구간 Tensor > 20%, FP32(TF32 끔) 구간 Tensor < 5%, 부하 중 SM > 50%, traceback 없음.
- **서버:** 이번에는 실기 확인을 하지 않는다(사용자 결정). 공유 서버에서 SYS_ADMIN 컨테이너를 띄우지 않는다. `gso cupti start`와 `--counters cupti`는 가짜 docker/popen 테스트로만 검증하고, 컨테이너 권한만으로 카운터가 열린다는 §5.5의 가정은 README에 "확인 안 됨"으로 남긴다.

## 7. 내가 정한 것 (확인 부탁)

1. 지표 이름을 `cupti.*`로 새로 두고, 화면과 리포트는 종류 표로 dcgm/cupti 중 있는 것을 쓴다.
2. 젯슨의 기본값(auto)은 cupti이고, 빌드가 안 되어 있으면 조용히 지금 화면으로 돌아간다(상태줄에 이유만).
3. gso는 sudo를 직접 실행하지 않는다. 수집기만 `sudo -n`으로 띄운다. NOPASSWD 규칙은 root 소유 복사본에만 안내한다.
4. 서버 기본값은 DCGM 그대로이고 cupti는 명시해야 쓴다.
5. 1 pass에 다 못 들어가면 tensor, sm, gr, occupancy, dram 순으로 남긴다.

## 8. 빌더에게 맡기는 것

- 공통 provider 코드를 얼마나 뽑을지
- sys clock 주파수를 읽는 방법(CUDA 속성이나 sysfs)
- GA10B의 DRAM 식(실기 `--list`와 시험 결과로)
- 컨테이너 이미지 태그
- 상태줄과 doctor의 정확한 문구(위 의미를 지키는 선에서)
