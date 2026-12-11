# gso live에서 컨테이너 안 프로그램의 nsys 커널 캡처

작성일: 2026-12-11 | 상태: 설계 (도커 시험 완료, 구현 전)

## 1. 목적

gso live로 GPU를 보다가 **내 프로그램이 느려 보일 때, 그 자리에서 왜 느린지 확인**한다. 원인으로 보고 싶은 것은 다음과 같다.

- GPU가 데이터를 기다리며 노는지 (커널 사이 유휴 구간)
- 텐서코어를 쓰는지
- attention이나 gemm 중 어디에 시간이 몰리는지
- 작은 커널이 너무 많은지

이 값들은 `gso analyze`가 이미 nsys 파일에서 계산한다(커널 분류, 텐서코어 비중, 유휴 구간, 상위 커널). 빠진 것은 **지금 돌고 있는 프로그램에서 그 파일을 몇 초 만에 얻는 방법**이다.

대상 프로그램은 보통 **서버나 컨테이너로 떠 있다**(사용자 답). 그래서 gso가 프로그램을 직접 띄우는 기존 `gso capture -- 명령`은 쓸 수 없다.

DCGM 프로파일링 값(SM Active, Tensor Active 등)이 다른 DCGM(예: 쿠버네티스 dcgm-exporter)과 충돌해 N/A일 때도, 이 방법은 성능 카운터를 쓰지 않으므로 텐서코어 사용 여부를 커널 이름으로 볼 수 있다.

## 2. 목표 / 비목표 / 실패 조건

**목표**
- 컨테이너를 띄울 때 nsys를 붙여 두는 방법을 gso가 알려 준다(한 번만 바꾸면 된다).
- gso live에서 F4로 그 컨테이너의 커널을 5~10초 기록하고, 끝나면 분석 결과를 화면에서 본다.
- 같은 일을 CLI로도 한다(`gso capture --container`).
- 결과의 GPU 번호는 호스트 기준(gso live가 보는 번호)으로 맞춘다.

**비목표**
- 쿠버네티스 파드 지원. 이 서버에는 `kubectl`이 없고 파드 설정을 바꿀 권한도 없다.
- nsys 없이 이미 떠 있는 프로세스에 나중에 붙기. nsys는 CUDA 커널 추적을 위해 프로그램 시작 때부터 붙어 있어야 한다.
- GPU 성능 카운터(`--gpu-metrics-devices`) 수집. DCGM과 같은 자원을 두고 충돌한다.
- 상시 기록, 느려지면 자동 기록.
- 이 서버의 docker GPU 연결 문제(§7) 해결.

**실패 조건 (동작하더라도 실패로 본다)**
- gso가 nsys 세션이 없는 컨테이너, 다른 사람의 컨테이너에 `docker exec`를 한다.
- 취소, 종료, 오류 뒤에 nsys 기록이 켜진 채 남는다.
- 기록 파일이 컨테이너 안에 남아 디스크를 채운다.
- 기록하지 않는 동안 프로그램이 눈에 띄게 느려진다.

## 3. 시험 결과 (2026-12-11, GPU 2, 버릴 시험)

| 항목 | 결과 |
|---|---|
| 컨테이너 | TensorRT 25.02 이미지(Ubuntu 24.04), 호스트 nsys 2026.6.1을 읽기 전용 마운트 |
| 띄우기 | `nsys launch --session-new=gso --trace=cuda /w/work 80` (`--cpuctxsw`는 launch에서 거부됨, start에만 줄 수 있음) |
| 기록 | `docker exec … nsys start --session=gso --sample=none --cpuctxsw=none -o /w/out/cap1` → 5초 → `nsys stop --session=gso` |
| 시간 | start 1.4초, stop + 파일 쓰기 4.2초, 파일 7 MB |
| 분석 | `gso analyze cap1.nsys-rep` 그대로 동작. GPU busy 12.8 %, 1 ms 이상 유휴 84.9 %, 커널 10만 개(p50 0.001 ms), gemm 텐서코어 100 % — 일부러 넣은 원인이 그대로 나옴 |
| 부담 | nsys 없이 82~83 it/s, 붙인 채 대기 82~83 it/s, 기록 중 첫 1초 67 그다음 79~81 it/s |
| GPU 번호 | 컨테이너에 GPU가 하나만 보여 파일에는 GPU 0으로 기록됨 |
| 경고 | `CUPTI buffers: 49 of 50. Some CUPTI events might be missing.` 프로그램이 계속 도는 중에 멈춰서 버퍼가 꽉 참 |

## 4. 고려한 방식

| 방식 | 내용 | 장단점 |
|---|---|---|
| **A. 띄울 때 붙여 두고 필요할 때 기록 (선택)** | 컨테이너 시작 명령을 `nsys launch`로 감싸 두고, gso가 `docker exec … nsys start/stop`으로 몇 초만 기록 | 원하는 순간에 그 컨테이너의 커널만 본다. 대기 중 부담 없음. 컨테이너를 한 번 다시 띄워야 한다 |
| B. 지금처럼 사람이 직접 `nsys profile` → `gso analyze` | 코드 변경 없음 | "지금 느린 순간"을 잡기 어렵다. A가 안 되는 환경의 보조로 남긴다 |
| C. 호스트에서 전체 캡처(F4) 확장 | 컨테이너 변경 없음 | 컨테이너 밖에서는 커널이 안 보여 원인을 알 수 없다. 다른 사용자 프로세스까지 기록된다 |

사용자가 A를 골랐고, 시험으로 동작을 확인했다.

## 5. 설계

### 5.1 감싸기 안내: `gso nsys-wrap`

컨테이너를 띄울 때 넣을 조각을 **출력만** 한다. docker를 직접 실행하지 않는다(사용자의 컨테이너 설정이기 때문).

```
$ gso nsys-wrap --name infer
# add to `docker run`:
  -v /path/to/nsys:/opt/gso-nsys:ro --label gso.nsys=infer
# put in front of the container command:
  /opt/gso-nsys/bin/nsys launch --session-new=gso-infer --trace=cuda <flush options> --
```

- nsys 경로는 gso가 이미 쓰는 nsys 찾기(capability)로 정하고, 설치 루트(`bin/nsys`의 상위)를 마운트한다.
- docker compose용 조각(`volumes`, `labels`, `entrypoint`/`command`)도 같이 출력한다.
- 이름은 기존 `_validate_name` 규칙(영문, 숫자, `-_.`)을 따른다.
- 세션 이름 `gso-<name>`과 라벨 `gso.nsys=<name>`이 gso가 건드려도 되는 컨테이너의 표시다.
- 라벨은 누구나 붙일 수 있으므로 라벨만으로는 내 컨테이너라고 보지 않는다(§5.2의 소유자 확인). *(설계자 결정)*

### 5.2 대상 컨테이너 찾기

- gso는 라벨 `gso.nsys`가 붙은 실행 중 컨테이너만 본다(`docker ps --filter label=gso.nsys`). 라벨이 없는 컨테이너에는 절대 `docker exec`를 하지 않는다.
- **소유자 확인** *(설계자 결정)*: docker는 누가 컨테이너를 띄웠는지 기록하지 않는다. 그래서 컨테이너의 첫 프로세스(`docker inspect`의 `State.Pid`)의 호스트 uid(`/proc/<pid>/status`)가 gso를 실행한 사용자의 uid와 같을 때만 내 컨테이너로 본다. 다르거나 읽을 수 없으면 목록에서 빼고, `gso doctor`에 "다른 사용자의 컨테이너라 건너뜀"으로 표시한다. 그래서 `nsys-wrap` 출력에 `-u $(id -u):$(id -g)`를 넣는다(root로 띄운 컨테이너는 대상이 아니다).
- 그 컨테이너가 지금 보는 GPU를 쓰는지: NVML 프로세스 목록의 호스트 PID를 `/proc/<pid>/cgroup`의 컨테이너 id와 맞춘다. 읽을 수 없는 PID는 건너뛴다.
- 결과:
  - 지금 GPU를 쓰는 감싼 컨테이너가 하나 → 그 컨테이너를 기록한다.
  - 여럿 → 확인 화면에서 고른다(같은 라벨 값을 가진 compose 복제본 포함).
  - 없음 → 지금의 전체 캡처(F4)를 그대로 제안한다. 확인 화면에 "nsys로 감싼 컨테이너가 없음, `gso nsys-wrap` 참고"를 한 줄 적는다.
- 세션 확인: `docker exec <c> /opt/gso-nsys/bin/nsys sessions list`에 `gso-<name>`이 `Launched` 상태여야 한다. 아니면 오류 문구로 끝낸다.

### 5.3 기록 흐름

1. `docker exec <c> /opt/gso-nsys/bin/nsys start --session=gso-<name> --sample=none --cpuctxsw=none -o /tmp/gso-cap-<ts> --force-overwrite=true`
2. 기간(5~10초, 기존 `MIN_DURATION_S`/`MAX_DURATION_S`) 대기. 취소 이벤트를 기존 캡처처럼 짧은 간격으로 확인한다.
3. `docker exec <c> … nsys stop --session=gso-<name>`
4. `docker cp <c>:/tmp/gso-cap-<ts>.nsys-rep <host tmpdir>/`
5. `docker exec <c> rm -f /tmp/gso-cap-<ts>.nsys-rep` (결과와 상관없이 항상)
6. 호스트 nsys로 sqlite 내보내기(`build_export_command`) → 분석 → 호스트 파일 삭제(기존 `run_global_capture`처럼 요약과 텍스트만 남긴다).

**반드시 지킬 것**
- 1이 성공한 뒤에는 어떤 경로(취소, 시간 초과, 예외, gso 종료)로 끝나도 3과 5를 실행한다. 3이 실패하면 상태줄에 "nsys session may still be recording in <c>"를 남긴다.
- 각 `docker exec`에 시간 제한을 둔다. stop은 파일 쓰기 때문에 넉넉히(기존 `EXPORT_TIMEOUT_S` 수준).
- 이미 기록 중인 세션(`nsys sessions list`가 Launched가 아님)이면 시작하지 않는다. 오류 문구에 멈추는 명령(`gso capture --container NAME --stop`)을 같이 보여 준다. gso가 자동으로 남의 기록을 멈추지는 않는다. *(설계자 결정: 이전 gso가 강제 종료되어 남은 기록도 사람이 멈춘다)*
- **gso live 종료 중 기록이 돌고 있으면** *(설계자 결정)*: 기간이 끝나기를 기다리지 않고 바로 stop과 rm을 실행하고, 끝날 때까지 "stopping nsys session in <c>…"를 보여 주며 기다린다(stop은 최대 30초, rm은 10초 제한). 제한을 넘기면 위의 "may still be recording" 문구를 터미널에 출력하고 종료한다. 별도 정리 프로세스는 두지 않는다.
- 로컬 `docker exec` 프로세스를 죽여도 컨테이너 안의 nsys 명령은 멈추지 않는다. 그래서 취소는 "start가 끝나기를 기다린 뒤 stop"으로 처리하고, start나 stop 도중의 `docker exec`는 시간 제한까지 죽이지 않는다.

### 5.4 이벤트 누락(flush)

시험에서 5초에 커널 10만 개일 때 CUPTI 버퍼 경고가 났다. `nsys launch`에 주기적 flush 옵션(`--cuda-flush-interval` 등, 설치 버전의 `--help`로 확인)을 넣어 다시 시험한다.

- 합격: 같은 시험 프로그램을 5초 기록해서 경고가 없거나, 경고가 나도 요약에 그대로 표시된다.
- 경고는 지금처럼 `warning:` 줄로 보여 준다. 숨기지 않는다.

**시험 결과 (2026-12-11, GPU 2):** `FLUSH_INTERVAL_MS = 1000`.

| `--cuda-flush-interval` | 기록 중 속도 (기록 없을 때 82~83 it/s) | 경고 | 누락 |
|---|---|---|---|
| 없음 | 첫 1초 67, 이후 79~81 | 남 | — |
| 1000 | 76 다음 81~82 | 남 | 없음: 1 ms 이상 공백 418개 = 반복 418회(81.5 it/s × 5.13 s), gemm 20,900개 = 418 × 50 |
| 500 | 62~81로 흔들림 | 남 | 비슷 |

경고 문구는 세 경우 모두 나왔다. 버퍼 49/50 사용을 알리는 nsys의 일반 문구로 보이며, 개수 대조로는 빠진 이벤트가 없었다. 1000이 기록 중 부담이 가장 작아 이 값을 쓴다. 경고는 그대로 보여 준다.

### 5.5 GPU 번호 맞추기

컨테이너 안 nsys는 보이는 GPU만 0부터 센다. 파일에 기록된 GPU UUID를 호스트 NVML UUID와 맞춰 호스트 번호로 바꾼다.

- UUID가 파일에 없거나 맞는 것이 없으면: 파일에 커널이 있는 GPU가 하나뿐이면 그 GPU를 지금 보는 GPU로 보고, 요약에 "GPU matched by assumption" 한 줄을 남긴다. 여럿이면 오류로 끝낸다.
- 커밋하는 테스트 데이터에는 실제 UUID를 넣지 않는다(가짜 UUID 사용).

### 5.6 결과 보기

- **gso live:** F4 확인 화면은 감싼 컨테이너가 있으면 "컨테이너 커널 기록"을 기본으로, 기존 "전체 캡처"를 다른 버튼으로 둔다. 둘 다 남는다. *(설계자 결정)* 결과는 F3 Timeline 화면에 커널 요약(`format_summary_lines`와 같은 줄)으로 보여 준다. 전체 캡처의 컨텍스트 전환 결과와 같은 자리를 쓰고, 제목에 `kernels: <container> · HH:MM:SS`를 붙인다.
- **확인 화면:** 대상 컨테이너 이름, 기간, 부담(시험값: 기록 중 첫 1초 약 -20 %, 나머지 약 -3 %, 대기 중 차이 없음)을 보여 준다. 다른 사용자 프로세스를 기록하지 않으므로 전체 캡처의 "모든 사용자 기록" 경고는 띄우지 않는다.
- **CLI:** `gso capture --container NAME [--duration 5] [--gpu N] [--out DIR]`. 출력은 `gso analyze`와 같다. `--out`이면 summary.json, timeline.txt, .nsys-rep을 남긴다. `--stop`은 그 컨테이너의 gso 세션 기록을 멈추기만 한다.
  - `NAME`은 `nsys-wrap --name` 값(라벨 값)이다. 같은 값의 컨테이너가 여럿이면 docker 컨테이너 이름이나 id로도 받는다. 그래도 여럿이면 후보 이름을 보여 주고 오류로 끝낸다. *(설계자 결정)*
- **요약 모드** *(설계자 결정)*: summary의 `mode`에 새 값 `"container"`를 더한다. 기존 `global`/`launched`의 뜻과 필드는 바꾸지 않는다(추가만). `container`에서는 "launched process" 관련 노트와 컨텍스트 전환 줄을 빼고 "nsys session in container <c>" 노트를 넣는다. Processes 표 제목의 `CTX SW/s (capture …)`는 global 결과가 있을 때만 붙인다. summary에 `container` 필드(컨테이너 이름)를 더한다.

### 5.7 확인 (`gso doctor`)

- docker를 쓸 수 있는지, 라벨 붙은 컨테이너와 그 세션 상태를 한 줄씩 보여 준다.
- 컨테이너 안에서 nsys가 실행되는지(`nsys --version`)는 감싼 컨테이너가 있을 때만 확인한다.

## 6. 제약

- sudo를 쓰지 않는다. docker는 사용자 권한(docker 그룹)으로 쓴다.
- 다른 사용자의 프로세스, 컨테이너, MPS 데몬은 건드리지 않는다. `docker exec`는 `gso.nsys` 라벨 컨테이너에만 한다.
- 공개 저장소: 회사 도메인, IP, 호스트 이름, 실제 GPU UUID나 PCI id, 다른 사용자 PID를 커밋하지 않는다.
- nsys는 호스트 설치본을 컨테이너에 마운트한다. 컨테이너의 glibc가 nsys 요구보다 낮으면 실행되지 않는다(Ubuntu 24.04에서만 확인, 22.04는 미확인). `nsys-wrap` 출력과 README에 이 점을 적는다.
- 컨테이너 사용자가 root가 아니어도 `/tmp`에 쓸 수 있어야 한다(시험은 비root uid, `HOME=/tmp`로 동작).
- 실험은 GPU 2에서만 한다. 시험할 때 다른 사용자 프로세스에 부하를 더하지 않도록 짧게 한다.

## 7. 별도 문제: 이 서버의 docker GPU 연결

2026-12-11 기준, 이 서버에서 새로 띄우는 컨테이너는 `--gpus all`, `--gpus device=2`, `--runtime=nvidia` 어느 것을 줘도 GPU 장치가 들어가지 않는다. 이미 떠 있는 `gso-dcgm`은 정상이다. 12/9에 쿠버네티스 GPU 드라이버가 `/var/run/cdi`에 파일을 만든 시점과 맞지만 원인은 확정하지 않았다.

- 시험은 `--device /dev/nvidia2`, `/dev/nvidiactl`, `/dev/nvidia-uvm(-tools)`와 호스트 드라이버 라이브러리(`libcuda.so.1` 등)를 직접 마운트해서 했다.
- 이 설계의 범위는 아니다. 다만 `gso dcgm start`가 이 상태에서 GPU 없는 컨테이너를 띄울 수 있으므로, `gso dcgm start` 뒤 컨테이너 안에서 GPU가 보이는지 확인하는 것은 별도 작업으로 다룬다.

## 8. 빌더에게 맡기는 것

- 모듈 배치(예: `gso/trace/container_session.py`)와 기존 `capture_job` 러너 인터페이스에 끼우는 방식.
- `docker` 호출을 테스트에서 가짜로 바꾸는 방법(기존 `run=` 주입 방식을 따른다).
- 확인 화면에서 여러 컨테이너를 고르는 UI 모양.
- flush 옵션의 정확한 이름과 값(§5.4 시험으로 정한다).
