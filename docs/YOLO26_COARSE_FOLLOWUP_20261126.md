# YOLO26 큰 그래프 후속 결과 — 2026-11-26

9번·19번 서버에서 실제 컴파일과 NPU 실행을 진행했습니다. 3번 서버에는 접속하지
않았습니다. 기준 main은 `537a243`, 후속 소스는 `fix/coarse-fp32-convolution`
작업 트리입니다. SDK는 `furiosa-torch/tcc 2026.4.0`, compiler `ae27d44cd8`,
Torch 2.10.0입니다. 아래 결과는 dry-run 또는 CPU 대체 실행이 아닙니다.

## 실제로 통과한 범위

모든 NPU 시험은 FP32를 유지하고 암묵적 형변환과 CPU 모델 폴백을 끕니다.
각 항목은 공식 추적에서 CPU 실행 0건·unknown graph 0개·NPU Task 2개를
확인했습니다. 외부 호출 1회와 내부 Task 2개는 서로 다른 수치입니다.

| 대상 | 원인과 공통 수정 | 실제 결과 |
|---|---|---|
| 첫 Conv→활성화 | padding을 축마다 concat하던 별칭 연결 대신 마지막 0행 하나를 가진 테이블과 경계 마스킹을 사용 | 첫 Conv 및 활성화 연결 통과 |
| 두 번째 Conv | `[1,16,320,320]`, `[32,16,3,3]`, stride2·pad1의 패딩 별칭 충돌. 위 동일 규칙 적용 | 최대 절대오차 `5.3406e-5`, 컴파일 9.22초 |
| stem 9연산 | Conv 3개·Sigmoid 3개·Mul 3개를 같은 TCL 소스로 합성 | **TCL 1개·외부 호출 1회**, 컴파일 40.48초, 두 실제 이미지 최대 절대오차 `3.7015e-5 / 3.7432e-5` |
| 큰 FP32 Conv | 전체 논리 작업량이 512MiB 추정을 초과. 출력 채널만 2개로 분할하고 전체 축 누산 순서는 유지 | 실제 `[1,64,160,160]`→64채널, `[0,32) / [32,64)` 통과, 오차 `1.1444e-5 / 9.5367e-6` |
| 채널 부분 뷰 | 크기 1 축의 stride 차이가 실제 주소에 영향을 주지 않는데 거부 | 로컬 geometry spec만 정규화. 원본 메타데이터·offset·외부 ABI 유지. offset409600의 실제 체크포인트 기반 이웃 입력 통과 |
| depthwise Conv | native SDK의 `non Tile O130` | multiplier1 FP32 depthwise 전체 TCL 사용. 실제 `[1,128,20,20]` 통과, 오차 `1.9073e-6 / 9.5367e-7` |
| FP32 MaxPool | native SDK의 `non Tile O29` | device gather와 범위 밖 `-inf` 마스킹 후 max. 5×5/stride1/pad2의 일반·모든 값 음수 입력에서 **오차 0** |
| 0D scalar mul | SDK가 0D 배율을 7차원 broadcast로 확장해 tactic 없음 | 기존 pointwise TCL을 재사용. 동적 `.25 / -1 / 0` 배율 및 scaled-bmm 통과, 오차 `9.5367e-7 / 7.6294e-6 / 0` |

개별 Conv·뷰·scaled-bmm의 허용오차는 `atol=rtol=1e-4`, MaxPool은 0,
원래 stem/stage 시험은 `atol=1e-3, rtol=1e-4`입니다. 허용오차를 완화해서
실패를 통과시키지 않았습니다. MaxPool의 모든 NaN·subnormal·signed-zero 조합을
검증한 것은 아니며, 위 통과는 실제로 시험한 입력 범위에 한정합니다.

512MiB는 생성기가 사용하는 보수적인 논리 중간 텐서 추정이며, 실제 HBM 측정이나
호스트 컴파일러 RAM 보장이 아닙니다. 기본 작은 EDF 경로와 기존 BF16 pool 규칙은
유지하고, 이번 새 경로는 명시적인 coarse 옵션에서만 사용했습니다.

## 속도 해석

stem 전체를 TCL 하나로 만든 20회 warm 측정의 중앙값은 **5.45ms**였습니다.
하지만 이미 큰 Conv TCL 3개로 나눈 경로와 비교한 ABBA 순서의 독립 실행에서는
아래처럼 차이가 흔들렸습니다. 각 실행은 새 프로세스·3회 warmup·30회 측정입니다.

| 순서 | 구성 | 중앙값 |
|---|---|---:|
| A1 | 큰 Conv TCL 3개 | 5.534ms |
| B1 | 9연산을 TCL 하나로 합성 | 5.468ms |
| B2 | 9연산을 TCL 하나로 합성 | 5.763ms |
| A2 | 큰 Conv TCL 3개 | 5.598ms |

즉 **합성 성공은 확인했지만, 이 비교에서 추가 속도 향상은 입증하지 못했습니다**.
7천여 작은 실행 단계의 예전 전체 YOLO 경로와 직접 비교한 수치가 아닙니다.
부분별 시간을 더해 전체 FPS로 환산하지 않습니다. 프로파일링은 각 컴파일 인스턴스별로
따로 수행해 artifact-local graph ID 충돌을 피했습니다.

## 전체 단계에서 새로 드러난 자원 한도

backbone과 neck은 위 연산 차단점을 지나 실제 backend 컴파일에 진입했습니다.
다음 중단은 미지원 연산 오류가 아니라 **cgroup 72GB 메모리 보호 중단**입니다.
사용자가 지정한 75GB 이하를 유지하기 위한 것이며 보호를 해제하지 않았습니다.

| 서버·대상 | 스레드 | 종료까지 | peak cgroup bytes | 결과 |
|---|---:|---:|---:|---|
| 9·neck 전체 | 16 | 114.08초 | 72,011,911,168 | memory_guard |
| 19·backbone 전체 | 16 | 194.94초 | 72,024,379,392 | memory_guard |
| 9·neck 전체 | 8 | 165.73초 | 72,035,741,696 | memory_guard |
| 19·backbone 전체 | 8 | 294.42초 | 72,015,695,872 | memory_guard |
| 9·neck 2분할 첫 단위 | 16 | 109.70초 | 72,006,127,616 | memory_guard |
| 19·backbone 2분할 첫 단위 | 8 | 252.97초 | 72,002,453,504 | memory_guard |
| 9·neck 4분할 전체 | 8 | 517.76초 | 71,589,707,776 | **컴파일·연결 NPU 실행 통과** |

neck은 원본 154개 FX 계산 노드를 `[39,38,39,38]`의 네 구간으로 나눴습니다.
각 실제 컴파일 시간은 `125.72 / 112.81 / 114.29 / 156.78초`였습니다. 원본 캡처의
두 이미지와 연결 실행 결과의 최대 절대오차는 `3.5584e-5 / 3.0518e-5`로 원래 stage
허용오차를 통과했습니다. 각 컴파일 인스턴스의 공식 추적에서 CPU 0건·unknown 0개·
NPU Task 2개를 확인했습니다. dispatch root는 모듈 호출과 tuple 추출만 수행합니다.
중간 텐서는 CPU로 가져오지 않습니다.

warmup 3회 뒤 실제 이미지/반전 이미지를 번갈아 20회 실행한 중앙값은 **3.854ms**입니다.
이는 NPU 상주 입력→neck 최종 CPU 출력까지이며, 컴파일·적재·입력 H2D·다른 YOLO
구간은 제외합니다. neck 전체가 **외부 호출 4회**로 동작한 증거이며, 전체 YOLO가
4번 호출로 동작하거나 259FPS를 달성했다는 뜻은 아닙니다.

유휴 시에도 cgroup 사용량은 9번 약68.3GB, 19번 약67.1GB였습니다. 그중 file
cache가 약65~67GB를 차지했습니다. 파일을 삭제하지 않는 제한적인
`POSIX_FADV_DONTNEED`를 시험했지만 **해당 cgroup의 여유 공간이 늘었다고 확인하지
못했습니다**. 전역 drop_caches·cgroup 한도 변경·다른 서비스 종료는 하지 않았습니다.

`tplmachine.coarse_partition.partition_exported`는 공식 FX `split_module`을 이용해
원래 ATen 그래프를 **2~4개 큰 단위**로 나눕니다. 원본 state를 공유하며, CPU에서
원본 출력과 bitwise 동등성을 먼저 확인합니다. 루트는 모듈 호출과 tuple/list 추출만
허용하고 루트 Tensor 연산·mutation·관찰된 indices 등의 새 계산은 우회하지 않습니다.
이 기능 자체는 CPU 준비 기능이며, NPU 지원 판정이나 자동 패키지 런타임이 아닙니다.

실험 하네스는 각 큰 단위를 coarse TCL+native ATen으로 컴파일하고, 상수와 입력을
NPU에 적재한 뒤 중간 텐서의 CPU 왕복 없이 연결합니다. 최종 결과만 CPU로 가져옵니다.
분할 수는 연산 개수 균등 기준으로, 비용·메모리 최적 분할을 입증한 것은 아닙니다.

## 검사와 재현

### 후기의 독립적인 두 경계

**타일 bias 소유권:** 백본4분할 첫 구간은 194.47초 후
`T3600 / T2589 / T2592`, 512byte FP32 소유권 충돌로 실패했습니다. 이것은 메모리
중단이 아니며 peak은70,484,410,368bytes였습니다. 텐서 ID만으로 원본 노드를
단정하지 않았습니다. 별도의 합성 입력을 쓰는 2Conv 이웃 사례에서도 57.68초 후
`T1056 / T717 / T718`, 256byte 소유권 충돌을 재현했습니다. 이 이웃 사례는
C64→K128, 3×3/stride2/pad1→SiLU→128채널 1×1 연결이며 실제 체크포인트 전체가
아닙니다. 가중치와 bias 타일에 clone을 넣어도 같은 오류가 났습니다.

각 타일의 FP32 projection을 쓴 뒤 결합하고, 전체 power-of-two 채널 블록에 bias를
한 번 더하는 후보는 실제 NPU에서 통과했습니다. 컴파일62.91초, 최대 절대오차
`5.1409e-7 / 5.3644e-7`, `atol=rtol=1e-4`, CPU0건·unknown0개·NPU Task2개입니다.
현재 확인한 것은 이 데이터 흐름 변경의 효과이며 컴파일러 내부 owner 병합의 모든
원인을 입증한 것은 아닙니다. 실제 백본 재검증은 별도로 수행합니다.

**80채널 투영 범위:** 디코더의 실제 `conv2d_3`를 따로 캡처했습니다.
입력`[1,64,80,80]`, W`[80,64,1,1]`, bias`[80]`, stride1/pad0입니다.
원본 가중치 바인딩은
`model/23/one2one_cv3/0/one2one_cv3/0/0/one2one_cv3/0/0/1/conv/Conv.{weight,bias}`입니다.
캡처 복사와 원본 디코더 CPU 출력은 두 이미지 모두 bitwise 일치를 확인했습니다.
fixture SHA256은`1ad9de1d783099b69619655a9399bbd144f9151774adb1e9c989bb43e0c5fe46`입니다.

native Conv, 단일 FP32 TCL, bias를 밖으로 옮긴 단일 TCL이 모두 약4초 이내에
`Fail to cover valid range; 80 vs128`로 실패했습니다. 따라서 이 문제는 전체 모델
없이 단일 출력층만으로 재현할 수 있으며, bias 위치 이동만으로 해결되지 않습니다.

원래 출력 채널을 **64+16으로 나누고 각 블록 안에서 원래 bias를 적용한 뒤 SDK
그래프 안에서 결합**하면 NPU 검증을 통과했습니다. 최종 공통 규칙의 실제 결과는
컴파일17.11초, 최대 절대오차`4.0531e-6 / 3.8147e-6`, CPU0건·unknown0개·Task2개,
warm20회 중앙값 **0.463ms**입니다. 원본80채널·FP32 출력과 허용오차1e-4를 유지하며,
원래 모델의 클래스 수를128로 바꾸거나 정밀도를 낮추지 않습니다.

`coarse_output_channel_tiles`는 이제 모델 이름 대신 논리 출력 채널을 내림차순
2의 거듭제곱 블록으로 나누고, 각 블록 안에서도 512MiB 추정을 만족하는 power-of-two
타일을 선택합니다. 여전히 최대8타일·전체F누산을 유지합니다. 한 타일짜리 논리 블록은
bias를 TCL 안에 두고, 여러 타일인 논리 블록만 결합 후 그 블록의 bias를 한 번 더합니다.
80/96채널 등에서는 전체 비정렬 bias를 다시 broadcast하지 않습니다.
coarse 경로의 일반 FP32 1×1 중 비거듭제곱 출력만 이 규칙에 자동 진입합니다.
기존 일반 power-of-two 1×1과 grouped/depthwise 1×1의 native 선택은 유지합니다.

공통 규칙 CPU 검사에서는 Torch가 추가한 `_guards_fn`까지 TCL 모듈 수로 세거나,
내부 SSA 출력 이름을 외부 ABI로 비교한 테스트 오류를 수정했습니다. 최종 검사는
실제 TCL 모듈 수·입력 명세·출력 tree/shape/dtype/stride·동적 W/bias 값을 확인합니다.

- depthwise까지의 완전한 소스 스냅샷 CPU 회귀: **873 passed, 3 skipped,
  803 subtests**. 첫 archive가 JSON fixture를 빠뜨려 난 검사 실패는 파일을 포함해
  다시 수행했으며, 연산 코드 오류로 집계하지 않았습니다.
- 후속 scalar/pool CPU 검사: **12개 통과**.
- 분할 helper의 실제 Torch CPU 검사: **5개 통과**. 첫 실행의 테스트 메시지 정규식
  오타만 바로잡았으며, 원본 실패와 재실행 로그를 모두 보존했습니다.
- 최신 전체 소스 회귀와 큰 단계 NPU 실행의 결과는 별도 실행 receipt로 관리합니다.
  이 문서의 개별 통과로 전체 YOLO26이 완성됐다고 판정하지 않습니다.

앞선 전체 CPU suite는 995개를 수집했고, 두 시도 모두 470개 통과·1개 skip까지
진행한 뒤 테스트 프로세스용 보수적인 별도 2GB 보호에서 멈췄습니다. 관찰된 assertion
실패는 0개이나 **전체 통과로 기록하지 않습니다**. fork된 Torch 프로세스들의 RSS는
공유 페이지를 중복 합산하므로 두 번째는 PSS도 확인했습니다. 사용자 지정 75GB와
전체 cgroup 72GB 한도를 넘긴 실패는 아닙니다. 이번에 추가한 partition 5개·pool 4개·
scalar 8개는 모두 통과했습니다. Rust 도구 부재 등 기존 skip을 NPU 성공으로 취급하지
않습니다.

이후 NPU 작업이 끝난 9번에서 전체 cgroup **72GB 보호만 적용**해 최신 소스를
다시 검사했고, **992 passed, 3 skipped, 56 warnings / 43.87초**로 완료했습니다.
guard wall time은45.86초, peak cgroup은69,604,020,224bytes입니다. 앞선 별도
테스트용 2GB 한도는 사용자 한도가 아니었으며, 사용자 메모리 상한은 유지했습니다.
skip3개는 Rust 실행 파일 없음, 해당 Torch export의 cast overload 차이,
명시적인 신뢰된 native scheduler 미설정입니다. CI나 실제 NPU 검사를 이 CPU
회귀 결과에 포함하지 않았습니다.

위 후기 규칙까지 포함한 최종 전체 CPU 회귀는 **1,001 passed, 3 skipped,
64 warnings /49.02초**로 끝났습니다. guard wall50.90초, peak69,790,351,360bytes입니다.
skip 사유는 위와 같습니다. 이전 992개 통과는 이 후기 수정 전의 결과로 보존했습니다.

19번에서는 다른 프로세스 사용량이 증가한 상태에서 bias 수정 백본4분할도
344.72초 후72GB 보호에 닿았습니다. 후기 재시도는 사용자 상한75GB보다 낮은
**작업 중단선73.5GB·50ms 감시·4컴파일 스레드**를 사용합니다. 전역 cgroup 설정을
바꾸거나 다른 프로세스를 종료하지 않았고, guard는75GB 설정을 작업 시작 전에
거부하도록 검사했습니다. 9번은 기존72GB 보호를 유지합니다.

백본 샘플 캡처는 원래 이름이 `bus / mirrored_bus`였는데 최초 하네스가 `mirror`를
가정해 사전검사에서 실패했습니다. 케이스 이름을 캡처 계약에서 읽도록 고쳤습니다.
컴파일을 시작하기 전의 하네스 오류이며 모델 또는 SDK 컴파일 오류가 아닙니다.

핵심 파일은 `coarse_padding.py`, `tcl_conv2d.py`, `spatial_convolution.py`,
`coarse_convolution.py`, `pooling_rules.py`, `coarse_scalars.py`, `coarse_partition.py`입니다.
테스트는 각 helper의 동명 CPU 검사 및 `tests/hardware/repro_coarse_conv.py`,
`benchmark_coarse_chain.py`, `repro_coarse_view_conv.py`에 있습니다.

원본 fixture를 다시 다운로드하지 않고, 9번의 다음 고정 캡처를 재사용할 수 있습니다.

```bash
SDK=/root/miniconda3/envs/furiosa02/bin/python
BASE=/root/.cache/fury-depthwise-outer-rows-20261125
export PYTHONPATH="$BASE/coarse-partition-source:/root/.cache/fury-dual-flux3-20261124/runtime-099"
RAYON_NUM_THREADS=8 OMP_NUM_THREADS=2 "$SDK" "$BASE/replay_coarse_partitions.py" \
  --captured "$BASE/coarse-neck-captured" --parts 4 --output "$BASE/new-neck-four-run"
```

출력은 새 디렉터리를 사용합니다. 실제 운영 호출에는 같은 `porting_job_guard.py`의
72GB 메모리 보호와 NPU lease를 유지해야 합니다. 하네스 자체는 수치·폴백·추적
게이트를 적용하지만, 위 한 줄은 외부 메모리 감시 명령을 생략한 재현 인자 예시입니다.

가중치를 제외한 실제 결과·실패 스택·TCL·추적은 로컬 작업 폴더의
`reports/yolo26-coarse-followup-20261126/server9/`, `server19/`에 보관했습니다.
원격 작업의 `result.json`과 상위 guard `result.json`을 함께 확인해야 합니다.
강제 중단된 작업의 내부 `status=compiling`은 성공이나 현재 실행 중이라는 뜻이 아닙니다.

전체 YOLO26 추론·40FPS·mAP·독립 FXBX 재로드는 미검증입니다. 새 모델은 게시하지
않았습니다. main 병합과 GitHub CI도 위 수치·NPU 통과 항목에 포함하지 않습니다.

현재 새 TCL 그래프는 fresh `CompileModule.from_exported` 경로로 시험합니다.
향후 기존 `direct_runtime.prepare_model`의 저장 Runnable 재사용에 연결하려면
`furiosa.dfg`의 컴파일 시점 내용/TCL 해시를 재사용 키에 포함하거나 그 경로의 재사용을
금지해야 합니다. 현재 metadata-only binding 키만으로 같은 ABI의 서로 다른 TCL을
구분한다고 보장할 수 없으므로 이번 coarse 경로를 기본 캐시 경로에 자동 연결하지
않았습니다.
